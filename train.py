import numpy as np
import random
import argparse
import os
import sys
import wandb # IT IS NECESSARY TO LOGIN TO YOUR WANDB ACCOUNT ON TERMINAL WITH API KEY
import pandas as pd
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from metrics import calculate_accuracy, calculate_precision_recall_f1score, calculate_rouge_l, calculate_bleu
from utils import save_model, save_model_llama
from dataloaders.surgicalGPT_Classification import SurgicalGPTCholec80Dataset, SurgicalGPTPSIAVADataset, SurgicalGPTEndoVis18Dataset
from dataloaders.surgicalGPT_Generation import SurgicalGPTEndoVis18Dataset_Generation
from dataloaders.surgicalGPT_396k import SurgicalGPTSurg396KDataset_Generation
from models.lvgpt import LVGPTClassification
from models.VLM_llama import VLM_LLaMA_Generation
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from sklearn.exceptions import UndefinedMetricWarning
import warnings
from transformers.utils import logging
import datetime
logging.set_verbosity_error()
warnings.filterwarnings(
    "ignore",
    message="enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.norm_first was True",
    category=UserWarning,
)

def set_seed(seed: int = 42):
    """
    Set the random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

def _norm_dtype(val: torch.dtype | str) -> torch.dtype:
    """
    Normalize the dtype input to a torch.dtype object.
    """
    import torch
    if isinstance(val, torch.dtype):
        return val
    if isinstance(val, str):
        # accetta "bfloat16" o "torch.bfloat16"
        key = val.replace("torch.", "")
        return DTYPE_MAP[key]
    # fallback
    return torch.bfloat16

def setup_ddp():
    """
    Initialize the process for Multi GPU Training
    """
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        device_id=local_rank,
        timeout=datetime.timedelta(seconds=3600),
    )
    device = torch.device(f"cuda:{local_rank}")
    return dist.get_rank(), dist.get_world_size(), local_rank, device

def cleanup_ddp():
    """
    Clean up the DDP process group.
    """
    dist.destroy_process_group()

def is_main_process():
    """
    Check if the current process is the main process (rank 0).
    """
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0

def _is_dist():
    return dist.is_available() and dist.is_initialized()

def str2bool(v: str) -> bool:
    """
    Convert a string to a boolean value.
    """
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")

def build_param_groups_llama(model: nn.Module, lr_lora: float = 5e-6, lr_vision: float = 5e-5, weight_decay: float = 1e-2) -> list[dict]:
    """
    Build parameter groups for the optimizer with separate learning rates
    and weight decay for different parts of a multimodal model.
    Returns a list of parameter groups suitable for optimizers like AdamW.
    This enables fine-grained control of learning rates and regularization.
    """
    decay, no_decay = set(), set()
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(x in n for x in ["bias", "LayerNorm.weight", "layernorm", "ln.", "rmsnorm","rms_norm","norm"]):
            no_decay.add(n)
        else:
            decay.add(n)

    def bucket(names, filt):
        return [p for n, p in model.named_parameters() if p.requires_grad and filt(n)]

    vis_filter = lambda n: ("vision.adapter" in n) or ("vision.projector" in n) or ("vision.pool" in n or ("crossmodal_layer" in n))
    lora_filter = lambda n: ("lora_" in n)

    groups = [
        {"params": bucket(decay,  lambda n: vis_filter(n) and (n in decay)),     "lr": lr_vision, "weight_decay": weight_decay},
        {"params": bucket(no_decay,lambda n: vis_filter(n) and (n in no_decay)), "lr": lr_vision, "weight_decay": 0.0},
        {"params": bucket(decay,  lambda n: lora_filter(n) and (n in decay)),    "lr": lr_lora,   "weight_decay": weight_decay},
        {"params": bucket(no_decay,lambda n: lora_filter(n) and (n in no_decay)),"lr": lr_lora,   "weight_decay": 0.0},
    ]

    # Remove empty param groups
    groups = [g for g in groups if len(g["params"]) > 0]

    # Additionally, include any gamma parameters if they exist
    gamma_params = [p for n,p in model.named_parameters()
                if p.requires_grad and ("gamma_txt" in n or "gamma_vis" in n)]
    if gamma_params:
        groups.append({"params": gamma_params, "lr": lr_lora, "weight_decay": 0.0})

    return groups

def build_scheduler(optimizer: torch.optim.Optimizer, num_training_steps: int, warmup_ratio: float = 0.05, kind: str = "linear"):
    """
    Build a learning rate scheduler.
    """
    num_warmup_steps = max(1, int(warmup_ratio * num_training_steps))
    if kind == "linear":
        return get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps
        )
    elif kind == "cosine":
        return get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps
        )
    else:
        raise ValueError("kind must be 'linear' or 'cosine'")

def train_one_epoch(model: nn.Module, dataloader: torch.utils.data.DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device, epoch: int) -> tuple[float, float, float, float, float]:
    """
    Train the model for one epoch (CLASSIFICATION).
    Args:
        model: Model to be trained.
        dataloader: Training DataLoader.
        criterion: Loss function.
        optimizer: Optimizer.
        device: Device to run the training on.
    Returns:
        float: Average loss for the epoch.
    """
    model.train()
    loss = 0.0
    truths = None
    predictions = None
    scores = None
    for batch in tqdm(dataloader, desc=f"Training Epoch {epoch}", leave=False, disable=not sys.stdout.isatty()):
        img_loc, img, question, label = batch
        img = img.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(img, question)
        batch_loss = criterion(outputs, label)
        batch_loss.backward()
        optimizer.step()
        if torch.is_tensor(img):
            batch_size = img.shape[0]
        else:
            first_key = next(iter(img))
            batch_size = img[first_key].shape[0]
        loss += batch_loss.item()*batch_size

        s, pred = torch.max(F.softmax(outputs, dim = 1).detach(), 1) # (B)
        if truths is None:
            truths = label.detach().cpu()
        else:
            truths = torch.cat((truths, label.detach().cpu()), dim=0)

        if predictions is None:
            predictions = pred.detach().cpu()
        else:
            predictions = torch.cat((predictions, pred.detach().cpu()), dim=0)

        if scores is None:
            scores = s.detach().cpu()
        else:
            scores = torch.cat((scores, s.detach().cpu()), dim=0)
        
    accuracy = calculate_accuracy(truths.numpy(), predictions.numpy())
    loss = loss/len(dataloader.dataset)
    precision, recall, f1 = calculate_precision_recall_f1score(truths.numpy(), predictions.numpy(), average='macro')
    print(f"Epoch: {epoch}, Train Loss: {loss:.4f}, Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}")

    if is_main_process():
        wandb.log({
            "epoch": epoch,
            "train/loss": loss,
            "train/accuracy": accuracy,
            "train/precision": precision,
            "train/recall": recall,
            "train/f1": f1
        })

    return loss, precision, recall, f1, accuracy

def train_one_epoch_generation_llama(model: nn.Module, dataloader: torch.utils.data.DataLoader, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler._LRScheduler | None, device: torch.device, epoch: int, grad_clip: float = 1.0, grad_accum_steps: int = 2, log_every_steps: int = 100) -> float:
    """
    Train the model for one epoch for sentence generation.
    Args:
        model: Model to be trained.
        dataloader: Training DataLoader.
        optimizer: Optimizer.
        scheduler: Learning rate scheduler.
        device: Device to run the training on.
        epoch: Current epoch number.
        grad_clip: Gradient clipping value.
        grad_accum_steps: Number of gradient accumulation steps.
        log_every_steps: Logging frequency in steps.
    """
    model.train()
    total_loss = 0.0
    total_batches = 0
    optimizer.zero_grad(set_to_none=True)

    total_lm_nll = 0.0
    total_lm_tok = 0
    total_combined_loss = 0.0
    running_batches = 0

    sum_lm_nll_epoch = 0.0
    sum_lm_tok_epoch = 0

    for step, batch in enumerate(
        tqdm(dataloader, desc=f"Training Epoch {epoch}", leave=False, disable=not sys.stdout.isatty()),
        start=1
    ):
        img_loc, img, questions, answers = batch
        img = img.to(device, non_blocking=True)
        out = model(img, questions, answers, prompt_loss_weight=args.prompt_loss_weight, contrastive_loss_weight=args.contrastive_loss_weight) # LLM output object with 'loss' attribute
        loss = out.loss / grad_accum_steps
        total_combined_loss += float(out.loss.item())
        running_batches += 1


        loss.backward()
        if step % grad_accum_steps == 0:
            if grad_clip is not None:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad),
                    grad_clip
                )
                if is_main_process():
                    wandb.log({
                        "train/grad_norm": float(grad_norm),
                    }, commit=False)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        total_loss += float(out.loss.item())
        total_batches += 1

        total_lm_nll += float(out.lm_nll_sum.item())
        total_lm_tok += int(out.lm_tok_cnt.item())

        sum_lm_nll_epoch += float(out.lm_nll_sum.item())
        sum_lm_tok_epoch += int(out.lm_tok_cnt.item())

        progress = (step / len(dataloader)) * 100
        global_step = (epoch - 1) * len(dataloader) + step

        if (step % log_every_steps) == 0 or (step == len(dataloader)):
            avg_so_far = (total_lm_nll / max(1, total_lm_tok)) if total_lm_tok > 0 else float("inf")
            ppl_so_far = math.exp(avg_so_far) if (avg_so_far != float("inf") and avg_so_far < 20) else float("inf")

            if is_main_process():
                wandb.log({
                    "global_step": (epoch - 1) * len(dataloader) + step,
                    "train/step_loss": avg_so_far,
                    "train/step_perplexity": ppl_so_far,
                    "train/step_loss_batch_scalar": float(out.loss.item()),
                    "train/epoch_progress": progress
                }, commit=True)

            total_lm_nll = 0.0
            total_lm_tok = 0
        else:
            progress = step / len(dataloader)
            global_step = (epoch - 1) * len(dataloader) + step
            if is_main_process():
                wandb.log({
                    "global_step": global_step,
                    "train/epoch_progress": (step / len(dataloader)) * 100
                }, commit=True)
    
    if (total_batches % grad_accum_steps) != 0:
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad),
                grad_clip
            )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()

    epoch_loss_tok = sum_lm_nll_epoch / max(1, sum_lm_tok_epoch)
    epoch_ppl = math.exp(epoch_loss_tok) if epoch_loss_tok < 20 else float("inf")

    if is_main_process():
        print(f"Epoch {epoch} — Token Loss: {epoch_loss_tok:.6f}, Perplexity: {epoch_ppl:.3f}")
        wandb.log({
            "epoch": epoch,
            "train/epoch_loss": epoch_loss_tok,
            "train/epoch_perplexity": epoch_ppl
        })

    return epoch_loss_tok

def evaluate(args: dict, epoch: int, model: nn.Module, dataloader: torch.utils.data.DataLoader, criterion: nn.Module, device: torch.device, save_output: bool = False, save_path: str | None = None) -> tuple[float, float, float, float, float]:
    """
    Evaluate the model (CLASSIFICATION).
    Args:
        model: Model to be evaluated.
        dataloader: Validation DataLoader.
        criterion: Loss function.
        device: Device to run the evaluation on.
    Returns:
        float: Average loss for the evaluation.
    """
    model.eval()
    loss = 0.0
    truths = None
    predictions = None
    scores = None
    files = list()

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False, disable=not sys.stdout.isatty()):
            img_loc, img, question, label = batch
            img = img.to(device, non_blocking=True)
            label = label.to(device)
            outputs = model(img, question) # (B, num_class)
            batch_loss = criterion(outputs, label)
            if torch.is_tensor(img):
                batch_size = img.shape[0]
            else:  # BatchFeature
                first_key = next(iter(img))
                batch_size = img[first_key].shape[0]              # B
            loss += batch_loss.item()*batch_size # multiply by batch size to get total loss for the batch

            s, pred = torch.max(F.softmax(outputs, dim = 1).detach(), 1) # (B)
            if truths is None:
                truths = label.detach().cpu()
            else:
                truths = torch.cat((truths, label.detach().cpu()), dim=0)

            if predictions is None:
                predictions = pred.detach().cpu()
            else:
                predictions = torch.cat((predictions, pred.detach().cpu()), dim=0)

            if scores is None:
                scores = s.detach().cpu()
            else:
                scores = torch.cat((scores, s.detach().cpu()), dim=0)

            files.extend(list(img_loc))

    accuracy = calculate_accuracy(truths.numpy(), predictions.numpy())
    loss = loss/len(dataloader.dataset)
    precision, recall, f1 = calculate_precision_recall_f1score(truths.numpy(), predictions.numpy(), average='macro')

    if is_main_process():
        print(f"Validation Loss: {loss:.4f}, Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}")
        wandb.log({
            "epoch": epoch,
            "val/loss": loss,
            "val/accuracy": accuracy,
            "val/precision": precision,
            "val/recall": recall,
            "val/f1": f1
        })

    if save_output and save_path is not None:
        """
        Save the evaluation outputs to a CSV file.
        Args:
            save_path (str): Path to save the CSV file.
        """
        out_dir = os.path.join(args.save_dir, "text_files")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "labels.txt"), "w") as f:
            f.write(str(truths.numpy().tolist()))
        with open(os.path.join(out_dir, "predictions.txt"), "w") as f:
            f.write(str(predictions.numpy().tolist()))

        if args.dataset == "m18":
            classes = ['kidney', 'Idle', 'Grasping', 'Retraction', 'Tissue_Manipulation',
                        'Tool_Manipulation', 'Cutting', 'Cauterization', 'Suction', 
                        'Looping', 'Suturing', 'Clipping', 'Staple', 'Ultrasound_Sensing',
                        'left-top', 'right-top', 'left-bottom', 'right-bottom']
        elif args.dataset == "c80":
            classes = ['no', 'calot triangle dissection', 'yes', '1', '2', 'gallbladder dissection', 
                        'clipping cutting', 'gallbladder retraction', '0', 'cleaning coagulation', 
                        'gallbladder packaging', 'preparation', '3']
        elif args.dataset == "psi":
            classes = ["top left", "top right", "bottom left", "bottom right",
                "Complejo_venoso_dorsal", "Control_Pediculos", "Espacio_de_Retzius", "Fascia_Denonvilliers","Id_Cuello_Vesical", 
                "LPAD", "LPAI", "Rec_Cuello_Vesical", "Separacion_Prostata_Uretra", "Tiempo_muerto", "Vesículas_Seminales",
                "Anudar", "Clip_Pediculos", "Corte", "Corte_Prostata", "Corte_Vejiga", "Diseccion_Denon", "Diseccion_Ganglios_Iliacos",
                "Diseccion_Ganglios_Obturadores", "Diseccion_Prevesical", "Diseccion_Prostata", "Diseccion_Seminal", "Empacar_Ganglios",  
                "Empacar_Prostata", "Halar_sutura", "Id_Vena_Arteria_Iliaca", "Pasar_Aguja_Cuello", "Pasar_Aguja_Cvdp", "Pasar_Aguja_Uretra", 
                "Succion","Sujetar_Prostata"]
            
        records = [
            {
                "Img": files[i],
                "Ground Truth": classes[truths.numpy().tolist()[i]],
                "Prediction": classes[predictions.numpy().tolist()[i]]
            }
            for i in range(len(truths.numpy().tolist()))
        ]
        df = pd.DataFrame.from_records(records)
        parts = args.save_dir.strip("/").split("/") # save_dir needs to be something like ckpts/trial_c80_rs18_v0_btv2_zeros
        csv_name = parts[1]
        csv_path = os.path.join(args.save_dir, f"{csv_name}_eval.csv")
        df.to_csv(csv_path, index=False)

    return loss, precision, recall, f1, accuracy

def evaluate_generation_llama(args: dict, epoch: int, model: nn.Module, dataloader: torch.utils.data.DataLoader, device: torch.device, save_output: bool = False, save_path: str | None = None, max_new_tokens: int = 16, num_beams: int = 1, use_stemmer: bool = True, smoothing: bool = True) -> tuple[float, float, float]:
    """
    Evaluate the model in generation.
    Args:
        model: Model to be evaluated.
        dataloader: Validation DataLoader.
    device: Device to run the evaluation on.
    Returns:
        float: Average loss for the evaluation.
    """
    model.eval()
    total_loss = 0.0
    total_batches = 0

    total_lm_nll = 0.0
    total_lm_tok = 0

    all_refs, all_hyps, all_files, all_qs = [], [], [], []

    raw_model = model.module if isinstance(model, DDP) else model

    with torch.inference_mode():
        for batch in tqdm(dataloader, desc="Evaluating (Generation)", leave=False, disable=not sys.stdout.isatty()):
            img_loc, img, questions, answers = batch
            img = img.to(device, non_blocking=True)
            out = model(img, questions, answers)
            loss = float(out.loss.item())

            if hasattr(out, "lm_nll_sum") and hasattr(out, "lm_tok_cnt"):
                total_lm_nll += float(out.lm_nll_sum.item())
                total_lm_tok += int(out.lm_tok_cnt.item())

            total_loss += loss
            total_batches += 1

            hyps = raw_model.generate(
                img,
                questions,
                max_new_tokens=max_new_tokens,
                num_beams=args.num_beams,
                eos_token_id=None,
                temperature = args.temperature,
                top_p = args.top_p,
                do_sample = args.do_sample
            )

            all_refs.extend(list(answers))
            all_hyps.extend(hyps)
            all_files.extend(list(img_loc))
            all_qs.extend(list(questions))

    val_loss = (total_lm_nll / max(1, total_lm_tok)) if total_lm_tok > 0 else float("inf")
    perplexity = math.exp(val_loss) if (val_loss != float("inf") and val_loss < 20) else float("inf")

    bleu = calculate_bleu(
        references=all_refs,
        hypotheses=all_hyps,
        max_n=4,
        smoothing=smoothing
    )
    rougeL = calculate_rouge_l(
        references=all_refs,
        hypotheses=all_hyps,
        use_stemmer=use_stemmer
    )

    if is_main_process():
        print(f"Validation Loss: {val_loss:.6f}, Perplexity: {perplexity:.3f}, BLEU: {bleu:.4f}, ROUGE-L: {rougeL:.4f}")
        wandb.log({
            "epoch": epoch,
            "val/loss": val_loss,
            "val/perplexity": perplexity,
            "val/bleu": bleu,
            "val/rougeL": rougeL
        })

    if save_output and save_path is not None:
        out_dir = os.path.join(args.save_dir, "text_files")
        os.makedirs(out_dir, exist_ok=True)
        records = [
            {
                "Img": all_files[i],
                "Question": all_qs[i],
                "Reference": all_refs[i],
                "Hypothesis": all_hyps[i]
            }
            for i in range(len(all_hyps))
        ]
        df = pd.DataFrame.from_records(records)
        parts = args.save_dir.strip("/").split("/")
        csv_name = parts[-1] if parts else "eval"
        csv_path = os.path.join(args.save_dir, f"{csv_name}_gen_eval_llama.csv")
        df.to_csv(csv_path, index=False)

    return val_loss, bleu, rougeL

if __name__ == "__main__":

    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

    parser = argparse.ArgumentParser(description="Train LVGPT model for surgical VQA classification tasks.")
    parser.add_argument('--model_version', type=str, default='rs18', choices=['rs18', 'vit', 'swin', 'llama'], help='Model version to determine visual feature extractor (for GPT2) or wheter to use llama.')
    parser.add_argument('--model_subversion', type=str, default='v0', choices=['v0', 'v1', 'v2', 'v3'], help='Model subversion to determine how the image is processed. Only used in classification')
    parser.add_argument('--dataset', type=str, default='c80', choices=['m18', 'm18_generation', 'c80', 'psi', 'surg396k'], help='Dataset to determine text embedder.')
    parser.add_argument('--tokenizer_version', type=str, default='btv2', choices=['btv2', 'gpt2v1'], help='Tokenizer version to determine text tokenizer. Only used in classification.')
    parser.add_argument('--max_length', type=int, default=30, help='Maximum sequence length for text input.')
    parser.add_argument('--visual_pos_emb', type=str, default=None, choices=[None, 'zeros', 'pos'], help='Type of positional embeddings for visual tokens. Only used in classification.')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training.')
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to checkpoint to resume training.')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs to train.')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to save checkpoints. Something like ckpts/trial_c80_rs18_v0_btv2_zeros')
    parser.add_argument('--embedding_dim', type=int, default=768, help='Dimension of the embeddings.')
    parser.add_argument('--lr', type=float, default=5e-6, help='Generical learning rate for the optimizer.')
    parser.add_argument('--weight_decay', type=float, default=1e-2, help='Weight decay for the optimizer.')
    parser.add_argument('--num_class', type=int, default=12, help='Number of classes for classification.')
    parser.add_argument('--save_output', type = str2bool, default=False, help='Whether to save evaluation outputs (the generated answers in a CSV file).')
    parser.add_argument('--num_workers', type=int, default=1, help='Number of workers for data loading.')
    parser.add_argument('--task', type=str, default='classification', choices=['classification', 'generation'], help='Whether to perform classification or sentence generation.')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='Value of clipping norm.')

    parser.add_argument('--llama_model_name', type=str, default='meta-llama/Meta-Llama-3.1-8B', help='Name of the LLaMA model from HuggingFace Hub.')
    parser.add_argument('--load_in_4bit', type=str2bool, default=True, help='Whether to load the LLaMA model in 4-bit precision.')
    parser.add_argument('--compute_dtype', type=str, default='bfloat16', choices=['float16', 'bfloat16', 'float32'], help='Data type for computation in LLaMA model.')
    parser.add_argument('--lora_r', type=int, default=16, help='LoRA rank.')
    parser.add_argument('--lora_alpha', type=int, default=32, help='LoRA alpha.')
    parser.add_argument('--lora_dropout', type=float, default=0.05, help='LoRA dropout rate.')
    parser.add_argument('--lora_targets', type=str, nargs='+', default=("q_proj","v_proj"), help='List of target modules for LoRA adaptation in LLaMA model.')
    parser.add_argument('--max_prompt_len', type=int, default=64, help='Maximum length of the prompt for LLaMA model.')
    parser.add_argument('--padding_side', type=str, default='left', choices=['left', 'right'], help='Padding side for the tokenizer in LLaMA model.')
    parser.add_argument('--add_context', type=str2bool, default=True, help='Whether to add context to the prompt in LLaMA model.')
    parser.add_argument('--grad_accum_steps', type=int, default=2, help='Number of gradient accumulation steps for LLaMA model training.')
    parser.add_argument('--two_phase_training', type=str2bool, default=False, help='Whether to use two-phase training for LLaMA model.')
    parser.add_argument('--max_new_tokens', type=int, default=16, help='Maximum number of new tokens to generate during evaluation.')
    parser.add_argument('--num_beams', type=int, default=5, help='Number of beams for beam search during evaluation.')
    parser.add_argument('--temperature', type=float, default=0.8, help='Temperature for sampling during generation.')
    parser.add_argument('--top_p', type=float, default=0.9, help='Top-p (nucleus) sampling parameter during generation.')
    parser.add_argument('--do_sample', type=str2bool, default=False, help='Whether to use sampling during generation.')
    parser.add_argument('--lora_lr', type=float, default=5e-6, help='Learning rate for LoRA parameters during two-phase training.')
    parser.add_argument('--vision_lr', type=float, default=5e-5, help='Learning rate for vision parameters during two-phase training.')
    parser.add_argument('--use_pooler', type=str2bool, default=True, help='Whether to use pooler output from LLaMA model.')
    parser.add_argument('--use_adapter', type=str2bool, default=False, help='Whether to use adapter layers in the vision encoder.')
    parser.add_argument('--prompt_loss_weight', type=float, default=0.1, help='Weight for the prompt loss during two-phase training.')
    parser.add_argument('--contrastive_loss_weight', type=float, default=0.1, help='Weight for the contrastive loss during two-phase training.')
    parser.add_argument('--use_crossmodal', type=str2bool, default=False, help='Whether to use cross-modal attention.')
    parser.add_argument('--log_every_steps', type=int, default=100, help='Logging frequency during training')
    parser.add_argument('--num_cross_layers', type=int, default=1, help="Number of Cross Modal Layers used by the VQA sentence generation model.")

    args = parser.parse_args()
    set_seed()
    USE_DDP = (
        args.task == "generation"
        and torch.cuda.is_available()
        and "LOCAL_RANK" in os.environ
    )
    if not USE_DDP and "LOCAL_RANK" in os.environ:
        if int(os.environ["LOCAL_RANK"]) != 0:
            sys.exit(0)

    if USE_DDP:
        rank, world_size, local_rank, device = setup_ddp()
    else:
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dist.is_available() and dist.is_initialized():
        torch.manual_seed(42 + rank)
        np.random.seed(42 + rank)
        random.seed(42 + rank)

    if is_main_process():
        print(f"Using device: {device} | rank={rank}, world_size={world_size}")
        print(f"Task: {args.task}, Model Version: {args.model_version}, Model Subversion: {args.model_subversion}, Dataset: {args.dataset}, Tokenizer Version: {args.tokenizer_version}, Visual Positional Embeddings: {args.visual_pos_emb}")

    start_epoch = 1
    best_epoch = [0]
    best_results = [0.0]
    epochs_since_improvement = 0

    DTYPE_MAP = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    llama_dtype = DTYPE_MAP[args.compute_dtype]

    if args.dataset == "m18":
        args.num_class = 18
    elif args.dataset == "c80":
        args.num_class = 13
    elif args.dataset == "psi":  
        args.num_class = 35
    else:
        pass

    if args.checkpoint is None and args.task=="classification":
        model = LVGPTClassification(num_class = args.num_class, embedding_dim = args.embedding_dim, model_version = args.model_version, model_subversion = args.model_subversion, dataset = args.dataset, tokenizer_version = args.tokenizer_version, max_length = args.max_length, visual_positional_embeddings = args.visual_pos_emb)
        model = model.to(device)
        optimizer = optim.AdamW(model.parameters(), lr = args.lr, weight_decay= args.weight_decay)
        if is_main_process():
            wandb.init(
                project="surgicalgpt",
                name=os.path.basename(args.save_dir),
                config=vars(args)
            )
    elif args.checkpoint is None and args.task=="generation" and args.model_version != "llama":
        raise ValueError("Only LLaMA model is supported for generation task. Please set --model_version llama.")
    elif args.checkpoint is None and args.task=="generation" and args.model_version == "llama":
        assert args.dataset == "m18_generation" or args.dataset == "surg396k", "Use --dataset m18_generation or surg396k for sentence generation"
        model = VLM_LLaMA_Generation(
            llama_model_name = args.llama_model_name,
            load_in_4bit = args.load_in_4bit,
            compute_dtype = llama_dtype,
            lora_r = args.lora_r,
            lora_alpha = args.lora_alpha,
            lora_dropout = args.lora_dropout,
            lora_targets = args.lora_targets,
            max_prompt_len = args.max_prompt_len,
            padding_side = args.padding_side,
            add_context = args.add_context,
            use_pooler = args.use_pooler,
            use_adapter = args.use_adapter,
            use_crossmodal = args.use_crossmodal,
            num_cross_layers = args.num_cross_layers
        ).to(device)

        if dist.is_available() and dist.is_initialized():
            model = DDP(model, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False, find_unused_parameters=True, bucket_cap_mb=50)

        raw_model = model.module if isinstance(model, DDP) else model
        if not args.two_phase_training:
            for name, p in raw_model.named_parameters():
                if "lora_" in name or "loraA" in name or "lora_B" in name:
                    p.requires_grad = True

        param_groups = build_param_groups_llama(
            raw_model,
            lr_lora=args.lora_lr,
            lr_vision=args.vision_lr,
            weight_decay=args.weight_decay
        )
        optimizer = optim.AdamW(param_groups, betas=(0.9, 0.99))

        if is_main_process():
            wandb.init(
                project="surgicalgpt_generation_llama3",
                name=os.path.basename(args.save_dir),
                config=vars(args)
            )
    else:
        if is_main_process():
            print(f"Resuming training from checkpoint")
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        config = checkpoint['config']
        start_epoch = checkpoint['epoch'] + 1
        best_epoch = checkpoint['best_epoch']
        best_results = checkpoint['best_results']
        epochs_since_improvement = checkpoint['epochs_since_improvement']

        task_ckpt = config.get('task', args.task)
        if task_ckpt == 'generation' and config.get('model_version', args.model_version) != "llama":
            raise ValueError("Only LLaMA model is supported for generation task. Please set --model_version llama.")
        elif task_ckpt == 'generation' and config.get('model_version', args.model_version) == "llama":
            cfg = {k: config[k] for k in [
                'llama_model_name','load_in_4bit','compute_dtype','lora_r','lora_alpha',
                'lora_dropout','lora_targets','max_prompt_len','padding_side','add_context', 
                'use_pooler', 'use_adapter','use_crossmodal'
            ] if k in config}
            val = config.get('compute_dtype', 'bfloat16')
            cfg['compute_dtype'] = _norm_dtype(val)  # robusto a str/torch.dtype
            model = VLM_LLaMA_Generation(**cfg)
        else:
            model = LVGPTClassification(**{
                k: config[k] for k in [
                    'num_class','embedding_dim','model_version','model_subversion',
                    'dataset','tokenizer_version','max_length','visual_positional_embeddings'
                ]
            })
        missing, unexpected = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        if is_main_process():
            print(f"[resume] loaded with missing={len(missing)}, unexpected={len(unexpected)}")
        torch.cuda.empty_cache()
        model.to(device)

        if USE_DDP and dist.is_available() and dist.is_initialized() and task_ckpt == "generation":
            model = DDP(model, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False, find_unused_parameters=True, bucket_cap_mb=25, gradient_as_bucket_view=True)

        raw_model = model.module if isinstance(model, DDP) else model
        if not config.get('two_phase_training', False):
            for name, p in raw_model.named_parameters():
                if "lora_" in name:
                    p.requires_grad = True
        param_groups = build_param_groups_llama(
            raw_model,
            lr_lora=config.get('lora_lr', 5e-6),
            lr_vision=config.get('vision_lr', 5e-5),
            weight_decay=config.get('weight_decay', 1e-2)
        )
        optimizer = optim.AdamW(param_groups, betas=(0.9, 0.995))
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        except Exception as e:
            if is_main_process():
                print(f"[WARN] optimizer state not loaded ({e}); keeping fresh optimizer with param groups")

        if args.dataset is not None:
            config['dataset'] = args.dataset
        config['epochs'] = args.epochs
        for k, v in config.items():
            setattr(args, k, v)

        if is_main_process():
            print(f"Resumed model from epoch {checkpoint['epoch']} with loss {checkpoint['loss']:.4f}")

        project_name = "surgicalgpt_generation_llama3" if (task_ckpt=="generation" and config.get('model_version')=="llama") \
               else ("surgicalgpt_generation" if task_ckpt=="generation" else "surgicalgpt")
        run_name = os.path.basename(args.save_dir) if args.save_dir else None
        if is_main_process():
            wandb.init(project=project_name, name=run_name, config=vars(args), resume="allow")

    if is_main_process():
        wandb.define_metric("global_step")
        wandb.define_metric("train/step_*", step_metric="global_step")
        wandb.define_metric("train/epoch_progress", step_metric="global_step")

        wandb.define_metric("epoch")
        wandb.define_metric("train/epoch_*", step_metric="epoch")
        wandb.define_metric("val/*", step_metric="epoch")

    if args.dataset == "m18":
        """
        Dataset: EndoVis18-VQA
        Training sequences: 2, 3, 4, 6, 7, 9, 10, 11, 12, 14, 15
        Validation sequences: 1, 5, 16
        Image path format: 'dataset/EndoVis-18-VQA/seq_{sequence_number}/vqa/Classification/*.txt'  
        """
        training_sequences = [2, 3, 4, 6, 7, 9, 10, 11, 12, 14, 15]
        validation_sequences = [1, 5, 16]
        folder_head = 'datasets/EndoVis-18-VQA/seq_'
        folder_tail = '/vqa/Classification/*.txt'

        training_dataset = SurgicalGPTEndoVis18Dataset(sequences=training_sequences, folder_head=folder_head, folder_tail=folder_tail, model_version=args.model_version)
        validation_dataset = SurgicalGPTEndoVis18Dataset(sequences=validation_sequences, folder_head=folder_head, folder_tail=folder_tail, model_version=args.model_version)
        training_dataloader = DataLoader(training_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True) # pin_memory=True makes data loading faster by storing tensors in page-locked memory, allowing quicker transfer from CPU to GPU.
        validation_dataloader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        args.num_class = 18

    elif args.dataset == "c80":
        """
        Dataset: Cholec80-VQA
        Training sequences: 1, 2, 3, 4, 6, 7, 8, 9, 10, 13, 14, 15, 16, 18, 20, 21, 22, 23, 24, 25, 28, 29, 30, 32, 33, 34, 35, 36, 37, 38, 39, 40
        Validation sequences: 5, 11, 12, 17, 19, 26, 27, 31
        Image path format: 'dataset/Cholec80-VQA/Classification/{sequence_number}/*.txt'  
        """
        training_sequences = [1, 2, 3, 4, 6, 7, 8, 9, 10, 13, 14, 15, 16, 18, 20, 21, 22, 23, 24, 25, 28, 29, 30, 32, 33, 34, 35, 36, 37, 38, 39, 40]
        validation_sequences = [5, 11, 12, 17, 19, 26, 27, 31]
        folder_head = 'datasets/Cholec80-VQA/Classification/'
        folder_tail = '/*.txt'

        training_dataset = SurgicalGPTCholec80Dataset(sequences=training_sequences, folder_head=folder_head, folder_tail=folder_tail, model_version=args.model_version)
        validation_dataset = SurgicalGPTCholec80Dataset(sequences=validation_sequences, folder_head=folder_head, folder_tail=folder_tail, model_version=args.model_version)
        training_dataloader = DataLoader(training_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True) # pin_memory=True makes data loading faster by storing tensors in page-locked memory, allowing quicker transfer from CPU to GPU.
        validation_dataloader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        args.num_class = 13
    
    elif args.dataset == "psi":
        """
        Dataset: PSI-AVA-VQA
        Training sequences: C1_location, C3_phase, C4_step
        Validation sequences: C1_location, C3_phase, C4_step
        Image path format: 'dataset/PSI-AVA-VQA/{Train/Val}/{sequence_name}.txt'
        """
        training_sequences = ["datasets/PSI-AVA-VQA/Train/C1_location.txt", "datasets/PSI-AVA-VQA/Train/C3_phase.txt", "datasets/PSI-AVA-VQA/Train/C4_step.txt"] 
        validation_sequences = ["datasets/PSI-AVA-VQA/Val/C1_location.txt", "datasets/PSI-AVA-VQA/Val/C3_phase.txt", "datasets/PSI-AVA-VQA/Val/C4_step.txt"]

        training_dataset = SurgicalGPTPSIAVADataset(sequences=training_sequences, model_version=args.model_version)
        validation_dataset = SurgicalGPTPSIAVADataset(sequences=validation_sequences, model_version=args.model_version)
        training_dataloader = DataLoader(training_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True) # pin_memory=True makes data loading faster by storing tensors in page-locked memory, allowing quicker transfer from CPU to GPU.
        validation_dataloader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        args.num_class = 35
    
    elif args.dataset == "m18_generation":
        """
        Dataset: EndoVis18-VQA_Sentence
        Training sequences: 2, 3, 4, 6, 7, 9, 10, 11, 12, 14, 15
        Validation sequences: 1, 5, 16
        Image path format: 'dataset/EndoVis-18-VQA/seq_{sequence_number}/vqa/Sentence/*.txt'  
        """
        training_sequences = [2, 3, 4, 6, 7, 9, 10, 11, 12, 14, 15]
        validation_sequences = [1, 5, 16]
        folder_head = 'datasets/EndoVis-18-VQA/seq_'
        folder_tail = '/vqa/Sentence/*.txt'
        mv = "clip" if args.model_version == "llama" else args.model_version
        
        training_dataset = SurgicalGPTEndoVis18Dataset_Generation(sequences=training_sequences, folder_head=folder_head, folder_tail=folder_tail, model_version=mv)
        validation_dataset = SurgicalGPTEndoVis18Dataset_Generation(sequences=validation_sequences, folder_head=folder_head, folder_tail=folder_tail, model_version=mv)
        if dist.is_available() and dist.is_initialized():
            train_sampler = DistributedSampler(training_dataset, shuffle=True, drop_last=True)
            training_dataloader = DataLoader(
                training_dataset,
                batch_size=args.batch_size,
                sampler=train_sampler,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
                drop_last=True
            )
        else:
            train_sampler = None
            training_dataloader = DataLoader(training_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
        validation_dataloader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

        if is_main_process():
            print(f"Number of training samples: {len(training_dataset)}")
            print(f"Number of validation samples: {len(validation_dataset)}")
    
    elif args.dataset == "surg396k":
        DATA_ROOT = 'datasets/Surg-396k'
        TRAIN_JSON_FILES = [
            'C80/C80_train.json',
            'C80/Sentence.json',
            'CoPESD/CoPESD_train_detailed_description.json',
            'CoPESD/CoPESD_train_extend_v3.json',
            'EndoVis_part/endovis_train_resampled.json'

        ]
        TEST_JSON_FILES = [
            'C80/C80_test.json',
            'CoPESD/CoPESD_test_detailed_description.json',
            'CoPESD/CoPESD_test_extend_v3.json',
            'EndoVis_part/endovis_test_resampled.json'
        ]

        training_dataset = SurgicalGPTSurg396KDataset_Generation(json_files=TRAIN_JSON_FILES, data_root_path=DATA_ROOT, model_version='clip')
        validation_dataset = SurgicalGPTSurg396KDataset_Generation(json_files=TEST_JSON_FILES, data_root_path=DATA_ROOT, model_version='clip')
        if USE_DDP:
            train_sampler = DistributedSampler(training_dataset, shuffle=True, drop_last=True)
            training_dataloader = DataLoader(training_dataset, batch_size=args.batch_size,
                                            sampler=train_sampler, shuffle=False,
                                            num_workers=args.num_workers, pin_memory=False, prefetch_factor=1,
                                            persistent_workers=False, drop_last=True)
        else:
            train_sampler = None
            training_dataloader = DataLoader(training_dataset, batch_size=args.batch_size,
                                            shuffle=True, num_workers=args.num_workers,
                                            pin_memory=True)
        validation_dataloader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=False, prefetch_factor=1, persistent_workers=False)

    if is_main_process():
        print(f"Number of training samples: {len(training_dataset)}")
        print(f"Number of validation samples: {len(validation_dataset)}")
        print(f"Number of model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    # === BUILD SCHEDULER ===
    scheduler = None
    if args.task == 'generation':
        if args.model_version == 'llama':
            opt_steps_per_epoch = math.ceil(len(training_dataloader) / args.grad_accum_steps)
            num_training_steps = (args.epochs - start_epoch + 1) * opt_steps_per_epoch
            scheduler = build_scheduler(optimizer, num_training_steps, warmup_ratio=0.05, kind="cosine")
        else:
            num_training_steps = (args.epochs - start_epoch + 1) * len(training_dataloader)
            scheduler = build_scheduler(optimizer, num_training_steps, warmup_ratio=0.05, kind="cosine")

        if 'checkpoint' in locals() and isinstance(checkpoint, dict) and 'scheduler_state_dict' in checkpoint:
            try:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            except Exception as e:
                if is_main_process():
                    print(f"[WARN] scheduler state not loaded ({e}); rebuilt fresh scheduler")

    if args.task == "classification":
        criterion = nn.CrossEntropyLoss().to(device)
        if is_main_process():
            os.makedirs(args.save_dir, exist_ok=True)
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        if is_main_process():
            print(f"Starting from epoch: {start_epoch}, Total epochs: {args.epochs}")

        for epoch in range(start_epoch, args.epochs + 1):
            train_loss, train_precision, train_recall, train_f1, train_accuracy = train_one_epoch(model, training_dataloader, criterion, optimizer, device, epoch)
            val_loss, val_precision, val_recall, val_f1, val_accuracy = evaluate(args, epoch, model, validation_dataloader, criterion, device, save_output = args.save_output, save_path = args.save_dir)

            is_best = val_accuracy > best_results[-1]
            best_results.append(max(val_accuracy, best_results[-1]))
            if is_best:
                best_epoch[0] = epoch
                epochs_since_improvement = 0
            else:
                epochs_since_improvement += 1
            save_model(args.save_dir, model, optimizer, epoch, epochs_since_improvement, train_loss, best_results, best_epoch, args)

        if is_main_process():
            print(f"Training complete. Best accuracy: {best_results[-1]:.4f} at epoch {best_epoch[0]}")
            wandb.finish()
    
    elif args.task == 'generation' and args.model_version == "llama":
        if is_main_process():
            os.makedirs(args.save_dir, exist_ok=True)
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        if is_main_process():
            print(f"Starting from epoch: {start_epoch}, Total epochs: {args.epochs}")

        for epoch in range(start_epoch, args.epochs + 1):
            if args.two_phase_training and epoch == 5:
                if is_main_process():
                    print(">>> Unfreezing LoRA & rebuilding optimizer (Phase B) <<<")
                raw_model = model.module if isinstance(model, DDP) else model
                for name, p in raw_model.named_parameters():
                    if "lora_" in name or "loraA" in name or "lora_B" in name:
                        p.requires_grad = True
                param_groups = build_param_groups_llama(
                    raw_model, lr_lora=args.lora_lr, lr_vision=args.vision_lr, weight_decay=args.weight_decay
                )
                optimizer = optim.AdamW(param_groups)
                optimizer.zero_grad(set_to_none=True)
                opt_steps_per_epoch = math.ceil(len(training_dataloader) / args.grad_accum_steps)
                remaining_epochs = args.epochs - epoch + 1
                scheduler = build_scheduler(optimizer, remaining_epochs * opt_steps_per_epoch, warmup_ratio=0.1, kind="cosine")


            raw_model = model.module if isinstance(model, DDP) else model
            trainable = [n for n, p in raw_model.named_parameters() if p.requires_grad]
            if is_main_process():
                print(f"Trainable params count: {sum(p.numel() for p in raw_model.parameters() if p.requires_grad)}")
            
            if USE_DDP and isinstance(training_dataloader.sampler, DistributedSampler):
                training_dataloader.sampler.set_epoch(epoch)
            train_loss = train_one_epoch_generation_llama(model, training_dataloader, optimizer, scheduler, device, epoch, grad_clip = args.grad_clip, grad_accum_steps=args.grad_accum_steps, log_every_steps=args.log_every_steps)

            if is_main_process():
                raw_model = model.module if isinstance(model, DDP) else model
                save_model_llama(args.save_dir, raw_model, optimizer, scheduler, epoch, epochs_since_improvement, train_loss, best_results, best_epoch, args)

            if epoch % 1 == 0:
                if dist.is_available() and dist.is_initialized():
                    if dist.get_rank() == 0:
                        val_loss, val_bleu, val_rougeL = evaluate_generation_llama(
                            args, epoch, model, validation_dataloader, device,
                            save_output=args.save_output, save_path=args.save_dir,
                            max_new_tokens=args.max_new_tokens, num_beams=args.num_beams
                        )

                        current = val_bleu
                        is_best = current > best_results[-1]
                        best_results.append(max(current, best_results[-1]))
                        if is_best:
                            best_epoch[0] = epoch
                            epochs_since_improvement = 0
                        else:
                            epochs_since_improvement += 1
                    dist.barrier()
                else:
                    val_loss, val_bleu, val_rougeL = evaluate_generation_llama(
                        args, epoch, model, validation_dataloader, device,
                        save_output=args.save_output, save_path=args.save_dir,
                        max_new_tokens=args.max_new_tokens, num_beams=args.num_beams
                    )
                    current = val_bleu
                    is_best = current > best_results[-1]
                    best_results.append(max(current, best_results[-1]))
                    if is_best:
                        best_epoch[0] = epoch
                        epochs_since_improvement = 0
                    else:
                        epochs_since_improvement += 1
                        
            if epoch == 4:
                break

        if is_main_process():
            print(f"Training complete. Best BLEU: {best_results[-1]:.4f} at epoch {best_epoch[0]}")
            wandb.finish()
    else:
        raise ValueError("Generation task is only supported with LLaMA model. Please set --model_version llama.")
    
    if USE_DDP and dist.is_available() and dist.is_initialized():
        cleanup_ddp()