import numpy as np
import math
import random
import argparse
import wandb
import os
import sys
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from metrics import (calculate_accuracy, calculate_precision_recall_f1score, calculate_rouge_l, calculate_bleu)
from dataloaders.surgicalGPT_Classification import SurgicalGPTCholec80Dataset, SurgicalGPTPSIAVADataset, SurgicalGPTEndoVis18Dataset
from models.lvgpt import LVGPTClassification
from models.VLM_llama import VLM_LLaMA_Generation
from dataloaders.surgicalGPT_Generation import SurgicalGPTEndoVis18Dataset_Generation
from dataloaders.surgicalGPT_396k import SurgicalGPTSurg396KDataset_Generation

def set_seed(seed: int = 42):
    """
    Set the random seed for reproducibility.
    Args:
        seed (int): Seed value.
    """
    random.seed(seed) # used in things like shuffling file lists or dataset order
    np.random.seed(seed) # for numpy
    torch.manual_seed(seed) #  Controls randomness in tensor initialization and operations on CPU.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed) # Ensures deterministic results when running on one or more GPUs.
        torch.backends.cudnn.deterministic = True  # Forces cuDNN (Nvidia GPUs backend) to choose deterministic algorithms
        torch.backends.cudnn.benchmark = False     # Prevents cuDNN from picking the fastest algorithm (which can be nondeterministic).

def evaluate(args: dict, model: nn.Module, dataloader: torch.utils.data.DataLoader, criterion: nn.Module, device: torch.device, save_output: bool = False, save_path: str | None = None) -> tuple[float, float, float, float, float]:
    """
    Evaluate the model.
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
        for batch in tqdm(dataloader, desc="Evaluating", disable=not sys.stdout.isatty()):
            img_loc, img, question, label = batch
            label = label.to(device)
            outputs = model(img, question) # (B, num_class)
            batch_loss = criterion(outputs, label)
            if torch.is_tensor(img):
                batch_size = img.shape[0]
            else:  # BatchFeature
                batch_size = img["pixel_values"].shape[0]                   # B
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
    print(f"Validation Loss: {loss:.4f}, Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}")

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

def evaluate_generation_llama(args: dict, epoch: int, model: nn.Module, dataloader: torch.utils.data.DataLoader, device: torch.device, save_output: bool = False, save_path: str | None = None, max_new_tokens: int = 16, num_beams: int = 1, temperature: float = 1.0, top_p: float = 1.0, do_sample: bool = False, use_stemmer: bool = True, smoothing: bool = True) -> tuple[float, float, float]:
    """
    Evaluate the model.
    Args:
        model: Model to be evaluated.
        dataloader: Validation DataLoader.
        criterion: Loss function.
        device: Device to run the evaluation on.
    Returns:
        float: Average loss for the evaluation.
    """
    model.eval()
    model.vision.eval()

    total_loss = 0.0
    total_batches = 0

    total_lm_nll = 0.0
    total_lm_tok = 0

    total_batches_wandb = len(dataloader)

    all_refs, all_hyps, all_files, all_qs = [], [], [], []

    amp_dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    with torch.inference_mode():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating (Generation)", leave=False, disable=not sys.stdout.isatty()), start=1):
            img_loc, img, questions, answers = batch
            img = img.to(device, non_blocking=True)
            out = model(img, questions, answers)
            loss = float(out.loss.item())

            if hasattr(out, "lm_nll_sum") and hasattr(out, "lm_tok_cnt"):
                total_lm_nll += float(out.lm_nll_sum.item())
                total_lm_tok += int(out.lm_tok_cnt.item())
            
            if (batch_idx % 20) == 0:
                torch.cuda.empty_cache()

            total_loss += loss
            total_batches += 1

            hyps = model.generate(
                img,
                questions,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                eos_token_id=None,
                temperature = temperature,
                top_p = top_p,
                do_sample = do_sample
            )

            del out

            all_refs.extend(list(answers))
            all_hyps.extend(hyps)
            all_files.extend(list(img_loc))
            all_qs.extend(list(questions))

            if batch_idx % 1 == 0:
                wandb.log({
                    "eval/step": batch_idx,
                    "eval/progress_pct": 100.0 * batch_idx / total_batches_wandb
                }, commit=True)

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

    print(f"Validation Loss: {val_loss:.6f}, Perplexity: {perplexity:.3f}, BLEU: {bleu:.4f}, ROUGE-L: {rougeL:.4f}")
    wandb.log({
        "eval/step": total_batches_wandb,
        "eval/loss": val_loss,
        "eval/perplexity": perplexity,
        "eval/bleu": bleu,
        "eval/rougeL": rougeL
    }, commit=True)

    if save_output and save_path is not None:
        """
        Save the evaluation outputs to a CSV file.
        Args:
            save_path (str): Path to save the CSV file.
        """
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

    parser = argparse.ArgumentParser(description="Train LVGPT model for surgical VQA classification tasks.")
    parser.add_argument('--save_output', default=False, help='Whether to save evaluation outputs.')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to save checkpoints. Something like ckpts/trial_c80_rs18_v0_btv2_zeros')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to the checkpoint to resume from.')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training.')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers for data loading.')
    parser.add_argument('--wandb_project', type=str, default='surgicalgpt_eval_generation3')
    parser.add_argument('--wandb_run_name', type=str, default=None)
    parser.add_argument('--dataset', type = str, default = None, help = 'Dataset name for evaluation (overrides config).')
        
    args = parser.parse_args()
    set_seed()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    DTYPE_MAP = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    print(f"Evaluating training from checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=str(device))
    print("Checkpoint loaded.")
    config = checkpoint['config']

    if args.dataset is not None:
        config['dataset'] = args.dataset

    for k, v in config.items():
        setattr(args, k, v)
    
    run_name = args.wandb_run_name or f"eval-{os.path.basename(args.save_dir)}"
    wandb.init(project=args.wandb_project, name=run_name, config=vars(args))
    wandb.define_metric("eval/step")
    wandb.define_metric("eval/*", step_metric="eval/step")  

    # === Branch 1: LLaMA generation ===
    if config.get('model_version') == 'llama' and config.get('task') == 'generation':
        llama_dtype = DTYPE_MAP[str(config.get('compute_dtype', 'bfloat16'))]

        model = VLM_LLaMA_Generation(
            llama_model_name = config.get('llama_model_name', 'meta-llama/Meta-Llama-3.1-8B'),
            load_in_4bit     = config.get('load_in_4bit', True),
            compute_dtype    = llama_dtype,
            lora_r           = config.get('lora_r', 16),
            lora_alpha       = config.get('lora_alpha', 32),
            lora_dropout     = config.get('lora_dropout', 0.05),
            lora_targets     = config.get('lora_targets', ["q_proj","k_proj","v_proj","o_proj"]),
            max_prompt_len   = config.get('max_prompt_len', 128),
            padding_side     = config.get('padding_side', 'left'),
            add_context      = config.get('add_context', True),
            use_pooler       = config.get('use_pooler', True),
            use_adapter      = config.get('use_adapter', False),
            use_crossmodal   = config.get('use_crossmodal', False),
        ).to(device)

        missing, unexpected = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        if missing or unexpected:
            print(f"[load_state_dict] missing={missing} unexpected={unexpected}")

        gen_cfg = config.get('gen', {}) or {}
        gen_max_new_tokens = gen_cfg.get('max_new_tokens', 16)
        gen_num_beams      = gen_cfg.get('num_beams', 5)
        gen_temperature    = gen_cfg.get('temperature', 0.8)
        gen_top_p          = gen_cfg.get('top_p', 0.9)
        gen_do_sample      = gen_cfg.get('do_sample', False)

        if config.get('dataset') == "m18_generation":
            print("Using EndoVis-18 VQA dataset for generation evaluation.")
            folder_head = 'datasets/EndoVis-18-VQA/seq_'
            folder_tail = '/vqa/Sentence/*.txt'
            validation_sequences = [1, 5, 16]
            
            validation_dataset = SurgicalGPTEndoVis18Dataset_Generation(
                sequences=validation_sequences,
                folder_head=folder_head,
                folder_tail=folder_tail,
                model_version='clip'
            )
            validation_dataloader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=False, prefetch_factor=2)

        elif config.get('dataset') == "surg396k":
            print("Using Surg-396k dataset for generation evaluation.")
            DATA_ROOT = 'datasets/Surg-396k'
            TEST_JSON_FILES = [
                'C80/C80_test.json',
                'CoPESD/CoPESD_test_detailed_description.json',
                'CoPESD/CoPESD_test_extend_v3.json',
                'EndoVis_part/endovis_test_resampled.json'
            ]
            validation_dataset = SurgicalGPTSurg396KDataset_Generation(
                json_files=TEST_JSON_FILES,
                data_root_path=DATA_ROOT,
                model_version='clip',
            )
            validation_dataloader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=False, prefetch_factor=2)
        else:
            raise ValueError(f"Unsupported dataset for llama generation: {config.get('dataset')}")
        
        val_loss, bleu, rougeL = evaluate_generation_llama(
            args, epoch=0, model=model, dataloader=validation_dataloader, device=device,
            save_output=args.save_output, save_path=args.save_dir,
            max_new_tokens=gen_max_new_tokens, num_beams=gen_num_beams, temperature = gen_temperature,
            top_p = gen_top_p, do_sample = gen_do_sample,
            use_stemmer=True, smoothing=True
        )
        print(f"Evaluation complete. BLEU: {bleu:.4f}, ROUGE-L: {rougeL:.4f}")

    # === Branch 2: Classification ===
    else:
        model = LVGPTClassification(**{k: config[k] for k in [
            'num_class', 'embedding_dim', 'model_version',
            'model_subversion', 'dataset', 'tokenizer_version',
            'max_length', 'visual_positional_embeddings'
        ]}).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])

        if args.dataset == "m18":
            training_sequences = [2,3,4,6,7,9,10,11,12,14,15]
            validation_sequences = [1,5,16]
            folder_head = 'datasets/EndoVis-18-VQA/seq_'
            folder_tail = '/vqa/Classification/*.txt'
            validation_dataset = SurgicalGPTEndoVis18Dataset(
                sequences=validation_sequences,
                folder_head=folder_head, folder_tail=folder_tail,
                model_version=args.model_version
            )
        elif args.dataset == "c80":
            validation_sequences = [5,11,12,17,19,26,27,31]
            folder_head = 'datasets/Cholec80-VQA/Classification/'
            folder_tail = '/*.txt'
            validation_dataset = SurgicalGPTCholec80Dataset(
                sequences=validation_sequences,
                folder_head=folder_head, folder_tail=folder_tail,
                model_version=args.model_version
            )
        elif args.dataset == "psi":
            validation_sequences = [
                "datasets/PSI-AVA-VQA/Val/C1_location.txt",
                "datasets/PSI-AVA-VQA/Val/C3_phase.txt",
                "datasets/PSI-AVA-VQA/Val/C4_step.txt",
            ]
            validation_dataset = SurgicalGPTPSIAVADataset(
                sequences=validation_sequences,
                model_version=args.model_version
            )
        else:
            raise ValueError(f"Unsupported dataset for classification: {args.dataset}")

        validation_dataloader = DataLoader(
            validation_dataset, batch_size=args.batch_size,
            shuffle=False, num_workers=args.num_workers, pin_memory=True
        )

        criterion = nn.CrossEntropyLoss().to(device)
        val_loss, val_precision, val_recall, val_f1, val_accuracy = evaluate(
            args, model, validation_dataloader, criterion, device,
            save_output=args.save_output, save_path=args.save_dir
        )
        print(f"Evaluation complete. Accuracy: {val_accuracy:.4f}")

    wandb.finish()