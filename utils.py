import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim, ms_ssim

def save_model(directory: str, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, epochs_since_improvement: int, loss: float, best_results, best_epoch: int, args: dict = None):
    """
    Save the model checkpoint.
    Args:
        directory (str): Directory to save the model.
        model (torch.nn.Module): Model to be saved.
        optimizer (torch.optim.Optimizer): Optimizer state to be saved.
        epoch (int): Current epoch number.
        epochs_since_improvement (int): Number of epochs since last improvement.
        loss (float): Current loss value.
    """
    state = {
        'epoch': epoch,
        'epochs_since_improvement': epochs_since_improvement,
        'loss': loss,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_results': best_results,
        'best_epoch': best_epoch,
        'config': {
            'num_class': args.num_class,
            'embedding_dim': args.embedding_dim,
            'model_version': args.model_version,
            'model_subversion': args.model_subversion,
            'dataset': args.dataset,
            'tokenizer_version': args.tokenizer_version,
            'max_length': args.max_length,
            'visual_positional_embeddings': args.visual_pos_emb,
            'lr': args.lr,
            'weight_decay': args.weight_decay,
            'task': args.task
        }
    }
    parts = directory.strip('/').split('/')
    filename = directory + '/checkpoint_' + parts[1] + '.pth.tar'
    torch.save(state, filename)

def save_model_llama(directory: str, model: nn.Module, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler._LRScheduler | None, epoch: int, epochs_since_improvement: int, loss: float, best_results, best_epoch: int, args: dict = None):
    """
    Save the model checkpoint (LLaMA + LoRA version).
    Same as save_model, but with extra llama-specific config fields.
    """
    state = {
        'epoch': epoch,
        'epochs_since_improvement': epochs_since_improvement,
        'loss': loss,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        'best_results': best_results,
        'best_epoch': best_epoch,
        'config': {
            'dataset': args.dataset,
            'task': args.task,
            'model_version': 'llama',
            'llama_model_name': getattr(args, 'llama_model_name', 'meta-llama/Llama-3.1-8b-hf'),
            'load_in_4bit': getattr(args, 'load_in_4bit', True),
            'compute_dtype': str(getattr(args, 'compute_dtype', 'bfloat16')).replace('torch.', ''),
            'lora_r': getattr(args, 'lora_r', 16),
            'lora_alpha': getattr(args, 'lora_alpha', 32),
            'lora_dropout': getattr(args, 'lora_dropout', 0.05),
            'lora_targets': list(getattr(args, 'lora_targets', ("q_proj", "k_proj", "v_proj", "o_proj"))),
            'max_prompt_len': getattr(args, 'max_prompt_len', 128),
            'padding_side': getattr(args, 'padding_side', 'left'),
            'add_context': getattr(args, 'add_context', True),
            'lr': args.lr,
            'weight_decay': args.weight_decay,
            'two_phase_training': args.two_phase_training if hasattr(args, 'two_phase_training') else False,
            'use_pooler': args.use_pooler if hasattr(args, 'use_pooler') else True,
            'use_adapter': args.use_adapter if hasattr(args, 'use_adapter') else False,
            'use_crossmodal': args.use_crossmodal if hasattr(args, 'use_crossmodal') else False,
            'gen': {
                'max_new_tokens': args.max_new_tokens,
                'num_beams': args.num_beams,
                'temperature': args.temperature,
                'top_p': args.top_p,
                'do_sample': args.do_sample,
            },
        }
    }
    parts = directory.strip('/').split('/')
    filename = directory + '/checkpoint_' + parts[1] + '_llama.pth.tar'
    torch.save(state, filename)

class ImageTextContrastiveLossSSIM(nn.Module):
    def __init__(
        self,
        temperature: float = 0.07,
        pooling: str = 'mean',
        ssim_strategy: str = 'weighted_far',
        ssim_alpha: float = 1.0,
        ssim_topk: int = 8,
        ssim_use_near: bool = True,
        add_bias_in_logits: bool = False,
        ssim_threshold: float | None = 0.90
    ):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(temperature, dtype=torch.float32))
        self.pooling = pooling
        self.cross_entropy = nn.CrossEntropyLoss()
        self.ssim_strategy = ssim_strategy
        self.ssim_alpha = ssim_alpha
        self.ssim_topk = ssim_topk
        self.ssim_use_near = ssim_use_near
        self.add_bias_in_logits = add_bias_in_logits
        self.ssim_threshold = ssim_threshold

    # ------- Embedding Pooling -------
    def _pool(self, emb: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if self.pooling == 'mean':
            if mask is None:
                return emb.mean(dim=1)
            valid_sum = (emb * mask.unsqueeze(-1)).sum(dim=1)
            valid_counts = mask.sum(dim=1).clamp(min=1).unsqueeze(-1)
            return valid_sum / valid_counts
        elif self.pooling == 'max':
            if mask is None:
                return emb.max(dim=1).values
            neg_inf = torch.finfo(emb.dtype).min
            emb_masked = emb.masked_fill(mask.unsqueeze(-1) == 0, neg_inf)
            return emb_masked.max(dim=1).values
        elif self.pooling == 'cls':
            return emb[:, 0, :]
        else:
            raise ValueError(f"Unsupported pooling type: {self.pooling}")

    # ------- SSIM matrix computation -------
    @torch.no_grad()
    def compute_ssim_matrix(self, images: torch.Tensor) -> torch.Tensor:
        """
        Calculate a proxy SSIM similarity matrix for a batch of images (B,C,H,W).
        """

        CLIP_MEAN = torch.tensor([0.48145466, 0.45786026, 0.40821073], device=images.device).view(1, -1, 1, 1)
        CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=images.device).view(1, -1, 1, 1)

        images_denorm = images * CLIP_STD + CLIP_MEAN
        images_denorm = images_denorm.clamp(0.0, 1.0)

        B = images_denorm.size(0)
        device = images_denorm.device
        ssim_matrix = torch.zeros((B, B), device=device, dtype=images.dtype)

        for i in range(B):
            # Reference image i
            img_i = images_denorm[i].unsqueeze(0)  # (1, C, H, W)
            
            for j in range(i, B):
                # Reference image j
                img_j = images_denorm[j].unsqueeze(0)  # (1, C, H, W)

                sim_val = ms_ssim( 
                    img_i, 
                    img_j, 
                    data_range=1.0, 
                    size_average=True,
                    win_size=11,
                    weights=[0.0448, 0.2856, 0.6696]
                )
                
                ssim_matrix[i, j] = sim_val
                ssim_matrix[j, i] = sim_val

        ssim_matrix.fill_diagonal_(1.0) 
        
        return ssim_matrix
    
    # ------- SSIM weighting -------

    def _apply_ssim_weighting(self, logits: torch.Tensor, ssim: torch.Tensor) -> torch.Tensor:
        """
        Apply SSIM-based weighting to the logits.
        """
        B = logits.size(0)
        device = logits.device
        eye = torch.eye(B, device=device, dtype=torch.bool)

        if self.ssim_strategy is None:
            return logits

        if self.ssim_strategy == 'weighted_near':
            weights = ssim.detach()
            weights = weights.masked_fill(eye, 0.0)

            if self.ssim_threshold is not None:
                tau = float(self.ssim_threshold)
                weights = torch.where(weights >= tau, torch.zeros_like(weights), weights)

            if self.add_bias_in_logits:
                logits = logits + self.ssim_alpha * weights
            else:
                logits = logits * (1.0 + self.ssim_alpha * weights)

        elif self.ssim_strategy == 'weighted_far':
            weights = (1.0 - ssim.detach()).clamp(min=0.0, max=0.8)
            weights = weights.masked_fill(eye, 0.0)
            if self.add_bias_in_logits:
                logits = logits + self.ssim_alpha * weights
            else:
                logits = logits * (1.0 + self.ssim_alpha * weights)

        elif self.ssim_strategy == 'topk_mask':
            mask = torch.zeros_like(logits, dtype=torch.bool)
            s = ssim.detach()
            neg_inf = torch.tensor(float('-inf'), device=logits.device, dtype=logits.dtype)

            for i in range(B):
                vals = s[i].clone()
                eligible = torch.ones_like(vals, dtype=torch.bool)
                eligible[i] = False

                if (self.ssim_threshold is not None):
                    tau = float(self.ssim_threshold)
                    eligible &= (vals <= tau)

                fill_val = torch.tensor(float('inf'), device=logits.device, dtype=logits.dtype)
                vals_masked = vals.masked_fill(~eligible, fill_val)
                jitter = torch.zeros_like(vals_masked)
                jitter[eligible] = 1e-6 * torch.rand_like(vals_masked[eligible])
                vals_masked = vals_masked + jitter
 
                k = min(self.ssim_topk, int(eligible.sum().item()))
                if k > 0:
                    largest = False
                    topk = torch.topk(vals_masked, k=k, largest=largest).indices
                    mask[i, topk] = True

            mask = mask | eye
            logits = torch.where(mask, logits, neg_inf)
        else:
            raise ValueError(f"Unknown ssim_strategy: {self.ssim_strategy}")

        return logits

    def forward(
        self,
        vision_embs: torch.Tensor,
        vision_mask: torch.Tensor,
        text_embs: torch.Tensor,
        text_mask: torch.Tensor,
        images: torch.Tensor = None
    ) -> torch.Tensor:
        
        dev = vision_embs.device
        common_dtype = torch.promote_types(vision_embs.dtype, text_embs.dtype)
        vision_embs = vision_embs.to(device=dev, dtype=common_dtype)
        text_embs   = text_embs.to(device=dev, dtype=common_dtype)
        if images is not None:
            images = images.to(device=dev)

        # Pooling
        vision_vec = self._pool(vision_embs, vision_mask)   # (B, H)
        text_vec   = self._pool(text_embs,   text_mask)     # (B, H)

        # Normalization
        vision_vec = F.normalize(vision_vec, p=2, dim=1)
        text_vec   = F.normalize(text_vec,   p=2, dim=1)

        # Logits (similarity) and temperature
        sim = vision_vec @ text_vec.t()   # (B,B)
        sim_t = sim.t().contiguous()

        if self.ssim_strategy is not None:
            if images is None:
                raise ValueError("SSIM strategy enabled but `images` is None. Pass the (B,C,H,W) batch.")
            ssim_mat = self.compute_ssim_matrix(images)
            sim   = self._apply_ssim_weighting(sim,   ssim_mat)
            sim_t = self._apply_ssim_weighting(sim_t, ssim_mat.t())

        temp = self.temperature.to(device=dev, dtype=vision_embs.dtype)
        logits   = sim   / temp
        logits_t = sim_t / temp

        # Labels (positives on diagonal)
        B = vision_vec.size(0)
        labels = torch.arange(B, device=vision_vec.device)

        # Cross-entropy loss
        loss_v2t = self.cross_entropy(logits, labels)
        loss_t2v = self.cross_entropy(logits_t, labels)
        return 0.5 * (loss_v2t + loss_t2v)
    
class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return self.weight * (x / rms)