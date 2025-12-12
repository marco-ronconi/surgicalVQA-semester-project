import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, BitsAndBytesConfig, AutoModelForCausalLM
from transformers.image_processing_base import BatchFeature
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel, set_peft_model_state_dict
from models.VisualTokenizers import VisionEncoderClip
from models.QuestionsTokenizers import TextEmbedderEndoVis18_LLaMA, TextEmbedderSurg396k_LLaMA
from models.FusionModels import CrossModalLayer
from typing import List, Tuple
from utils import ImageTextContrastiveLossSSIM
from transformers.utils import ModelOutput
from dataclasses import dataclass
from typing import Optional
from utils import RMSNorm
import re, unicodedata, html

ALLOWED_CHARS = re.compile(r"[^a-zA-Z0-9 ,\.\?\-\_']+")
DUP_RE = re.compile(r'\b(\w+(?: \w+){0,3})\b(?: \1\b)+')

def clean_generation(text: str) -> str:
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = ALLOWED_CHARS.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def dedup_phrases(text: str) -> str:
    return DUP_RE.sub(r'\1', text)

def postprocess(text: str) -> str:
    text = clean_generation(text)
    text = dedup_phrases(text)
    return text

@dataclass
class VLMOutput(ModelOutput):
    loss: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    lm_nll_sum: Optional[torch.Tensor] = None
    lm_tok_cnt: Optional[torch.Tensor] = None

class VLM_LLaMA_Generation(nn.Module):
    """
    VLM, based on LLaMA, model for surgical VQA sentence generation tasks.
    """
    def __init__(self,
            llama_model_name: str = "meta-llama/Meta-Llama-3.1-8B",
            load_in_4bit: bool = True,
            compute_dtype: torch.dtype = torch.bfloat16,
            lora_r: int = 8,
            lora_alpha: int = 16,
            lora_dropout: float = 0.05,
            lora_targets: Tuple[str, ...] = ("q_proj","k_proj","v_proj","o_proj", "gate_proj","up_proj","down_proj"),
            max_prompt_len: int = 128,
            padding_side: str = "left",
            add_context: bool = True,
            use_pooler: bool = True,
            use_adapter: bool = False,
            use_crossmodal: bool = False,
            num_cross_layers: int = 4,
            use_vision_cls_token: bool = False,
        ):
        super(VLM_LLaMA_Generation, self).__init__()
        if llama_model_name == "meta-llama/Meta-Llama-3.1-8B" or llama_model_name == "meta-llama/Meta-Llama-3.1-8B-Instruct":
            projector_out_dim = 4096
        elif llama_model_name == "meta-llama/Llama-3.2-3B":
            projector_out_dim = 3072
        elif llama_model_name == "meta-llama/Llama-3.2-1B":
            projector_out_dim = 2048
        elif llama_model_name == "meta-llama/Llama-2-13b-hf":
            projector_out_dim = 5120
        elif llama_model_name == "swiss-ai/Apertus-8B-Instruct-2509":
            projector_out_dim = 4096
        elif llama_model_name == "swiss-ai/Apertus-8B-2509":
            projector_out_dim = 4096
        
        self.vision = VisionEncoderClip(projector_out_dim = projector_out_dim, use_pooler=use_pooler, use_adapter = use_adapter)
        self.text = TextEmbedderSurg396k_LLaMA(model_name = llama_model_name, max_length = max_prompt_len, padding_side = padding_side, load_in_4bit = load_in_4bit, compute_dtype = compute_dtype, add_context = add_context)

        self.max_prompt_len = max_prompt_len
        self.CACHE_DIR = os.environ.get("HF_HOME", "/cluster/project/hilliges/mronconi/.cache/hf")
        self.tokenizer = self.text.tokenizer
        self.llama_model_name = llama_model_name
        self.contrastive_loss = ImageTextContrastiveLossSSIM(ssim_strategy='topk_mask', ssim_topk=4, ssim_use_near=True, ssim_threshold=0.3)
        self.use_crossmodal = use_crossmodal
        self.num_cross_layers = num_cross_layers
        self.use_vision_cls_token = use_vision_cls_token

        if use_crossmodal:
            self.crossmodal_layers = nn.ModuleList([
                CrossModalLayer(
                    hidden_size=projector_out_dim,
                    num_heads=8,
                    dropout=0.1
                )
                for _ in range(num_cross_layers)
            ])

        # LLaMA decoder
        config = AutoConfig.from_pretrained(llama_model_name, cache_dir=self.CACHE_DIR)
        quant_cfg = None
        if load_in_4bit:
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
            )

        self.llama = AutoModelForCausalLM.from_pretrained(
            llama_model_name,
            config=config,
            cache_dir=self.CACHE_DIR,
            local_files_only=False,
            quantization_config=quant_cfg,
            device_map={"": torch.cuda.current_device()},
            torch_dtype=compute_dtype,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        self.llama.config.use_cache = False
        self.llama.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

        for p in self.llama.parameters():
            p.requires_grad = False

        # QLoRA
        if load_in_4bit:
            self.llama = prepare_model_for_kbit_training(self.llama)

        # LoRA
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(lora_targets),
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.llama = get_peft_model(self.llama, lora_cfg)

        if hasattr(self.llama, "enable_input_require_grads"):
            self.llama.enable_input_require_grads()

        for p in self.parameters():
            p.requires_grad = False

        for name, p in self.vision.named_parameters():
            if any(k in name for k in ["adapter", "projector", "pool", "engine"]):
                p.requires_grad = True
        
        if use_crossmodal:
            for layer in self.crossmodal_layers:
                for p in layer.parameters():
                    p.requires_grad = True
                
        self.tok_emb = self.llama.get_input_embeddings()

        llama_h = self.llama.config.hidden_size
        proj_out = None
        if isinstance(self.vision.projector, nn.Linear):
            proj_out = self.vision.projector.out_features
        elif isinstance(self.vision.projector, nn.Sequential):
            last_lin = [m for m in self.vision.projector.modules() if isinstance(m, nn.Linear)][-1]
            proj_out = last_lin.out_features
        if proj_out is not None:
            assert proj_out == llama_h, f"projector_out_dim ({proj_out}) != llama hidden size ({llama_h})"

        self.llama.config.pad_token_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        self.llama.config.eos_token_id = self.tokenizer.eos_token_id

        model_dtype = self.llama.dtype
        dev = next(self.llama.parameters()).device
        H = projector_out_dim

        self.txt_norm = RMSNorm(projector_out_dim, eps=1e-6)
        self.vis_norm1 = RMSNorm(projector_out_dim, eps=1e-6)
        self.vis_norm2 = RMSNorm(projector_out_dim, eps=1e-6)

        self.gamma_txt = nn.Parameter(torch.tensor(0.0, dtype=model_dtype, device=dev))
        self.gamma_vis = nn.Parameter(torch.tensor(0.0, dtype=model_dtype, device=dev))

        self.start_img = nn.Parameter(torch.empty(1, 1, H, dtype=model_dtype, device=dev))
        self.end_img   = nn.Parameter(torch.empty(1, 1, H, dtype=model_dtype, device=dev))
        nn.init.trunc_normal_(self.start_img, std=0.02)
        nn.init.trunc_normal_(self.end_img,   std=0.02)

        for name, p in self.named_parameters():
            if "gamma_txt" in name or "gamma_vis" in name:
                p.requires_grad = True

        self.start_img.requires_grad = True
        self.end_img.requires_grad = True
        
        self.txt_norm.to(device=dev, dtype=model_dtype)
        self.vis_norm1.to(device=dev, dtype=model_dtype)
        self.vis_norm2.to(device=dev, dtype=model_dtype)

        if self.use_crossmodal:
            for layer in self.crossmodal_layers:
                layer.to(device=dev, dtype=model_dtype)

    @property
    def hidden_size(self):
        return self.llama.config.hidden_size

    def _inject_vision_cls(self, emb_prompt: torch.Tensor, attn_prompt: torch.Tensor, V: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.use_vision_cls_token:
            return emb_prompt, attn_prompt

        B, Lp, H = emb_prompt.shape
        device = emb_prompt.device
        dtype = emb_prompt.dtype

        cls_tokens = V[:, 0:1, :].to(device=device, dtype=dtype)
        new_emb_list = []
        new_attn_list = []

        for b in range(B):
            attn_row = attn_prompt[b]
            ones = (attn_row != 0)
            if not ones.any():
                e = emb_prompt[b]
                a = attn_row
                new_e = torch.cat([cls_tokens[b], e], dim=0)
                new_a = torch.cat([a.new_ones(1), a], dim=0)
            else:
                bos_idx = torch.nonzero(ones, as_tuple=False)[0, 0].item()
                e = emb_prompt[b]
                a = attn_row

                new_e = torch.cat(
                    [e[:bos_idx+1], cls_tokens[b], e[bos_idx+1:]],
                    dim=0
                )
                new_a = torch.cat(
                    [a[:bos_idx+1], a.new_ones(1), a[bos_idx+1:]],
                    dim=0
                )

            new_emb_list.append(new_e)
            new_attn_list.append(new_a)

        emb_prompt_new = torch.stack(new_emb_list, dim=0)
        attn_prompt_new = torch.stack(new_attn_list, dim=0)

        return emb_prompt_new, attn_prompt_new
    
    def forward(self, img: torch.Tensor, questions: torch.Tensor, answers: torch.Tensor, prompt_loss_weight: float = 0.0, contrastive_loss_weight: float = 0.0) -> VLMOutput:
        device = next(self.parameters()).device

        # --- Vision encoder ---
        V, mask_v = self.vision(img)
        V = V.to(device, dtype=self.llama.dtype)
        mask_v = mask_v.to(device, dtype=torch.bool)

        # --- Text encoders ---
        emb_prompt, attn_prompt, tok_prompt = self.text.encode_prompt_base(questions, device=device)
        emb_answ,   attn_answ,   ans_ids    = self.text.encode_answer_inputs(answers,  device=device)

        # dtype & device
        emb_prompt = emb_prompt.to(device=device, dtype=V.dtype)     # (B, Lp, H)
        attn_prompt = attn_prompt.to(device=device, dtype=torch.long)
        emb_answ   = emb_answ.to(device=device, dtype=V.dtype)       # (B, La, H)
        attn_answ  = attn_answ.to(device=device, dtype=torch.long)
        ans_ids    = ans_ids.to(device=device, dtype=torch.long)

        # --- Pre-fusion ---
        if self.use_crossmodal:
            t = self.txt_norm(emb_prompt)
            v = self.vis_norm2(V)
            for layer in self.crossmodal_layers:
                t, v = layer(
                    text_emb=t,
                    vision_emb=v,
                    text_mask=attn_prompt,
                    vision_mask=mask_v
                )
            # t ora è il testo "fuso" dopo N layer
            emb_prompt = emb_prompt + self.gamma_txt * t

        # --- Inject vision cls token into text prompt (OPTIONAL) ---
        if self.use_vision_cls_token:
            emb_prompt, attn_prompt = self._inject_vision_cls(emb_prompt, attn_prompt, V)

        # --- Building input with ONLY text ---
        inputs_embeds = torch.cat([emb_prompt, emb_answ], dim=1)
        attn_mask     = torch.cat([attn_prompt, attn_answ], dim=1)
        attn_bool     = attn_mask.bool()

        # --- Full labels ---
        B, L_total, _ = inputs_embeds.shape
        Lp = emb_prompt.size(1)
        La = emb_answ.size(1)

        labels_full = torch.full((B, L_total), -100, device=device, dtype=torch.long)
        labels_full[:, Lp:Lp+La] = torch.where(attn_answ.bool(), ans_ids, torch.full_like(ans_ids, -100))

        position_ids = (attn_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        position_ids = position_ids.masked_fill(~attn_bool, 0)

        out = self.llama(
            inputs_embeds=inputs_embeds.to(self.llama.dtype),
            attention_mask=attn_mask.long(),
            position_ids=position_ids,
            return_dict=True,
            use_cache=False
        )
        logits = out.logits

        # --- CE with shift ---
        shift_logits = logits.contiguous()
        shift_labels = labels_full.contiguous()
        shift_attn   = attn_bool.contiguous()

        loss_fct = nn.CrossEntropyLoss(reduction='none', ignore_index=-100, label_smoothing=0.05)
        per_tok = loss_fct(shift_logits.view(-1, shift_logits.size(-1)),shift_labels.view(-1)).view_as(shift_labels)

        valid = (shift_labels != -100) & shift_attn
        denom = valid.float().sum().clamp_min(1.0)
        loss  = (per_tok * valid.float()).sum() / denom

        # --- Optional prompt loss ---
        if prompt_loss_weight and prompt_loss_weight > 0.0 and (not self.use_vision_cls_token):
            with torch.no_grad():
                pl_mask = attn_prompt[:, 1:Lp].bool() 
            if pl_mask.any():
                pl_logits = logits[:, :Lp-1, :]
                pl_labels = tok_prompt["input_ids"].to(device).long()[:, 1:Lp]
                pl_labels = torch.where(pl_mask, pl_labels, torch.full_like(pl_labels, -100))

                pl = F.cross_entropy(
                    pl_logits.reshape(-1, pl_logits.size(-1)),
                    pl_labels.reshape(-1),
                    reduction='none',
                    ignore_index=-100
                ).view(B, Lp-1)
                denom_pl = pl_mask.float().sum().clamp_min(1.0)
                loss = loss + prompt_loss_weight * (pl * pl_mask.float()).sum() / denom_pl

        # --- LM NLL sum and token count for logging ---
        lm_nll_sum = torch.tensor(0.0, device=device)
        lm_tok_cnt = torch.tensor(0.0, device=device)
        if (shift_labels != -100).any():
            ce_plain = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction='none',
                ignore_index=-100
            ).view_as(shift_labels)
            lm_mask = (shift_labels != -100) & shift_attn
            lm_nll_sum = ce_plain[lm_mask].sum().detach().float()
            lm_tok_cnt = lm_mask.sum().detach().float()

        # --- Contrastive Loss (OPTIONAL) ---
        if contrastive_loss_weight and contrastive_loss_weight > 0.0:
            if torch.is_tensor(img):
                images_for_ssim = img
            elif isinstance(img, BatchFeature):
                images_for_ssim = None
                if "pixel_values" in img and torch.is_tensor(img["pixel_values"]):
                    images_for_ssim = img["pixel_values"]
                elif hasattr(img, "data") and isinstance(img.data, dict) and "pixel_values" in img.data:
                    images_for_ssim = img.data["pixel_values"]
                else:
                    for v in img.values():
                        if torch.is_tensor(v) and v.dim() == 4:
                            images_for_ssim = v; break
                if images_for_ssim is None:
                    raise ValueError("BatchFeature non contiene 'pixel_values' (B,C,H,W) per SSIM.")
            elif isinstance(img, dict):
                images_for_ssim = img.get("pixel_values", None)
                if images_for_ssim is None:
                    for v in img.values():
                        if torch.is_tensor(v) and v.dim() == 4:
                            images_for_ssim = v; break
                if images_for_ssim is None:
                    raise ValueError("Dict `img` non contiene un tensore (B,C,H,W) per SSIM.")
            else:
                raise TypeError(f"Tipo non supportato per `img`: {type(img)}")

            images_for_ssim = images_for_ssim.to(device, dtype=V.dtype)

            c_loss = self.contrastive_loss(
                vision_embs=V, vision_mask=mask_v,
                text_embs=emb_prompt, text_mask=attn_prompt.bool(),
                images=images_for_ssim
            )
            loss = loss + contrastive_loss_weight * c_loss

        return VLMOutput(
            loss=loss,
            logits=logits,
            lm_nll_sum=lm_nll_sum,
            lm_tok_cnt=lm_tok_cnt
        )

    @torch.no_grad()
    def generate(self, img: torch.Tensor, questions: torch.Tensor, max_new_tokens: int = 32, num_beams: int = 1, do_sample: bool = False, temperature: float = 1.0, top_p: float | None = None, repetition_penalty: float = 1.15, no_repeat_ngram_size: int = 3, eos_token_id: int | None = None) -> List[str]:
        self.llama.eval()
        device = next(self.parameters()).device

        # --- Vision ---
        V, mask_v = self.vision(img)
        V = V.to(device, dtype=self.llama.dtype)
        mask_v = mask_v.to(device, dtype=torch.bool)

        # --- Text ---
        emb_prompt, attn_prompt, tok_prompt = self.text.encode_prompt_base(questions, device=device)
        emb_prompt = emb_prompt.to(device, dtype=V.dtype)
        attn_prompt = attn_prompt.to(device, dtype=torch.long)

        # --- Pre-fusion: text attending to vision ---
        if self.use_crossmodal:
            t = self.txt_norm(emb_prompt)
            v = self.vis_norm2(V)
            for layer in self.crossmodal_layers:
                t, v = layer(
                    text_emb=t,
                    vision_emb=v,
                    text_mask=attn_prompt,
                    vision_mask=mask_v
                )
            emb_prompt = emb_prompt + self.gamma_txt * t
        
        if self.use_vision_cls_token:
            emb_prompt, attn_prompt = self._inject_vision_cls(emb_prompt, attn_prompt, V)

        # --- Only Text to LLaMA ---
        E = emb_prompt
        B, L_in, _ = E.shape
        pad_id = self.text.tokenizer.pad_token_id or self.text.tokenizer.eos_token_id
        eos_id = eos_token_id if eos_token_id is not None else self.text.tokenizer.eos_token_id
        dummy_input_ids = torch.full((B, L_in), pad_id, dtype=torch.long, device=device)

        attn_bool = attn_prompt.bool()
        attn_mask = attn_prompt.long()
        attn_bool = attn_mask.bool()

        position_ids = (attn_mask.cumsum(-1) - 1).clamp_min(0)
        position_ids = position_ids.masked_fill(~attn_bool, 0)

        gen_kwargs = dict(
            input_ids=dummy_input_ids,
            inputs_embeds=E.to(self.llama.dtype),
            attention_mask=attn_mask,
            position_ids=position_ids,
            max_new_tokens=20,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=True,
            no_repeat_ngram_size=max(3, no_repeat_ngram_size),
            repetition_penalty=max(repetition_penalty, 1.25),
            renormalize_logits=True,
            remove_invalid_values=True,
            num_beams = num_beams if num_beams and num_beams > 1 else 1,
        )
        if num_beams and num_beams > 1:
            gen_kwargs.update(dict(num_beams=num_beams, early_stopping=True, length_penalty=1.0))
        if do_sample:
            gen_kwargs.update(dict(do_sample=True, temperature=temperature))
            if top_p is not None:
                gen_kwargs["top_p"] = top_p

        seq = self.llama.generate(**gen_kwargs)
        cont = seq[:, L_in:]

        # --- Decoding ---
        texts = []
        for i in range(cont.size(0)):
            s = self.text.tokenizer.decode(
                cont[i],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            ).strip()
            texts.append(s)

        texts = [postprocess(t) for t in texts]

        return texts