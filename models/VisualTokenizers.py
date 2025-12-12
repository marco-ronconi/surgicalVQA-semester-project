import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTModel, SwinModel, VisualBertConfig, VisualBertModel, CLIPVisionModel
from torchvision import models
from torchvision.models import ResNet18_Weights
import os
import math
from models.mvte import SingleVisualTokenEngine, ContextualGlobalToken
from utils import RMSNorm
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ResNet18Tokenizer(nn.Module):
    """
    Tokenizer using ResNet18 as the visual feature extractor.
    Model subversion indicates how the image is processed:
        - v0/v1 treat the image as a single token (global descriptor).
        - v2/v3 treat the image as a sequence of tokens (spatial grid/patches), which is better for early fusion with text.
    """
    def __init__(self, d_out: int = 768, model_subversion: str = "v0", pretrained: bool = True):
        super(ResNet18Tokenizer, self).__init__()

        self.model_subversion = model_subversion
        assert self.model_subversion in ["v0", "v1", "v2", "v3"], "Invalid model subversion"
        self.CACHE_DIR = os.environ.get("HF_HOME", "/cluster/project/hilliges/mronconi/.cache/hf")

        self.d_out = d_out
        if pretrained:
            self.model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            self.model = models.resnet18(weights=None)

        if self.model_subversion in ["v0", "v1"]:
            self.feature_extractor = nn.Sequential(*(list(self.model.children())[:-1])) # Remove the last fc layer
        else:
            self.feature_extractor = nn.Sequential(*(list(self.model.children())[:-2])) # Remove the last two layers to get feature maps

        if self.model_subversion in ["v0", "v2"]:
            VisualBert_config = VisualBertConfig.from_pretrained("uclanlp/visualbert-vqa-coco-pre")
            VisualBert_config.visual_embedding_dim = 512
            visualbert = VisualBertModel(config=VisualBert_config)
            self.visual_embedder = visualbert.embeddings.visual_projection # VisualBERT projection layer becomes nn.Linear(512 -> 768), so any (B, L, 512) image features are mapped to (B, L, 768), to be aligned with GPT2 embedding size
        else:
            self.visual_embedder = nn.Linear(512, 768)
    
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img (Tensor): Input image tensor of shape (B, 3, H, W)
        Returns:
            Tensor: Visual embeddings of shape (B, 1, 768) with v0/v1 or (B, H*W, 768) with v2/v3
        """
        model_device = next(self.parameters()).device
        img = img.to(model_device)
        visual_features = self.feature_extractor(img) # (B, 512, 1, 1) with v0/v1 or (B, 512, H, W) with v2/v3
        if self.model_subversion in ["v0", "v1"]:
            visual_features = torch.flatten(visual_features, start_dim=1) # (B, 512)
            visual_features = visual_features.unsqueeze(1) # (B, 1, 512)
        else:
            visual_features = torch.flatten(visual_features, start_dim=2) # (B, 512, H*W)
            visual_features = visual_features.permute(0,2,1) # (B, H*W, 512) to gen H*W tokens for a single image
        
        visual_embeddings = self.visual_embedder(visual_features) # (B, 1, 768) with v0/v1 or (B, H*W, 768) with v2/v3
        return visual_embeddings

class ViTTokenizer(nn.Module):
    """
    Tokenizer using ViT as the visual feature extractor.
    Model subversion indicates how the image is processed:
        - v0: visual embedding : Default patch1 + embedding form VisualBert
        - v1: visual embedding : Default patch1
    """
    def __init__(self, d_out: int = 768, model_subversion: str = "v0"):
        super(ViTTokenizer, self).__init__()

        self.model_subversion = model_subversion
        assert self.model_subversion in ["v0", "v1"], "Invalid model subversion"
        self.CACHE_DIR = os.environ.get("HF_HOME", "/cluster/project/hilliges/mronconi/.cache/hf")

        self.feature_extractor = ViTModel.from_pretrained(
            "google/vit-base-patch16-224-in21k",
            cache_dir=self.CACHE_DIR,
            local_files_only=True
        )
        if self.model_subversion == "v0":
            vb_cfg = VisualBertConfig.from_pretrained(
                "uclanlp/visualbert-vqa-coco-pre",
                cache_dir=self.CACHE_DIR,
                local_files_only=True
            )
            vb_cfg.visual_embedding_dim = 768
            visualbert = VisualBertModel(config=vb_cfg)
            self.visual_embedder = visualbert.embeddings.visual_projection # VisualBERT projection layer becomes nn.Linear(768 -> 768), so any (B, L, 768) image features are mapped to (B, L, 768), to be aligned with GPT2 embedding size
    
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img (Tensor): Input image tensor of shape (B, 3, H, W)
        Returns:
            Tensor: Visual embeddings of shape (B, 197, 768) with 196 patches + 1 cls token
        """
        model_device = next(self.parameters()).device
        img['pixel_values'] = torch.squeeze(img['pixel_values'],1)
        img['pixel_values'] = img['pixel_values'].to(model_device) # img is a dict (from a HF image processor) with a key "pixel_values".
        img_feature = self.feature_extractor(**img) # (B, 197, 768) with 196 patches + 1 cls token
        if self.model_subversion == "v0":
            visual_embeddings = self.visual_embedder(img_feature.last_hidden_state) # img_feature.last_hidden_state -> shape (B, 197, 768) (CLS + 196 patch)
        else:
            visual_embeddings = img_feature.last_hidden_state

        return visual_embeddings

class SwinTokenizer(nn.Module):
    """
    Tokenizer using Swin as the visual feature extractor.
    Model subversion indicates how the image is processed:
        - v0: visual embedding : Default patch1 + embedding form VisualBert
        - v1: visual embedding : Default patch1
    """
    def __init__(self, d_out: int = 768, pretrained: bool = True, model_subversion: str = "v0"):
        super(SwinTokenizer, self).__init__()

        self.model_subversion = model_subversion
        assert self.model_subversion in ["v0", "v1"], "Invalid model subversion"
        self.CACHE_DIR = "/cluster/project/hilliges/mronconi/.cache/hf"

        self.feature_extractor = SwinModel.from_pretrained(
            "microsoft/swin-tiny-patch4-window7-224",
            cache_dir=self.CACHE_DIR,
            local_files_only=True
        )

        if self.model_subversion == "v0":
            VisualBert_config = VisualBertConfig.from_pretrained("uclanlp/visualbert-vqa-coco-pre")
            VisualBert_config.visual_embedding_dim = 768
            visualbert = VisualBertModel(config=VisualBert_config)
            self.visual_embedder = visualbert.embeddings.visual_projection # VisualBERT projection layer becomes nn.Linear(768 -> 768), so any (B, L, 768) image features are mapped to (B, L, 768), to be aligned with GPT2 embedding size
    
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img (Tensor): Input image tensor of shape (B, 3, H, W)
        Returns:
            Tensor: Visual embeddings of shape (B, 197, 768) with 196 patches + 1 cls token
        """
        model_device = next(self.parameters()).device
        img['pixel_values'] = torch.squeeze(img['pixel_values'],1)
        img['pixel_values'] = img['pixel_values'].to(model_device) # img is a dict (from a HF image processor) with a key "pixel_values".
        img_feature = self.feature_extractor(**img) # (B, 197, 768) with 196 patches + 1 cls token
        if self.model_subversion == "v0":
            visual_embeddings = self.visual_embedder(img_feature.last_hidden_state) # img_feature.last_hidden_state -> shape (B, 197, 768) (CLS + 196 patch)
        else:
            visual_embeddings = img_feature.last_hidden_state

        return visual_embeddings
    
class ViTTokenizer_Generation(nn.Module):
    """
    Tokenizer using ViT as the visual feature extractor.
    Model subversion indicates how the image is processed:
        - v0: visual embedding : Default patch1 + embedding form VisualBert
        - v1: visual embedding : Default patch1
    """
    def __init__(self, d_out: int = 768, model_subversion: str = "v0", drop_cls: bool = True, patch_stride: int = 1):
        super(ViTTokenizer_Generation, self).__init__()

        self.model_subversion = model_subversion
        assert self.model_subversion in ["v0", "v1"], "Invalid model subversion"
        self.CACHE_DIR = os.environ.get("HF_HOME", "/cluster/project/hilliges/mronconi/.cache/hf")

        self.drop_cls = drop_cls          # NEW: rimuovi il token [CLS]
        self.patch_stride = patch_stride  # NEW: tieni 1 token ogni N (subsample)

        self.feature_extractor = ViTModel.from_pretrained(
            "google/vit-base-patch16-224-in21k",
            cache_dir=self.CACHE_DIR,
            local_files_only=True
        )
        if self.model_subversion == "v0":
            vb_cfg = VisualBertConfig.from_pretrained(
                "uclanlp/visualbert-vqa-coco-pre",
                cache_dir=self.CACHE_DIR,
                local_files_only=True
            )
            vb_cfg.visual_embedding_dim = 768
            visualbert = VisualBertModel(config=vb_cfg)
            self.visual_embedder = visualbert.embeddings.visual_projection # VisualBERT projection layer becomes nn.Linear(768 -> 768), so any (B, L, 768) image features are mapped to (B, L, 768), to be aligned with GPT2 embedding size
    
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img (Tensor): Input image tensor of shape (B, 3, H, W)
        Returns:
            Tensor: Visual embeddings of shape (B, 197, 768) with 196 patches + 1 cls token
        """
        model_device = next(self.parameters()).device
        img['pixel_values'] = torch.squeeze(img['pixel_values'],1)
        img['pixel_values'] = img['pixel_values'].to(model_device) # img is a dict (from a HF image processor) with a key "pixel_values".
        feats = self.feature_extractor(**img).last_hidden_state # (B, 197, 768) with 196 patches + 1 cls token

        '''
        if self.model_subversion == "v0":
            visual_embeddings = self.visual_embedder(img_feature.last_hidden_state) # img_feature.last_hidden_state -> shape (B, 197, 768) (CLS + 196 patch)
        else:
            visual_embeddings = img_feature.last_hidden_state
        '''
        if self.drop_cls:
            feats = feats[:, 1:, :]  # (B, 196, 768) solo patch token

        if self.patch_stride > 1:
            feats = feats[:, ::self.patch_stride, :]  # es. stride=2 => ~98 token

        if self.model_subversion == "v0":
            feats = self.visual_embedder(feats)  # (B, L, 768)

        return feats

class VisionEncoderClip(nn.Module):
    """
    Vision Encoder using CLIP as the visual feature extractor with optional adapter layers and projection head.
    """
    def __init__(self,
        clip_model_name: str = "openai/clip-vit-base-patch16",
        pretrained: bool = True,
        keep_cls: bool = True,
        freeze_clip: bool = True,
        use_adapter: bool = True,
        adapter_layers: int = 8,
        adapter_nhead: int = 8,
        adapter_ffn_dim: int = 2048,
        adapter_dropout: float = 0.1,
        projector_out_dim: int = 3072,
        projector_type: str = "mlp",
        max_visual_tokens: int = 16,
        use_pooler = True,
        use_mixed_engine: bool = False,
        num_global_tokens: int = 2,
        proj_hidden: int = 1024,
        engine_dropout: float = 0.1,
    ):
        super(VisionEncoderClip, self).__init__()

        clip_model_name = "openai/clip-vit-large-patch14-336"
        # openai/clip-vit-large-patch14-336
        # openai/clip-vit-base-patch16
        projector_out_dim = projector_out_dim
            
        self.CACHE_DIR = os.environ.get("HF_HOME", "/cluster/project/hilliges/mronconi/.cache/hf")
        self.keep_cls = keep_cls
        self.use_adapter = use_adapter
        self.freeze_clip = freeze_clip
        self.max_visual_tokens = max_visual_tokens
        self.use_mixed_engine = use_mixed_engine

        self.use_pooler = use_pooler
        if self.use_pooler:
            self.pool = LearnablePooler(d_model=projector_out_dim, K=self.max_visual_tokens, n_heads=8, mlp_ratio=4.0, n_layers=1, dropout=0.1)

        # CLIP vision model
        self.vision = CLIPVisionModel.from_pretrained(
            clip_model_name,
            cache_dir=self.CACHE_DIR,
            local_files_only=True
        )

        self.d_clip = self.vision.config.hidden_size
        if self.use_adapter and (self.d_clip % adapter_nhead != 0):
            raise ValueError(f"adapter_nhead={adapter_nhead} must divide d_clip={self.d_clip}")

        # Freeze CLIP weights 
        if self.freeze_clip:
            for param in self.vision.parameters():
                param.requires_grad = False
            self.vision.eval()
        
        # Adapter Transformer layers
        if self.use_adapter:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.d_clip,
                nhead=adapter_nhead,
                dim_feedforward=adapter_ffn_dim,
                dropout=adapter_dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True
            )
            self.adapter = nn.TransformerEncoder(encoder_layer, num_layers=adapter_layers)
            self.adapter_gate = nn.Parameter(torch.zeros(self.d_clip, dtype=torch.bfloat16), requires_grad=True)
            self.post_adapter_norm = RMSNorm(self.d_clip, eps=1e-6)
        else:
            self.adapter = nn.Identity()
        
        # Projection head
        if self.use_mixed_engine:
            self.engine = SingleVisualTokenEngine(
                dim_clip=self.d_clip,
                out_dim=projector_out_dim,
                num_global_tokens=num_global_tokens,
                proj_hidden=proj_hidden,
                dropout=engine_dropout
            )
            self.projector = nn.Identity()
        else:
            if projector_type == "mlp":
                self.projector = nn.Sequential(
                    nn.Linear(self.d_clip, projector_out_dim),
                    nn.GELU(),
                    nn.Linear(projector_out_dim, projector_out_dim)
                )
            elif projector_type == "linear":
                self.projector = nn.Linear(self.d_clip, projector_out_dim)
            elif projector_type == "identity":
                self.projector = nn.Identity()
            else:
                raise ValueError(f"Invalid projector type: {projector_type}")
            
            if self.d_clip != projector_out_dim:
                self.skip_proj = nn.Linear(self.d_clip, projector_out_dim, bias=False)
            else:
                self.skip_proj = nn.Identity()
            self.use_skip_proj = True

        self.post_projector_norm = RMSNorm(projector_out_dim, eps=1e-6)
        self.gamma_proj = nn.Parameter(torch.tensor(0.0, dtype=torch.bfloat16), requires_grad=True)
    
    def encode_img(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Encode images into visual embeddings.
        Args:
            pixel_values (Tensor): Input image tensor of shape (B, 3, H, W)
        Returns:
            Tensor: Visual embeddings of shape (B, L, D) where L depends on keep_cls and D is d_clip
        """
        out = self.vision(pixel_values=pixel_values, output_hidden_states=False)
        x = out.last_hidden_state
        if not self.keep_cls:
            x = x[:, 1:, :] # (B, L-1, d_clip) without cls token
        return x
    
    def forward(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            images (Tensor): Input image tensor of shape (B, 3, H, W)
        Returns:
            Tensor: Visual embeddings of shape (B, L, D) where L depends on keep_cls and D is projector_out_dim
        """
        model_device = next(self.parameters()).device
        img['pixel_values'] = torch.squeeze(img['pixel_values'],1)
        pixel_values = img['pixel_values'].to(model_device)

        if self.freeze_clip:
            with torch.no_grad():
                feats = self.encode_img(pixel_values)
        else:
            feats = self.encode_img(pixel_values)

        feats_orig = feats
        feats = self.adapter(feats)
        if self.use_adapter:
            print("Using adapter")
            feats = feats_orig + (self.adapter_gate.unsqueeze(0).unsqueeze(0)) * (feats - feats_orig)
            feats = self.post_adapter_norm(feats)
        else:
            feats = feats_orig


        if self.use_mixed_engine:
            B, Lc, _ = feats.shape
            mask_c = torch.ones(B, Lc, dtype=torch.long, device=feats.device)
            V, mask_v = self.engine(feats, mask_c)
        else:
            V_proj = self.projector(feats)
            if self.use_skip_proj:
                skip = self.skip_proj(feats)
                V = skip + self.gamma_proj * V_proj
            else:
                V = V_proj
            mask_v = torch.ones(V.size()[:2], dtype=torch.bool, device=V.device)

        if self.max_visual_tokens is not None and V.size(1) > self.max_visual_tokens and self.use_pooler:
            V = self.post_projector_norm(V)
            V = self.pool(V, key_padding_mask=None)

        attn_mask = torch.ones(V.size()[:2], dtype=torch.bool, device=model_device)  # (B, L)

        return V, attn_mask

class LearnablePooler(nn.Module):
    """
    Learnable Pooling Layer to aggregate a variable number of input tokens into a fixed number K of output tokens.
    """
    def __init__(self, d_model: int, K: int = 32, n_heads: int = 8, mlp_ratio: float = 4.0, n_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.K = K
        self.queries = nn.Parameter(torch.randn(K, d_model) / math.sqrt(d_model))

        def block():
            return nn.ModuleDict({
                "ln_q": nn.LayerNorm(d_model),
                "ln_kv": nn.LayerNorm(d_model),
                "attn": nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True),
                "ln_mlp": nn.LayerNorm(d_model),
                "mlp": nn.Sequential(
                    nn.Linear(d_model, int(d_model * mlp_ratio)),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(int(d_model * mlp_ratio), d_model),
                    nn.Dropout(dropout),
                ),
            })
        self.layers = nn.ModuleList(block() for _ in range(n_layers))

        self.gamma_pool = nn.Parameter(torch.tensor(0.0), requires_grad=True)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x (Tensor): Input tensor of shape (B, L, D) where L is the number of input tokens and D is the feature dimension.
            key_padding_mask (Tensor, optional): Optional mask of shape (B, L) indicating which input tokens to ignore (True = ignore).
        Returns:
            Tensor: Output tensor of shape (B, K, D) where K is the fixed number of output tokens.
        """
        B, L, D = x.shape
        q = self.queries.unsqueeze(0).expand(B, self.K, D).contiguous()

        for blk in self.layers:
            # Cross-attn: queries attend to x
            q_norm = blk["ln_q"](q)
            kv_norm = blk["ln_kv"](x)
            attn_out, _ = blk["attn"](
                q_norm, kv_norm, kv_norm,
                key_padding_mask=key_padding_mask,
            )
            q = q + attn_out
            q = q + blk["mlp"](blk["ln_mlp"](q))
        
        if key_padding_mask is not None:
            valid = ~key_padding_mask
            valid = valid.unsqueeze(-1)
            x_masked = x * valid 
            denom = valid.sum(dim=1, keepdim=True).clamp_min(1)
            skip = x_masked.sum(dim=1, keepdim=True) / denom 
        else:
            skip = x.mean(dim=1, keepdim=True)

        skip = skip.expand(-1, self.K, -1) 
        q = skip + self.gamma_pool * q

        return q