import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import RMSNorm

class TransformerFFN(nn.Module):
    """
    Utility: FFN transformer-like
    """
    def __init__(self, d_model: int, d_bottleneck: int = None, dropout: float = 0.1):
        super(TransformerFFN, self).__init__()
        d_bottleneck = d_bottleneck if d_bottleneck is not None else 4 * d_model
        self.net = nn.Sequential(
            nn.Linear(d_model, d_bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_bottleneck, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class _HeadLinear(nn.Module):
    """Per-head linear: applies an independent Linear(Dh->Do) for each head (shared across tokens)."""
    def __init__(self, num_heads: int, in_dim: int, out_dim: int, bias: bool = True):
        super(_HeadLinear, self).__init__()
        self.H = num_heads
        self.W = nn.Parameter(torch.randn(self.H, out_dim, in_dim) * (in_dim ** -0.5)) # Xavier-like initialization
        self.b = nn.Parameter(torch.zeros(self.H, out_dim)) if bias else None

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        Y = torch.einsum('h o i, b l h i -> b l h o', self.W, X)
        if self.b is not None:
            Y = Y + self.b.view(1, 1, self.H, -1)
        return Y

class CoAttentionModule(nn.Module):
    """
    Initialize the Co-Attention module.
    Performs self-attention within each modality (vision, text) and cross-attention between them.
    Args:
        d_model (int): Hidden dimension of embeddings.
        nhead (int): Number of attention heads.
        dropout (float): Dropout probability.
        bidirectional (bool): If True, performs both text→vision and vision→text attention.
        batch_first (bool): If True, expects input as (B, L, D).
    """
    def __init__(self, d_model: int, nhead: int = 8, dropout: float = 0.1, bidirectional: bool = False, batch_first: bool = True):
        super(CoAttentionModule, self).__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.bidirectional = bidirectional

        # Self-Attention Layers
        self.self_v = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)
        self.self_t = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)

        # Cross attention layers
        self.cross_tv = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)
        if self.bidirectional == True:
            self.cross_vt = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)
        
        # Layer Norms after each sublayer
        self.ln_v1 = nn.LayerNorm(d_model)  # after self-attn V
        self.ln_t1 = nn.LayerNorm(d_model)  # after self-attn T
        self.ln_v2 = nn.LayerNorm(d_model)  # after cross V<-T
        self.ln_t2 = nn.LayerNorm(d_model)  # after cross T<-V

        self.dropout = nn.Dropout(dropout)

    def forward(self, V: torch.Tensor, T: torch.Tensor, visual_attention_mask = None, text_attention_mask = None, key_padding_mask_v = None, key_padding_mask_t = None):
        """
        Forward pass of the Co-Attention module.
        Args:
            V (Tensor): Visual embeddings of shape (B, Lv, D).
            T (Tensor): Text embeddings of shape (B, Lt, D).
            key_padding_mask_v (BoolTensor, optional): Mask for visual tokens (True = pad).
            key_padding_mask_t (BoolTensor, optional): Mask for text tokens (True = pad).

        Returns:
            (Tensor, Tensor): Updated visual and text embeddings after co-attention.
        """
        V_self, _ = self.self_v(V, V, V, key_padding_mask=key_padding_mask_v) # Self Attention for Visual Tokens
        V = V + self.dropout(V_self) # Residual connection + Dropout
        V = self.ln_v1(V) # Layer Norm

        T_self, _ = self.self_t(T, T, T, key_padding_mask=key_padding_mask_t) # Self Attention for Text Tokens
        T = T + self.dropout(T_self) # Residual connection + Dropout
        T = self.ln_t1(T) # Layer Norm

        # Cross attention
        V_cross, _ = self.cross_tv(V, T, T, key_padding_mask=key_padding_mask_t)
        V = V + self.dropout(V_cross)
        V = self.ln_v2(V)

        if self.bidirectional:
            T_cross, _ = self.cross_vt(T, V, V, key_padding_mask=key_padding_mask_v)
            T = T + self.dropout(T_cross)
            T = self.ln_t2(T)

        return V, T

class MultiModal_Collaborated_Calibration(nn.Module):
    """
    Multimodal Collaborated Calibration (MCC).
    Each stream (vision/text) is calibrated using global context from the other stream
    via a gated residual update.
    Args:
        d_model (int): Hidden size for both modalities.
        dropout (float): Dropout prob after gated updates.
        num_heads (int): Number of heads
    """
    def __init__(self, d_model: int, dropout: float = 0.1, num_heads: int = 8):
        super(MultiModal_Collaborated_Calibration, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.H = num_heads
        self.D = d_model
        self.Dh = d_model // num_heads

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(dropout)

        self.v_in = nn.Linear(self.D, self.D, bias=False)
        self.t_in = nn.Linear(self.D, self.D, bias=False)
       
        # Visual branch
        self.v_base = _HeadLinear(self.H, self.Dh, self.Dh, bias=True)
        self.t_v1 = _HeadLinear(self.H, self.Dh, self.Dh, bias=True)
        self.t_v2 = _HeadLinear(self.H, self.Dh, self.Dh, bias=True)
        self.output_visual = TransformerFFN(d_model, dropout = dropout)

        # Text branch
        self.t_base = _HeadLinear(self.H, self.Dh, self.Dh, bias=True)
        self.v_t1 = _HeadLinear(self.H, self.Dh, self.Dh, bias=True)
        self.v_t2 = _HeadLinear(self.H, self.Dh, self.Dh, bias=True)
        self.output_text = TransformerFFN(d_model, dropout = dropout)
    
    def forward(self, V: torch.Tensor, T: torch.Tensor, mask_v: torch.Tensor = None, mask_t: torch.Tensor = None):
        """
        Calibrates visual tokens (V) using global text context and text tokens (T)
        using global visual context.
        """
        # Visual Branch
        B, L_v, _ = V.shape
        _, L_t, _ = T.shape

        V_in = self.v_in(V)
        T_in = self.t_in(T)
        V_start = V_in.contiguous().view(B, L_v, self.H, self.Dh)
        T_start = T_in.contiguous().view(B, L_t, self.H, self.Dh)

        # Visual Branch
        V1 = self.v_base(V_start)
        T1 = self.t_v1(T_start)
        T1 = self.relu(T1)
        T1 = self.dropout(T1)
        T1 = self.t_v2(T1)

        # To deal with padding tokens, we use a mask if provided
        if mask_t is not None:
            w = mask_t.float().unsqueeze(-1).unsqueeze(-1)        # (B, L_t, 1, 1)
            t_gate_sum = (T1 * w).sum(dim=1, keepdim=True)    # (B, 1, H, Dh)
            t_gate_den = w.sum(dim=1, keepdim=True).clamp_min(1.) # (B, 1, 1, 1)
            T1_gating = t_gate_sum/t_gate_den
        else:
            T1_gating = T1.mean(dim=1, keepdim=True)             # (B, 1, H, Dh)
        
        T1_gating = self.sigmoid(T1_gating)
        T1_gating = self.dropout(T1_gating)
        V_gated = V1 * T1_gating # element wise product
        V_gated = V_gated.contiguous().view(B, L_v, self.H * self.Dh)
        V_out = V_in + self.output_visual(V_gated)

        # Text Branch
        T2 = self.t_base(T_start)
        V2 = self.v_t1(V_start)
        V2 = self.relu(V2)
        V2 = self.dropout(V2)
        V2 = self.v_t2(V2)

        if mask_v is not None:
            w = mask_v.float().unsqueeze(-1).unsqueeze(-1)         # (B, L_v, 1, 1)
            v_gate_sum = (V2 * w).sum(dim=1, keepdim=True)     # (B, 1, H, Dh)
            v_gate_den = w.sum(dim=1, keepdim=True).clamp_min(1.)
            V2_gating = v_gate_sum/v_gate_den
        else:
            V2_gating  = V2.mean(dim=1, keepdim=True)

        V2_gating = self.sigmoid(V2_gating)
        V2_gating = self.dropout(V2_gating)
        T_gated = T2 * V2_gating 
        T_gated = T_gated.contiguous().view(B, L_t, self.H * self.Dh)
        T_out = T_in + self.output_text(T_gated)
        
        return V_out, T_out

class _GCCDirection(nn.Module):
    """
    One GCC direction: calibrate one modality, using only its embeddings.
    Split D into H heads of Dh=D/H and do per-head bilinear pooling:
    Args:
        d_model: total dim D
        num_heads: number of calibration heads H (D % H == 0)
    """
    def __init__(self, d_model: int, num_heads: int = 8):
        super(_GCCDirection, self).__init__()
        assert d_model % num_heads == 0, "D must be divisible by num_heads"
        self.D = d_model
        self.H = num_heads
        self.Dh = d_model//num_heads

        # Per-head linears L1, L2, L3 (Dh->Dh)
        self.L1 = _HeadLinear(self.H, self.Dh, self.Dh, bias=True)
        self.L2 = _HeadLinear(self.H, self.Dh, self.Dh, bias=True)
        self.L3 = _HeadLinear(self.H, self.Dh, self.Dh, bias=True)

        # theta: per-head vector to score Dh-dim features -> scalar
        self.theta = nn.Parameter(torch.randn(self.H, self.Dh)*(self.Dh ** -0.5)) # Xavier-like init

        # Final projections (Eq. 8): L4, layernorm, ReLU, L5 + residual
        self.L4 = nn.Linear(self.D, self.D, bias=True)
        self.ln = nn.LayerNorm(self.D)
        self.L5 = nn.Linear(self.D, self.D, bias=True)

    def forward(self, En: torch.Tensor, Em: torch.Tensor) -> torch.Tensor:
        """
        Args:
            En: (B, L, D) target stream to calibrate
            Em: (B, L, D) source stream that provides context (same L; if not, align beforehand)
        Returns:
            (B, L, D): calibrated En'' per Eq. (8)
        """
        assert En.shape[:2] == Em.shape[:2], "GCC expects same (B,L,*) for En and Em"
        B, L, D = En.shape
        En_h = En.view(B, L, self.H, self.Dh)              # (B,L,H,Dh)
        Em_h = Em.view(B, L, self.H, self.Dh)              # (B,L,H,Dh)

        a = self.L1(En_h)                                  # (B,L,H,Dh)
        b = self.L2(Em_h)                                  # (B,L,H,Dh)
        bil = a*b                                        # (B,L,H,Dh) element-wise

        scores = torch.einsum('b l h d, h d -> b l h', bil, self.theta)  # (B,L,H)
        alpha = F.softmax(scores, dim=-1)                  # (B,L,H)

        # Project Em again (L3) and scale by α_h
        v = self.L3(Em_h)                                  # (B,L,H,Dh)
        v = v*alpha.unsqueeze(-1)                        # broadcast alpha -> (B,L,H,Dh)

        # Concatenate heads
        Egcc_prime = v.contiguous().view(B, L, self.D)     # (B,L,D)

        # Eq. (8): residual refinement of En
        out = self.L5(F.relu(self.ln(self.L4(Egcc_prime))))  # (B,L,D)
        out = En + out
        return out


class GlobalContextualCalibration(nn.Module):
    """
    Global Contextual Calibration.
    Refine and enhance the global contextual semantics within each modality.
    Args:
        d_model (int): feature dim D
        num_heads (int): number of calibration heads H (D % H == 0)
    """
    def __init__(self, d_model: int, num_heads: int = 8):
        super(GlobalContextualCalibration, self).__init__()
        self.v = _GCCDirection(d_model, num_heads)
        self.t = _GCCDirection(d_model, num_heads)

    def forward(self, V: torch.Tensor, T: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            V: (B, L, D) visual embeddings
            T: (B, L, D) textual embeddings
        Returns:
            V_out, T_out: calibrated embeddings, same shapes as inputs
        """
        V_out = self.v(V, V)
        T_out = self.t(T, T)
        return V_out, T_out
    
class C2GViLBlock(nn.Module):
    """
    C2G-ViL: CoAttention -> MultiModal_Collaborated_Calibration (MCC) -> GlobalContextualCalibration (GCC).
    """
    def __init__(self, d_model: int, nhead: int = 8, num_heads_mcc_gcc: int = 8, num_coattn_layers: int = 1, dropout: float = 0.1, max_pos: int = 1024):
        super(C2GViLBlock, self).__init__()
        self.d_model = d_model
        self.num_coattn_layers = num_coattn_layers

        self.pos_embed = nn.Embedding(max_pos, d_model)
        self.type_embed = nn.Embedding(2, d_model)    # 0 = text, 1 = vision

        self.co_layers = nn.ModuleList([
            CoAttentionModule(d_model=d_model, nhead=nhead, dropout=dropout, bidirectional=True, batch_first=True)
            for _ in range(num_coattn_layers)
        ])

        # MCC + GCC
        self.mcc = MultiModal_Collaborated_Calibration(d_model=d_model, dropout=dropout, num_heads=num_heads_mcc_gcc)
        self.gcc = GlobalContextualCalibration(d_model=d_model, num_heads=num_heads_mcc_gcc)

    def _add_pos_type(self, X: torch.Tensor, t_id: int) -> torch.Tensor:
        """
        Add positional and type embeddings to the input tensor X.
        Args:
            X (Tensor): Input tensor of shape (B, L, D).
            t_id (int): Type ID (0 for text, 1 for vision).
        """
        B, L, D = X.shape
        device = X.device
        pos = torch.arange(L, device=device).unsqueeze(0).expand(B, L)   # (B,L)
        return X + self.pos_embed(pos) + self.type_embed(torch.full((B, L), t_id, device=device))

    def forward(self, V: torch.Tensor, T: torch.Tensor, mask_v: torch.Tensor = None, mask_t: torch.Tensor = None):
        """
        Forward pass of the C2G-ViL block.
        Args:
            V (Tensor): Visual embeddings of shape (B, Lv, D).
            T (Tensor): Text embeddings of shape (B, Lt, D).
            mask_v (BoolTensor, optional): Mask for visual tokens (1 = keep, 0 = pad).
            mask_t (BoolTensor, optional): Mask for text tokens (1 = keep, 0 = pad).
        Returns:
            (Tensor, Tensor): Updated visual and text embeddings after processing.
        """
        V = self._add_pos_type(V, t_id=1)
        T = self._add_pos_type(T, t_id=0)

        kp_v = (mask_v == 0) if mask_v is not None else None
        kp_t = (mask_t == 0) if mask_t is not None else None

        for layer in self.co_layers:
            V, T = layer(V, T, key_padding_mask_v=kp_v, key_padding_mask_t=kp_t)

        V, T = self.mcc(V, T, mask_v=mask_v, mask_t=mask_t)
        V, T = self.gcc(V, T)

        return V, T

class CrossModalLayer(nn.Module):
    """
    Cross-Modal Layer with Bidirectional Attention and Feed-Forward Networks.
    This layer allows text embeddings to attend to vision embeddings and vice versa,
    followed by feed-forward networks for both modalities.
    Args:
        hidden_size (int): Dimensionality of the embeddings.
        num_heads (int): Number of attention heads.
        ff_size (int, optional): Dimensionality of the feed-forward network. Defaults to 4 * hidden_size.
        dropout (float): Dropout probability.
    """
    def __init__(self, hidden_size: int, num_heads: int, ff_size: int = None, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads   = num_heads

        # two modules of attention, to make it bidirectional
        self.text_to_vis = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.vis_to_text = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)

        self.ln_t1 = RMSNorm(hidden_size)
        self.ln_t2 = RMSNorm(hidden_size)
        self.ln_v1 = RMSNorm(hidden_size)
        self.ln_v2 = RMSNorm(hidden_size)

        self.gamma_t1 = nn.Parameter(torch.tensor(0.0))
        self.gamma_t2 = nn.Parameter(torch.tensor(0.0))
        self.gamma_v1 = nn.Parameter(torch.tensor(0.0))
        self.gamma_v2 = nn.Parameter(torch.tensor(0.0))

        self.ff_size = ff_size or hidden_size * 4
        self.ff_text = nn.Sequential(
            nn.Linear(hidden_size, self.ff_size),
            nn.GELU(),
            nn.Linear(self.ff_size, hidden_size),
            nn.Dropout(dropout)
        )
        self.ff_vis = nn.Sequential(
            nn.Linear(hidden_size, self.ff_size),
            nn.GELU(),
            nn.Linear(self.ff_size, hidden_size),
            nn.Dropout(dropout)
        )

    def forward(self, text_emb: torch.Tensor, vision_emb: torch.Tensor, text_mask: torch.Tensor = None, vision_mask: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        # --- text attends to vision ---
        key_padding_vis = (vision_mask == 0) if vision_mask is not None else None
        attn_t, _ = self.text_to_vis(
            query=text_emb,
            key=vision_emb,
            value=vision_emb,
            key_padding_mask=key_padding_vis,
            need_weights=False
        )
        text_out = self.ln_t1(text_emb + self.gamma_t1 * attn_t)
        text_out = self.ln_t2(text_out + self.gamma_t2 * self.ff_text(text_out)) 

        # --- vision attends to text ---
        key_padding_text = (text_mask == 0) if text_mask is not None else None
        attn_v, _ = self.vis_to_text(
            query=vision_emb,
            key=text_emb,
            value=text_emb,
            key_padding_mask=key_padding_text,
            need_weights=False
        )
        vision_out = self.ln_v1(vision_emb + self.gamma_v1 * attn_v)
        vision_out = self.ln_v2(vision_out + self.gamma_v2 * self.ff_vis(vision_out))

        return text_out, vision_out