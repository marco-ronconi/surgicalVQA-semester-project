import torch
import torch.nn as nn
import torch.nn.functional as F

class ContextualGlobalToken(nn.Module):
    """
    Contextual Global Token Module
    1. MLP for Attention Scores
    2. Attention Weight Computation
    3. Global Token Generation
    4. Concatenation with Original Tokens
    """
    def __init__(self, dim: int, hidden: int = None, num_global_tokens: int = 1):
        super().__init__()
        h = hidden or max(256, dim // 2)
        self.num_global = num_global_tokens
        self.mlp = nn.Sequential(
            nn.Linear(dim, h, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(h, self.num_global, bias=True)
        )
    def forward(self, X: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        B, L, D = X.shape
        scores = self.mlp(X).transpose(1, 2)  # (B, m, L)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask.unsqueeze(1) == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)       # (B, m, L)
        G = torch.matmul(weights, X)              # (B, m, D)
        Xp = torch.cat([X, G], dim=1)             # (B, L+m, D)
        return Xp

class SingleVisualTokenEngine(nn.Module):
    """
    Single Visual Token Engine with Contextual Global Tokens
    1. Contextual Global Token Module
    2. Visual Token Projector
    3. Forward Method
    """
    def __init__(self, dim_clip: int, out_dim: int, num_global_tokens: int = 1, proj_hidden: int | None = None, dropout: float = 0.0):
        super().__init__()
        self.ctx = ContextualGlobalToken(dim_clip, hidden=None, num_global_tokens=num_global_tokens)
        hid = proj_hidden or max(512, dim_clip // 2)
        self.projector = nn.Sequential(
            nn.Linear(dim_clip, hid, bias=True),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, out_dim, bias=True)
        )
    def forward(self, Xc: torch.Tensor, mask_c: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        Xp = self.ctx(Xc, attn_mask=mask_c)             # (B, Lc+m, Dc)
        V  = self.projector(Xp)                         # (B, Lc+m, H)
        mask_v = None
        if mask_c is not None:
            B, Lc = mask_c.shape
            m = Xp.size(1) - Lc
            mask_v = torch.cat([mask_c, torch.ones(B, m, device=mask_c.device, dtype=mask_c.dtype)], dim=1)
        return V, mask_v