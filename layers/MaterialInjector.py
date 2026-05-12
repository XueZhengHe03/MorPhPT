import torch
import torch.nn as nn


class AdaLNZeroInjector(nn.Module):
    """AdaLN-Zero (Adaptive LayerNorm with Zero Initialization).

    Takes material/conditioning parameters and predicts scale + shift
    factors for adaptive normalization, following the DiT/Sora approach.

    At initialization, the last Linear layer is zero-initialized so that
    scale=0 and shift=0, making the formula reduce to plain LayerNorm.
    This preserves the pretrained model's behavior at the start of fine-tuning.

    Forward formula (after LayerNorm): x_norm = x_norm * (1 + scale) + shift
    """

    def __init__(self, material_dim: int, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(material_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        # Zero initialization of the last Linear layer
        # ensures scale=0, shift=0 at the start
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, material_prompt: torch.Tensor):
        """
        Args:
            material_prompt: [Batch, material_dim] or [Batch, 1, material_dim]

        Returns:
            scale: [Batch, 1, hidden_dim]
            shift: [Batch, 1, hidden_dim]
        """
        if material_prompt.dim() == 2:
            material_prompt = material_prompt.unsqueeze(1)
        emb = self.mlp(material_prompt)  # [B, 1, 2*hidden_dim] or [B, N, 2*hidden_dim]
        # For now we only support broadcast from [B, 1, ...]
        # Take the first "timestep" / global token if N > 1
        if emb.shape[1] > 1:
            emb = emb[:, :1, :]
        scale, shift = emb.chunk(2, dim=-1)
        return scale, shift
