import torch


@torch.no_grad()
def weight_norm(model: torch.nn.Module) -> float:
    total = sum(p.detach().pow(2).sum() for p in model.parameters())
    return total.sqrt().item()


@torch.no_grad()
def effective_rank(weight: torch.Tensor, eps: float = 1e-12) -> float:
    """
    Effective rank = exp(-sum(p_i * log(p_i))) where p_i = sigma_i / sum(sigma).
    """
    s = torch.linalg.svdvals(weight.float())
    s = s[s > eps]
    if s.numel() == 0:
        return 0.0
    probs = s / s.sum()
    entropy = -(probs * torch.log(probs)).sum()
    return torch.exp(entropy).item()


def nuclear_norm(model: torch.nn.Module, target: str = "embed") -> torch.Tensor:
    """
    Differentiable nuclear norm (sum of singular values) for soft low-rank regularization.
    target: 'embed', 'mlp', or 'both'.
    """
    nuc = torch.tensor(0.0, device=next(model.parameters()).device)
    if target in ("embed", "both"):
        w_e = model.token_embed.effective_weight()[: model.p]
        nuc = nuc + torch.linalg.svdvals(w_e).sum()
    if target in ("mlp", "both"):
        for block in model.blocks:
            nuc = nuc + torch.linalg.svdvals(block.mlp_in.effective_weight()).sum()
            nuc = nuc + torch.linalg.svdvals(block.mlp_out.effective_weight()).sum()
    return nuc


def find_t(steps, values, thr: float = 0.99):
    """Returns first step where value >= thr, or None if never reached."""
    for s, v in zip(steps, values):
        if v >= thr:
            return s
    return None