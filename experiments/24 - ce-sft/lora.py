"""LoRA on the reranker attention projections. Rank is fixed by the 8 GB GPU."""

from pathlib import Path

import torch
from torch import nn

RANK = 8
ALPHA = 16
TARGETS = ("query", "key", "value")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        device = base.weight.device
        self.A = nn.Parameter(torch.empty(RANK, base.in_features, device=device))
        self.B = nn.Parameter(torch.zeros(base.out_features, RANK, device=device))
        nn.init.normal_(self.A, std=0.02)
        self.scale = ALPHA / RANK

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = (x.float() @ self.A.T.float()) @ self.B.T.float()
        return self.base(x) + update.to(dtype=x.dtype) * self.scale


def apply_lora(model: nn.Module) -> int:
    wrapped = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or not name.endswith(TARGETS):
            continue
        parent = model
        parts = name.split(".")
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], LoRALinear(module))
        wrapped += 1
    if wrapped == 0:
        raise RuntimeError("no attention projections were wrapped")
    return wrapped


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [param for param in model.parameters() if param.requires_grad]


def save_lora(model: nn.Module, path: Path) -> None:
    state = {
        name: param.detach().float().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    torch.save({"rank": RANK, "alpha": ALPHA, "state": state}, path)


def load_lora(model: nn.Module, path: Path) -> None:
    apply_lora(model)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    state = model.state_dict()
    for name, value in saved["state"].items():
        state[name] = value
    model.load_state_dict(state)
