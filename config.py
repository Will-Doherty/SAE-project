from dataclasses import dataclass, field
import os

import torch


@dataclass
class _SharedDataConfig:
    context_len: int = 64
    batch_size: int = 32


@dataclass
class TrainingConfig(_SharedDataConfig):
    target_layer: int = 8
    n_latents: int = 768 * 16
    world_size: int = field(default_factory=lambda: int(os.environ.get("WORLD_SIZE", 1)))
    accumulation_steps: int | None = None
    bf16: bool = False
    learning_rate: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.999
    sparsity_lambda: float = 0.01
    max_steps: int = 0
    log_every: int = 100
    checkpoint_every: int = 0
    checkpoint_dir: str = "checkpoints"
    loss_plot_path: str = "loss_curves.png"
    compile_sae: bool = torch.cuda.is_available()
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0

    def __post_init__(self):
        if self.accumulation_steps is None:
            self.accumulation_steps = max(1, 64 // self.world_size)
        if not self.max_steps:
            self.max_steps = max(1, 10_000_000_000 // self.tokens_per_step)
        if not self.checkpoint_every:
            self.checkpoint_every = max(1, min(1000, self.max_steps // 20))

    @property
    def tokens_per_step(self):
        return self.context_len * self.batch_size * self.accumulation_steps * self.world_size

    @property
    def activation_site(self):
        return f"block {self.target_layer - 1} resid_post (zero-based, before final layer norm)"


@dataclass
class DatasetConfig(_SharedDataConfig):
    buffer_size_multiplier: int = 4096 if torch.cuda.is_available() else 4
