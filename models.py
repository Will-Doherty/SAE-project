import torch
import torch.nn as nn
from transformers import GPT2Model


class SAE(nn.Module):
    def __init__(self, d_model=768, n_latents=768 * 16, eps=1e-8):
        super().__init__()
        self.d_model = d_model
        self.n_latents = n_latents
        self.eps = eps

        self.w_enc = nn.Linear(d_model, n_latents, bias=False)
        self.w_dec = nn.Linear(n_latents, d_model, bias=False)
        self.b_pre = nn.Parameter(torch.zeros(d_model))
        self.b_enc = nn.Parameter(torch.zeros(n_latents))

        self.normalize_decoder()
        self.w_enc.weight.data.copy_(self.w_dec.weight.data.t())

    @torch.no_grad()
    def normalize_decoder(self):
        weight = self.w_dec.weight
        weight.div_(weight.norm(dim=0, keepdim=True).clamp_min(self.eps))

    @torch.no_grad()
    def remove_parallel_grad(self):
        weight = self.w_dec.weight
        grad = weight.grad
        if grad is None:
            return
        units = weight / weight.norm(dim=0, keepdim=True).clamp_min(self.eps)
        grad.sub_((grad * units).sum(dim=0, keepdim=True) * units)

    def normalize_activations(self, activations):
        centered = activations - activations.mean(dim=-1, keepdim=True)
        norm = centered.norm(p=2, dim=-1, keepdim=True).clamp_min(self.eps)
        return centered / norm

    def encoder(self, x_norm):
        pre = x_norm - self.b_pre
        return torch.relu(self.w_enc(pre) + self.b_enc)

    def decoder(self, latents):
        return self.w_dec(latents) + self.b_pre

    def forward(self, activations):
        x_norm = self.normalize_activations(activations)
        z = self.encoder(x_norm)
        x_hat = self.decoder(z)
        return x_hat, z, x_norm


class TruncatedGPT2(nn.Module):
    """Residual stream after target_layer blocks."""
    def __init__(
        self,
        target_layer=8,
    ):
        super().__init__()
        model = GPT2Model.from_pretrained("gpt2")
        if not 1 <= target_layer <= len(model.h):
            raise ValueError(f"target_layer must be between 1 and {len(model.h)}")
        model.h = nn.ModuleList(list(model.h[: target_layer]))
        model.config.n_layer = target_layer
        model.ln_f = nn.Identity()

        self.model = model
        self.model.requires_grad_(False)
        self.model.eval()

    def forward(self, x):
        return self.model(x, use_cache=False)

