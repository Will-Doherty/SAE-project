from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.optim import Adam

from data import TokenizedStream
from distributed_training import training_group, unwrapped_sae, wrap_sae
from losses import sae_loss
from models import SAE, TruncatedGPT2
from config import DatasetConfig, TrainingConfig
from plotting import plot_losses


def build_models(cfg):
    gpt2 = TruncatedGPT2(target_layer=cfg.target_layer).to(cfg.device)
    gpt2.requires_grad_(False)
    gpt2.eval()

    sae = SAE(d_model=gpt2.model.config.n_embd, n_latents=cfg.n_latents).to(cfg.device)
    if cfg.compile_sae:
        sae = torch.compile(sae)
    return gpt2, sae


def train_step(gpt2, sae, optimizer, input_ids, sparsity_lambda, *, bf16=False, global_batches=None):
    batches = [input_ids] if isinstance(input_ids, torch.Tensor) else input_ids
    distributed = global_batches is not None
    world_size = dist.get_world_size() if distributed else 1
    total_batches = global_batches if distributed else len(batches)
    device = next(sae.parameters()).device
    metrics = torch.zeros(4, device=device)
    optimizer.zero_grad(set_to_none=True)

    has_data = bool(batches)
    grad_scale = world_size / total_batches if has_data else 0.0
    if not has_data:
        batches = [torch.zeros((1, 1), dtype=torch.long, device=device)]
    for index, batch in enumerate(batches):
        accumulate = distributed and index + 1 < len(batches)
        with sae.no_sync() if accumulate else nullcontext():
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                with torch.no_grad():
                    activations = gpt2(batch.to(device)).last_hidden_state
                x_hat, z, target = sae(activations.float())
            total, recon, sparse = sae_loss(target, x_hat.float(), z.float(), sparsity_lambda)
            (total * grad_scale).backward()
        if has_data:
            with torch.no_grad():
                l0 = (z > 0).float().sum(dim=-1).mean()
                metrics += torch.stack((total.detach(), recon.detach(), sparse.detach(), l0))
        del activations, x_hat, z, target, total, recon, sparse

    if distributed:
        dist.all_reduce(metrics)
    metrics /= total_batches
    model = unwrapped_sae(sae)
    model.remove_parallel_grad()
    optimizer.step()
    model.normalize_decoder()
    return tuple(metrics)


def save_checkpoint(sae, optimizer, step, cfg, filename, losses, history, dataset, tokens_seen,
                    checkpoint_group=None):
    local_state = {"dataset_state_dict": dataset.state_dict(), "rng_state": torch.get_rng_state()}
    if cfg.world_size > 1:
        # A prefetched stream can contain millions of token IDs per worker.
        stream_state = local_state["dataset_state_dict"]
        stream_state["token_buffer"] = torch.tensor(stream_state["token_buffer"], dtype=torch.int32)
        if cfg.device.startswith("cuda"):
            local_state["cuda_rng_state"] = torch.cuda.get_rng_state()
        rank_states = [None] * cfg.world_size if dist.get_rank() == 0 else None
        dist.gather_object(local_state, rank_states, dst=0, group=checkpoint_group)
        if dist.get_rank() != 0:
            return
        runtime_state = {"rank_states": rank_states}
    else:
        local_state["cuda_rng_states"] = torch.cuda.get_rng_state_all() if cfg.device.startswith("cuda") else []
        runtime_state = local_state

    checkpoint_dir = Path(cfg.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    sae_model = unwrapped_sae(sae)
    checkpoint_path = checkpoint_dir / filename
    temporary_path = checkpoint_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "tokens_seen": tokens_seen,
            "sae_state_dict": sae_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            **runtime_state,
            "config": asdict(cfg),
            "activation_site": cfg.activation_site,
            "losses": losses,
            "history": history,
        },
        temporary_path,
    )
    temporary_path.replace(checkpoint_path)
    return checkpoint_path


def restore_checkpoint(checkpoint, sae, optimizer, dataset, cfg):
    if cfg.world_size != checkpoint["config"].get("world_size", 1):
        raise ValueError("Resume requires the original world size")
    if cfg.bf16 != checkpoint["config"].get("bf16", False):
        raise ValueError("Resume requires the original precision")
    state = checkpoint["rank_states"][dist.get_rank()] if cfg.world_size > 1 else checkpoint
    if "dataset_state_dict" not in state or "rng_state" not in state:
        raise ValueError("This checkpoint lacks stream/RNG state and cannot resume faithfully")
    for key in (
        "target_layer", "n_latents", "batch_size", "context_len", "accumulation_steps",
        "sparsity_lambda", "learning_rate", "beta1", "beta2", "seed",
    ):
        if checkpoint["config"][key] != getattr(cfg, key):
            raise ValueError(f"Resume requires the original {key}={checkpoint['config'][key]}")
    unwrapped_sae(sae).load_state_dict(checkpoint["sae_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    dataset.load_state_dict(state["dataset_state_dict"])
    torch.set_rng_state(state["rng_state"])
    if cfg.device.startswith("cuda"):
        if "cuda_rng_state" in state:
            torch.cuda.set_rng_state(state["cuda_rng_state"])
        elif state.get("cuda_rng_states"):
            torch.cuda.set_rng_state_all(state["cuda_rng_states"])


def next_batches(dataloader, cfg):
    batches = []
    error = None
    try:
        for _ in range(cfg.accumulation_steps):
            batches.append(next(dataloader).view(cfg.batch_size, cfg.context_len))
    except StopIteration:
        pass
    except Exception as exc:
        error = exc
    count = len(batches)
    if cfg.world_size > 1:
        status = torch.tensor([count, int(error is not None)], device=cfg.device)
        dist.all_reduce(status)
        count, failed = status.tolist()
        if failed:
            raise RuntimeError("A worker failed while reading the training stream") from error
    elif error is not None:
        raise error
    return batches, count


def train_sae(config=None, resume=None, overrides=None):
    checkpoint = torch.load(resume, map_location="cpu", weights_only=True, mmap=True) if resume else None
    if config is None:
        settings = dict(checkpoint["config"]) if checkpoint else {}
        settings.update(overrides or {})
        config = TrainingConfig(**settings)
    elif overrides:
        raise ValueError("Pass either a config or overrides")
    with training_group(config) as (rank, checkpoint_group):
        return _train(config, checkpoint, rank, checkpoint_group)


def _train(cfg, checkpoint, rank, checkpoint_group):
    torch.manual_seed(cfg.seed)
    if rank == 0:
        print(f"device={cfg.device} | torch={torch.__version__} | activation={cfg.activation_site}", flush=True)
        print(
            f"workers={cfg.world_size} | bf16={cfg.bf16} | microbatch={cfg.batch_size} x {cfg.context_len} tokens | "
            f"accumulation/worker={cfg.accumulation_steps} | global tokens/update={cfg.tokens_per_step:,}",
            flush=True,
        )

    gpt2, sae = build_models(cfg)
    sae = wrap_sae(sae, cfg)
    data_cfg = DatasetConfig(context_len=cfg.context_len, batch_size=cfg.batch_size)
    dataset = TokenizedStream(
        data_cfg.context_len,
        batch_size=data_cfg.batch_size,
        buffer_size_multiplier=max(1, data_cfg.buffer_size_multiplier // cfg.world_size),
        rank=rank,
        world_size=cfg.world_size,
    )
    optimizer = Adam(sae.parameters(), lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2))
    step = 0
    tokens_seen = 0
    losses = {}
    history = {key: [] for key in ("step", "tokens", "total", "reconstruction", "sparsity", "l0")}
    if checkpoint:
        restore_checkpoint(checkpoint, sae, optimizer, dataset, cfg)
        step = checkpoint["step"]
        tokens_seen = checkpoint["tokens_seen"]
        losses = checkpoint["losses"]
        history = checkpoint["history"]
        if rank == 0:
            print(f"resumed step {step:,} after {tokens_seen:,} tokens", flush=True)
        del checkpoint

    dataloader = iter(dataset)
    start_step, start_tokens = step, tokens_seen
    started_at = time.monotonic()
    if cfg.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(cfg.device)

    try:
        while step < cfg.max_steps:
            batches, total_batches = next_batches(dataloader, cfg)
            if not total_batches:
                break
            partial_update = total_batches < cfg.accumulation_steps * cfg.world_size
            metrics = train_step(
                gpt2, sae, optimizer, batches, cfg.sparsity_lambda, bf16=cfg.bf16,
                global_batches=total_batches if cfg.world_size > 1 else None,
            )
            step += 1
            tokens_seen += total_batches * cfg.batch_size * cfg.context_len
            losses = dict(zip(("total", "reconstruction", "sparsity", "l0"), (m.item() for m in metrics)))

            if step == start_step + 1 or step % cfg.log_every == 0 or step == cfg.max_steps or partial_update:
                history["step"].append(step)
                history["tokens"].append(tokens_seen)
                for key in losses:
                    history[key].append(losses[key])
                rate = (tokens_seen - start_tokens) / max(time.monotonic() - started_at, 1e-8)
                memory = ""
                if cfg.device.startswith("cuda"):
                    peak_gib = torch.cuda.max_memory_allocated(cfg.device) / 2**30
                    memory = f" | peak_gpu_allocated={peak_gib:.2f}GiB"
                if rank == 0:
                    print(
                        f"step {step:>6} | tokens={tokens_seen:,} | "
                        f"reconstruction_loss={losses['reconstruction']:.6f} | "
                        f"sparsity_loss={losses['sparsity']:.6f} | l0={losses['l0']:.1f} | "
                        f"total_loss={losses['total']:.6f} | tokens/s={rate:,.0f}{memory}",
                        flush=True,
                    )

            if step % cfg.checkpoint_every == 0:
                path = save_checkpoint(
                    sae, optimizer, step, cfg, f"sae_step_{step:06d}.pt",
                    losses, history, dataset, tokens_seen, checkpoint_group,
                )
                if rank == 0:
                    print(f"saved checkpoint: {path}", flush=True)
            if partial_update and cfg.world_size == 1:
                break

        final_path = save_checkpoint(
            sae, optimizer, step, cfg, "sae_final.pt", losses, history, dataset, tokens_seen, checkpoint_group,
        )
        if rank == 0:
            print(f"saved final SAE: {final_path}", flush=True)
    finally:
        dataloader.close()

    if rank == 0:
        plot_path = plot_losses(history, cfg.loss_plot_path)
        print(f"saved loss graph: {plot_path}", flush=True)
    return (sae.module if cfg.world_size > 1 else sae), history
