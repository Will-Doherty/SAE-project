import argparse
import os

from training import train_sae


def parse_args():
    parser = argparse.ArgumentParser(description="Train a ReLU + L1 SAE on GPT-2 residual activations")
    parser.add_argument("--resume", help="Checkpoint to restore, including its configuration and stream position")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None,
                        help="Use BF16 autocast for GPT-2 and SAE matrix multiplies")
    for option in ("batch-size", "context-len", "accumulation-steps", "target-layer", "n-latents",
                   "max-steps", "log-every", "checkpoint-every", "seed"):
        parser.add_argument(f"--{option}", type=int, default=None)
    for option in ("learning-rate", "sparsity-lambda"):
        parser.add_argument(f"--{option}", type=float, default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--loss-plot-path", default=None)
    parser.add_argument("--compile", dest="compile_sae", action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = vars(parse_args())
    local_rank = args.pop("local_rank")
    if local_rank is not None:
        os.environ["LOCAL_RANK"] = str(local_rank)
    resume = args.pop("resume")
    train_sae(resume=resume, overrides={key: value for key, value in args.items() if value is not None})
