import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_losses(history, path):
    PLOT_PANELS = (
        ("reconstruction", "reconstruction loss (||x - x_hat||^2, target has ||x||^2 = 1)"),
        ("sparsity", "sparsity loss (L1)"),
        ("l0", "L0 (active latents per token)"),
        ("total", "total loss"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, (key, title) in zip(axes.flat, PLOT_PANELS):
        ax.plot(history["step"], history[key], linewidth=1.2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


