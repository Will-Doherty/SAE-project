def reconstruction_loss(x, x_hat):
    return ((x - x_hat) ** 2).sum(dim=-1).mean()


def sparsity_loss(z):
    return z.abs().sum(dim=-1).mean()


def sae_loss(x, x_hat, z, sparsity_lambda):
    recon = reconstruction_loss(x, x_hat)
    sparse = sparsity_loss(z)
    total = recon + sparsity_lambda * sparse
    return total, recon, sparse
