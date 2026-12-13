"""Shared synthetic data for the alexct_quant tests."""
import torch


def weights(E, N, K, seed):
    torch.manual_seed(seed)
    w = torch.distributions.StudentT(4.0).sample((E, N, K)) * 0.02
    gen = torch.Generator().manual_seed(seed)
    w *= torch.exp(0.4 * torch.randn(E, N, 1, generator=gen))
    return w.float()


def correlated_x(T, K, seed, rank=32, sample_seed=None):
    """Activations with strong channel correlation, a few loud channels, heavy tails. seed fixes the distribution,
    sample_seed the draw (a held-out set = same seed, another sample_seed)."""
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(rank, K, generator=gen) / rank ** 0.5
    loud = torch.randperm(K, generator=gen)[:K // 64]
    chan = torch.exp(0.5 * torch.randn(1, K, generator=gen))
    gs = torch.Generator().manual_seed(seed if sample_seed is None else 1000003 * sample_seed + seed)
    if sample_seed is None:
        z = torch.randn(T, rank, generator=gs)
    else:
        torch.manual_seed(1000003 * sample_seed + seed)
        z = torch.distributions.StudentT(5.0).sample((T, rank))
    x = z @ a + 0.3 * torch.randn(T, K, generator=gs)
    x[:, loud] *= 8
    return x * chan
