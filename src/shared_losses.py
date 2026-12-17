"""Losses of the shared-bottom encoder (torch only, no model code).

info_nce / symmetric_info_nce : contrastive losses with in-batch negatives
split_view_means              : two random views of each instance's reviews (review<->review task)
grad_reverse / DomainHead     : domain discriminator with gradient reversal (DANN)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def info_nce(q, d, temperature, mask=None):
    """Row i of q matches column i of d; the other columns are negatives. mask=True columns are left out."""
    logits = (q @ d.T).float() / temperature
    if mask is not None:
        logits = logits.masked_fill(mask, -1e4)
    return F.cross_entropy(logits, torch.arange(len(q), device=q.device))


def symmetric_info_nce(a, b, temperature):
    return 0.5 * (info_nce(a, b, temperature) + info_nce(b, a, temperature))


def _masked_mean(emb, owner, n, keep):
    out = torch.zeros(n, emb.size(1), device=emb.device, dtype=emb.dtype).index_add_(0, owner[keep], emb[keep])
    cnt = torch.bincount(owner[keep], minlength=n).clamp(min=1).unsqueeze(1).to(emb.dtype)
    return F.normalize(out / cnt, dim=-1)


def split_view_means(emb, owner, n, gen):
    """Per instance, a random max(1, count // 2) reviews form view A and the rest view B (5 -> 2 + 3).

    An instance with a single review uses it in both views. Returns two L2-normalized (n, d) tensors.
    """
    owner_cpu = owner.cpu()
    key = torch.rand(len(owner_cpu), generator=gen)
    by_key = torch.argsort(key)
    order = by_key[torch.argsort(owner_cpu[by_key], stable=True)]  # grouped by owner, random inside a group
    count = torch.bincount(owner_cpu, minlength=n)
    start = torch.cumsum(count, 0) - count
    rank = torch.empty_like(owner_cpu)
    rank[order] = torch.arange(len(owner_cpu)) - start[owner_cpu[order]]
    in_a = rank < (count // 2).clamp(min=1)[owner_cpu]
    in_b = ~in_a | (count[owner_cpu] == 1)
    dev = emb.device
    return _masked_mean(emb, owner, n, in_a.to(dev)), _masked_mean(emb, owner, n, in_b.to(dev))


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeff):
        ctx.coeff = coeff
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.coeff * grad, None


def grad_reverse(x, coeff):
    """Identity in the forward pass; multiplies the gradient by -coeff in the backward pass."""
    return _GradReverse.apply(x, coeff)


def dann_coeff(progress):
    """DANN schedule: 0 at the start of training, close to 1 at the end."""
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0


class DomainHead(nn.Module):
    """Predicts whether an embedding comes from reviews (1) or product text (0)."""

    def __init__(self, dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)  # starts at p = 0.5: the encoder is not pushed before the head learns
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x.float()).squeeze(-1)


def domain_loss(head, rev, prod, coeff):
    """Balanced BCE (mean of the per-class means) and balanced accuracy; gradient reversal before the head."""
    logits = head(grad_reverse(torch.cat([rev, prod]), coeff))
    lr, lp = logits[:len(rev)], logits[len(rev):]
    loss = 0.5 * (F.binary_cross_entropy_with_logits(lr, torch.ones_like(lr))
                  + F.binary_cross_entropy_with_logits(lp, torch.zeros_like(lp)))
    acc = 0.5 * ((lr > 0).float().mean() + (lp <= 0).float().mean())
    return loss, float(acc)
