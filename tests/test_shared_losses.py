import math

import pytest
import torch
import torch.nn.functional as F

from src.shared_losses import (DomainHead, dann_coeff, domain_loss, grad_reverse, info_nce, split_view_means,
                               symmetric_info_nce)


def _unit(n, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, d, generator=g), dim=-1)


def test_info_nce_diagonal_low_loss():
    x = _unit(8, 64)
    assert info_nce(x, x, 0.05).item() < 0.01


def test_info_nce_mask_excludes():
    q = _unit(4, 32, seed=1)
    d = q.clone()
    d = torch.cat([d, q[0:1]])  # column 4 duplicates query 0's positive: a false negative for row 0
    full = info_nce(q, d, 0.05)
    mask = torch.zeros(4, 5, dtype=torch.bool)
    mask[0, 4] = True
    assert info_nce(q, d, 0.05, mask).item() < full.item() - 0.05


def test_symmetric_info_nce_symmetric():
    a, b = _unit(6, 16, seed=2), _unit(6, 16, seed=3)
    assert symmetric_info_nce(a, b, 0.1).item() == pytest.approx(symmetric_info_nce(b, a, 0.1).item(), rel=1e-6)


def test_split_views_partition():
    # one instance with 5 reviews: review r has embedding e_r (one-hot), so the view means reveal the split
    emb = torch.eye(5)
    owner = torch.zeros(5, dtype=torch.long)
    a, b = split_view_means(emb, owner, 1, torch.Generator().manual_seed(42))
    in_a = a[0] > 0
    in_b = b[0] > 0
    assert int(in_a.sum()) == 2 and int(in_b.sum()) == 3
    assert not (in_a & in_b).any()
    assert torch.allclose(a.norm(dim=-1), torch.ones(1)) and torch.allclose(b.norm(dim=-1), torch.ones(1))


def test_split_views_uneven_owners():
    # instance 0 has 5 reviews, instance 1 has 3, instance 2 has 1 (empty or missing reviews in real data)
    emb = torch.eye(9)
    owner = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 2])
    a, b = split_view_means(emb, owner, 3, torch.Generator().manual_seed(0))
    assert int((a[1] > 0).sum()) == 1 and int((b[1] > 0).sum()) == 2
    assert torch.allclose(a[2], b[2])  # a single review is used in both views


def test_grad_reverse():
    x = torch.ones(3, requires_grad=True)
    y = grad_reverse(x, 0.3)
    assert torch.equal(y.detach(), x.detach())
    y.sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.3))


def test_dann_coeff():
    assert dann_coeff(0.0) == pytest.approx(0.0)
    assert dann_coeff(1.0) == pytest.approx(2 / (1 + math.exp(-10)) - 1)


def test_domain_loss_balanced():
    torch.manual_seed(0)
    rev = F.normalize(torch.randn(2, 16) + 3, dim=-1)
    prod = F.normalize(torch.randn(6, 16) - 3, dim=-1)
    head = DomainHead(16, hidden=8)
    loss0, _ = domain_loss(head, rev, prod, 0.0)
    assert loss0.item() == pytest.approx(math.log(2), abs=0.1)  # last layer starts at zero
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(200):
        loss, acc = domain_loss(head, rev, prod, 0.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert acc == 1.0


def test_domain_loss_reverses_gradient_to_encoder():
    rev = torch.randn(2, 8, requires_grad=True)
    prod = torch.randn(3, 8)
    head = DomainHead(8, hidden=4)
    torch.nn.init.normal_(head.net[-1].weight)
    loss, _ = domain_loss(head, rev, prod, 1.0)
    loss.backward()
    g_rev = rev.grad.clone()
    rev.grad = None
    loss, _ = domain_loss(head, rev, prod, -1.0)  # coeff -1 = plain gradient
    loss.backward()
    assert torch.allclose(g_rev, -rev.grad)
