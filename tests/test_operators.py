import pytest
import torch

from invdp.methods import Projection
from invdp.operators import LinearIntegrator, Mask, MatrixOperator, Unicycle, compose
from invdp.priors import GaussianPrior
from invdp.utils import generator

H, DT = 16, 0.1


def rollout_linear(a, s0):
    s = torch.as_tensor(s0, dtype=torch.float64).clone()
    for h in range(H):
        s = s + DT * a[2 * h:2 * h + 2]
    return s


def test_linear_integrator_matches_rollout():
    a = torch.randn(2 * H, generator=generator(0), dtype=torch.float64)
    op = LinearIntegrator(H, DT, s0=(0.3, -0.2))
    assert torch.allclose(op(a[None])[0], rollout_linear(a, (0.3, -0.2)))


def test_partial_measurement_stays_linear_and_projects_exactly():
    op = compose(Mask(2, [0]), LinearIntegrator(H, DT))
    assert isinstance(op, MatrixOperator) and op.has_pinv
    xh = torch.randn(5, 2 * H, generator=generator(1), dtype=torch.float64)
    y = torch.tensor([0.7], dtype=torch.float64)
    est = Projection().guided_estimate(xh, 0.5, GaussianPrior(torch.zeros(2 * H), torch.ones(2 * H)), op, y)
    assert torch.allclose(op(est), y.expand(5, 1))


def test_mask_pinv_handles_single_and_batched_measurements():
    m = Mask(3, [0, 2])
    assert torch.equal(m.pinv(torch.tensor([1.0, 2.0])), torch.tensor([1.0, 0.0, 2.0]))
    assert m.pinv(torch.ones(4, 2)).shape == (4, 3)


@pytest.mark.parametrize("keep", [[0, 0], [0, -2], [2]])
def test_mask_rejects_repeated_or_out_of_range_indices(keep):
    with pytest.raises(ValueError):
        Mask(2, keep)


def test_mask_accepts_negative_indices():
    assert Mask(3, [-1]).keep.tolist() == [2]


def test_unicycle_jacobian_matches_finite_differences():
    op = Unicycle(H, DT)
    a = torch.randn(3, 2 * H, generator=generator(2), dtype=torch.float64) * 0.5 + torch.tensor([1.0, 0.0]).repeat(H)
    J = op.jacobian(a)
    eps = 1e-6
    for i in (0, 5, 2 * H - 1):
        e = torch.zeros(2 * H, dtype=torch.float64)
        e[i] = eps
        fd = (op(a + e) - op(a - e)) / (2 * eps)
        assert torch.allclose(J[:, :, i], fd, atol=1e-6)
    assert not op.has_pinv
