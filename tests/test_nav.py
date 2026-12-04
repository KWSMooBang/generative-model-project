"""Reaching-task generator: noise-free demonstrations must land on their goals, for both dynamics."""
import math

import pytest
import torch

from invdp.nav import ReachTask
from invdp.utils import generator


def task(kind):
    return ReachTask({"dynamics": kind, "horizon": 16, "dt": 0.1, "action_scale": 2.0 if kind == "linear" else [2.0, 2.0],
                      "heading0": math.pi / 2, "goals": [[-1.0, 1.0], [1.0, 1.0], [-1.0, 2.5], [1.0, 2.5]],
                      "goal_weights": [1, 1, 1, 1], "start_box": [[-0.2, 0.2], [-0.2, 0.2]],
                      "radial_std": 0.0, "angle_std": 0.0, "bend_std": 0.0, "step_std": 0.0})


# unicycle: the midpoint-heading rollout of a constant-curvature arc has an O(dt^2) error (about 2e-3 here)
@pytest.mark.parametrize("kind,tol", [("linear", 1e-9), ("unicycle", 5e-3)])
def test_noise_free_demos_reach_their_goals(kind, tol):
    t = task(kind)
    starts = t.sample_starts(200, generator(0))
    d = t.sample(starts, 200, generator(1))
    assert (d["endpoint"] - t.goals[d["goal"]]).norm(dim=-1).max() < tol


def test_unicycle_turns_toward_the_goal_side():
    """Heading up, a goal on the right needs a right (clockwise, negative) turn rate."""
    t = task("unicycle")
    d = t.sample(torch.zeros(2), 400, generator(2))
    turn = d["actions"].reshape(400, 16, 2)[..., 1].sum(-1)
    right = t.goals[d["goal"], 0] > 0
    assert (turn[right] < 0).all() and (turn[~right] > 0).all()


def test_unicycle_operator_matches_positions():
    t = task("unicycle")
    a = t.sample(torch.zeros(2), 5, generator(3))["actions"]
    op = t.operator(torch.zeros(2), "waypoint_endpoint", waypoint=8)
    pos = t.positions(torch.zeros(2), a)
    assert torch.allclose(op(a), torch.cat([pos[:, 7], pos[:, -1]], dim=-1))
