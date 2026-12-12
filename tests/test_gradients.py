import numpy as np
import pytest

from config import MPCConfig, VehicleConfig
from control import NonlinearMPC
from models import KinematicBicycle


@pytest.mark.parametrize("horizon", [1, 4, 8, 15])
def test_analytic_derivatives(horizon):
    rng = np.random.default_rng(42 + horizon)
    limits = VehicleConfig(wheelbase=3.1)
    model = KinematicBicycle(limits, 0.13)
    cfg = MPCConfig(horizon=horizon)
    controller = NonlinearMPC(model, limits, cfg)
    controller.previous_solution[0] = [0.7, -0.02]
    state = np.array([3.2, 1.1, np.pi - 0.01, 12.0])
    controls = rng.uniform([-2, 0.07], [1, 0.25], size=(horizon, 2))
    predictions = controller._rollout(state, controls)
    targets = predictions + rng.normal(0.0, 0.3, predictions.shape)
    targets[:, 2] += 2 * np.pi
    flat = controls.ravel()
    speed = predictions[:, 3]
    slack = controller._speed_constraints(flat, state)
    np.testing.assert_allclose(
        slack, np.r_[speed - limits.min_speed, limits.max_speed - speed]
    )
    cost, grad = controller._cost_and_gradient(flat, state, targets)
    diff = predictions - targets
    diff[:, 2] += 2 * np.pi
    du = np.diff(np.vstack([controller.previous_solution[0], controls]), axis=0)
    expected = (
        np.sum(diff**2 * [cfg.q_x, cfg.q_y, cfg.q_yaw, cfg.q_v])
        + np.sum(controls**2 * [cfg.r_accel, cfg.r_steer])
        + np.sum(du**2 * [cfg.rd_accel, cfg.rd_steer])
    )
    assert cost == pytest.approx(expected)
    for k, step in enumerate(1e-6 * np.eye(len(flat))):

        def evaluate(u):
            return np.r_[
                controller._cost_and_gradient(u, state, targets)[0],
                controller._speed_constraints(u, state),
            ]

        numeric = (evaluate(flat + step) - evaluate(flat - step)) / 2e-6
        np.testing.assert_allclose(
            numeric, np.r_[grad[k], controller._speed_jac[:, k]], atol=2e-6, rtol=2e-6
        )
