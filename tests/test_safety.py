from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from config import MPCConfig, VehicleConfig, load_project_config
from control import LeadVehicle, NonlinearMPC, SafetyEnvelope
from control.safety import SafetyConstraints
from models import KinematicBicycle
from safety_benchmark import Scenario, run_case


def controller(**kwargs):
    vehicle = VehicleConfig()
    return NonlinearMPC(
        KinematicBicycle(vehicle, 0.1), vehicle, MPCConfig(horizon=4), **kwargs
    )


STATE = np.array([0.0, 0.0, 0.0, 10.0])
REF = np.array([[i + 1, 0.0, 0.0, 10.0] for i in range(4)])


@pytest.mark.parametrize("horizon", [1, 4, 10])
def test_safety_values_and_derivatives_match_rollout(horizon):
    vehicle = VehicleConfig(wheelbase=3.1)
    model = KinematicBicycle(vehicle, 0.13)
    state = np.array([1.5, 0.2, 0.08, 12.0])
    lead = LeadVehicle(42, 7, gap_error_m=1.2, speed_error_mps=0.4)
    cfg = SafetyEnvelope(0.6, 0.1, (-2, 2), 0.2, lead, 0.5, 0.4)
    c = SafetyConstraints(model, state, cfg, horizon)
    controls = np.random.default_rng(2).uniform([-1.0, -0.1], [1.0, 0.1], (horizon, 2))
    flat = controls.ravel()
    states = [state]
    demand = []
    for u in controls:
        ay = states[-1][3] ** 2 * np.tan(u[1]) / vehicle.wheelbase
        demand.append(1 - (ay**2 + u[0] ** 2) / (9.81 * 0.5) ** 2)
        states.append(model.step_array_unclipped(states[-1], u))
    x, y, _, v = np.array(states).T
    h = (
        42
        - 1.2
        + 6.6 * model.dt * np.arange(horizon + 1)
        - x
        - 5
        - 0.5 * v
        - (v - 6.6) ** 2 / 6
    )
    expected = np.r_[
        demand,
        1.8 + y[2:] - 0.6 * (1.8 + y[1:-1]),
        1.8 - y[2:] - 0.6 * (1.8 - y[1:-1]),
        h[1:] - 0.6 * h[:-1],
    ]
    assert c.first_step_possible()
    np.testing.assert_allclose(c.slack(flat), expected, atol=1e-10)
    jac = c.jacobian(flat)
    for k, delta in enumerate(1e-6 * np.eye(flat.size)):
        numeric = (c.slack(flat + delta) - c.slack(flat - delta)) / 2e-6
        np.testing.assert_allclose(numeric, jac[:, k], atol=1e-7, rtol=1e-6)
    # SLSQP may reuse an input array in place.
    original = c.slack(flat).copy()
    flat[0] += 0.3
    assert not np.allclose(c.slack(flat), original)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mu": np.nan},
        {"mu": 0.2, "mu_error": 0.2},
        {"mu": 0.5, "lane_bounds_m": (-1, 1), "lateral_error_m": 1.0},
        {"mu": 0.4, "alpha": 0},
        {"mu": 0.4, "headway_s": -0.1},
    ],
)
def test_invalid_safety_settings(kwargs):
    with pytest.raises(ValueError):
        SafetyEnvelope(**kwargs)


def test_invalid_lead_and_budget():
    with pytest.raises(ValueError):
        LeadVehicle(20, 2, speed_error_mps=-1)
    with pytest.raises(ValueError):
        LeadVehicle(float("inf"), 0)
    for budget in [0.0, np.nan, -1, np.inf]:
        with pytest.raises(ValueError):
            controller(deadline_s=budget)


def test_time_gate_discards_late_success_and_clears_warm_start(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("control.mpc.perf_counter", lambda: now[0])
    c = controller(deadline_s=0.01, max_steer_rate=0.3)

    def late(*args, **kwargs):
        now[0] = 0.02
        return SimpleNamespace(success=True, x=np.tile([1.0, 0.05], 4))

    with patch("control.mpc.minimize", side_effect=late):
        command = c.control(STATE, REF, 0.05, safety=SafetyEnvelope(0.25))
    assert c.last_deadline_missed and c.last_status == "deadline"
    assert c.last_fallback_used and not c.last_success and not c.last_reused_plan
    assert command[1] == pytest.approx(0.02)
    assert -2.4525 <= command[0] < 0
    np.testing.assert_allclose(c.previous_solution, np.tile(command, (4, 1)))


def test_budget_can_interrupt_an_iteration(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("control.mpc.perf_counter", lambda: now[0])
    c = controller(deadline_s=0.01)

    def overrun(*args, **kwargs):
        now[0] = 0.01
        kwargs["callback"](np.zeros(8))
        pytest.fail("the callback should interrupt SLSQP")

    with patch("control.mpc.minimize", side_effect=overrun):
        u = c.control(np.array([0, 0, 0, 0.05]), REF)
    assert c.last_status == "deadline"
    assert u[0] == pytest.approx(-0.5)


def test_precheck_rejects_unrecoverable_lead_or_lane_without_solving():
    c = controller()
    with patch("control.mpc.minimize") as solve:
        u = c.control(STATE, REF, safety=SafetyEnvelope(0.2, lead=LeadVehicle(12, 0)))
        assert c.last_status == "infeasible"
        assert u[0] == pytest.approx(-0.2 * 9.81)
        c.control(
            np.array([0.0, 0.99, 0.2, 10.0]),
            REF,
            safety=SafetyEnvelope(0.5, lane_bounds_m=(-1, 1)),
        )
        assert c.last_status == "infeasible"
        solve.assert_not_called()


def test_solver_success_still_needs_feasible_solution():
    c = controller()
    invalid = SimpleNamespace(success=True, x=np.tile([0.0, 0.3], 4))
    with patch("control.mpc.minimize", return_value=invalid):
        u = c.control(STATE, REF, safety=SafetyEnvelope(0.2))
    assert c.last_status == "constraint_violation"
    assert c.last_min_slack < 0
    assert u[0] < 0 and u[1] == 0


def test_shifted_plan_rechecked_against_new_friction():
    c = controller()
    good = SimpleNamespace(success=True, x=np.tile([0.5, 0.12], 4))
    bad = SimpleNamespace(success=False)
    with patch("control.mpc.minimize", side_effect=[good, bad, good, bad]):
        c.control(STATE, REF, safety=SafetyEnvelope(0.8))
        u = c.control(STATE, REF, safety=SafetyEnvelope(0.8))
        assert c.last_reused_plan and c.last_status == "solver_failure"
        assert u[0] == pytest.approx(0.5)
        c.control(STATE, REF, safety=SafetyEnvelope(0.8))
        u = c.control(STATE, REF, safety=SafetyEnvelope(0.2))
        assert not c.last_reused_plan and u[0] < 0


def test_combined_disturbance_ablation():
    project = load_project_config("configs/safety_benchmark.json")
    cases = project.raw["safety_benchmark"]["scenarios"]
    case = Scenario(**next(r for r in cases if r["name"] == "combined"))
    nominal = run_case(case, "cbf", project, 10000)
    robust = run_case(case, "robust", project, 10000)
    for metric in ("lane_violations", "gap_violations", "friction_violations"):
        assert nominal[metric] > 0
        assert robust[metric] == 0
    assert robust["min_lane_margin_m"] >= 0.049
    assert robust["mean_speed_mps"] > 3
    assert robust["infeasible_first_steps"] == 0


def test_every_mode_has_identical_lead_free_tracking_inputs():
    case = Scenario("no_lead")
    env = case.envelope("robust", 2.0, {"alpha": 0.4, "headway_s": 0.3})
    assert env.lead is None and env.mu == case.mu
    assert case.envelope("tracking", 0, {}) is None
    with pytest.raises(ValueError):
        case.envelope("unknown", 0, {})
