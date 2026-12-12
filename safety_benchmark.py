"""Straight-road ablation of friction limits, discrete barriers and tightening."""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from config import load_project_config
from control import LeadVehicle, NonlinearMPC, SafetyEnvelope
from models import KinematicBicycle
from planning import ReferencePath, generate_lane_change

MODES = ("tracking", "friction", "cbf", "robust")


@dataclass(frozen=True)
class Scenario:
    name: str
    speed: float = 10.0
    target_y: float = 0.0
    change_s: float = 3.0
    half_width: float = 5.25
    mu: float = 0.8
    lead_x: float | None = None
    lead_speed: float = 0.0
    # Injected errors and controller bounds are independent scenario inputs.
    gap_bias: float = 0.0
    gap_bound: float = 0.0
    speed_bias: float = 0.0
    speed_bound: float = 0.0
    y_bias: float = 0.0
    y_bound: float = 0.0
    mu_bias: float = 0.0
    mu_bound: float = 0.0

    def envelope(self, mode, t, settings):
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode}")
        if mode == "tracking":
            return None
        estimate = self.mu + self.mu_bias
        if mode == "friction":
            return SafetyEnvelope(estimate)
        robust = mode == "robust"
        lead = None
        if self.lead_x is not None:
            lead = LeadVehicle(
                self.lead_x + self.lead_speed * t + self.gap_bias,
                self.lead_speed + self.speed_bias,
                settings["min_gap_m"],
                self.gap_bound if robust else 0.0,
                self.speed_bound if robust else 0.0,
            )
        return SafetyEnvelope(
            mu=estimate,
            mu_error=self.mu_bound if robust else 0.0,
            lane_bounds_m=(-self.half_width, self.half_width),
            lateral_error_m=self.y_bound if robust else 0.0,
            lead=lead,
            headway_s=settings["headway_s"],
            alpha=settings["alpha"],
        )


def run_case(case, mode, project, deadline_ms):
    """Use the same time-indexed reference and actual plant in all four modes."""
    settings = project.raw["safety_benchmark"]
    sim, limits, cfg = project.simulation, project.vehicle, project.mpc
    dt = sim.dt
    plant = KinematicBicycle(limits, dt)
    controller = NonlinearMPC(plant, limits, cfg, deadline_s=deadline_ms * 1e-3)
    reference = generate_lane_change(
        ReferencePath.sinusoidal(amplitude=0.0, length=project.road.length_m),
        sim.duration + cfg.horizon * dt,
        dt,
        case.speed,
        case.target_y,
        case.change_s,
    ).states
    state = np.array([0.0, 0.0, 0.0, case.speed])
    elapsed, gaps, lane, utilization, errors, speeds = [], [], [], [], [], []
    status = Counter()
    steps = round(sim.duration / dt)
    for k in range(steps):
        measured = state.copy()
        measured[1] -= case.y_bias
        limits_k = case.envelope(mode, k * dt, settings)
        preview = reference[k + 1 : k + 1 + cfg.horizon]
        start = perf_counter()
        action = controller.control(measured, preview, safety=limits_k)
        elapsed.append((perf_counter() - start) * 1000)
        status[controller.last_status] += 1
        status["reused"] += int(controller.last_reused_plan)
        ay = state[3] ** 2 * np.tan(action[1]) / limits.wheelbase
        utilization.append(np.hypot(action[0], ay) / (9.81 * case.mu))
        state = plant.step_array(state, action)
        if case.lead_x is not None:
            gaps.append(
                case.lead_x
                + (k + 1) * dt * case.lead_speed
                - state[0]
                - settings["min_gap_m"]
            )
        lane.append(case.half_width - abs(state[1]))
        errors.append(state[1] - reference[k + 1, 1])
        speeds.append(state[3])

    def violations(margins):
        return int(np.count_nonzero(np.asarray(margins) < -1e-5))

    return {
        "scenario": case.name,
        "mode": mode,
        "steps": steps,
        "min_gap_margin_m": round(min(gaps), 6) if gaps else None,
        "min_lane_margin_m": round(min(lane), 6),
        "peak_friction_demand": round(max(utilization), 6),
        "gap_violations": violations(gaps),
        "lane_violations": violations(lane),
        "friction_violations": violations(1 - np.asarray(utilization)),
        "lateral_rmse_m": round(np.sqrt(np.mean(np.square(errors))), 6),
        "mean_speed_mps": round(np.mean(speeds), 6),
        "final_speed_mps": round(state[3], 6),
        "fallbacks": steps - status["success"],
        "reused_plans": status["reused"],
        "infeasible_first_steps": status["infeasible"],
        "solver_failures": status["solver_failure"],
        "rejected": status["invalid_solution"] + status["constraint_violation"],
        "deadline_fallbacks": status["deadline"],
        "deadline_ms": deadline_ms,
        "late_returns": sum(t >= deadline_ms for t in elapsed),
        "mean_ms": round(np.mean(elapsed), 4),
        "p95_ms": round(np.percentile(elapsed, 95), 4),
        "max_ms": round(max(elapsed), 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/safety_benchmark.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/metrics/safety_benchmark.csv")
    )
    parser.add_argument(
        "--deadline-ms",
        type=float,
        help="Override the acceptance budget for stress testing",
    )
    args = parser.parse_args()
    project = load_project_config(args.config)
    settings = project.raw["safety_benchmark"]
    deadline = (
        args.deadline_ms if args.deadline_ms is not None else settings["deadline_ms"]
    )
    cases = [Scenario(**item) for item in settings["scenarios"]]
    rows = [run_case(case, mode, project, deadline) for case in cases for mode in MODES]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} cases to {args.output}")


if __name__ == "__main__":
    main()
