"""Profile the default closed-loop controller on the current machine."""

import argparse
import json
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from config import load_project_config
from control import NonlinearMPC
from simulation import run_closed_loop


def profile(repeats=4):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    cfg = load_project_config()
    latencies = []
    original = NonlinearMPC.control

    def timed(self, *args, **kwargs):
        start = perf_counter_ns()
        output = original(self, *args, **kwargs)
        latencies.append((perf_counter_ns() - start) / 1e6)
        return output

    rows = []
    with patch.object(NonlinearMPC, "control", timed):
        for _ in range(repeats):
            result = run_closed_loop(
                "nmpc",
                cfg.simulation,
                cfg.road.amplitude_m,
                cfg.road.initial_lateral_offset_m,
                cfg.vehicle,
                cfg.mpc,
                cfg.road.wavelength_m,
                cfg.road.length_m,
            )
            rows.append(result.metrics)
    period = cfg.simulation.dt * 1000
    return {
        "control_calls": len(latencies),
        "period_ms": period,
        "duration_ms": {
            str(p): float(np.percentile(latencies, p)) for p in (50, 95, 99, 100)
        },
        "over_period": sum(t > period for t in latencies),
        "worst_lateral_rmse_m": max(row["lateral_rmse_m"] for row in rows),
        "solver_failures": sum(row["solver_failures"] for row in rows),
        "constraint_violations": sum(row["constraint_violations"] for row in rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=4)
    print(json.dumps(profile(parser.parse_args().repeats), indent=2))
