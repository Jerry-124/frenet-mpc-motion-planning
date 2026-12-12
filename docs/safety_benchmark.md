# Friction and discrete CBF experiment

The tracking controller accepts a fresh `SafetyEnvelope` for each call. Use the
same coordinates, time origin and speed units for the state and lead. The lead
occupies the entire corridor. Passing, lead acceleration, arbitrary obstacle
shapes and curved lane boundaries are outside this experiment.

```python
import numpy as np
from config import MPCConfig, VehicleConfig
from control import LeadVehicle, NonlinearMPC, SafetyEnvelope
from models import KinematicBicycle

vehicle = VehicleConfig()
model = KinematicBicycle(vehicle, dt=0.1)
ctrl = NonlinearMPC(model, vehicle, MPCConfig(), deadline_s=0.1)
envelope = SafetyEnvelope(
    mu=0.41, mu_error=0.10,
    lane_bounds_m=(-1.0, 1.0), lateral_error_m=0.25,
    lead=LeadVehicle(x_m=37.2, speed_mps=0.6, gap_error_m=1.5, speed_error_mps=0.8),
)
state = np.array([0.0, -0.2, 0.0, 10.0])
preview = np.array([[k, 0.0, 0.0, 10.0] for k in range(1, 9)])
command = ctrl.control(state, preview, safety=envelope)
print(command, ctrl.last_status, ctrl.last_elapsed_s)
```

## Constraints

- The pre-step friction demand obeys
  `a² + (v² tan(steer) / wheelbase)² <= [9.81 (mu - mu_error)]²`.
  The kinematic plant can execute commands outside the true friction circle.
  The benchmark counts those commands as violations of the demand limit.
- The corridor applies to the rear-axle reference point. Supply limits that
  already account for vehicle width. Both lateral margins are reduced by
  `lateral_error_m`.
- The lead margin is `h = gap - min_gap - headway * v - max(v - v_lead, 0)² / (2 b)`.
  The controller deducts the gap error and predicts constant lead motion at
  `max(0, estimated_speed - speed_error)`. Braking magnitude `b` is bounded by
  the actuator limit and conservative friction budget. Simultaneous lateral
  loading can reduce achievable braking.
- Each clearance margin must satisfy `h[k+1] >= (1 - alpha) h[k]`.
  A negative initial margin requires recovery to zero at the next sample.
  The Euler model fixes the first lateral position before the command can
  affect it. The controller checks that step outside SLSQP and rejects an
  impossible longitudinal recovery using an optimistic braking bound.
  Later rows and the friction circle use analytic derivatives. Accepted
  solutions are checked against input, speed, slew and enabled safety limits
  with a numerical tolerance of 1e-5.

These bounds address specified errors in the straight-road prediction.
Recursive feasibility, inter-sample safety, general model mismatch and
robustness to arbitrary disturbances remain open.

## Deadline and recovery

The optional deadline starts at entry to `control()`. The controller checks
the clock during optimization and before accepting a plan. Python cannot
preempt a blocking native solver call. `deadline_fallbacks` counts rejected
plans and `late_returns` measures complete calls from outside the controller.
The latter includes recovery and return overhead.

After a solver failure the shifted plan from the last successful call can
be used once if it passes the current constraints and deadline. This counts
as both a solver failure and a fallback. Late solutions are discarded.
Otherwise recovery requests bounded braking while slewing toward straight
steering. If lateral demand alone exceeds the available budget, or if initial
clearance is insufficient, recovery cannot guarantee feasibility. The original
fallback remains in use when both optional features are disabled.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python safety_benchmark.py --output reproduction.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python safety_benchmark.py --deadline-ms 0.001 --output timeout.csv
```

The [configuration](../configs/safety_benchmark.json) defines ten six-second
scenarios at 10 Hz. Each mode tracks the same reference. Positive gap and
lead-speed biases inflate the measurements. Positive lateral bias lowers
measured y. Some references deliberately cross a lane limit or continue
through a lead to isolate controller behavior. A violation is a sampled
shortfall beyond 1e-5 against the actual 5 m lead gap, lateral limits or unit
friction demand. After a gap breach the simulation continues without contact
physics. Counts describe time samples and must not be interpreted as crashes.

## Recorded run

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, one OpenBLAS thread, shared CPU.
The [40 rows](../results/metrics/safety_benchmark.csv) include per-case
latency, speed, tracking error, fallback reasons and constraint margins.

| Enabled constraints | Cases with zero sampled violations / 10 | Gap violation steps | Lane violation steps | Friction violation steps | Mean call (ms) |
|---|---:|---:|---:|---:|---:|
| Tracking | 2 | 182 | 86 | 25 | 1.98 |
| Estimated friction | 2 | 182 | 86 | 40 | 2.81 |
| Estimated friction and CBF | 4 | 93 | 86 | 41 | 4.33 |
| Tightened friction and CBF | 9 | 53 | 0 | 0 | 4.13 |

- In the combined case, tightening changes the minimum gap margin from
  −1.249 to +0.335 m and the lane margin from −0.200 to +0.050 m.
  Lateral RMSE rises from 0.111 to 0.217 m. The requested offset exceeds
  the permitted corridor.
- At 14 m/s on the low-friction road, tightening reduces peak demand from
  1.267 to 0.933 of the true limit. Lateral RMSE rises from 0.038 to
  0.286 m. One solver failure uses the revalidated shifted plan. A friction
  estimate that is too optimistic can keep demand above the true limit
  for more samples than unconstrained tracking.
- The late-detection lead starts 12 m ahead at 10 m/s ego speed. The discrete
  full-braking trajectory travels 17.17 m. Both barrier modes reject all
  60 first steps and still violate the required gap on 53 samples.
- None of the 2,400 calls exceeded 100 ms in this run. In a separate 1 µs
  stress run all 2,400 calls took the deadline fallback and returned late.
  Clock measurements depend on host load and do not establish a hard bound.
