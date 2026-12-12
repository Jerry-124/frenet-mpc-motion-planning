from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from config import MPCConfig, VehicleConfig
from models.vehicle import KinematicBicycle

from .safety import SafetyConstraints, SafetyEnvelope


class _InfeasibleFirstStep(Exception):
    """A necessary one-step condition already fails."""


class _DeadlineExpired(Exception):
    """Internal cooperative stop, caught only at the solve boundary."""


class NonlinearMPC:
    """Direct-shooting NMPC solved by SLSQP; inputs are acceleration and steering."""

    def __init__(
        self,
        model: KinematicBicycle,
        vehicle: VehicleConfig,
        config: MPCConfig,
        max_steer_rate: float | None = None,
        *,
        deadline_s: float | None = None,
    ):
        if deadline_s is not None and (not np.isfinite(deadline_s) or deadline_s <= 0):
            raise ValueError("deadline_s must be finite and positive")
        if max_steer_rate is not None and (
            not np.isfinite(max_steer_rate) or max_steer_rate < 0
        ):
            raise ValueError("max_steer_rate must be finite and nonnegative")
        self.deadline_s = deadline_s
        self.last_deadline_missed = False
        self.last_elapsed_s = 0.0
        self.last_status = "idle"
        self.last_reused_plan = False
        self.last_min_slack = None
        self.model = model
        self.vehicle = vehicle
        self.config = config
        self.previous_solution = np.zeros((config.horizon, 2), dtype=float)
        self.last_success = True
        self.last_fallback_used = False
        self.max_steer_rate = max_steer_rate
        # For this kinematic model only, speed is affine in bounded acceleration.
        h = config.horizon
        jac = np.zeros((h, 2 * h))
        jac[:, ::2] = model.dt * np.tril(np.ones((h, h)))
        self._speed_jac = np.vstack((jac, -jac))

    def _rollout(self, state: np.ndarray, controls: np.ndarray) -> np.ndarray:
        predicted = []
        current = state.copy()
        for control in controls:
            current = self.model.step_array_unclipped(current, control)
            predicted.append(current)
        return np.asarray(predicted)

    def _cost_and_gradient(
        self, flat_controls: np.ndarray, state: np.ndarray, references: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """Differentiate the bounded kinematic rollout with one reverse sweep.

        SLSQP supplies controls inside the box. The wrapped heading error has
        unit derivative away from the discontinuity at an odd multiple of pi.
        """
        cfg = self.config
        controls = flat_controls.reshape(cfg.horizon, 2)
        predicted = self._rollout(state, controls)
        errors = predicted - references
        errors[:, 2] = np.arctan2(np.sin(errors[:, 2]), np.cos(errors[:, 2]))
        delta = np.diff(np.vstack((self.previous_solution[0], controls)), axis=0)
        state_terms = errors * [cfg.q_x, cfg.q_y, cfg.q_yaw, cfg.q_v]
        input_terms = controls * [cfg.r_accel, cfg.r_steer]
        rate_terms = delta * [cfg.rd_accel, cfg.rd_steer]
        cost = (
            np.sum(errors * state_terms)
            + np.sum(controls * input_terms)
            + np.sum(delta * rate_terms)
        )
        gradient = 2.0 * (input_terms + rate_terms)
        gradient[:-1] -= 2.0 * rate_terms[1:]

        dt = self.model.dt
        turn = dt / self.model.config.wheelbase
        tangent = np.tan(controls[:, 1])
        adjoint = np.zeros(4)
        for k in reversed(range(cfg.horizon)):
            # Apply the transposed input and state Jacobians at x[k], u[k].
            _, _, yaw, speed = state if k == 0 else predicted[k - 1]
            adjoint += 2.0 * state_terms[k]
            px, py, heading, velocity = adjoint
            gradient[k, 0] += dt * velocity
            gradient[k, 1] += turn * speed * (1 + tangent[k] ** 2) * heading
            sin_yaw, cos_yaw = np.sin(yaw), np.cos(yaw)
            adjoint[2] += dt * speed * (-sin_yaw * px + cos_yaw * py)
            adjoint[3] += (
                dt * (cos_yaw * px + sin_yaw * py) + turn * tangent[k] * heading
            )
        return float(cost), gradient.ravel()

    def _speed_constraints(
        self, flat_controls: np.ndarray, state: np.ndarray
    ) -> np.ndarray:
        accel = np.clip(
            flat_controls[::2], self.vehicle.min_accel, self.vehicle.max_accel
        )
        predicted_speed = np.cumsum(np.r_[state[3], self.model.dt * accel])[1:]
        return np.r_[
            predicted_speed - self.vehicle.min_speed,
            self.vehicle.max_speed - predicted_speed,
        ]

    def _safe_fallback_control(self, actual_steer: float | None) -> np.ndarray:
        """Return a bounded, deterministic command after a failed optimizer solve."""
        accel = float(np.clip(-1.0, self.vehicle.min_accel, self.vehicle.max_accel))
        steer = 0.0 if actual_steer is None else float(actual_steer)
        steer = float(np.clip(steer, -self.vehicle.max_steer, self.vehicle.max_steer))
        return np.array([accel, steer], dtype=float)

    def _recovery_control(self, state, actual_steer, safety):
        """Best-effort bounded braking. Cannot recover every infeasible state."""
        dt = self.model.dt
        steer = 0.0
        if self.max_steer_rate is not None:
            step = self.max_steer_rate * dt
            steer = float(np.clip(0.0, actual_steer - step, actual_steer + step))
        steer = np.clip(steer, -self.vehicle.max_steer, self.vehicle.max_steer)
        brake = min(
            -self.vehicle.min_accel, max(0.0, state[3] - self.vehicle.min_speed) / dt
        )
        if safety is not None:
            lateral = state[3] ** 2 * np.tan(steer) / self.model.config.wheelbase
            brake = min(brake, np.sqrt(max(0.0, safety.accel_budget**2 - lateral**2)))
        return np.array([-brake, steer])

    def _problem(self, state, actual_steer, safety):
        guess = np.vstack((self.previous_solution[1:], self.previous_solution[-1]))
        constraints = [
            {
                "type": "ineq",
                "fun": lambda flat: self._speed_constraints(flat, state),
                "jac": lambda flat: self._speed_jac,
            }
        ]
        if self.max_steer_rate is not None:
            if actual_steer is None:
                raise ValueError(
                    "actual_steer is required when steering-rate constraints are enabled"
                )
            steer_step = self.max_steer_rate * self.model.dt
            previous = float(actual_steer)
            for index in range(self.config.horizon):
                guess[index, 1] = np.clip(
                    guess[index, 1], previous - steer_step, previous + steer_step
                )
                previous = guess[index, 1]

            # Two smooth affine inequalities per sample avoid abs at zero.
            def rate_slack(flat):
                changes = np.diff(np.r_[float(actual_steer), flat[1::2]])
                return np.r_[steer_step - changes, steer_step + changes]

            rate_jac = np.zeros_like(self._speed_jac[: self.config.horizon])
            h = self.config.horizon
            rate_jac[:, 1::2] = np.eye(h) - np.eye(h, k=-1)
            rate_jac = np.vstack((-rate_jac, rate_jac))
            constraints.append(
                {"type": "ineq", "fun": rate_slack, "jac": lambda flat: rate_jac}
            )
        extra = None
        if safety is not None:
            extra = SafetyConstraints(self.model, state, safety, self.config.horizon)
            constraints.append(
                {"type": "ineq", "fun": extra.slack, "jac": extra.jacobian}
            )
        bounds = []
        for _ in range(self.config.horizon):
            bounds.extend(
                [
                    (self.vehicle.min_accel, self.vehicle.max_accel),
                    (-self.vehicle.max_steer, self.vehicle.max_steer),
                ]
            )
        return guess, bounds, constraints, extra

    @staticmethod
    def _min_slack(flat, bounds, constraints):
        # A success flag by itself does not establish primal feasibility.
        lo, hi = np.asarray(bounds).T
        residuals = [flat - lo, hi - flat]
        residuals.extend(c["fun"](flat) for c in constraints)
        return float(np.min(np.concatenate(residuals)))

    def control(
        self,
        state: np.ndarray,
        references: np.ndarray,
        actual_steer: float | None = None,
        *,
        safety: SafetyEnvelope | None = None,
    ) -> np.ndarray:
        """Return one command and record acceptance, fallback and timing.

        deadline_s gates acceptance of a solution and interrupts SLSQP at
        Python call boundaries. A blocking native step can still return late.
        """
        start = perf_counter()
        deadline = None if self.deadline_s is None else start + self.deadline_s
        self.last_min_slack = None

        def check_time(*_):
            if deadline is not None and perf_counter() >= deadline:
                raise _DeadlineExpired

        def objective(*args):
            check_time()
            return self._cost_and_gradient(*args)

        if len(references) < self.config.horizon:
            references = np.vstack(
                (
                    references,
                    np.repeat(
                        references[-1][None, :],
                        self.config.horizon - len(references),
                        axis=0,
                    ),
                )
            )
        else:
            references = references[: self.config.horizon]
        guess, bounds, constraints, extra = self._problem(state, actual_steer, safety)
        try:
            check_time()
            if safety is not None and not extra.first_step_possible():
                raise _InfeasibleFirstStep
            result = minimize(
                objective if deadline is not None else self._cost_and_gradient,
                guess.ravel(),
                jac=True,
                args=(state, references),
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                callback=check_time if deadline is not None else None,
                options={
                    "maxiter": self.config.max_iterations,
                    "ftol": 1e-6 if safety is not None else 1e-3,
                    "disp": False,
                },
            )
            check_time()
            status = "success" if result.success else "solver_failure"
            if result.success:
                if np.shape(result.x) != (guess.size,) or not np.all(
                    np.isfinite(result.x)
                ):
                    status = "invalid_solution"
                elif safety is not None or deadline is not None:
                    margin = self._min_slack(result.x, bounds, constraints)
                    if np.isfinite(margin):
                        self.last_min_slack = margin
                    if not np.isfinite(margin) or margin < -1e-5:
                        status = "constraint_violation"
            check_time()
        except _InfeasibleFirstStep:
            status = "infeasible"
        except _DeadlineExpired:
            status = "deadline"

        candidate = None
        if status == "success":
            candidate = result.x.reshape(self.config.horizon, 2).copy()
        elif (
            status == "solver_failure"
            and safety is not None
            and self.last_status == "success"
        ):
            # The shifted plan is useful only if it still satisfies the current
            # state, lead forecast, friction, actuator and speed constraints.
            margin = self._min_slack(guess.ravel(), bounds, constraints)
            if np.isfinite(margin) and margin >= -1e-5:
                self.last_min_slack = margin
                candidate = guess
        # Gate the candidate at the last clock read before accepting it.
        end = perf_counter()
        if deadline is not None and end >= deadline:
            status = "deadline"
            candidate = None
            self.last_min_slack = None
        self.last_reused_plan = status == "solver_failure" and candidate is not None
        if candidate is None:
            if safety is None and deadline is None:
                fallback = self._safe_fallback_control(actual_steer)
            else:
                fallback = self._recovery_control(state, actual_steer, safety)
            candidate = np.repeat(fallback[None, :], self.config.horizon, axis=0)
            end = perf_counter()
        self.previous_solution = candidate
        self.last_status = status
        self.last_success = status == "success"
        self.last_fallback_used = not self.last_success
        self.last_elapsed_s = end - start
        self.last_deadline_missed = (
            self.deadline_s is not None and self.last_elapsed_s >= self.deadline_s
        )
        return self.previous_solution[0].copy()
