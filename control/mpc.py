import numpy as np
from scipy.optimize import minimize

from config import MPCConfig, VehicleConfig
from models.vehicle import KinematicBicycle


class NonlinearMPC:
    """Direct-shooting NMPC solved by SLSQP; inputs are acceleration and steering."""

    def __init__(
        self,
        model: KinematicBicycle,
        vehicle: VehicleConfig,
        config: MPCConfig,
        max_steer_rate: float | None = None,
    ):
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

    def control(
        self,
        state: np.ndarray,
        references: np.ndarray,
        actual_steer: float | None = None,
    ) -> np.ndarray:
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
        bounds = []
        for _ in range(self.config.horizon):
            bounds.extend(
                [
                    (self.vehicle.min_accel, self.vehicle.max_accel),
                    (-self.vehicle.max_steer, self.vehicle.max_steer),
                ]
            )
        result = minimize(
            self._cost_and_gradient,
            guess.ravel(),
            jac=True,
            args=(state, references),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={
                "maxiter": self.config.max_iterations,
                "ftol": 1e-3,
                "disp": False,
            },
        )
        solution_is_valid = bool(result.success and np.all(np.isfinite(result.x)))
        self.last_success = solution_is_valid
        self.last_fallback_used = not solution_is_valid
        if solution_is_valid:
            self.previous_solution = result.x.reshape(self.config.horizon, 2)
        else:
            fallback = self._safe_fallback_control(actual_steer)
            self.previous_solution = np.repeat(
                fallback[None, :], self.config.horizon, axis=0
            )
        return self.previous_solution[0].copy()
