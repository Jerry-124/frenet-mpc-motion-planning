"""Optional friction and discrete barrier constraints for straight-road NMPC.

All positions use the same world coordinates as the rear-axle model. The lead
occupies the corridor across its entire width. These constraints model following,
so they must be disabled or replaced when a pass is intended.
"""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from models.vehicle import KinematicBicycle


@dataclass(frozen=True)
class LeadVehicle:
    x_m: float
    speed_mps: float
    min_gap_m: float = 5.0
    gap_error_m: float = 0.0
    speed_error_mps: float = 0.0

    def __post_init__(self):
        if not all(isfinite(x) for x in vars(self).values()):
            raise ValueError("Lead vehicle parameters must be finite")
        if (
            self.min_gap_m <= 0
            or min(self.speed_mps, self.gap_error_m, self.speed_error_mps) < 0
        ):
            raise ValueError(
                "Require a positive gap, nonnegative speed and error bounds"
            )

    @property
    def slowest_speed(self) -> float:
        return max(0.0, self.speed_mps - self.speed_error_mps)


@dataclass(frozen=True)
class SafetyEnvelope:
    """Independent bounds on friction, lateral position and a leading vehicle.

    Lane bounds must already account for vehicle width. Use the lead's position
    at the instant of this control call, not the initial position of the episode.
    A missing lead or corridor switches off the corresponding barrier.
    """

    mu: float
    mu_error: float = 0.0
    lane_bounds_m: tuple[float, float] | None = None
    lateral_error_m: float = 0.0
    lead: LeadVehicle | None = None
    headway_s: float = 0.4
    alpha: float = 0.35

    def __post_init__(self):
        values = (
            self.mu,
            self.mu_error,
            self.lateral_error_m,
            self.headway_s,
            self.alpha,
        )
        if not all(isfinite(x) for x in values) or not 0 <= self.mu_error < self.mu:
            raise ValueError("Require finite parameters and 0 <= mu_error < mu")
        if min(self.lateral_error_m, self.headway_s) < 0 or not 0 < self.alpha <= 1:
            raise ValueError("Require nonnegative margins and 0 < alpha <= 1")
        if self.lane_bounds_m is not None:
            low, high = self.lane_bounds_m
            if not (
                isfinite(low)
                and isfinite(high)
                and high - low > 2 * self.lateral_error_m
            ):
                raise ValueError("The tightened lane must have positive width")
        elif self.lateral_error_m:
            raise ValueError("lateral_error_m requires lane_bounds_m")

    @property
    def accel_budget(self) -> float:
        return 9.81 * (self.mu - self.mu_error)


class SafetyConstraints:
    """SLSQP values and exact input sensitivities, cached for a single solve."""

    def __init__(
        self,
        model: KinematicBicycle,
        state: np.ndarray,
        envelope: SafetyEnvelope,
        horizon: int,
    ):
        self.model = model
        self.state = state
        self.envelope = envelope
        self.horizon = horizon
        self._last = None
        basis = np.eye(2 * horizon)
        self._da = basis[::2]
        self._dsteer = basis[1::2]
        self._dv = self._integrate(self._da, np.zeros(2 * horizon))

    def first_step_possible(self, tolerance=1e-5) -> bool:
        """Reject provably infeasible first steps before invoking SLSQP.

        The Euler position update has zero first-step input sensitivity.
        Test both lateral rows here, where roundoff near an active bound
        cannot create an inconsistent constant inequality in the QP.
        The longitudinal test uses the most optimistic available braking.
        Passing these necessary checks does not prove horizon feasibility.
        """
        cfg = self.envelope
        x, y, yaw, speed = self.state
        dt = self.model.dt
        if cfg.lane_bounds_m is not None:
            low, high = cfg.lane_bounds_m
            lower = y - low - cfg.lateral_error_m
            upper = high - y - cfg.lateral_error_m
            dy = dt * speed * np.sin(yaw)
            for h, change in ((lower, dy), (upper, -dy)):
                if h + change < (1 - cfg.alpha) * max(h, 0.0) - tolerance:
                    return False
        if cfg.lead is not None:
            lead = cfg.lead
            brake = min(-self.model.config.min_accel, cfg.accel_budget)
            slow = max(self.model.config.min_speed, speed - brake * dt)
            gap = lead.x_m - lead.gap_error_m - x
            step = dt * (lead.slowest_speed - speed * np.cos(yaw))

            def margin(distance, v):
                closing = max(0.0, v - lead.slowest_speed)
                return (
                    distance
                    - lead.min_gap_m
                    - cfg.headway_s * v
                    - closing**2 / (2 * brake)
                )

            if (
                margin(gap + step, slow)
                < (1 - cfg.alpha) * max(0.0, margin(gap, speed)) - tolerance
            ):
                return False
        return True

    def _integrate(self, rate, initial):
        """Euler integration including the current sample and its derivatives."""
        return np.concatenate(
            ([initial], initial + self.model.dt * np.cumsum(rate, axis=0))
        )

    def _compute(self, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0, y0, yaw0, v0 = self.state
        cfg = self.envelope
        length = self.model.config.wheelbase
        a, tan = flat[::2], np.tan(flat[1::2])
        v = self._integrate(a, v0)
        speed, dv = v[:-1], self._dv[:-1]
        curvature = tan / length
        dk = ((1 + tan**2) / length)[:, None] * self._dsteer
        lateral = speed**2 * curvature
        dlat = (2 * speed * curvature)[:, None] * dv + (speed**2)[:, None] * dk
        budget_sq = cfg.accel_budget**2
        values = [1 - (a**2 + lateral**2) / budget_sq]
        jacobians = [-2 * (a[:, None] * self._da + lateral[:, None] * dlat) / budget_sq]

        def barrier(h, dh, *, start=0):
            # A negative initial margin calls for recovery at the first sample.
            # For h[0] >= 0 this is the ordinary discrete CBF inequality.
            slack = h[1:] - (1 - cfg.alpha) * h[:-1]
            slack[0] = h[1] - (1 - cfg.alpha) * max(0.0, h[0])
            values.append(slack[start:])
            jacobians.append(dh[1 + start :] - (1 - cfg.alpha) * dh[start:-1])

        if cfg.lane_bounds_m is not None or cfg.lead is not None:
            zeros = np.zeros(flat.size)
            yaw = self._integrate(speed * curvature, yaw0)[:-1]
            dyaw = self._integrate(
                curvature[:, None] * dv + speed[:, None] * dk, zeros
            )[:-1]
            sin, cos = np.sin(yaw), np.cos(yaw)
            if cfg.lane_bounds_m is not None:
                low, high = cfg.lane_bounds_m
                y = self._integrate(speed * sin, y0)
                dy = self._integrate(
                    sin[:, None] * dv + (speed * cos)[:, None] * dyaw, zeros
                )
                barrier(y - low - cfg.lateral_error_m, dy, start=1)
                barrier(high - cfg.lateral_error_m - y, -dy, start=1)
            if cfg.lead is not None:
                lead = cfg.lead
                x = self._integrate(speed * cos, x0)
                dx = self._integrate(
                    cos[:, None] * dv - (speed * sin)[:, None] * dyaw, zeros
                )
                times = np.arange(self.horizon + 1) * self.model.dt
                gap = lead.x_m - lead.gap_error_m + times * lead.slowest_speed - x
                closing = np.maximum(0.0, v - lead.slowest_speed)
                brake = min(-self.model.config.min_accel, cfg.accel_budget)
                h = gap - lead.min_gap_m - cfg.headway_s * v - closing**2 / (2 * brake)
                dh = -dx - (cfg.headway_s + closing / brake)[:, None] * self._dv
                barrier(h, dh)
        return np.concatenate(values), np.vstack(jacobians)

    def _evaluate(self, flat):
        if self._last is None or not np.array_equal(self._last, flat):
            self._values, self._jac = self._compute(flat)
            self._last = flat.copy()
        return self._values, self._jac

    def slack(self, flat):
        return self._evaluate(flat)[0]

    def jacobian(self, flat):
        return self._evaluate(flat)[1]
