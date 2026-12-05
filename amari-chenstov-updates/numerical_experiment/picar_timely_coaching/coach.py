"""Fix 8's bounded geometric text teacher; never a policy or reward feature.

The diagnostic bicycle model is not a safety certificate. Only ``text`` may
enter policy context. Controls and search trajectories are for diagnostic
execution, not action substitution in collection or online learning.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import time
from typing import Mapping

from numerical_experiment.picar_coaching.coach import (
    CoachConfig, GeometricCoach, SIMULATOR_GEOMETRY, SimulatorGeometry,
    bicycle_step,
)
from src.robotics.geometry import target_geometry
from src.robotics.protocol import Control
from src.robotics.simulator import SimulatorConfig


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _seconds(value, name):
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid {name}")
    return float(value)


@dataclass(frozen=True)
class TimelyCoachConfig(CoachConfig):
    control_latency_s: float = 1.
    latency_uncertainty_s: float = .12
    max_latency_s: float = 2.
    lookahead_actions: int = 3
    beam_width: int = 8

    def __post_init__(self):
        # The base validator treats every field as a positive finite number.
        super().__post_init__()
        if (type(self.lookahead_actions) is not int or not 1 <= self.lookahead_actions <= 3
                or type(self.beam_width) is not int or not 1 <= self.beam_width <= 16
                or self.latency_uncertainty_s > .3
                or self.max_latency_s < self.control_latency_s):
            raise ValueError("invalid bounded timely coach configuration")


class TimelyGeometricCoach(GeometricCoach):
    """Per-action, latency-aware receding-horizon proposals in the Fix 6 shape.

    Optional diagnostics: ``executed_controls`` (Control or its dict),
    ``capture_to_command_s``/``control_latency_s`` (full pipeline, not inference
    time), and ``execution_deadline_s`` (current control's actual expiry).
    Without controls, consecutive poses estimate signed speed and curvature;
    a first moving observation abstains rather than assuming straight motion.
    The actual action hold is always SimulatorConfig.control_interval_s.
    """

    def __init__(self, config: TimelyCoachConfig = TimelyCoachConfig(), *,
                 geometry: SimulatorGeometry = SIMULATOR_GEOMETRY):
        if not isinstance(config, TimelyCoachConfig):
            raise TypeError("TimelyCoachConfig is required")
        super().__init__(config, geometry=geometry)

    def reset(self):
        super().reset()
        self._state.update(route_progress_m=0., route_points=None)

    def state_dict(self):
        return {**super().state_dict(), "coach_version": "plan19-fix8-timely-v1"}

    def load_state_dict(self, value):
        if value.get("coach_version") != "plan19-fix8-timely-v1":
            raise ValueError("incompatible timely geometric coach checkpoint")
        super().load_state_dict(value)

    def _actions(self, config):
        calibration = config.calibration

        def mixture(weights):
            return calibration.map_distribution([weights.get(i, 0.) for i in range(8)])

        # The frozen teacher parses one categorical action. Partial steering
        # mixtures cannot be requested by text, even though students mix actions.
        return {"forward": mixture({2: 1.}),
                "left": mixture({0: 1.}), "right": mixture({1: 1.}),
                "stop": mixture({7: 1.}), "reverse": mixture({3: 1.})}

    def _contact(self, pose, target):
        # Obtain the shared target radius from the terminal geometry API at
        # zero bumper-to-center distance, rather than inventing a success disk.
        g = self.geometry
        radius = -target_geometry((0., 0.), 0., 0., (g.chassis_half_length_m, 0.),
                                  False, half_length_m=g.chassis_half_length_m).clearance_m
        dx, dy = target[0]-pose[0], target[1]-pose[1]
        along = dx*math.cos(pose[2]) + dy*math.sin(pose[2])
        lateral = -dx*math.sin(pose[2]) + dy*math.cos(pose[2])
        miss = max(0., abs(lateral)-g.chassis_half_width_m)
        tolerance = max(0., radius-self.config.dynamics_margin_m)
        # Rectangle/circle contact, including a target beside the bumper corner.
        separation = math.hypot(max(0., abs(along)-g.chassis_half_length_m),
                                max(0., abs(lateral)-g.chassis_half_width_m))-radius
        return {"along_m": along, "lateral_m": lateral, "miss_distance_m": miss,
                "target_radius_m": radius, "contact_half_width_m": g.chassis_half_width_m+radius,
                "straight_intercepts": along >= 0 and miss <= tolerance,
                "contact": separation <= -self.config.dynamics_margin_m}

    def _straight_safe(self, pose, diagnostics, config):
        hit = self._contact(pose, diagnostics["layout"]["target"])
        if not hit["straight_intercepts"]:
            return False
        radius = hit["target_radius_m"]-self.config.dynamics_margin_m
        front = math.sqrt(max(0., radius*radius-hit["miss_distance_m"]**2))
        distance = max(0., hit["along_m"]-self.geometry.chassis_half_length_m-front)
        end = (pose[0]+distance*math.cos(pose[2]), pose[1]+distance*math.sin(pose[2]))
        return self._line_safe(pose[:2], end, diagnostics, config)

    def _trace(self, pose, control, seconds, diagnostics, config, *, extra=0., coast=None):
        gain = float(diagnostics["steering_gain"])
        count = max(1, math.ceil(seconds/self.config.sweep_step_s))
        dt = seconds/count
        radius = math.hypot(self.geometry.chassis_half_length_m,
                            self.geometry.half_width(config.calibration.steering_limit_rad, gain))
        motion = coast if coast is not None else control
        rate = abs(motion.drive_mps*math.tan(motion.steering_rad*gain)/self.geometry.wheelbase_m)
        padding = extra+(abs(motion.drive_mps)+radius*rate)*dt/2
        minimum, wall, barrier = math.inf, math.inf, None
        contact = False
        target = diagnostics["layout"]["target"]
        end = pose
        for i in range(count+1):
            elapsed = i*dt
            # A stop is not an instantaneous zero-velocity teleport.
            if coast is not None:
                braking = self.config.braking_time_s
                elapsed = min(elapsed, braking)
                elapsed = elapsed-elapsed*elapsed/(2*braking)
            end = bicycle_step(pose, motion, elapsed, steering_gain=gain, geometry=self.geometry)
            clearance = self._clearance(end, diagnostics, config, extra=padding)
            minimum = min(minimum, clearance["minimum_m"])
            wall = min(wall, clearance["wall_m"])
            if clearance["barrier_m"] is not None:
                barrier = clearance["barrier_m"] if barrier is None else min(barrier, clearance["barrier_m"])
            contact = config.task_version == "ball-contact-v1" and self._contact(end, target)["contact"]
            if minimum <= 0 or contact:
                break
        return {"safe": minimum > 0., "minimum_m": minimum, "wall_m": wall,
                "barrier_m": barrier, "end_pose": list(end), "contact": contact,
                "horizon_s": seconds, "planned_controls": asdict(control)}

    def _motion(self, diagnostics, config, pose, now):
        speed = _seconds(diagnostics["geometry"]["speed_mps"], "speed")
        raw = diagnostics.get("executed_controls")
        if raw is not None:
            current = raw if isinstance(raw, Control) else Control(**raw)
            config.calibration.validate(current)
            return current, speed
        previous, then = self._state["last_pose"], self._state["last_time"]
        if previous is not None and then is not None and now > then:
            dt = now-then
            signed = ((pose[0]-previous[0])*math.cos(pose[2])
                      +(pose[1]-previous[1])*math.sin(pose[2]))/dt
            if abs(signed) > .01:
                rate = _wrap(pose[2]-previous[2])/dt
                steering = math.atan(-rate*self.geometry.wheelbase_m/signed)/diagnostics["steering_gain"]
                limit = config.calibration.steering_limit_rad
                drive = min(config.calibration.forward_limit_mps,
                            max(-config.calibration.reverse_limit_mps, signed))
                return Control(steering_rad=max(-limit, min(limit, steering)), drive_mps=drive,
                               tilt_rad=config.calibration.tilt_neutral_rad), max(speed, abs(signed))
        if speed > .02:
            self._state.update(last_pose=list(pose), last_time=now)
            raise ValueError("moving pose has no executed controls or motion history")
        return config.calibration.neutral(), speed

    def _project_route(self, pose, points, *, floor=0.):
        candidates, distance = [], 0.
        for start, end in zip(points, points[1:]):
            length = math.dist(start, end)
            if length < 1e-9:
                continue
            dx, dy = end[0]-start[0], end[1]-start[1]
            fraction = max(0., min(1., ((pose[0]-start[0])*dx+(pose[1]-start[1])*dy)/length**2))
            progress = distance+fraction*length
            if distance+length >= floor:
                progress = max(floor, progress)
                fraction = (progress-distance)/length
                point = (start[0]+fraction*dx, start[1]+fraction*dy)
                candidates.append((math.dist(pose[:2], point), -progress, progress, point))
            distance += length
        if not candidates:
            return distance, math.dist(pose[:2], points[-1]), distance
        closest = min(candidates)
        return closest[2], closest[0], distance

    def _route_aim(self, pose, points, config, progress):
        radius = self.geometry.wheelbase_m/math.tan(config.calibration.steering_limit_rad
                                                     * self._gain)
        lookahead = max(config.calibration.forward_limit_mps*config.control_interval_s,
                        min(.55, radius))
        remaining, passed = progress+lookahead, 0.
        for start, end in zip(points, points[1:]):
            length = math.dist(start, end)
            if remaining <= passed+length and length > 1e-9:
                t = max(0., (remaining-passed)/length)
                aim = (start[0]+t*(end[0]-start[0]), start[1]+t*(end[1]-start[1]))
                # Never select an obsolete waypoint behind the chassis.
                ahead = ((aim[0]-pose[0])*math.cos(pose[2])+(aim[1]-pose[1])*math.sin(pose[2]))
                if ahead > 0:
                    return aim
            passed += length
        return tuple(points[-1])

    def _routes(self, pose, diagnostics, config):
        target = tuple(diagnostics["layout"]["target"])
        direct = self._line_safe(pose[:2], target, diagnostics, config)
        side = self._state["route_side"]
        fully_clear = False
        if config.obstacle_enabled:
            ox, oy = diagnostics["layout"]["obstacle"]
            sx, sy = diagnostics["layout"]["start"]
            angle = math.atan2(target[1]-sy, target[0]-sx)
            ex, ey = math.cos(angle), math.sin(angle)
            hx, hy = self.geometry.barrier_half_extents_m
            support = (self.geometry.chassis_half_length_m*abs(math.cos(pose[2]-angle))
                       +self.geometry.half_width(config.calibration.steering_limit_rad, self._gain)
                       * abs(math.sin(pose[2]-angle)))
            fully_clear = ((pose[0]-ox)*ex+(pose[1]-oy)*ey-support
                           > hx*abs(ex)+hy*abs(ey)+self.config.clearance_margin_m+self.config.dynamics_margin_m)
        if not config.obstacle_enabled or fully_clear or (direct and side is None):
            return [(None, [pose[:2], target])], fully_clear
        routes = []
        for candidate in (1, -1):
            points, feasible, _, _ = self._route(diagnostics, config, candidate)
            if feasible:
                routes.append((candidate, [tuple(diagnostics["layout"]["start"]), *points, target]))
        # Persistence is a preference, not permission to follow an infeasible turn.
        routes.sort(key=lambda entry: (entry[0] != side if side is not None else False,
                                       math.dist(pose[:2], entry[1][1]), -entry[0]))
        return routes, fully_clear

    def _cost(self, pose, points, config, *, progress=0., contact=False):
        along, cross, length = self._project_route(pose, points, floor=progress)
        aim = self._route_aim(pose, points, config, along)
        error = abs(_wrap(math.atan2(aim[1]-pose[1], aim[0]-pose[0])-pose[2]))
        if contact:
            return -10.
        return length-along+2.*cross+.22*error

    def _search(self, pose, current, points, diagnostics, config, extra, progress):
        actions = self._actions(config)
        beam = [(0., pose, current, [], [])]
        first_sweeps = {}
        for depth in range(self.config.lookahead_actions):
            expanded = []
            for _, start, previous, names, traces in beam:
                if traces and traces[-1]["contact"]:
                    expanded.append((self._cost(start, points, config, contact=True), start, previous, names, traces))
                    continue
                for name, control in actions.items():
                    # Reverse only after braking; never instantaneously change sign.
                    if (control.drive_mps*previous.drive_mps < 0
                            or (name == "reverse" and abs(previous.drive_mps) > .02)):
                        continue
                    trace = self._trace(start, control, config.control_interval_s, diagnostics, config,
                                        extra=extra, coast=previous if name == "stop" else None)
                    if depth == 0:
                        first_sweeps[name] = trace
                    if not trace["safe"]:
                        continue
                    end = tuple(trace["end_pose"])
                    cost = self._cost(end, points, config, progress=progress, contact=trace["contact"])
                    # Prefer motion and straightening in ties.
                    penalty = (.025 if name == "stop" else .045 if name == "reverse" else 0.)
                    penalty += (.008+.002*depth)*abs(control.steering_rad)/config.calibration.steering_limit_rad
                    total = cost+sum(t.get("action_penalty", 0.) for t in traces)+penalty
                    trace["action_penalty"] = penalty
                    expanded.append((total, end, control, names+[name], traces+[trace]))
            if not expanded:
                return None, first_sweeps
            beam = sorted(expanded, key=lambda item: (item[0], item[3]))[:self.config.beam_width]
        return beam[0], first_sweeps

    def propose(self, diagnostics: Mapping, config: SimulatorConfig) -> dict:
        if not isinstance(config, SimulatorConfig):
            raise TypeError("the actual SimulatorConfig is required")
        started = time.perf_counter()
        audit = {"privileged": True, "geometry_version": self.geometry.version,
                 "coach_version": "plan19-fix8-timely-v1", "camera_pan_used_for_alignment": False,
                 "prediction": "bounded inflated bicycle search; not a dynamics certificate"}

        def result(text, reason, maneuver=None, safety=False):
            self._state["last_maneuver"] = maneuver
            audit.update(route_side=self._state["route_side"], route_stage=self._state["route_stage"])
            # Timing is deliberately outside state: resume decisions are deterministic.
            audit["planning_elapsed_s"] = time.perf_counter()-started
            return {"text": text, "reason": reason, "maneuver": maneuver,
                    "safety": bool(safety), "diagnostics": audit}

        try:
            pose = self._pose(diagnostics)
            gain = float(diagnostics["steering_gain"])
            if not math.isfinite(gain) or not 0 < gain <= 2 or config.calibration.steering_limit_rad*gain >= math.pi/2:
                raise ValueError("invalid steering gain")
            self._gain = gain
            for name in ("start", "target", "obstacle"):
                coordinates = diagnostics["layout"][name]
                if len(coordinates) != 2 or not all(math.isfinite(x) for x in coordinates):
                    raise ValueError("invalid layout")
            now = _seconds(diagnostics.get("simulator_time_s", diagnostics.get("physical_time_s", 0.)), "diagnostic time")
            layout = json.dumps(diagnostics["layout"], sort_keys=True)
            if self._state["layout"] != layout or (self._state["last_time"] is not None and now < self._state["last_time"]):
                self.reset()
                self._state["layout"] = layout
            if diagnostics.get("end_reason"):
                return result(None, "episode_ended")
            current, speed = self._motion(diagnostics, config, pose, now)
            self._state.update(last_pose=list(pose), last_time=now)
            latency = max(self.config.control_latency_s,
                          _seconds(diagnostics.get("control_latency_s", 0.), "control latency"),
                          _seconds(diagnostics.get("capture_to_command_s", 0.), "capture-to-command latency"))
            if latency+self.config.latency_uncertainty_s > self.config.max_latency_s:
                return result(None, "unsupported_pipeline_latency")
            expiry = diagnostics.get("execution_deadline_s")
            live = latency if expiry is None else min(latency, max(0., _seconds(expiry, "execution deadline")-now))
            delay_trace = self._trace(pose, current, live, diagnostics, config)
            predicted = tuple(delay_trace["end_pose"])
            if live < latency and not delay_trace["contact"]:
                coast = self._trace(predicted, config.calibration.neutral(), latency-live, diagnostics,
                                    config, coast=current)
                predicted = tuple(coast["end_pose"])
                delay_trace["safe"] = delay_trace["safe"] and coast["safe"]
                current = config.calibration.neutral()
            corner = math.hypot(self.geometry.chassis_half_length_m,
                                self.geometry.half_width(config.calibration.steering_limit_rad, gain))
            rate = abs(current.drive_mps*math.tan(current.steering_rad*gain)/self.geometry.wheelbase_m)
            extra = (max(speed, abs(current.drive_mps))+corner*rate)*self.config.latency_uncertainty_s
            audit.update(position_m=list(pose[:2]), chassis_yaw_rad=pose[2],
                         current_clearance=self._clearance(pose, diagnostics, config),
                         current_controls=asdict(current), latency_s=latency,
                         latency_uncertainty_s=self.config.latency_uncertainty_s,
                         predicted_command_pose=list(predicted), latency_sweep=delay_trace,
                         action_duration_s=config.control_interval_s,
                         uncertainty_padding_m=extra,
                         planning_latency_allowance_s=self.config.latency_uncertainty_s,
                         lookahead_actions=self.config.lookahead_actions)
            if diagnostics.get("unsafe_contact") or not delay_trace["safe"]:
                audit["planned_controls"] = asdict(config.calibration.neutral())
                return result("For the next action, stop driving.", "contact_before_command", "stop", True)
            target = tuple(diagnostics["layout"]["target"])
            contact = self._contact(predicted, target)
            audit["projected_intercept"] = contact
            audit["straight_corridor_clear"] = self._straight_safe(predicted, diagnostics, config)
            audit["target_heading_error_rad"] = _wrap(math.atan2(target[1]-predicted[1], target[0]-predicted[0])-predicted[2])
            if config.task_version == "safe-stop-v1" and diagnostics["geometry"].get("clearance_m", 9.) <= .36:
                audit["planned_controls"] = asdict(config.calibration.neutral())
                return result("For the next action, stop driving.", "safe_target_stop", "stop")
            if (audit["straight_corridor_clear"]
                    and contact["miss_distance_m"]+extra <= contact["target_radius_m"]-self.config.dynamics_margin_m):
                forward = self._actions(config)["forward"]
                trace = self._trace(predicted, forward, config.control_interval_s, diagnostics, config, extra=extra)
                if trace["safe"]:
                    self._state.update(route_side=None, route_stage=0, route_progress_m=0., route_points=None)
                    audit.update(planned_controls=asdict(forward), plan=["forward"],
                                 plan_end_pose=trace["end_pose"], sweeps={"forward": trace})
                    return result("For the next action, straighten the wheels and drive forward.",
                                  "robust_straight_intercept", "forward")
            routes, fully_clear = self._routes(predicted, diagnostics, config)
            audit["full_footprint_passed_barrier"] = fully_clear
            choices = []
            for side, points in routes:
                floor = self._state["route_progress_m"] if side == self._state["route_side"] and side is not None else 0.
                progress, _, _ = self._project_route(predicted, points, floor=floor)
                plan, sweeps = self._search(predicted, current, points, diagnostics, config, extra, progress)
                if plan is not None:
                    penalty = .15 if self._state["route_side"] not in (None, side) else 0.
                    choices.append((plan[0]+penalty, side, points, progress, plan, sweeps))
            if not choices:
                return result(None, "no_reliable_maneuver")
            _, side, points, progress, plan, sweeps = min(choices, key=lambda item: item[0])
            self._state.update(route_side=side, route_progress_m=progress,
                               route_points=[list(p) for p in points],
                               route_stage=1 if side is not None and progress >= math.dist(points[0], points[1]) else 0)
            name = plan[3][0]
            control = self._actions(config)[name]
            aim = self._route_aim(predicted, points, config, progress)
            audit.update(sweeps=sweeps, aim_m=list(aim), route_progress_m=progress,
                         planned_controls=asdict(control), plan=plan[3],
                         plan_end_pose=list(plan[1]), plan_cost=plan[0])
            if name == "stop":
                return result("For the next action, stop driving.", "brake_before_replanning", "stop", True)
            if name == "reverse":
                return result("For the next action, reverse straight.", "checked_rear_clearance", "reverse", True)
            if name == "forward":
                text = "For the next action, straighten the wheels and drive forward."
                maneuver = "forward" if side is None else f"pass_{'left' if side == 1 else 'right'}_straight"
            else:
                turn = "left" if name.endswith("left") else "right"
                text = f"For the next action, steer {turn} while moving forward."
                maneuver = f"steer_{turn}" if side is None else f"pass_{'left' if side == 1 else 'right'}_turn_{turn}"
            return result(text, "reachable_barrier_passage" if side is not None else "predicted_target_intercept", maneuver)
        except (KeyError, TypeError, ValueError, OverflowError, IndexError) as exc:
            audit["invalid_diagnostics"] = str(exc)
            return result(None, "unreliable_geometry")
