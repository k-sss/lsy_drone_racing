"""SkyX racing controller: state estimator -> policy -> safety filter -> attitude command.

Use with ``env.control_mode = "attitude"``. Weights and the settings they were trained with are
read from ``skyx_racer.npz`` next to this file (written by ``training/skyx_train.py``).

Each control step:

1. ``skyx_state_estimator``: estimate the command delay and predict the state at the moment the
   new command will act;
2. ``skyx_policy``: network input from the predicted state -> action -> desired horizontal
   acceleration and thrust;
3. ``skyx_safety``: barrier filter on acceleration and thrust (poles, gate frames, stands, walls);
4. attitude command ``[roll, pitch, 0, thrust]``; the state estimator records it.

Environment variables for debugging (not set in the race; a warning is printed if any is set):

* ``SKYX_POLICY``: path of another weights file.
* ``SKYX_FLIGHT_LOG``: path prefix; each episode is saved as ``<prefix>_ep<k>.npz`` (measured and
  predicted state, all other observations as ``obs_*``, delay estimate, thrust state, network
  output, command before and after the safety filter, computation time per step, plus the weights
  file, switches and end flags as ``meta_*``). Rewritten every 50 steps, at the end of the episode
  and at exit, so that an aborted real flight keeps its log.
* ``SKYX_SAFETY_MODE``: ``none`` (no safety filter) or ``cbf``, instead of the stored setting.
* ``SKYX_SPEED_LIMIT``: horizontal speed limit in m/s enforced by the safety filter (cautious
  first real flights).
* ``SKYX_FIXED_DELAY``: command delay in control periods (20 ms) used instead of the online
  estimate (0 = act on the measured state).
* ``SKYX_MAX_DESCENT``: descent-speed limit in m/s instead of ``MAX_DESCENT_SPEED`` (0 = off).
"""

from __future__ import annotations

import atexit
import dataclasses
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from crazyflow.dynamics import load_params as load_dynamics_params

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control import skyx_policy as policy
from lsy_drone_racing.control import skyx_safety as safety
from lsy_drone_racing.control import skyx_state_estimator as estimator

if TYPE_CHECKING:
    from numpy.typing import NDArray

POLICY_PATH = Path(os.environ.get("SKYX_POLICY", Path(__file__).parent / "skyx_racer.npz"))
FLIGHT_LOG_PREFIX = os.environ.get("SKYX_FLIGHT_LOG", "")
SAFETY_MODE = os.environ.get("SKYX_SAFETY_MODE", "")
SPEED_LIMIT = os.environ.get("SKYX_SPEED_LIMIT", "")
FIXED_DELAY = os.environ.get("SKYX_FIXED_DELAY", "")
MAX_DESCENT = os.environ.get("SKYX_MAX_DESCENT", "")
MAX_DESCENT_SPEED = 1.2
"""Descent-speed limit of the safety filter (m/s): faster, nearly vertical descents lose about a
third of the thrust on the real drone (12/16 flights), which the simulator does not model."""
CONFIG_CLASSES = {
    "policy": policy.PolicyConfig,
    "safety": safety.SafetyConfig,
    "state_estimator": estimator.StateEstimatorConfig,
}
"""Settings stored in the weights file (name -> dataclass)."""
LOG_SAVE_INTERVAL = 50
"""Control steps between two saves of the flight log."""
_STATE_KEYS = ("pos", "quat", "vel", "ang_vel")
_episode_counter = [0]  # episodes logged in this process (one controller is created per episode)


class SkyxRacer(Controller):
    """Racing policy trained with PPO behind a barrier safety filter, with delay compensation."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Load weights and settings, initialise the state estimator.

        Args:
            obs: Initial observation.
            info: Initial info.
            config: Race configuration.
        """
        super().__init__(obs, info, config)
        self.weights, cfgs, self.source = policy.load_policy_file(POLICY_PATH, CONFIG_CLASSES)
        self.policy_cfg: policy.PolicyConfig = cfgs["policy"]
        self.safety_cfg: safety.SafetyConfig = cfgs["safety"]
        self.max_descent_speed = MAX_DESCENT_SPEED
        self.estimator_cfg: estimator.StateEstimatorConfig = cfgs["state_estimator"]
        self._apply_debug_switches()
        dynamics = load_dynamics_params(config.sim.dynamics, config.sim.drone)
        self.thrust_min = float(dynamics["thrust_min"] * 4)
        self.thrust_max = float(dynamics["thrust_max"] * 4)
        self.mass = float(dynamics["mass"])
        self.fixed_delay = float(FIXED_DELAY) if FIXED_DELAY else None
        if self.estimator_cfg.prediction:
            self.predictor = estimator.StatePredictor(estimator.load_model_params(config.sim.drone))
            self.delay_estimator = estimator.DelayEstimator(self.estimator_cfg)
        self.delay = 0.0
        self.speed_level = np.array([self.policy_cfg.speed_level])
        self.last_action = self.weights["act_offset"].copy()[None]
        self.prev_vel = np.asarray(obs["vel"], dtype=np.float64)[None]
        self.log_path = Path(f"{FLIGHT_LOG_PREFIX}_ep{_episode_counter[0]}.npz")
        _episode_counter[0] += 1
        self.log: list[dict[str, np.ndarray]] = []
        self.end_flags = (False, False)  # (terminated, truncated) of the last step
        if FLIGHT_LOG_PREFIX:
            atexit.register(self._save_log)  # deploy.py does not call episode_callback

    def _apply_debug_switches(self) -> None:
        """Apply the ``SKYX_*`` environment variables (see the module docstring)."""
        active = {k: v for k, v in os.environ.items() if k.startswith("SKYX_") and v}
        if active:
            print(f"SkyxRacer: debug switches set (not the race settings): {active}")
        if SAFETY_MODE:
            if SAFETY_MODE not in ("none", "cbf"):
                raise ValueError(f"SKYX_SAFETY_MODE must be 'none' or 'cbf', got {SAFETY_MODE!r}")
            self.safety_cfg = dataclasses.replace(self.safety_cfg, enabled=SAFETY_MODE == "cbf")
        if SPEED_LIMIT:
            if not self.safety_cfg.enabled:
                raise ValueError("SKYX_SPEED_LIMIT needs the safety filter (SKYX_SAFETY_MODE=cbf)")
            self.safety_cfg = dataclasses.replace(self.safety_cfg, speed_limit=float(SPEED_LIMIT))
        if MAX_DESCENT:
            self.max_descent_speed = float(MAX_DESCENT)
        if FIXED_DELAY and not self.estimator_cfg.prediction:
            raise ValueError("SKYX_FIXED_DELAY: this policy was trained without state prediction")

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Attitude command ``[roll, pitch, yaw, collective thrust]``."""
        t_start = time.perf_counter()
        measured = {k: np.asarray(v)[None] for k, v in obs.items()}
        state, prev_vel = measured, self.prev_vel
        if self.estimator_cfg.prediction:
            if self.fixed_delay is None:
                self.delay = self.delay_estimator.update(obs)
            else:
                self.delay = self.fixed_delay
            as_f64 = {
                k: (v.astype(np.float64) if k in _STATE_KEYS else v) for k, v in measured.items()
            }
            state, prev_vel = self.predictor.predict(as_f64, prev_vel, self.delay)
        x = policy.policy_input(state, self.last_action, prev_vel, self.speed_level, np)
        action = np.clip(policy.policy_mean(self.weights, x), -1.0, 1.0)
        self.last_action = action
        self.prev_vel = measured["vel"].astype(np.float64)
        acc, thrust = policy.action_to_acceleration(
            action, state, self.policy_cfg, self.thrust_min, self.thrust_max, np
        )
        if self.estimator_cfg.prediction:
            thrust_state = self.predictor.thrust
        else:
            thrust_state = np.array([self.mass * safety.GRAVITY])
        acc_safe, thrust_safe, correction = safety.apply_safety(
            acc,
            thrust,
            state,
            thrust_state,
            self.safety_cfg,
            self.policy_cfg.max_tilt,
            self.mass,
            self.thrust_min,
            self.thrust_max,
            np,
            max_descent_speed=self.max_descent_speed,
        )
        command = policy.acceleration_to_command(acc_safe, thrust_safe, np)[0]
        if self.estimator_cfg.prediction:
            self.predictor.sent(command, self.delay)
            self.delay_estimator.sent(command)
        if FLIGHT_LOG_PREFIX:
            self._record(
                measured, state, action, acc, thrust, command, correction, thrust_state, t_start
            )
        return command.astype(np.float32)

    def _record(
        self, measured, state, action, acc, thrust, command, correction, thrust_state, t_start
    ) -> None:
        """Append one control step to the flight log (saved every ``LOG_SAVE_INTERVAL`` steps)."""
        self.log.append(
            {
                "time": np.array(t_start),
                "compute_time": np.array(time.perf_counter() - t_start),
                **{k: np.asarray(measured[k][0]) for k in _STATE_KEYS},
                "n_gates_passed": np.asarray(measured["n_gates_passed"][0]),
                **{
                    f"obs_{k}": np.asarray(v[0])
                    for k, v in measured.items()
                    if k not in _STATE_KEYS and k != "n_gates_passed"
                },
                **{f"predicted_{k}": np.asarray(state[k][0]) for k in _STATE_KEYS},
                "delay_estimate": np.array(self.delay),
                "thrust_state": np.asarray(thrust_state, dtype=np.float64).reshape(-1),
                "action": action[0],
                "command_before_safety": policy.acceleration_to_command(acc, thrust, np)[0],
                "command": command,
                "safety_correction": np.asarray(correction[0]),
            }
        )
        if len(self.log) % LOG_SAVE_INTERVAL == 0:
            self._save_log()

    def _save_log(self) -> None:
        """Write the flight log of this episode so far."""
        if not self.log:
            return
        meta = {
            "meta_policy_file": np.array(str(POLICY_PATH)),
            "meta_policy_source": np.array(str(self.source)),
            "meta_switches": np.array(
                repr({k: v for k, v in os.environ.items() if k.startswith("SKYX_") and v})
            ),
            "meta_terminated": np.array(bool(self.end_flags[0])),
            "meta_truncated": np.array(bool(self.end_flags[1])),
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        steps = {k: np.stack([s[k] for s in self.log]) for k in self.log[0]}
        np.savez(self.log_path, **steps, **meta)

    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: dict[str, NDArray[np.floating]],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Save the flight log when the episode ends; the controller never ends it itself."""
        self.end_flags = (bool(np.any(terminated)), bool(np.any(truncated)))
        if FLIGHT_LOG_PREFIX and any(self.end_flags):
            self._save_log()
        return False

    def episode_callback(self):
        """Save the complete flight log of the episode (if enabled)."""
        if FLIGHT_LOG_PREFIX and self.log:
            self._save_log()
            print(f"flight log: {self.log_path} ({len(self.log)} steps)")
        self.log = []