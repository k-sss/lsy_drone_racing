"""SkyX racing controller: neural network policy -> attitude command (NumPy only).

Use with ``env.control_mode = "attitude"``. The weights and their settings are read from
``skyx_racer.npz`` next to this file (written by the training code).

Optional environment variables (debugging; the defaults are the race settings):

* ``SKYX_POLICY``: path of another weights file.
* ``SKYX_FLIGHT_LOG``: path prefix; each episode is saved as ``<prefix>_ep<k>.npz`` with the
  observations, network outputs and commands of every control step. The file is rewritten every
  50 steps, so an aborted real flight keeps its log.
* ``SKYX_SPEED_COMMAND``: speed limit in m/s for policies with a speed command (feature version 4);
  default: the value stored with the weights. Lower it for first real flights.
* ``SKYX_SAFETY_MODE``: ``none`` or ``cbf`` instead of the safety mode stored with the weights
  (to compare flying with and without the barrier filter).
* ``SKYX_DEBUG_SPEED_LIMIT``: hard horizontal speed limit in m/s enforced by the barrier filter
  (cautious first real flights; needs safety mode ``cbf``).
"""

from __future__ import annotations

import dataclasses
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from crazyflow.dynamics import load_params as load_dynamics_params

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control import skyx_policy as sp

if TYPE_CHECKING:
    from numpy.typing import NDArray

POLICY_PATH = Path(os.environ.get("SKYX_POLICY", Path(__file__).parent / "skyx_racer.npz"))
FLIGHT_LOG_PREFIX = os.environ.get("SKYX_FLIGHT_LOG", "")
_LOG_KEYS = ("pos", "quat", "vel", "ang_vel", "n_gates_passed")
SPEED_COMMAND = os.environ.get("SKYX_SPEED_COMMAND", "")
SAFETY_MODE = os.environ.get("SKYX_SAFETY_MODE", "")
DEBUG_SPEED_LIMIT = os.environ.get("SKYX_DEBUG_SPEED_LIMIT", "")
LOG_SAVE_INTERVAL = 50
"""Control steps between two saves of the flight log."""
_episode_counter = [0]  # episodes logged in this process (one controller is created per episode)


class SkyxRacer(Controller):
    """Racing policy trained with PPO (see ``skyx_policy`` for the network input and output)."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Load the policy and initialise its memory.

        Args:
            obs: Initial observation.
            info: Initial info.
            config: Race configuration.
        """
        super().__init__(obs, info, config)
        with np.load(POLICY_PATH) as f:
            arrays = {k: f[k] for k in f.files}
        self.params, self.policy_cfg, self.safety_cfg, self.provenance = sp.policy_from_npz_dict(
            arrays
        )
        if SAFETY_MODE:
            self.safety_cfg = dataclasses.replace(self.safety_cfg, mode=SAFETY_MODE)
        if DEBUG_SPEED_LIMIT:
            limit = float(DEBUG_SPEED_LIMIT)
            self.safety_cfg = dataclasses.replace(self.safety_cfg, debug_speed_limit=limit)
        dynamics = load_dynamics_params(config.sim.dynamics, config.sim.drone)
        self.thrust_min = float(dynamics["thrust_min"] * 4)
        self.thrust_max = float(dynamics["thrust_max"] * 4)
        self.mass = float(dynamics["mass"])
        speed = float(SPEED_COMMAND) if SPEED_COMMAND else self.policy_cfg.speed_command
        self.memory = sp.init_memory(
            self._batch(obs), self.policy_cfg, np, np.array([speed], dtype=np.float32)
        )
        self.log_path = Path(f"{FLIGHT_LOG_PREFIX}_ep{_episode_counter[0]}.npz")
        _episode_counter[0] += 1
        self.log: list[dict[str, np.ndarray]] = []

    @staticmethod
    def _batch(obs: dict[str, NDArray]) -> dict[str, NDArray]:
        """Add the batch axis used by ``skyx_policy``."""
        return {k: np.asarray(v)[None] for k, v in obs.items()}

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Attitude command ``[roll, pitch, yaw, collective thrust]``."""
        batched = self._batch(obs)
        command, self.memory, step_info = sp.act(
            batched,
            self.memory,
            self.params,
            self.policy_cfg,
            self.safety_cfg,
            self.thrust_min,
            self.thrust_max,
            self.mass,
            np,
        )
        if FLIGHT_LOG_PREFIX:
            self.log.append(
                {
                    "time": np.array(time.perf_counter()),
                    **{k: np.asarray(obs[k]) for k in _LOG_KEYS},
                    "action": step_info["action"][0],
                    "safety_correction": step_info["safety_correction"][0],
                    "command": command[0],
                }
            )
            if len(self.log) % LOG_SAVE_INTERVAL == 0:
                self._save_log()
        return command[0].astype(np.float32)

    def _save_log(self) -> None:
        """Write the flight log of this episode so far."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.log_path, **{k: np.stack([s[k] for s in self.log]) for k in self.log[0]})

    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: dict[str, NDArray[np.floating]],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """The controller never ends the episode itself."""
        return False

    def episode_callback(self):
        """Save the complete flight log of the episode (if enabled)."""
        if FLIGHT_LOG_PREFIX and self.log:
            self._save_log()
            print(f"flight log: {self.log_path} ({len(self.log)} steps)")
        self.log = []
