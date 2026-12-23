"""Battery voltage (and motor command) log of a real flight, recorded through the Crazyflie log subsystem.

Started by ``RealRaceCoreEnv`` right after the drone is connected; runs as a coroutine on the
drone wrapper's own event loop, so it shares the radio link and never blocks the control loop.
Each sample stores ``time.perf_counter()`` (the clock of the controller's flight log, so the two
logs line up), the Crazyflie timestamp and the logged values. The log is written to
``$SKYX_VBAT_LOG`` (default ``~/flight_logs/vbat_<date>_<time>.npz``) every 50 samples and when the
program exits. Any error only disables the log: it never affects the flight.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

VARIABLES = ("pm.vbat", "motor.m1", "motor.m2", "motor.m3", "motor.m4")
"""Logged if the firmware has them (battery voltage in V, motor PWM commands)."""
PERIOD_MS = 50
SAVE_EVERY = 50


class BatteryLog:
    """Background log of ``VARIABLES`` (see the module docstring)."""

    def __init__(self, drone, path: Path):
        self.drone = drone
        self.path = path
        self.names: list[str] = []
        self.rows: list[list[float]] = []
        self._future = None
        atexit.register(self.save)

    def start(self) -> None:
        cf = getattr(self.drone, "cf", None)
        loop = getattr(self.drone, "_loop", None)
        if cf is None or loop is None or not loop.is_running():
            logger.warning("battery log disabled: drone not connected or its event loop not running")
            return
        self._future = asyncio.run_coroutine_threadsafe(self._record(cf), loop)

    async def _record(self, cf) -> None:
        try:
            log = cf.log()
            available = set(log.names())
            self.names = [v for v in VARIABLES if v in available]
            if not self.names:
                logger.warning("battery log disabled: none of %s in the log TOC", VARIABLES)
                return
            block = await log.create_block()
            for name in self.names:
                await block.add_variable(name)
            stream = await block.start(PERIOD_MS)
            logger.info("battery log started: %s -> %s", self.names, self.path)
            while True:
                sample = await stream.next()
                values = sample.data
                self.rows.append(
                    [time.perf_counter(), float(sample.timestamp)]
                    + [float(values.get(n, np.nan)) for n in self.names]
                )
                if len(self.rows) % SAVE_EVERY == 0:
                    self.save()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # disconnect at the end of a flight ends the stream
            logger.info("battery log stopped: %s", e)
        finally:
            self.save()

    def save(self) -> None:
        """Write the samples so far (no-op without samples)."""
        if not self.rows:
            return
        try:
            data = np.asarray(self.rows, dtype=np.float64)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            columns = {"time": data[:, 0], "cf_timestamp_ms": data[:, 1]}
            for i, name in enumerate(self.names):
                columns[name.replace(".", "_")] = data[:, 2 + i]
            np.savez(self.path, **columns)
        except Exception as e:
            logger.warning("battery log could not be saved: %s", e)

    @property
    def last_vbat(self) -> float:
        """Most recent battery voltage in V (NaN if none yet)."""
        if not self.rows or "pm.vbat" not in self.names:
            return float("nan")
        return self.rows[-1][2 + self.names.index("pm.vbat")]


def start_battery_log(drone) -> BatteryLog | None:
    """Start the battery log of a connected ``lsy_drone_racing.utils.crazyflie.Crazyflie``."""
    try:
        default = Path.home() / "flight_logs" / f"vbat_{time.strftime('%Y%m%d_%H%M%S')}.npz"
        log = BatteryLog(drone, Path(os.environ.get("SKYX_VBAT_LOG", default)))
        log.start()
        return log
    except Exception as e:
        logger.warning("battery log disabled: %s", e)
        return None
