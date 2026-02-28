#!/usr/bin/env python3
"""
Servo + Laser Controller for Raspberry Pi Laser Turret

Hardware connections (defaults, override via config):
  Pan  servo  → GPIO 18  (hardware PWM)
  Tilt servo  → GPIO 19  (hardware PWM)
  Laser diode → GPIO 17  (digital output, active HIGH)

Uses pigpio for smooth hardware PWM.  Falls back to a
SimulatedServoController when pigpio is unavailable (dev/desktop).

NOTE: This controller does NOT apply its own smoothing.
      Smoothing is handled upstream in main.py's aim loop.
      This keeps a single, predictable smoothing layer.
"""

import time
import logging

logger = logging.getLogger(__name__)

# ── pigpio pulse-width constants ──────────────────────────────────────────────
_PW_MIN = 500    # µs → fully counter-clockwise / up
_PW_MAX = 2500   # µs → fully clockwise / down

# Servo angle limits
PAN_MIN_DEG = 0
PAN_MAX_DEG = 180
TILT_MIN_DEG = 30   # don't tilt too far down (floor) or up (ceiling)
TILT_MAX_DEG = 150


def _deg_to_pw(deg: float, min_deg: float = 0, max_deg: float = 180) -> int:
    """Convert an angle in degrees to a pigpio pulse-width (µs)."""
    deg = max(min_deg, min(max_deg, deg))
    frac = (deg - min_deg) / (max_deg - min_deg)
    return int(_PW_MIN + frac * (_PW_MAX - _PW_MIN))


def _pixel_to_angles(pixel_x: float, pixel_y: float,
                     frame_width: int, frame_height: int):
    """Convert pixel coordinates to servo angles. Pure math, no smoothing."""
    pan = PAN_MIN_DEG + (pixel_x / frame_width) * (PAN_MAX_DEG - PAN_MIN_DEG)
    tilt = TILT_MIN_DEG + (pixel_y / frame_height) * (TILT_MAX_DEG - TILT_MIN_DEG)
    # Clamp
    pan = max(PAN_MIN_DEG, min(PAN_MAX_DEG, pan))
    tilt = max(TILT_MIN_DEG, min(TILT_MAX_DEG, tilt))
    return pan, tilt


# ─────────────────────────────────────────────────────────────────────────────
class SimulatedServoController:
    """
    Drop-in replacement used on non-Pi machines.
    Logs angle changes so you can verify the maths without hardware.
    """

    def __init__(self, pan_pin: int, tilt_pin: int, laser_pin: int):
        self.pan_angle = 90.0
        self.tilt_angle = 90.0
        self.laser_on = False
        logger.info("[SIM] ServoController initialised (simulation mode)")

    def move_to_pixel(self, pixel_x: float, pixel_y: float,
                      frame_width: int, frame_height: int):
        """Convert pixel position to servo angles. No extra smoothing."""
        self.pan_angle, self.tilt_angle = _pixel_to_angles(
            pixel_x, pixel_y, frame_width, frame_height
        )
        logger.debug(f"[SIM] Pan={self.pan_angle:.1f}°  Tilt={self.tilt_angle:.1f}°")

    def set_laser(self, state: bool):
        if state != self.laser_on:
            self.laser_on = state
            logger.info(f"[SIM] Laser {'ON' if state else 'OFF'}")

    def center(self):
        self.pan_angle = 90.0
        self.tilt_angle = 90.0
        logger.info("[SIM] Servos centred")

    def cleanup(self):
        logger.info("[SIM] Cleanup complete")

    @property
    def current_angles(self):
        return self.pan_angle, self.tilt_angle


# ─────────────────────────────────────────────────────────────────────────────
class PigpioServoController:
    """
    Real servo controller using the pigpio daemon for hardware PWM.

    To use on a Raspberry Pi:
        sudo apt install pigpio python3-pigpio
        sudo pigpiod
    """

    def __init__(self, pan_pin: int = 18, tilt_pin: int = 19,
                 laser_pin: int = 17):
        import pigpio  # type: ignore
        self._pi = pigpio.pi()
        if not self._pi.connected:
            raise RuntimeError("pigpio daemon is not running. Run: sudo pigpiod")

        self.pan_pin = pan_pin
        self.tilt_pin = tilt_pin
        self.laser_pin = laser_pin

        self.pan_angle = 90.0
        self.tilt_angle = 90.0
        self.laser_on = False

        # Set laser pin as output, laser off
        self._pi.set_mode(laser_pin, pigpio.OUTPUT)
        self._pi.write(laser_pin, 0)

        # Centre both servos on startup
        self.center()
        time.sleep(0.5)
        logger.info(f"ServoController ready  pan={pan_pin}  tilt={tilt_pin}  laser={laser_pin}")

    def _set_servo(self, pin: int, angle: float,
                   min_deg: float = 0, max_deg: float = 180):
        pw = _deg_to_pw(angle, min_deg, max_deg)
        self._pi.set_servo_pulsewidth(pin, pw)

    def move_to_pixel(self, pixel_x: float, pixel_y: float,
                      frame_width: int, frame_height: int):
        """Convert pixel position to servo angles. No extra smoothing."""
        self.pan_angle, self.tilt_angle = _pixel_to_angles(
            pixel_x, pixel_y, frame_width, frame_height
        )
        self._set_servo(self.pan_pin, self.pan_angle, PAN_MIN_DEG, PAN_MAX_DEG)
        self._set_servo(self.tilt_pin, self.tilt_angle, TILT_MIN_DEG, TILT_MAX_DEG)

    def set_laser(self, state: bool):
        if state != self.laser_on:
            self.laser_on = state
            self._pi.write(self.laser_pin, 1 if state else 0)
            logger.info(f"Laser {'ON' if state else 'OFF'}")

    def center(self):
        self.pan_angle = 90.0
        self.tilt_angle = 90.0
        self._set_servo(self.pan_pin, 90.0)
        self._set_servo(self.tilt_pin, 90.0)

    def cleanup(self):
        self.set_laser(False)
        self._pi.set_servo_pulsewidth(self.pan_pin, 0)
        self._pi.set_servo_pulsewidth(self.tilt_pin, 0)
        self._pi.stop()
        logger.info("pigpio cleanup complete")

    @property
    def current_angles(self):
        return self.pan_angle, self.tilt_angle


# ─────────────────────────────────────────────────────────────────────────────
def create_servo_controller(pan_pin: int = 18, tilt_pin: int = 19,
                            laser_pin: int = 17,
                            force_sim: bool = False):
    """
    Factory — returns a real or simulated controller.
    """
    if force_sim:
        return SimulatedServoController(pan_pin, tilt_pin, laser_pin)

    try:
        ctrl = PigpioServoController(pan_pin, tilt_pin, laser_pin)
        logger.info("Using hardware pigpio servo controller")
        return ctrl
    except Exception as exc:
        logger.warning(f"Hardware servo unavailable ({exc}). Falling back to simulation.")
        return SimulatedServoController(pan_pin, tilt_pin, laser_pin)
