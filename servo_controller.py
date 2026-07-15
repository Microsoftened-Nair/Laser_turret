#!/usr/bin/env python3
"""
Servo, serial, and laser controllers for the turret demo.

Hardware connections (defaults, override via config):
    Pan  servo  → GPIO 18  (hardware PWM)
    Tilt servo  → GPIO 19  (hardware PWM)
    Laser diode → GPIO 17  (digital output, active HIGH)

The serial controller is meant for an STM32 that receives tracking
commands over UART and then drives the motor locally.

NOTE: This controller does NOT apply its own smoothing.
            Smoothing is handled upstream in main.py's aim loop.
            This keeps a single, predictable smoothing layer.
"""

import os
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


def _pixel_to_normalized_offset(pixel_x: float, pixel_y: float,
                                frame_width: int, frame_height: int) -> tuple[float, float]:
    """Convert a pixel position to a centered [-1, 1] offset."""
    if frame_width <= 0 or frame_height <= 0:
        return 0.0, 0.0
    x = (pixel_x / frame_width) * 2.0 - 1.0
    y = (pixel_y / frame_height) * 2.0 - 1.0
    return max(-1.0, min(1.0, x)), max(-1.0, min(1.0, y))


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
class SerialMotorController:
    """
    UART bridge for an STM32 motor controller.

    The host sends line-based commands:
      TRACK,<x_offset>,<y_offset>
      LASER,0|1
      CENTER
      STOP

    Offsets are normalized to [-1, 1] with 0 being the center of frame.
    """

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 0.1):
        try:
            import serial  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on local env
            raise RuntimeError(
                "pyserial is required for STM32 serial control. Install it with: pip install pyserial"
            ) from exc

        self._serial = serial.Serial(port, baudrate=baudrate, timeout=timeout)
        time.sleep(0.2)
        self.pan_angle = 90.0
        self.tilt_angle = 90.0
        self.laser_on = False
        self._last_offset = (0.0, 0.0)
        logger.info(f"[STM32] Serial controller connected on {port} @ {baudrate}")

    def _send(self, message: str):
        payload = (message.strip() + "\n").encode("utf-8")
        self._serial.write(payload)

    def move_to_pixel(self, pixel_x: float, pixel_y: float,
                      frame_width: int, frame_height: int):
        x_offset, y_offset = _pixel_to_normalized_offset(
            pixel_x, pixel_y, frame_width, frame_height
        )
        self._last_offset = (x_offset, y_offset)
        self.pan_angle, self.tilt_angle = _pixel_to_angles(
            pixel_x, pixel_y, frame_width, frame_height
        )
        self._send(f"TRACK,{x_offset:.3f},{y_offset:.3f}")

    def set_laser(self, state: bool):
        if state != self.laser_on:
            self.laser_on = state
            self._send(f"LASER,{1 if state else 0}")
            logger.info(f"[STM32] Laser {'ON' if state else 'OFF'}")

    def center(self):
        self.pan_angle = 90.0
        self.tilt_angle = 90.0
        self._last_offset = (0.0, 0.0)
        self._send("CENTER")

    def cleanup(self):
        try:
            self.set_laser(False)
            self._send("STOP")
        finally:
            self._serial.close()
            logger.info("[STM32] Serial connection closed")

    @property
    def current_angles(self):
        return self.pan_angle, self.tilt_angle


# ─────────────────────────────────────────────────────────────────────────────
class ArduinoServoController:
    """
    Serial controller for the Arduino running Laser_Turret_360_source_code_v3.
    Sends standard TRACK, LASER, CENTER, and STOP commands over USB serial.
    Includes a longer boot time delay to account for Arduino auto-reset on connect.

    If a calibration.json file exists (created by calibrate.py), the saved
    gain / inversion / deadzone / neutral values are sent to the Arduino
    as a CONFIG command on startup.
    """

    _CALIBRATION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 0.1):
        try:
            import serial  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "pyserial is required for Arduino serial control. Install it with: pip install pyserial"
            ) from exc

        logger.info(f"[Arduino] Connecting on {port} @ {baudrate}...")
        self._serial = serial.Serial(port, baudrate=baudrate, timeout=timeout)
        self._serial.dtr = True
        self._serial.rts = True
        # Arduino auto-resets when the serial port opens. We must wait for it to boot and calibrate.
        time.sleep(2.0)

        self.pan_angle = 90.0
        self.tilt_angle = 90.0
        self.laser_on = False
        self._last_offset = (0.0, 0.0)

        # Load and apply saved calibration if available
        self._apply_calibration()

        logger.info(f"[Arduino] Controller ready on {port}")

    def _apply_calibration(self):
        """Load calibration.json and send CONFIG command to the Arduino."""
        if not os.path.exists(self._CALIBRATION_FILE):
            logger.info("[Arduino] No calibration.json found, using Arduino defaults")
            return
        try:
            import json
            with open(self._CALIBRATION_FILE, "r") as f:
                cal = json.load(f)
            cmd = (
                f"CONFIG,"
                f"{cal.get('speed_gain_x', 80.0):.1f},"
                f"{cal.get('speed_gain_y', 80.0):.1f},"
                f"{cal.get('deadzone', 0.03):.3f},"
                f"{cal.get('invert_x', 1)},"
                f"{cal.get('invert_y', 1)},"
                f"{cal.get('neutral_x', 90)},"
                f"{cal.get('neutral_y', 90)}"
            )
            self._send(cmd)
            logger.info(f"[Arduino] Applied calibration: {cal}")
        except Exception as e:
            logger.warning(f"[Arduino] Failed to load calibration: {e}")

    def _send(self, message: str):
        payload = (message.strip() + "\n").encode("utf-8")
        self._serial.write(payload)
        
        # Read back any pending feedback from the Arduino
        while self._serial.in_waiting > 0:
            try:
                line = self._serial.readline().decode("utf-8", errors="ignore").strip()
                if line:
                    logger.info(f"[Arduino Feedback] {line}")
            except Exception as e:
                logger.debug(f"Failed to read from serial: {e}")

    def move_to_pixel(self, pixel_x: float, pixel_y: float,
                      frame_width: int, frame_height: int):
        x_offset, y_offset = _pixel_to_normalized_offset(
            pixel_x, pixel_y, frame_width, frame_height
        )
        self._last_offset = (x_offset, y_offset)
        self.pan_angle, self.tilt_angle = _pixel_to_angles(
            pixel_x, pixel_y, frame_width, frame_height
        )
        self._send(f"TRACK,{x_offset:.3f},{y_offset:.3f}")

    def set_laser(self, state: bool):
        if state != self.laser_on:
            self.laser_on = state
            self._send(f"LASER,{1 if state else 0}")
            logger.info(f"[Arduino] Laser {'ON' if state else 'OFF'}")

    def center(self):
        self.pan_angle = 90.0
        self.tilt_angle = 90.0
        self._last_offset = (0.0, 0.0)
        self._send("CENTER")

    def cleanup(self):
        try:
            self.set_laser(False)
            self._send("STOP")
        finally:
            self._serial.close()
            logger.info("[Arduino] Serial connection closed")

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
                            stm32_port: str | None = None,
                            serial_baud: int = 115200,
                            arduino_port: str | None = None,
                            arduino_baud: int = 115200,
                            force_sim: bool = False):
    """
    Factory — returns a real, serial (STM32/Arduino) or simulated controller.
    """
    if force_sim:
        return SimulatedServoController(pan_pin, tilt_pin, laser_pin)

    if arduino_port:
        return ArduinoServoController(arduino_port, baudrate=arduino_baud)

    if stm32_port:
        return SerialMotorController(stm32_port, baudrate=serial_baud)

    try:
        ctrl = PigpioServoController(pan_pin, tilt_pin, laser_pin)
        logger.info("Using hardware pigpio servo controller")
        return ctrl
    except Exception as exc:
        logger.warning(f"Hardware servo unavailable ({exc}). Falling back to simulation.")
        return SimulatedServoController(pan_pin, tilt_pin, laser_pin)
