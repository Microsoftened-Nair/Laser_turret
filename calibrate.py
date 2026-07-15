#!/usr/bin/env python3
"""
Interactive calibration tool for the Arduino laser turret.

Usage:
    python calibrate.py --port /dev/ttyACM0

This tool connects to the Arduino and lets you interactively adjust:
  - Speed gain (X and Y)   — how fast the servo chases the target
  - Direction inversion     — flip if servo moves away from target
  - Deadzone               — how close to center before servo stops
  - Neutral PWM            — the "stop" point for each servo

The calibrated values are saved to calibration.json and automatically
loaded by main.py on subsequent runs.
"""

import argparse
import json
import os
import sys
import time
import threading

try:
    import serial
except ImportError:
    print("ERROR: pyserial is required. Install with: pip install pyserial")
    sys.exit(1)

CALIBRATION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")

DEFAULT_CONFIG = {
    "speed_gain_x": 80.0,
    "speed_gain_y": 80.0,
    "deadzone": 0.03,
    "invert_x": 1,
    "invert_y": 1,
    "neutral_x": 90,
    "neutral_y": 90,
}


def load_calibration() -> dict:
    """Load calibration from file, or return defaults."""
    if os.path.exists(CALIBRATION_FILE):
        try:
            with open(CALIBRATION_FILE, "r") as f:
                data = json.load(f)
            print(f"  Loaded existing calibration from {CALIBRATION_FILE}")
            # Merge with defaults for any missing keys
            merged = {**DEFAULT_CONFIG, **data}
            return merged
        except Exception as e:
            print(f"  Warning: Could not load {CALIBRATION_FILE}: {e}")
    return dict(DEFAULT_CONFIG)


def save_calibration(config: dict):
    """Save calibration to file."""
    with open(CALIBRATION_FILE, "w") as f:
        json.dump(config, f, indent=2)
    print(f"\n  ✓ Calibration saved to {CALIBRATION_FILE}")


def send_config(ser: serial.Serial, config: dict):
    """Send CONFIG command to Arduino."""
    cmd = (
        f"CONFIG,"
        f"{config['speed_gain_x']:.1f},"
        f"{config['speed_gain_y']:.1f},"
        f"{config['deadzone']:.3f},"
        f"{config['invert_x']},"
        f"{config['invert_y']},"
        f"{config['neutral_x']},"
        f"{config['neutral_y']}"
    )
    ser.write((cmd + "\n").encode("utf-8"))
    time.sleep(0.1)
    # Read any response
    while ser.in_waiting > 0:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line:
            print(f"  Arduino: {line}")


def send_track(ser: serial.Serial, x: float, y: float):
    """Send a TRACK command."""
    ser.write(f"TRACK,{x:.3f},{y:.3f}\n".encode("utf-8"))


def send_stop(ser: serial.Serial):
    """Send STOP command."""
    ser.write(b"STOP\n")


def send_laser(ser: serial.Serial, on: bool):
    """Toggle laser."""
    ser.write(f"LASER,{1 if on else 0}\n".encode("utf-8"))


def flush_serial(ser: serial.Serial):
    """Read and print any pending Arduino output."""
    while ser.in_waiting > 0:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line:
            print(f"  Arduino: {line}")


def print_config(config: dict):
    """Pretty-print current configuration."""
    print("\n  ╔══════════════════════════════════════╗")
    print("  ║     Current Calibration Settings     ║")
    print("  ╠══════════════════════════════════════╣")
    print(f"  ║  Speed Gain X:  {config['speed_gain_x']:>6.1f}              ║")
    print(f"  ║  Speed Gain Y:  {config['speed_gain_y']:>6.1f}              ║")
    print(f"  ║  Deadzone:      {config['deadzone']:>6.3f}              ║")
    print(f"  ║  Invert X:      {'Yes' if config['invert_x'] == -1 else 'No':>6}              ║")
    print(f"  ║  Invert Y:      {'Yes' if config['invert_y'] == -1 else 'No':>6}              ║")
    print(f"  ║  Neutral X:     {config['neutral_x']:>6}              ║")
    print(f"  ║  Neutral Y:     {config['neutral_y']:>6}              ║")
    print("  ╚══════════════════════════════════════╝")


def test_direction(ser: serial.Serial, axis: str, config: dict):
    """Interactive direction test for one axis."""
    print(f"\n  ── Testing {axis.upper()}-axis direction ──")
    print(f"  Sending a positive offset on the {axis.upper()}-axis for 2 seconds.")
    print(f"  Watch which direction the servo spins.\n")

    input("  Press Enter to start the test...")

    offset_x = 0.5 if axis == "x" else 0.0
    offset_y = 0.5 if axis == "y" else 0.0

    send_laser(ser, True)
    for _ in range(20):  # 2 seconds at 10 Hz
        send_track(ser, offset_x, offset_y)
        time.sleep(0.1)
        flush_serial(ser)
    send_stop(ser)
    flush_serial(ser)

    print(f"\n  Did the laser move towards the RIGHT (for X) or DOWN (for Y)?")
    answer = input("  [y]es / [n]o (it moved the wrong way) / [s]kip: ").strip().lower()

    if answer == "n":
        key = f"invert_{axis}"
        config[key] = -config[key]
        print(f"  → Direction inverted! invert_{axis} = {config[key]}")
        send_config(ser, config)
    elif answer == "y":
        print(f"  → Direction is correct.")
    else:
        print(f"  → Skipped.")


def test_speed(ser: serial.Serial, axis: str, config: dict):
    """Interactive speed gain tuning for one axis."""
    key = f"speed_gain_{axis}"
    print(f"\n  ── Tuning {axis.upper()}-axis speed gain ──")
    print(f"  Current gain: {config[key]:.1f}")
    print(f"  Higher = faster response, but may overshoot.")
    print(f"  Lower  = smoother, but may lag behind target.\n")
    print(f"  Sending a constant 0.3 offset for testing.")
    print(f"  Press Ctrl+C to stop the test.\n")

    while True:
        try:
            print(f"  Current {axis.upper()}-gain = {config[key]:.1f}")
            new_val = input(f"  Enter new value (or 'test' to test, 'done' to finish): ").strip()

            if new_val.lower() == "done":
                break
            elif new_val.lower() == "test":
                # Run a 3-second burst
                send_config(ser, config)
                offset_x = 0.3 if axis == "x" else 0.0
                offset_y = 0.3 if axis == "y" else 0.0
                print("  Testing for 3 seconds...")
                for _ in range(30):
                    send_track(ser, offset_x, offset_y)
                    time.sleep(0.1)
                    flush_serial(ser)
                send_stop(ser)
                flush_serial(ser)
                print("  Test complete.")
            else:
                try:
                    config[key] = float(new_val)
                    send_config(ser, config)
                except ValueError:
                    print("  Invalid number, try again.")
        except KeyboardInterrupt:
            send_stop(ser)
            print("\n  Stopped.")
            break


def test_neutral(ser: serial.Serial, axis: str, config: dict):
    """Interactive neutral calibration for one axis."""
    key = f"neutral_{axis}"
    print(f"\n  ── Calibrating {axis.upper()}-axis neutral (stop point) ──")
    print(f"  Current neutral: {config[key]}")
    print(f"  The servo should be completely still at the neutral value.")
    print(f"  If it creeps, adjust the value up or down by 1.\n")

    while True:
        print(f"  Current neutral_{axis} = {config[key]}")
        new_val = input(f"  Enter new value (or 'done' to finish): ").strip()

        if new_val.lower() == "done":
            break
        try:
            config[key] = int(new_val)
            send_config(ser, config)
            # Send zero offset to test
            send_track(ser, 0.0, 0.0)
            time.sleep(1.0)
            flush_serial(ser)
            send_stop(ser)
        except ValueError:
            print("  Invalid number, try again.")


def test_deadzone(ser: serial.Serial, config: dict):
    """Interactive deadzone tuning."""
    print(f"\n  ── Tuning deadzone ──")
    print(f"  Current deadzone: {config['deadzone']:.3f}")
    print(f"  Higher = more stable when centered, but less responsive.")
    print(f"  Lower  = more responsive, but may jitter near center.\n")

    while True:
        print(f"  Current deadzone = {config['deadzone']:.3f}")
        new_val = input(f"  Enter new value (or 'done' to finish): ").strip()

        if new_val.lower() == "done":
            break
        try:
            config["deadzone"] = float(new_val)
            send_config(ser, config)
        except ValueError:
            print("  Invalid number, try again.")


def main():
    parser = argparse.ArgumentParser(
        description="Interactive calibration tool for the Arduino laser turret."
    )
    parser.add_argument("--port", default="/dev/ttyACM0",
                        help="Serial port for the Arduino (default: /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200,
                        help="Baud rate (default: 115200)")
    args = parser.parse_args()

    print("\n  ╔══════════════════════════════════════╗")
    print("  ║   Laser Turret Calibration Tool      ║")
    print("  ╚══════════════════════════════════════╝\n")

    # Load existing calibration
    config = load_calibration()

    # Connect to Arduino
    print(f"  Connecting to Arduino on {args.port}...")
    try:
        ser = serial.Serial(args.port, baudrate=args.baud, timeout=1.0)
        ser.dtr = True
        ser.rts = True
    except Exception as e:
        print(f"  ERROR: Could not open {args.port}: {e}")
        sys.exit(1)

    print("  Waiting for Arduino boot...")
    time.sleep(2.5)
    flush_serial(ser)

    # Send current calibration to Arduino
    print("  Sending calibration to Arduino...")
    send_config(ser, config)
    print_config(config)

    try:
        while True:
            print("\n  ── Main Menu ──")
            print("  1) Test & fix X-axis direction")
            print("  2) Test & fix Y-axis direction")
            print("  3) Tune X-axis speed gain")
            print("  4) Tune Y-axis speed gain")
            print("  5) Calibrate X-axis neutral (stop point)")
            print("  6) Calibrate Y-axis neutral (stop point)")
            print("  7) Tune deadzone")
            print("  8) Show current settings")
            print("  9) Quick test (move both axes)")
            print("  s) Save calibration & exit")
            print("  q) Quit without saving")

            choice = input("\n  Select option: ").strip().lower()

            if choice == "1":
                test_direction(ser, "x", config)
            elif choice == "2":
                test_direction(ser, "y", config)
            elif choice == "3":
                test_speed(ser, "x", config)
            elif choice == "4":
                test_speed(ser, "y", config)
            elif choice == "5":
                test_neutral(ser, "x", config)
            elif choice == "6":
                test_neutral(ser, "y", config)
            elif choice == "7":
                test_deadzone(ser, config)
            elif choice == "8":
                print_config(config)
            elif choice == "9":
                print("\n  Quick test: moving X right, Y down for 3 sec...")
                send_laser(ser, True)
                for _ in range(30):
                    send_track(ser, 0.4, 0.4)
                    time.sleep(0.1)
                    flush_serial(ser)
                send_stop(ser)
                send_laser(ser, False)
                flush_serial(ser)
                print("  Done.")
            elif choice == "s":
                save_calibration(config)
                break
            elif choice == "q":
                print("\n  Exiting without saving.")
                break
            else:
                print("  Invalid option.")

    except KeyboardInterrupt:
        print("\n  Interrupted.")

    finally:
        send_stop(ser)
        send_laser(ser, False)
        time.sleep(0.2)
        ser.close()
        print("  Serial connection closed.\n")


if __name__ == "__main__":
    main()
