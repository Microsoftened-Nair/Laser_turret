# 🎯 Laser Turret — Human Detection & Servo Tracking

Detects humans in real-time using **YOLOv8s**, tracks them with a **Kalman-filter SORT tracker**, and sends the primary target position to either a **pan/tilt servo assembly + laser** or an **STM32 motor controller over UART**.

Designed for **Raspberry Pi 4 / 5** with a USB or CSI camera.

---

## Hardware

| Component                      | Notes                                                                 |
| ------------------------------ | --------------------------------------------------------------------- |
| Raspberry Pi 4/5               | Any RAM will work; 4 GB+ recommended                                  |
| USB webcam or Pi Camera Module | `/dev/video0`                                                         |
| Pan/tilt servo bracket         | Any two 9g–25g hobby servos                                           |
| Laser diode module             | 5 V KY-008 or similar, with current-limiting resistor                 |
| External 5 V power for servos  | Pi GPIO 5V pin can power small servos; use a BEC/UBEC for larger ones |
| STM32 motor controller         | Optional. Receives `TRACK` / `LASER` / `CENTER` / `STOP` commands over UART |

### GPIO Wiring (BCM numbering)

```
Pan servo  signal → GPIO 18   (hardware PWM0)
Tilt servo signal → GPIO 19   (hardware PWM1)
Laser enable      → GPIO 17   (3.3 V logic → NPN transistor → laser)
Servo VCC         → 5V pin or external 5V rail
All GNDs          → shared GND
```

> ⚠️ **Never drive a laser diode directly from a GPIO pin.** Use a small NPN transistor (e.g. 2N2222) or MOSFET with a gate resistor. GPIO pins source a maximum of ~16 mA.

---

## Software Setup

### 1. Clone & install dependencies

```bash
git clone <this-repo>
cd Laser_turret
python -m venv virt
source virt/bin/activate
pip install -r requirements.txt
```

### 2. Install pigpio (Raspberry Pi only)

```bash
sudo apt update
sudo apt install pigpio python3-pigpio
pip install pigpio

# Start the daemon (required before running the script)
sudo pigpiod

# Optional: start pigpiod automatically at boot
sudo systemctl enable pigpiod
```

### 3. Download the YOLOv8s model (if not already present)

```bash
python -c "from ultralytics import YOLO; YOLO('yolov8s.pt')"
```

---

## Running

### On Raspberry Pi (headless, with servos)

```bash
source virt/bin/activate
sudo pigpiod          # if not already running
python main.py --no-display
```

### On Raspberry Pi with HDMI monitor

```bash
python main.py
```

### With an STM32 motor controller over USB/UART

```bash
python main.py --stm32-port /dev/ttyUSB0 --serial-baud 115200
```

The host sends one-line commands to the STM32:

```text
TRACK,<x_offset>,<y_offset>
LASER,0|1
CENTER
STOP
```

`TRACK` uses normalized offsets in the range `[-1, 1]`, with `0` meaning the target is centered in the camera frame. The STM32 firmware should translate that into whatever motor control you use locally, and it should stop the motor if it stops receiving `TRACK` updates for a short timeout.

### With an Arduino servo controller over USB/UART

```bash
python main.py --arduino-port /dev/ttyACM0 --arduino-baud 115200
```

The host sends standard line commands to the Arduino:
```text
TRACK,<x_offset>,<y_offset>
LASER,0|1
CENTER
STOP
```

The Arduino sketch (`Laser_Turret_360_source_code_v3.ino`) supports dual control mode: it automatically switches to serial control mode upon receiving a command, and reverts to manual joystick control if no serial commands are received for 2 seconds.

### On a desktop / laptop (simulation mode — no hardware needed)

```bash
python main.py --sim
```

### All CLI flags

```
--source        Camera index (default: 0) or path to video file
--model         YOLOv8 weights (default: yolov8n.pt)
--conf          Detection confidence threshold (default: 0.45)
--iou           NMS IOU threshold (default: 0.45)
--imgsz         YOLO inference image size (default: 480)
--no-async      Disable asynchronous YOLO inference worker
--detect-interval In sync mode, run YOLO every N frames (default: 1)
--coast         Kalman filter coasting frames between detections (default: 5)
--no-face-detect Disable Haar cascade face detection; use fast proportional head positioning
--face-interval  Run Haar face refinement every N frames on target (default: 3)
--width         Camera capture width (e.g. 640)
--height        Camera capture height (e.g. 480)
--fps           Camera capture FPS (e.g. 30)
--no-display    Headless mode — no OpenCV window
--save PATH     Save annotated output video to PATH

--pan-pin       BCM GPIO for pan servo  (default: 18)
--tilt-pin      BCM GPIO for tilt servo (default: 19)
--laser-pin     BCM GPIO for laser      (default: 17)
--no-servo      Disable all servo/laser control
--no-laser      Move servos but keep laser off
--sim           Force simulation mode (no pigpio needed)
--stm32-port    Serial port for an STM32 motor controller
--serial-baud   Baud rate for the STM32 serial link (default: 115200)
--arduino-port  Serial port for an Arduino servo controller (e.g. /dev/ttyACM0 or COM3)
--arduino-baud  Baud rate for the Arduino serial link (default: 115200)
```
```

---

## How It Works

```
Camera frame
    │
    ▼
YOLOv8s ──────────────► person bounding boxes
    │
    ▼
Kalman-Filter SORT tracker ──► tracked objects with stable IDs
    │
    ▼
Target selector ──► largest box = primary target
    │
    ├──► Servo controller or STM32 serial bridge
    │        pan/tilt = map(target center to control output)
    │        exponential smoothing applied to reduce jitter
    │
    └──► Laser enable (GPIO HIGH when target locked)
```

### Smoothing Factor

The `--smoothing` parameter controls how quickly servos follow the target:

| Value | Behaviour               |
| ----- | ----------------------- |
| 0.05  | Very slow, ultra-smooth |
| 0.12  | Default — good balance  |
| 0.30  | Fast but may jitter     |
| 1.00  | Instant (no smoothing)  |

---

## File Structure

```
Laser_turret/
├── main.py              # Main loop — detection, tracking, servo control
├── servo_controller.py  # Hardware abstraction (pigpio / simulation)
├── sort.py              # Kalman-filter SORT tracker
├── yolov8s.pt           # YOLOv8s weights
├── requirements.txt
└── README.md
```

---

## Tuning Tips

1. **Camera latency**: Use `cv2.VideoCapture(0, cv2.CAP_V4L2)` and set a lower resolution (e.g. 480p) for better FPS on Pi.
2. **Model size**: Switch to `yolov8n.pt` (nano) for higher FPS at some accuracy cost.
3. **Servo jitter**: Lower `--smoothing`, check power supply (servos need stable 5 V, ≥ 1 A).
4. **Angle limits**: Edit `PAN_MIN_DEG / PAN_MAX_DEG / TILT_MIN_DEG / TILT_MAX_DEG` in `servo_controller.py` to match your physical pan/tilt bracket's range.
5. **Smoothing**: The host-side aim smoothing is fixed in `main.py` as `AIM_ALPHA`. Adjust that constant if you want faster or slower motion.
6. **Target priority**: Change `select_primary_target()` in `main.py` to track the nearest, centre-most, or first-seen person instead of the largest.
7. **STM32 control**: If your motor is driven by STM32, keep the host side focused on detection and send the target offset over UART. Your STM32 firmware should handle the actual motor driver, limits, and stop timeout.
