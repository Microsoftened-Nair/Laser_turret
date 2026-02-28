# 🎯 Laser Turret — Human Detection & Servo Tracking

Detects humans in real-time using **YOLOv8s**, tracks them with a **Kalman-filter SORT tracker**, and aims a **pan/tilt servo assembly + laser** at the primary target.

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

### On a desktop / laptop (simulation mode — no hardware needed)

```bash
python main.py --sim
```

### All CLI flags

```
--source      Camera index (default: 0) or path to video file
--model       YOLOv8 weights (default: yolov8s.pt)
--conf        Detection confidence threshold (default: 0.5)
--iou         NMS IOU threshold (default: 0.45)
--no-display  Headless mode — no OpenCV window
--save PATH   Save annotated output video to PATH

--pan-pin     BCM GPIO for pan servo  (default: 18)
--tilt-pin    BCM GPIO for tilt servo (default: 19)
--laser-pin   BCM GPIO for laser      (default: 17)
--smoothing   Servo smoothing 0..1    (default: 0.12)
--no-servo    Disable all servo/laser control
--no-laser    Move servos but keep laser off
--sim         Force simulation mode (no pigpio needed)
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
    ├──► Servo controller
    │        pan  = map(center_x, 0→frame_w,  0°→180°)
    │        tilt = map(center_y, 0→frame_h, 30°→150°)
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
5. **Target priority**: Change `select_primary_target()` in `main.py` to track the nearest, centre-most, or first-seen person instead of the largest.
