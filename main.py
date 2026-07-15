#!/usr/bin/env python3
"""
Laser Turret — Human Detection + Servo Tracking
================================================
Uses YOLOv8s to detect humans, SORT to track them across frames,
and a pan/tilt servo assembly to aim a laser at the primary target.

Designed for Raspberry Pi 4/5 with:
  - USB or CSI camera
  - Two hobby servos on a pan/tilt bracket
  - A laser diode module (5V, GPIO-switchable)
  - pigpio daemon for smooth hardware PWM

Run on Pi:
    sudo pigpiod          # once at boot
    python main.py --no-display

Run on a desktop (simulation, no hardware needed):
    python main.py

Run with an STM32 motor controller over USB/UART:
    python main.py --stm32-port /dev/ttyUSB0
"""

import cv2
import numpy as np
from ultralytics import YOLO
from sort import Sort
import time
import argparse
import logging

from servo_controller import create_servo_controller

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("turret")


# ─────────────────────────────────────────────────────────────────────────────
# NMS: suppress overlapping YOLO detections before feeding to tracker
# ─────────────────────────────────────────────────────────────────────────────
def nms(detections: np.ndarray, iou_thresh: float = 0.5) -> np.ndarray:
    """
    Non-Maximum Suppression on (N,5) array [x1,y1,x2,y2,conf].
    Returns filtered detections with redundant boxes removed.
    """
    if len(detections) == 0:
        return detections

    x1 = detections[:, 0]
    y1 = detections[:, 1]
    x2 = detections[:, 2]
    y2 = detections[:, 3]
    scores = detections[:, 4]

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]  # highest confidence first

    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)

        if len(order) == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)

        # Only keep boxes that don't overlap too much with the current best
        remaining = np.where(iou < iou_thresh)[0]
        order = rest[remaining]

    return detections[keep]


# ─────────────────────────────────────────────────────────────────────────────
class HumanDetector:
    def __init__(self, model_path: str = "yolov8s.pt",
                 conf_threshold: float = 0.5,
                 iou_threshold: float = 0.45):
        logger.info(f"Loading YOLOv8 model: {model_path}")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.person_class_id = 0  # COCO class-0 = person

        # Tracker: stricter settings for stable tracking
        #   min_hits=3  → track must be seen 3 consecutive frames before shown
        #   max_age=15  → keep coasting for 15 frames if temporarily lost
        #   iou_thresh=0.3  → require decent overlap for matching
        self.tracker = Sort(max_age=15, min_hits=3, iou_threshold=0.3)

        # Sticky target: remember the track ID we're following
        self._target_id = None

        # Face detection cascades for aiming exactly at the head
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')

        # Per-track colour cache
        self._colors: dict[int, tuple] = {}

        logger.info("Model loaded.")

    # ── Colour helper ─────────────────────────────────────────────────────────
    def _get_color(self, track_id: int) -> tuple:
        if track_id not in self._colors:
            rng = np.random.RandomState(int(track_id) * 7 + 13)
            self._colors[track_id] = tuple(int(c) for c in rng.randint(80, 230, 3))
        return self._colors[track_id]

    # ── Detection ─────────────────────────────────────────────────────────────
    def detect_humans(self, frame: np.ndarray) -> np.ndarray:
        """
        Run YOLO on frame, return person detections as (N, 5) [x1,y1,x2,y2,conf].
        Applies extra NMS to remove duplicate/overlapping boxes.
        """
        results = self.model(frame,
                             conf=self.conf_threshold,
                             iou=self.iou_threshold,
                             verbose=False)
        detections = []
        for result in results:
            for box in result.boxes:
                if int(box.cls[0]) == self.person_class_id:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    detections.append([x1, y1, x2, y2, conf])

        dets = np.array(detections) if detections else np.empty((0, 5))

        # Extra NMS pass: YOLO sometimes outputs near-duplicate boxes
        # (especially for a single person viewed closely)
        if len(dets) > 1:
            dets = nms(dets, iou_thresh=0.45)

        return dets

    # ── Target selection (sticky) ─────────────────────────────────────────────
    def select_primary_target(self, tracked_objects: list) -> np.ndarray | None:
        """
        Pick the best target to track using a STICKY strategy:
        - If we were already tracking someone (by ID), keep tracking them
          as long as they're still in the list.
        - If they disappeared, switch to the largest bbox (closest person).
        - This prevents the target from "jumping" between people.
        """
        if not tracked_objects:
            self._target_id = None
            return None

        # Try to keep tracking the same person
        if self._target_id is not None:
            for obj in tracked_objects:
                if int(obj[4]) == self._target_id:
                    return obj

        # Target lost — pick the largest bounding box (closest/most prominent)
        best = max(tracked_objects,
                   key=lambda o: (o[2] - o[0]) * (o[3] - o[1]))
        self._target_id = int(best[4])
        return best

    # ── Face position estimate ─────────────────────────────────────────────────
    def estimate_face_position(self, frame: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
        """
        Estimate actual head position using a face detector inside the primary body bounding box.
        Falls back to a proportional estimate if the face is hidden or looking away.
        """
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        h, w = y2 - y1, x2 - x1
        
        # Search for a face in the top 40% of the bounding box
        crop_y1 = max(0, y1)
        crop_y2 = min(frame.shape[0], int(y1 + h * 0.40))
        crop_x1 = max(0, x1)
        crop_x2 = min(frame.shape[1], x2)
        
        if crop_y2 > crop_y1 and crop_x2 > crop_x1:
            roi_color = frame[crop_y1:crop_y2, crop_x1:crop_x2]
            roi_gray = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)
            
            # Detect frontal faces
            faces = self.face_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(15, 15))
            
            # If no frontal face, try profile face
            if len(faces) == 0:
                faces = self.profile_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(15, 15))
                
            if len(faces) > 0:
                # Pick the largest detected face (likely the target person's)
                best_face = max(faces, key=lambda f: f[2]*f[3])
                fx, fy, fw, fh = best_face
                return float(crop_x1 + fx + fw / 2.0), float(crop_y1 + fy + fh / 2.0)
                
        # Fallback
        cx = (x1 + x2) / 2.0
        head_y = y1 + h * 0.12
        return float(cx), float(head_y)

    # ── Visualisation ─────────────────────────────────────────────────────────
    def draw_detections(self, frame: np.ndarray, tracked_objects: list,
                        primary_target=None, aim_point=None) -> np.ndarray:
        out = frame.copy()

        for obj in tracked_objects:
            x1, y1, x2, y2, track_id = (int(obj[0]), int(obj[1]),
                                          int(obj[2]), int(obj[3]),
                                          int(obj[4]))

            is_primary = (primary_target is not None and
                          int(primary_target[4]) == track_id)

            color = (0, 0, 220) if is_primary else self._get_color(track_id)
            thickness = 3 if is_primary else 2

            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

            label = f"{'[TARGET] ' if is_primary else ''}Person #{track_id}"
            ls, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(out, (x1, y1 - ls[1] - 10), (x1 + ls[0], y1), color, -1)
            cv2.putText(out, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if is_primary:
                fx, fy = self.estimate_face_position(frame, x1, y1, x2, y2)
                cv2.circle(out, (int(fx), int(fy)), 6, (0, 255, 255), 2)

        # Aim crosshair (where the laser actually points)
        if aim_point is not None:
            ax, ay = int(aim_point[0]), int(aim_point[1])
            ch = 18
            cv2.line(out, (ax - ch, ay), (ax + ch, ay), (0, 0, 255), 2)
            cv2.line(out, (ax, ay - ch), (ax, ay + ch), (0, 0, 255), 2)
            cv2.circle(out, (ax, ay), 4, (0, 0, 255), -1)

        return out

    # ── Main loop ─────────────────────────────────────────────────────────────
    def process_video(self, source=0, display: bool = True,
                      save_output: str | None = None,
                      servo_ctrl=None,
                      laser_enabled: bool = True):
        try:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                print(f"No camera detected at source: {source}")
                return
        except Exception as e:
            print(f"No camera detected at source: {source} (Error: {e})")
            return

        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(f"Stream: {width}×{height} @ {fps} FPS")

        writer = None
        if save_output:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(save_output, fourcc, fps, (width, height))
            logger.info(f"Saving → {save_output}")

        window_name = "Laser Turret - Human Detection"
        if display:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, width, height)

        frame_count = 0
        start_time = time.time()

        # ── Aim state ─────────────────────────────────────────────────
        # Single smoothed aim point — the ONLY smoothing layer.
        # (servo_controller does NOT do its own smoothing anymore)
        aim_x = width / 2.0
        aim_y = height / 2.0
        AIM_ALPHA = 0.35  # 0 = frozen, 1 = instant. 0.35 is responsive but smooth.

        # ── Laser hold ────────────────────────────────────────────────
        # Keep laser on for N frames after target is lost to avoid flicker
        LASER_HOLD_FRAMES = 20
        laser_hold_counter = 0

        # ── Lost target grace period ──────────────────────────────────
        # Don't reset aim when target briefly disappears (< N frames)
        frames_without_target = 0
        TARGET_GRACE_FRAMES = 10  # keep aiming at last known position

        logger.info("Detection running — press 'q' to quit")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.info("End of stream.")
                    break

                frame_count += 1

                # ── Detect & track ────────────────────────────────────
                detections = self.detect_humans(frame)
                tracked_objects = self.tracker.update(detections)

                # ── Pick primary target ───────────────────────────────
                primary = self.select_primary_target(tracked_objects)

                # ── Servo + laser control ─────────────────────────────
                aim_point = None
                if servo_ctrl is not None:
                    if primary is not None:
                        x1, y1, x2, y2 = (primary[0], primary[1],
                                           primary[2], primary[3])
                        # Aim at estimated face/head position
                        fx, fy = self.estimate_face_position(frame, x1, y1, x2, y2)

                        # Smooth the aim point (single layer of smoothing)
                        aim_x += AIM_ALPHA * (fx - aim_x)
                        aim_y += AIM_ALPHA * (fy - aim_y)

                        servo_ctrl.move_to_pixel(aim_x, aim_y, width, height)

                        if laser_enabled:
                            servo_ctrl.set_laser(True)
                        laser_hold_counter = LASER_HOLD_FRAMES
                        frames_without_target = 0

                    else:
                        # No target this frame
                        frames_without_target += 1

                        # Laser hold-off: keep laser on briefly
                        if laser_enabled:
                            laser_hold_counter -= 1
                            if laser_hold_counter <= 0:
                                servo_ctrl.set_laser(False)

                        # Don't move servos during grace period
                        # (keeps aiming at last known position)

                    aim_point = (aim_x, aim_y)

                # ── Annotate frame ────────────────────────────────────
                annotated = self.draw_detections(
                    frame, tracked_objects, primary, aim_point
                )

                # Servo angle overlay
                if servo_ctrl is not None:
                    pan, tilt = servo_ctrl.current_angles
                    cv2.putText(annotated,
                                f"Pan={pan:.1f}  Tilt={tilt:.1f}",
                                (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 0), 2)

                # FPS + target count
                elapsed = time.time() - start_time
                cur_fps = frame_count / elapsed if elapsed > 0 else 0
                laser_on = servo_ctrl and servo_ctrl.laser_on
                info = (f"FPS: {cur_fps:.1f}  |  "
                        f"Humans: {len(tracked_objects)}  |  "
                        f"Laser: {'ON' if laser_on else 'OFF'}")
                cv2.putText(annotated, info, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                if display:
                    cv2.imshow(window_name, annotated)

                if writer:
                    writer.write(annotated)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("User quit.")
                    break

        except KeyboardInterrupt:
            logger.info("Interrupted.")

        finally:
            cap.release()
            if writer:
                writer.release()
            if display:
                cv2.destroyAllWindows()
            if servo_ctrl:
                servo_ctrl.set_laser(False)
                servo_ctrl.center()
                time.sleep(0.3)
                servo_ctrl.cleanup()

            elapsed = time.time() - start_time
            avg_fps = frame_count / elapsed if elapsed > 0 else 0
            logger.info(f"Done — {frame_count} frames in {elapsed:.1f}s  avg {avg_fps:.1f} FPS")


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Laser Turret — YOLOv8 human detection + servo tracking"
    )
    # ── Detection ──────────────────────────────────────────────────────────
    parser.add_argument("--source", default="0",
                        help="Camera index (e.g. 0) or video file path")
    parser.add_argument("--model", default="yolov8s.pt",
                        help="YOLOv8 model weights")
    parser.add_argument("--conf", type=float, default=0.45,
                        help="Detection confidence threshold (default: 0.45)")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="NMS IOU threshold")

    # ── Display / output ───────────────────────────────────────────────────
    parser.add_argument("--no-display", action="store_true",
                        help="Headless mode (no OpenCV window)")
    parser.add_argument("--save", default=None,
                        help="Path to save annotated output video")

    # ── Servo hardware ─────────────────────────────────────────────────────
    parser.add_argument("--pan-pin", type=int, default=18,
                        help="BCM GPIO pin for pan servo")
    parser.add_argument("--tilt-pin", type=int, default=19,
                        help="BCM GPIO pin for tilt servo")
    parser.add_argument("--laser-pin", type=int, default=17,
                        help="BCM GPIO pin for laser enable")
    parser.add_argument("--stm32-port", default=None,
                        help="Serial port for an STM32 motor controller (e.g. /dev/ttyUSB0)")
    parser.add_argument("--serial-baud", type=int, default=115200,
                        help="Baud rate for the STM32 serial link")
    parser.add_argument("--arduino-port", default=None,
                        help="Serial port for an Arduino servo controller (e.g. /dev/ttyACM0 or COM3)")
    parser.add_argument("--arduino-baud", type=int, default=115200,
                        help="Baud rate for the Arduino serial link (default: 115200)")
    parser.add_argument("--no-servo", action="store_true",
                        help="Disable all servo/laser control")
    parser.add_argument("--no-laser", action="store_true",
                        help="Keep servos active but disable laser output")
    parser.add_argument("--sim", action="store_true",
                        help="Force simulation mode even on Raspberry Pi")

    args = parser.parse_args()

    # Source: int index or file path
    try:
        source = int(args.source)
    except ValueError:
        source = args.source

    # ── Servo controller ───────────────────────────────────────────────────
    servo_ctrl = None
    if not args.no_servo:
        try:
            servo_ctrl = create_servo_controller(
                pan_pin=args.pan_pin,
                tilt_pin=args.tilt_pin,
                laser_pin=args.laser_pin,
                stm32_port=args.stm32_port,
                serial_baud=args.serial_baud,
                arduino_port=args.arduino_port,
                arduino_baud=args.arduino_baud,
                force_sim=args.sim,
            )
        except Exception as exc:
            logger.error(f"Failed to create controller: {exc}")
            raise SystemExit(1)

    # ── Detector ───────────────────────────────────────────────────────────
    detector = HumanDetector(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
    )

    detector.process_video(
        source=source,
        display=not args.no_display,
        save_output=args.save,
        servo_ctrl=servo_ctrl,
        laser_enabled=not args.no_laser,
    )


if __name__ == "__main__":
    main()
