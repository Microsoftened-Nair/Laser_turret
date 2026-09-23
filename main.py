#!/usr/bin/env python3
"""
Laser Turret — Human Detection + Servo Tracking (High-Performance Optimized)
=============================================================================
Uses YOLOv8 (default: yolov8n) to detect humans, SORT to track them across frames,
and a pan/tilt servo assembly to aim a laser at the primary target.

Performance Optimizations:
  - Threaded VideoStream: Decouples camera I/O from inference & control loops.
  - Asynchronous YOLO worker thread: Runs detection concurrently while camera capture,
    SORT Kalman tracking, and servo aiming update at full camera FPS (30–60 FPS).
  - Fast YOLO configuration: classes=[0] person filtering, imgsz tuning, and
    vectorized tensor extraction under torch.inference_mode().
  - Downscaled Haar cascades & face caching: 8x faster face refinement, called once
    per frame without redundant passes.
  - Skip annotations when headless (--no-display and no --save).
  - Preserves full support for Raspberry Pi GPIO (pigpio), STM32 UART, Arduino, and simulation.

Run on Pi:
    sudo pigpiod          # once at boot
    python main.py --no-display

Run on desktop (simulation):
    python main.py

Run with Arduino / STM32:
    python main.py --arduino-port /dev/ttyACM0
    python main.py --stm32-port /dev/ttyUSB0
"""

import os
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from sort import Sort
import time
import argparse
import logging
import threading
import queue

from servo_controller import create_servo_controller

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("turret")


# ── Optimal PyTorch CPU thread configuration ──────────────────────────────────
# Using physical cores avoids thread contention on hyperthreaded CPUs
if not torch.cuda.is_available():
    cpu_count = os.cpu_count() or 4
    # Recommend up to 4 threads for optimal real-time latency
    optimal_threads = min(4, max(1, cpu_count // 2 if cpu_count > 4 else cpu_count))
    torch.set_num_threads(optimal_threads)
    logger.debug(f"Configured PyTorch CPU threads: {optimal_threads}")


# ─────────────────────────────────────────────────────────────────────────────
# Threaded Video Stream (Wait-Free Camera Capture)
# ─────────────────────────────────────────────────────────────────────────────
class VideoStream:
    """
    Threaded video reader that grabs camera frames in a background thread.
    Prevents cv2.VideoCapture.read() from blocking the tracking & control loop.
    Falls back to synchronous reading for static video files.
    """

    def __init__(self, source=0, width: int | None = None, height: int | None = None, fps: int | None = None):
        self.source = source
        self.is_file = isinstance(source, str) and not source.isdigit() and os.path.exists(source)
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")

        if not self.is_file:
            if width:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps:
                self.cap.set(cv2.CAP_PROP_FPS, fps)
            # Minimize driver frame buffering to eliminate input lag
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or (width or 640)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or (height or 480)
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 30

        self.stopped = False
        self.lock = threading.Lock()
        self.grabbed, self.frame = self.cap.read()

        if not self.is_file:
            self.thread = threading.Thread(target=self._update, daemon=True)
            self.thread.start()
        else:
            self.thread = None

    def _update(self):
        while not self.stopped:
            grabbed, frame = self.cap.read()
            if not grabbed:
                self.stopped = True
                break
            with self.lock:
                self.grabbed = grabbed
                self.frame = frame

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.is_file:
            return self.cap.read()
        with self.lock:
            if not self.grabbed or self.frame is None:
                return False, None
            return True, self.frame.copy()

    def stop(self):
        self.stopped = True
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()


# ─────────────────────────────────────────────────────────────────────────────
# Human Detector & Tracker
# ─────────────────────────────────────────────────────────────────────────────
class HumanDetector:
    def __init__(self, model_path: str = "yolov8n.pt",
                 conf_threshold: float = 0.35,
                 iou_threshold: float = 0.20,
                 imgsz: int = 480,
                 max_age: int = 60,
                 max_coast: int = 20,
                 min_hits: int = 1,
                 enable_face_detect: bool = True,
                 face_interval: int = 3):
        logger.info(f"Loading YOLOv8 model: {model_path} (imgsz={imgsz}, conf={conf_threshold})")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.person_class_id = 0  # COCO class-0 = person
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.enable_face_detect = enable_face_detect
        self.face_interval = face_interval

        # Tracker: persistent tracking with coasting and velocity damping
        self.tracker = Sort(max_age=max_age, min_hits=min_hits, iou_threshold=self.iou_threshold, max_coast=max_coast)

        # Sticky target: remember track ID we are currently following
        self._target_id = None
        self._target_lost_frames = 0


        # Face detection cascades (used for head aim refinement)
        if self.enable_face_detect:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
        else:
            self.face_cascade = None
            self.profile_cascade = None

        # Cache relative face offsets per track_id: {track_id: (rel_fx, rel_fy, last_frame_idx)}
        self._face_cache: dict[int, tuple[float, float, int]] = {}

        # Per-track colour cache
        self._colors: dict[int, tuple] = {}

        logger.info(f"HumanDetector initialized on {self.device} (face_detect={enable_face_detect})")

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
        Filters person class directly in YOLO tensor inference.
        """
        with torch.inference_mode():
            results = self.model(
                frame,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                classes=[self.person_class_id],
                device=self.device,
                verbose=False,
            )

        if len(results) > 0 and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()[:, None]
            return np.hstack([xyxy, conf])

        return np.empty((0, 5), dtype=np.float32)

    # ── Target selection (sticky) ─────────────────────────────────────────────
    def select_primary_target(self, tracked_objects: list) -> np.ndarray | None:
        """
        Pick the best target to track using a STICKY strategy:
        - If we were already tracking someone (by ID), keep tracking them
          as long as they're still in the list.
        - If they disappeared briefly, remember their ID for up to 30 frames.
        - This prevents the target from "jumping" between people or resetting.
        """
        if not tracked_objects:
            self._target_lost_frames += 1
            if self._target_lost_frames > 30:
                self._target_id = None
            return None

        self._target_lost_frames = 0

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
    def estimate_face_position(self, frame: np.ndarray, x1: float, y1: float,
                               x2: float, y2: float, track_id: int | None = None,
                               frame_idx: int = 0) -> tuple[float, float]:
        """
        Estimate head position inside the primary bounding box.
        Optimized with downscaled Haar cascade and relative offset caching.
        Falls back to instant proportional estimate if face detection is disabled or hidden.
        """
        x1_i, y1_i, x2_i, y2_i = int(x1), int(y1), int(x2), int(y2)
        h, w = y2_i - y1_i, x2_i - x1_i

        # Fast proportional head fallback
        prop_x = (x1 + x2) / 2.0
        prop_y = y1 + h * 0.12

        if not self.enable_face_detect or self.face_cascade is None or h <= 10 or w <= 10:
            return float(prop_x), float(prop_y)

        # Check face cache for this track_id: reuse relative offset if within interval
        if track_id is not None and track_id in self._face_cache:
            rel_fx, rel_fy, last_frame = self._face_cache[track_id]
            if (frame_idx - last_frame) < self.face_interval:
                return float(x1 + rel_fx * w), float(y1 + rel_fy * h)

        # Search for a face in the top 40% of the bounding box
        crop_y1 = max(0, y1_i)
        crop_y2 = min(frame.shape[0], int(y1_i + h * 0.40))
        crop_x1 = max(0, x1_i)
        crop_x2 = min(frame.shape[1], x2_i)

        if crop_y2 > crop_y1 and crop_x2 > crop_x1:
            roi_color = frame[crop_y1:crop_y2, crop_x1:crop_x2]
            roi_gray = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)

            # Downscale ROI to ~140px width for fast Haar cascade execution (~2.5ms vs ~23ms)
            crop_h, crop_w = roi_gray.shape[:2]
            if crop_w > 140:
                scale = 140.0 / crop_w
                small = cv2.resize(roi_gray, (140, max(1, int(crop_h * scale))), interpolation=cv2.INTER_LINEAR)
            else:
                scale = 1.0
                small = roi_gray

            # Detect frontal faces
            faces = self.face_cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=3, minSize=(15, 15))

            # If no frontal face, try profile face
            if len(faces) == 0 and self.profile_cascade is not None:
                faces = self.profile_cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=3, minSize=(15, 15))

            if len(faces) > 0:
                # Pick the largest detected face
                best_face = max(faces, key=lambda f: f[2] * f[3])
                fx, fy, fw, fh = best_face
                real_fx = crop_x1 + (fx + fw / 2.0) / scale
                real_fy = crop_y1 + (fy + fh / 2.0) / scale

                # Cache relative offset for track_id
                if track_id is not None and w > 0 and h > 0:
                    rel_fx = (real_fx - x1) / w
                    rel_fy = (real_fy - y1) / h
                    self._face_cache[track_id] = (rel_fx, rel_fy, frame_idx)

                return float(real_fx), float(real_fy)

        # Fallback to proportional head estimate
        return float(prop_x), float(prop_y)

    # ── Visualisation ─────────────────────────────────────────────────────────
    def draw_detections(self, frame: np.ndarray, tracked_objects: list,
                        primary_target=None, aim_point=None,
                        primary_face: tuple[float, float] | None = None) -> np.ndarray:
        """Draw tracked targets, bounding boxes, labels, and aim crosshairs."""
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
            cv2.rectangle(out, (x1, max(0, y1 - ls[1] - 10)), (x1 + ls[0], max(0, y1)), color, -1)
            cv2.putText(out, label, (x1, max(5, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if is_primary and primary_face is not None:
                cv2.circle(out, (int(primary_face[0]), int(primary_face[1])), 6, (0, 255, 255), 2)

        # Aim crosshair (where the laser aims)
        if aim_point is not None:
            ax, ay = int(aim_point[0]), int(aim_point[1])
            ch = 18
            cv2.line(out, (ax - ch, ay), (ax + ch, ay), (0, 0, 255), 2)
            cv2.line(out, (ax, ay - ch), (ax, ay + ch), (0, 0, 255), 2)
            cv2.circle(out, (ax, ay), 4, (0, 0, 255), -1)

        return out

    # ── Main processing loop ──────────────────────────────────────────────────
    def process_video(self, source=0, display: bool = True,
                      save_output: str | None = None,
                      servo_ctrl=None,
                      laser_enabled: bool = True,
                      width: int | None = None,
                      height: int | None = None,
                      target_fps: int | None = None,
                      async_mode: bool = True,
                      detect_interval: int = 1):
        try:
            stream = VideoStream(source, width=width, height=height, fps=target_fps)
        except Exception as e:
            logger.error(f"Cannot initialize video stream at '{source}': {e}")
            return

        stream_w, stream_h = stream.width, stream.height
        stream_fps = stream.fps
        logger.info(f"Stream: {stream_w}×{stream_h} @ {stream_fps} FPS (Async={async_mode})")

        writer = None
        if save_output:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(save_output, fourcc, stream_fps, (stream_w, stream_h))
            logger.info(f"Saving output → {save_output}")

        window_name = "Laser Turret - Human Detection"
        if display:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, stream_w, stream_h)

        frame_count = 0
        start_time = time.time()
        fps_timer = time.time()
        fps_frame_count = 0
        cur_fps = 0.0

        # ── Aim state ─────────────────────────────────────────────────
        aim_x = stream_w / 2.0
        aim_y = stream_h / 2.0
        AIM_ALPHA = 0.35  # Smoothing factor: 0 = frozen, 1 = instant

        # ── Laser hold ────────────────────────────────────────────────
        LASER_HOLD_FRAMES = 20
        laser_hold_counter = 0

        # ── Setup Asynchronous Worker ─────────────────────────────────
        worker_thread = None
        detection_in: queue.Queue = queue.Queue(maxsize=1)
        detection_out: queue.Queue = queue.Queue(maxsize=1)
        stop_worker = threading.Event()

        # If input is a static video file, disable async mode to avoid frame-skip race
        if stream.is_file:
            async_mode = False

        if async_mode:
            def detection_worker():
                while not stop_worker.is_set():
                    try:
                        work_frame, work_idx = detection_in.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    try:
                        dets = self.detect_humans(work_frame)
                    except Exception as e:
                        logger.error(f"Error in detection worker: {e}")
                        dets = np.empty((0, 5), dtype=np.float32)

                    # Put latest detections in output queue
                    try:
                        if not detection_out.empty():
                            try:
                                detection_out.get_nowait()
                            except queue.Empty:
                                pass
                        detection_out.put_nowait((dets, work_idx))
                    except Exception:
                        pass
                    detection_in.task_done()

            worker_thread = threading.Thread(target=detection_worker, daemon=True)
            worker_thread.start()

        logger.info("Turret tracking active — press 'q' to quit")

        try:
            while True:
                ret, frame = stream.read()
                if not ret or frame is None:
                    logger.info("End of stream or no frame received.")
                    break

                frame_count += 1
                fps_frame_count += 1
                now = time.time()
                if now - fps_timer >= 0.5:
                    cur_fps = fps_frame_count / (now - fps_timer)
                    fps_frame_count = 0
                    fps_timer = now

                # ── Detection & Tracking Pipeline ─────────────────────
                if async_mode:
                    # Submit current frame to worker if worker is ready
                    if detection_in.empty():
                        try:
                            detection_in.put_nowait((frame.copy(), frame_count))
                        except queue.Full:
                            pass

                    # Check for fresh detections from worker
                    fresh_dets = None
                    try:
                        fresh_dets, _ = detection_out.get_nowait()
                    except queue.Empty:
                        pass

                    if fresh_dets is not None:
                        tracked_objects = self.tracker.update(fresh_dets)
                    else:
                        # Advance Kalman filters with velocity prediction
                        tracked_objects = self.tracker.step_predict()

                else:
                    # Synchronous mode (with optional frame-skipping detect_interval)
                    if (frame_count % max(1, detect_interval)) == 0:
                        detections = self.detect_humans(frame)
                        tracked_objects = self.tracker.update(detections)
                    else:
                        tracked_objects = self.tracker.step_predict()

                # ── Pick primary target ───────────────────────────────
                primary = self.select_primary_target(tracked_objects)
                primary_face = None
                aim_point = None

                # ── Servo + laser control ─────────────────────────────
                if servo_ctrl is not None:
                    if primary is not None:
                        x1, y1, x2, y2, track_id = primary[:5]
                        # Estimate head/face position once per frame
                        fx, fy = self.estimate_face_position(
                            frame, x1, y1, x2, y2, track_id=int(track_id), frame_idx=frame_count
                        )
                        primary_face = (fx, fy)

                        # Smooth the aim point
                        aim_x += AIM_ALPHA * (fx - aim_x)
                        aim_y += AIM_ALPHA * (fy - aim_y)

                        servo_ctrl.move_to_pixel(aim_x, aim_y, stream_w, stream_h)

                        if laser_enabled:
                            servo_ctrl.set_laser(True)
                        laser_hold_counter = LASER_HOLD_FRAMES

                    else:
                        # Target lost — handle laser hold-off
                        if laser_enabled:
                            laser_hold_counter -= 1
                            if laser_hold_counter <= 0:
                                servo_ctrl.set_laser(False)

                    aim_point = (aim_x, aim_y)

                # ── Render Annotations (only if displaying or saving) ──
                if display or writer:
                    # If primary exists but servo_ctrl was None, still get head point for visual feedback
                    if primary is not None and primary_face is None:
                        x1, y1, x2, y2, track_id = primary[:5]
                        primary_face = self.estimate_face_position(
                            frame, x1, y1, x2, y2, track_id=int(track_id), frame_idx=frame_count
                        )

                    annotated = self.draw_detections(
                        frame, tracked_objects, primary, aim_point, primary_face
                    )

                    # Servo angle overlay
                    if servo_ctrl is not None:
                        pan, tilt = servo_ctrl.current_angles
                        cv2.putText(annotated,
                                    f"Pan={pan:.1f}  Tilt={tilt:.1f}",
                                    (10, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 0), 2)

                    # FPS + target count overlay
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

                if display:
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("User quit.")
                        break

        except KeyboardInterrupt:
            logger.info("Interrupted.")

        finally:
            # Stop background threads and release resources
            stop_worker.set()
            if worker_thread is not None and worker_thread.is_alive():
                worker_thread.join(timeout=1.0)

            stream.stop()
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
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Laser Turret — YOLOv8 human detection + servo tracking (Optimized)"
    )
    # ── Detection ──────────────────────────────────────────────────────────
    parser.add_argument("--source", default="0",
                        help="Camera index (e.g. 0) or video file path")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="YOLOv8 model weights (default: yolov8n.pt)")
    parser.add_argument("--conf", type=float, default=0.35,
                        help="Detection confidence threshold (default: 0.35)")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="NMS IOU threshold (default: 0.45)")
    parser.add_argument("--imgsz", type=int, default=480,
                        help="YOLO inference image size (default: 480)")

    # ── Performance & Pipeline ─────────────────────────────────────────────
    parser.add_argument("--no-async", dest="async_mode", action="store_false",
                        help="Disable asynchronous YOLO inference worker")
    parser.set_defaults(async_mode=True)
    parser.add_argument("--detect-interval", type=int, default=1,
                        help="In sync mode, run YOLO every N frames (default: 1)")
    parser.add_argument("--coast", type=int, default=20,
                        help="Kalman filter coasting frames between detections (default: 20)")
    parser.add_argument("--max-age", type=int, default=60,
                        help="Frames to retain track without any detection match before pruning (default: 60)")
    parser.add_argument("--min-hits", type=int, default=1,
                        help="Consecutive/total detections before track is confirmed (default: 1)")
    parser.add_argument("--no-face-detect", dest="face_detect", action="store_false",
                        help="Disable Haar cascade face detection; use fast proportional head positioning")
    parser.set_defaults(face_detect=True)
    parser.add_argument("--face-interval", type=int, default=3,
                        help="Run Haar face refinement every N frames on target (default: 3)")



    # ── Camera Resolution / Stream ─────────────────────────────────────────
    parser.add_argument("--width", type=int, default=None,
                        help="Camera capture width (e.g. 640)")
    parser.add_argument("--height", type=int, default=None,
                        help="Camera capture height (e.g. 480)")
    parser.add_argument("--fps", type=int, default=None,
                        help="Camera capture FPS (e.g. 30)")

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
        imgsz=args.imgsz,
        max_age=args.max_age,
        max_coast=args.coast,
        min_hits=args.min_hits,
        enable_face_detect=args.face_detect,
        face_interval=args.face_interval,
    )



    detector.process_video(
        source=source,
        display=not args.no_display,
        save_output=args.save,
        servo_ctrl=servo_ctrl,
        laser_enabled=not args.no_laser,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        async_mode=args.async_mode,
        detect_interval=args.detect_interval,
    )


if __name__ == "__main__":
    main()
