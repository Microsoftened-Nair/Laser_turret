"""
Simplified SORT (Simple Online and Realtime Tracking).

Each track uses a constant-velocity Kalman filter in [x1,y1,x2,y2] space
(NOT cx,cy,area,ar — the original parameterization is unstable for aspect
ratio and area, leading to exploding values).

Tracks are associated via Hungarian algorithm + IoU.
Stale tracks are pruned after `max_age` unmatched frames.

Reference: Bewley et al., "Simple Online and Realtime Tracking" (2016)
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


# ── Kalman filter for a single bounding-box track ────────────────────────────
class KalmanBoxTracker:
    """
    State vector: [x1, y1, x2, y2, vx1, vy1, vx2, vy2]

    This parameterization is numerically stable — no sqrt(area*ar) that can
    explode when area goes negative due to prediction drift.
    """

    _count = 0  # global track-id counter

    def __init__(self, bbox):
        """
        Args:
            bbox: array-like with at least 4 values [x1, y1, x2, y2, ...]
        """
        # State: [x1, y1, x2, y2, vx1, vy1, vx2, vy2]  (dim=8)
        # Observation: [x1, y1, x2, y2]                   (dim=4)

        self.dim_x = 8
        self.dim_z = 4

        # State transition: position += velocity each step
        self.F = np.eye(self.dim_x)
        for i in range(4):
            self.F[i, i + 4] = 1.0  # x' = x + vx

        # Observation matrix: we only observe positions
        self.H = np.zeros((self.dim_z, self.dim_x))
        self.H[:4, :4] = np.eye(4)

        # Process noise — small for velocities
        self.Q = np.eye(self.dim_x) * 1.0
        self.Q[4:, 4:] *= 0.01

        # Measurement noise — moderate
        self.R = np.eye(self.dim_z) * 1.0

        # Initial covariance — high uncertainty on velocities
        self.P = np.eye(self.dim_x) * 10.0
        self.P[4:, 4:] *= 100.0

        # State vector
        self.x = np.zeros(self.dim_x)
        self.x[:4] = np.array(bbox[:4], dtype=float)

        # Track metadata
        self.id = KalmanBoxTracker._count
        KalmanBoxTracker._count += 1

        self.hits = 1               # total matched updates
        self.hit_streak = 1         # consecutive matched updates
        self.age = 0                # total frames since creation
        self.time_since_update = 0  # frames since last matched update
        self.confirmed = False      # becomes True once hit_streak >= min_hits

    def predict(self, is_step_predict: bool = False) -> np.ndarray:

        """Advance state by one frame. Returns predicted [x1,y1,x2,y2]."""
        # Damp velocity when coasting without detection update to prevent trajectory runaway
        if self.time_since_update > 0:
            self.x[4:] *= 0.85

        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        # Clamp: ensure x2 > x1 and y2 > y1 (prevent bbox collapse)
        if self.x[2] <= self.x[0]:
            self.x[2] = self.x[0] + 1.0
        if self.x[3] <= self.x[1]:
            self.x[3] = self.x[1] + 1.0

        self.age += 1
        if not is_step_predict:
            if self.time_since_update > 0:
                self.hit_streak = 0
        self.time_since_update += 1

        return self.x[:4].copy()

    def update(self, bbox):
        """Update state with a matched detection [x1, y1, x2, y2, ...]."""
        z = np.array(bbox[:4], dtype=float)

        y = z - self.H @ self.x          # innovation
        S = self.H @ self.P @ self.H.T + self.R  # innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)  # Kalman gain

        self.x = self.x + K @ y
        I_KH = np.eye(self.dim_x) - K @ self.H
        self.P = I_KH @ self.P

        self.hits += 1
        self.hit_streak += 1
        self.time_since_update = 0

    def get_bbox(self) -> np.ndarray:
        """Return current estimated [x1, y1, x2, y2]."""
        return self.x[:4].copy()


# ── IoU computation ──────────────────────────────────────────────────────────
def iou_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute IoU between every pair in a (N×4) and b (M×4).
    Returns (N, M) matrix.
    """
    # Intersection
    x1 = np.maximum(a[:, 0:1], b[:, 0])  # (N, M)
    y1 = np.maximum(a[:, 1:2], b[:, 1])
    x2 = np.minimum(a[:, 2:3], b[:, 2])
    y2 = np.minimum(a[:, 3:4], b[:, 3])

    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])

    union = area_a[:, None] + area_b[None, :] - inter
    return inter / (union + 1e-6)


def associate_detections(detections: np.ndarray,
                         predictions: np.ndarray,
                         iou_threshold: float = 0.20):
    """
    Match detections → predicted tracks using Hungarian algorithm on IoU
    with center-distance fallback for robust continuous tracking.

    Returns:
        matches       — list of (det_idx, trk_idx)
        unmatched_det — list of detection indices
        unmatched_trk — list of tracker indices
    """
    if len(predictions) == 0:
        return [], list(range(len(detections))), []
    if len(detections) == 0:
        return [], [], list(range(len(predictions)))

    # Stage 1: Hungarian IoU matching
    iou_mat = iou_batch(detections[:, :4], predictions)
    cost = 1.0 - iou_mat

    row_idx, col_idx = linear_sum_assignment(cost)

    matched_det = set()
    matched_trk = set()
    matches = []

    for r, c in zip(row_idx, col_idx):
        if iou_mat[r, c] >= iou_threshold:
            matches.append((r, c))
            matched_det.add(r)
            matched_trk.add(c)

    unmatched_det = [i for i in range(len(detections)) if i not in matched_det]
    unmatched_trk = [j for j in range(len(predictions)) if j not in matched_trk]

    # Stage 2: Center distance fallback for remaining unmatched candidates
    if unmatched_det and unmatched_trk:
        for d in list(unmatched_det):
            det_box = detections[d, :4]
            det_cx = (det_box[0] + det_box[2]) / 2.0
            det_cy = (det_box[1] + det_box[3]) / 2.0
            det_diag = np.hypot(det_box[2] - det_box[0], det_box[3] - det_box[1])

            best_t = None
            best_dist = float("inf")
            for t in unmatched_trk:
                trk_box = predictions[t]
                trk_cx = (trk_box[0] + trk_box[2]) / 2.0
                trk_cy = (trk_box[1] + trk_box[3]) / 2.0
                dist = np.hypot(det_cx - trk_cx, det_cy - trk_cy)
                # If center distance is within 70% of box diagonal, associate to prevent ID hopping
                if dist < 0.7 * det_diag and dist < best_dist:
                    best_dist = dist
                    best_t = t

            if best_t is not None:
                matches.append((d, best_t))
                unmatched_det.remove(d)
                unmatched_trk.remove(best_t)

    return matches, unmatched_det, unmatched_trk


# ── SORT Tracker ─────────────────────────────────────────────────────────────
class Sort:
    """
    SORT multi-object tracker.

    Usage:
        tracker = Sort()
        tracked = tracker.update(detections)   # detections: ndarray (N, 5)
        # tracked is a list of [x1, y1, x2, y2, track_id]
    """

    def __init__(self, max_age: int = 60, min_hits: int = 1,
                 iou_threshold: float = 0.20, max_coast: int = 20):
        """
        Args:
            max_age:       Delete track after this many unmatched frames (default: 60)
            min_hits:      Require this many hits before reporting (default: 1)
            iou_threshold: Minimum IoU to accept a detection↔track match (default: 0.20)
            max_coast:     Number of consecutive frames a track can coast on Kalman
                           predictions when detection is skipped or async (default: 20)
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.max_coast = max_coast
        self.trackers: list[KalmanBoxTracker] = []
        self.frame_count = 0

    def step_predict(self) -> list:

        """
        Advance all tracks by one step without feeding new detections.
        Useful when detection runs asynchronously or is skipped on intermediate frames.
        Returns list of [x1, y1, x2, y2, track_id] for tracks within max_coast.
        """
        self.frame_count += 1
        alive = []
        results = []
        for trk in self.trackers:
            trk.predict(is_step_predict=True)
            if trk.time_since_update > self.max_age:
                continue
            alive.append(trk)
            if trk.confirmed and trk.time_since_update <= self.max_coast:
                bbox = trk.get_bbox()
                results.append([*bbox, trk.id])
        self.trackers = alive
        return results

    def update(self, detections: np.ndarray) -> list:
        """
        Args:
            detections: (N, 5) array of [x1, y1, x2, y2, confidence]
                        Pass np.empty((0, 5)) when there are no detections.

        Returns:
            list of [x1, y1, x2, y2, track_id] for confirmed tracks
        """
        self.frame_count += 1

        # ── Predict all existing tracks ──────────────────────────────
        predictions = []
        for trk in self.trackers:
            pred = trk.predict(is_step_predict=False)
            predictions.append(pred)
        predictions = np.array(predictions) if predictions else np.empty((0, 4))

        # ── Associate detections with predictions ────────────────────
        if len(detections) == 0:
            detections = np.empty((0, 5))

        matches, unmatched_det, _ = associate_detections(
            detections, predictions, self.iou_threshold
        )

        # ── Update matched tracks ────────────────────────────────────
        for det_idx, trk_idx in matches:
            self.trackers[trk_idx].update(detections[det_idx])

        # ── Create new tracks for unmatched detections ───────────────
        for det_idx in unmatched_det:
            self.trackers.append(KalmanBoxTracker(detections[det_idx]))

        # ── Collect results and prune dead tracks ────────────────────
        results = []
        alive = []
        for trk in self.trackers:
            if trk.time_since_update > self.max_age:
                continue  # track is dead, don't keep it
            alive.append(trk)

            if trk.hit_streak >= self.min_hits or trk.hits >= self.min_hits:
                trk.confirmed = True

            # Only report tracks that have been confirmed and are within max_coast
            if trk.confirmed and trk.time_since_update <= self.max_coast:
                bbox = trk.get_bbox()
                results.append([*bbox, trk.id])

        self.trackers = alive
        return results


