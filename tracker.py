"""
Phase 2: Multi-Object Tracking Module
Encapsulates ByteTrack and BoT-SORT multi-object tracking via Ultralytics YOLO.
Maintains persistent track IDs, movement histories, and track lifecycles.
"""

import os
from collections import defaultdict, deque
from typing import Dict, List, Tuple
import numpy as np
import torch
from ultralytics import YOLO


class PersonTracker:
    """
    Multi-Object Person Tracker.
    Uses ByteTrack or BoT-SORT to assign and maintain persistent IDs across frames.
    """
    def __init__(
        self,
        model_path: str = "yolo11s.pt",
        tracker_type: str = "bytetrack",
        conf_thresh: float = 0.25,
        imgsz: int = 1280,
        trail_len: int = 30,
        device: str = None
    ):
        """
        Initializes the tracker.

        Args:
            model_path: Path to YOLO weights (.pt file).
            tracker_type: 'bytetrack' or 'botsort'.
            conf_thresh: Detection confidence threshold.
            imgsz: Inference image size.
            trail_len: Number of historical points to keep for trajectory visualization.
            device: 'cuda:0', 'cpu', or None for auto-detection.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at: {model_path}")

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_name = os.path.basename(model_path)
        self.tracker_name = tracker_type.lower()
        self.tracker_yaml = f"{self.tracker_name}.yaml"
        self.conf_thresh = float(conf_thresh)
        self.imgsz = int(imgsz)
        self.trail_len = int(trail_len)

        print(f"[PersonTracker] Initializing '{self.model_name}' with tracker '{self.tracker_name}' on {self.device}...")
        self.model = YOLO(model_path)

        # Trajectory store: track_id -> deque of (x, y) coordinates
        self.trajectories: Dict[int, deque] = defaultdict(lambda: deque(maxlen=self.trail_len))

        # Track lifecycle tracking
        self.cumulative_unique_ids = set()
        self.last_seen_frame: Dict[int, int] = {}
        self.current_frame_idx = 0

        # GPU Warm-up
        if "cuda" in self.device:
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            _ = self.model.track(
                dummy,
                persist=True,
                tracker=self.tracker_yaml,
                classes=[0],
                imgsz=640,
                device=self.device,
                verbose=False
            )
            print("[PersonTracker] CUDA tracker warm-up complete.")

    def update(self, frame: np.ndarray) -> List[dict]:
        """
        Processes a single frame through YOLO and the multi-object tracker.

        Args:
            frame: OpenCV BGR frame.

        Returns:
            active_tracks: List of dicts, each containing:
                - 'id': int track ID
                - 'box': [x1, y1, x2, y2]
                - 'conf': float detection confidence
                - 'foot': (x, y) bottom-center contact point
                - 'centroid': (cx, cy) box center
                - 'trail': list of historical (x, y) coordinates
        """
        self.current_frame_idx += 1

        results = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker_yaml,
            classes=[0],            # Person class only
            conf=self.conf_thresh,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False
        )

        active_tracks = []
        boxes_obj = results[0].boxes

        if boxes_obj is not None and boxes_obj.id is not None:
            track_ids = boxes_obj.id.int().cpu().tolist()
            xyxy_arr = boxes_obj.xyxy.cpu().numpy()
            conf_arr = boxes_obj.conf.cpu().numpy()

            for xyxy, track_id, conf in zip(xyxy_arr, track_ids, conf_arr):
                x1, y1, x2, y2 = map(int, xyxy)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                foot_point = (cx, y2)

                # Update state
                self.cumulative_unique_ids.add(track_id)
                self.last_seen_frame[track_id] = self.current_frame_idx
                self.trajectories[track_id].append(foot_point)

                active_tracks.append({
                    "id": track_id,
                    "box": (x1, y1, x2, y2),
                    "conf": float(conf),
                    "foot": foot_point,
                    "centroid": (cx, cy),
                    "trail": list(self.trajectories[track_id])
                })

        # Memory Cleanup: Prune trajectory records for people who left the scene (> 90 frames ago)
        if self.current_frame_idx % 100 == 0:
            stale_ids = [
                tid for tid, last_f in self.last_seen_frame.items()
                if (self.current_frame_idx - last_f) > 90
            ]
            for tid in stale_ids:
                if tid in self.trajectories:
                    del self.trajectories[tid]
                del self.last_seen_frame[tid]

        return active_tracks

    @property
    def total_unique_count(self) -> int:
        """Returns the total number of unique people tracked since video start."""
        return len(self.cumulative_unique_ids)
