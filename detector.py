"""
Phase 1: Person Detection Module
Encapsulates Ultralytics YOLO inference specifically filtered for the COCO 'person' class (class ID 0).
"""

import os
import torch
import numpy as np
from ultralytics import YOLO


class PersonDetector:
    """
    Ultralytics YOLO Person Detector.
    Strictly detects COCO Class 0 ('person') with configurable confidence and input resolution.
    """
    def __init__(self, model_path: str = "yolo11s.pt", conf_thresh: float = 0.25, imgsz: int = 1280, device: str = None):
        """
        Initializes the YOLO detector.

        Args:
            model_path: Path to YOLO weights (.pt file).
            conf_thresh: Confidence score threshold (0.0 to 1.0).
            imgsz: Inference image size (e.g. 640, 1280).
            device: 'cuda:0', 'cpu', or None (auto-detect).
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at: {model_path}")

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"[PersonDetector] Initializing model '{model_path}' on device '{self.device}'...")
        self.model = YOLO(model_path)
        self.conf_thresh = float(conf_thresh)
        self.imgsz = int(imgsz)
        self.model_name = os.path.basename(model_path)

        # Warm-up inference on a dummy tensor to prime CUDA kernels
        if "cuda" in self.device:
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            _ = self.model(dummy, classes=[0], imgsz=640, device=self.device, verbose=False)
            print("[PersonDetector] CUDA warm-up complete.")

    def detect(self, frame: np.ndarray):
        """
        Performs person detection on a single frame.

        Args:
            frame: BGR image from OpenCV (np.ndarray).

        Returns:
            boxes: np.ndarray of shape (N, 4) in [x1, y1, x2, y2] format.
            scores: np.ndarray of shape (N,) containing confidence scores.
        """
        results = self.model(
            frame,
            classes=[0],            # Filter strictly for COCO 'person' class
            conf=self.conf_thresh,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False
        )

        detections = results[0].boxes
        if len(detections) == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

        boxes = detections.xyxy.cpu().numpy()
        scores = detections.conf.cpu().numpy()
        return boxes, scores
