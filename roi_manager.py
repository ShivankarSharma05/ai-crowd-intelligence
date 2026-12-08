"""
Phase 3: Region-of-Interest (ROI) & Crowd Density Monitoring Module
AI-Based Crowd Detection and Intelligence System

Explicit Density Methodology:
-----------------------------
1. Ground Contact Localization:
   Pedestrian locations are represented by their bottom-center contact point:
   foot_point = ((x1 + x2) // 2, y2). This avoids perspective tilt errors caused
   by leaning heads/shoulders extending across boundary planes.

2. Image-Space Apparent Density vs. Calibrated Physical Density:
   - Without camera intrinsic calibration and a ground-plane homography matrix (H),
     pixels cannot be uniformly converted to real-world square meters (m^2).
   - In oblique CCTV cameras, perspective causes distant areas to compress more physical
     area into fewer pixels than foreground areas.
   - Therefore, this system computes:
     a) Instantaneous Headcount per Region (N_roi)
     b) Apparent Image Density Index: D_app = (N_roi / Area_px) * 100,000 (people per 100k pixels)
     c) Configurable Capacity Levels (LOW, MEDIUM, HIGH) tailored to each specific zone.
"""

import json
import os
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


class ROIZone:
    """
    Represents an individual monitoring zone defined by an arbitrary polygon.
    """
    def __init__(self, name: str, polygon: List[List[int]], low_threshold: int = 8, high_threshold: int = 18):
        self.name = name
        self.polygon = np.array(polygon, dtype=np.int32)
        self.low_threshold = int(low_threshold)
        self.high_threshold = int(high_threshold)

        # Geometric properties
        self.area_px = max(1.0, float(cv2.contourArea(self.polygon)))
        self.centroid_x = int(np.mean(self.polygon[:, 0]))
        self.top_y = int(np.min(self.polygon[:, 1]))

        # State tracking
        self.current_count = 0
        self.current_ids: List[int] = []
        self.current_level = "LOW"
        self.apparent_density = 0.0
        self.peak_count = 0

    def contains_point(self, point: Tuple[int, int]) -> bool:
        """
        Determines if a 2D point (x, y) falls inside the polygon boundary.
        Uses cv2.pointPolygonTest (>= 0 means on edge or strictly inside).
        """
        return cv2.pointPolygonTest(self.polygon, (float(point[0]), float(point[1])), False) >= 0

    def update(self, active_tracks: List[dict]) -> dict:
        """
        Evaluates active tracked individuals against this ROI.

        Args:
            active_tracks: List of track dicts containing 'foot' = (x, y) and 'id'.

        Returns:
            dict containing ROI telemetry for the current frame.
        """
        inside_ids = []
        for track in active_tracks:
            foot = track["foot"]
            if self.contains_point(foot):
                inside_ids.append(track["id"])

        self.current_count = len(inside_ids)
        self.current_ids = inside_ids
        if self.current_count > self.peak_count:
            self.peak_count = self.current_count

        # Apparent density: people per 100k pixels
        self.apparent_density = (self.current_count / self.area_px) * 100000.0

        # Threshold-based crowd level classification
        if self.current_count <= self.low_threshold:
            self.current_level = "LOW"
            color = (0, 255, 0)      # Green (Normal)
        elif self.current_count <= self.high_threshold:
            self.current_level = "MEDIUM"
            color = (0, 200, 255)    # Amber / Orange (Moderate)
        else:
            self.current_level = "HIGH"
            color = (0, 0, 255)      # Red (Crowded / Overcrowding warning)

        return {
            "name": self.name,
            "polygon": self.polygon,
            "count": self.current_count,
            "ids": self.current_ids,
            "level": self.current_level,
            "color": color,
            "apparent_density": self.apparent_density,
            "peak_count": self.peak_count,
            "centroid_x": self.centroid_x,
            "top_y": self.top_y
        }


class CrowdDensityManager:
    """
    Manages multiple ROIs and coordinates scene-wide crowd density analysis.
    """
    def __init__(self, config_path: Optional[str] = None, video_filename: Optional[str] = None):
        self.zones: List[ROIZone] = []
        self._load_configuration(config_path, video_filename)

    def _load_configuration(self, config_path: Optional[str], video_filename: Optional[str]):
        """Loads ROI configurations from file or applies smart defaults."""
        default_file = os.path.join(os.path.dirname(__file__), "config", "default_rois.json")

        cfg_to_use = config_path if (config_path and os.path.exists(config_path)) else default_file
        if os.path.exists(cfg_to_use):
            try:
                with open(cfg_to_use, "r") as f:
                    data = json.load(f)

                # Match by video filename if matching key exists
                key = os.path.basename(video_filename) if video_filename else None
                if key and key in data:
                    zone_list = data[key]
                elif "crowd.mp4" in data:
                    zone_list = data["crowd.mp4"]
                else:
                    zone_list = list(data.values())[0]

                for item in zone_list:
                    zone = ROIZone(
                        name=item["name"],
                        polygon=item["polygon"],
                        low_threshold=item.get("low_threshold", 8),
                        high_threshold=item.get("high_threshold", 18)
                    )
                    self.zones.append(zone)
                print(f"[CrowdDensityManager] Successfully loaded {len(self.zones)} ROIs from '{cfg_to_use}'.")
                return
            except Exception as e:
                print(f"[Warning] Failed to load JSON ROI config: {e}. Falling back to default hardcoded zones.")

        # Hardcoded fallback default zones for 1080p concourse
        self.zones = [
            ROIZone("West Corridor", [[30, 450], [420, 450], [300, 1050], [20, 1050]], low_threshold=6, high_threshold=12),
            ROIZone("Central Atrium", [[450, 450], [1300, 450], [1480, 1050], [320, 1050]], low_threshold=15, high_threshold=25),
            ROIZone("East Walkway", [[1320, 420], [1880, 420], [1880, 1050], [1500, 1050]], low_threshold=6, high_threshold=12)
        ]
        print(f"[CrowdDensityManager] Initialized with {len(self.zones)} default concourse zones.")

    def update(self, active_tracks: List[dict]) -> List[dict]:
        """
        Evaluates active tracks across all registered monitoring zones.

        Returns:
            List of telemetry dictionaries for each zone.
        """
        results = []
        for zone in self.zones:
            results.append(zone.update(active_tracks))
        return results

    def get_summary(self) -> List[dict]:
        """Returns peak and final summary statistics for all zones."""
        return [
            {
                "name": z.name,
                "current_count": z.current_count,
                "peak_count": z.peak_count,
                "low_threshold": z.low_threshold,
                "high_threshold": z.high_threshold,
                "apparent_density": z.apparent_density
            }
            for z in self.zones
        ]
