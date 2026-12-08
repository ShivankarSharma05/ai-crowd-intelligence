"""
Phase 4: Movement and Crowd Flow Analytics Module
AI-Based Crowd Detection and Intelligence System

Provides:
1. Virtual Tripwire Gates: Hysteresis-buffered bidirectional entry/exit line counting.
2. Directional Flow & Velocity: Movement vectors, speed calculation, and compass heading.
3. Spatial Heatmap Accumulator: 2D Gaussian density accumulation with exponential temporal decay.
4. Surge & Dispersal Detection: Rate-of-change (dN/dt) analysis over rolling temporal windows.
"""

import json
import math
import os
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


class CountingLine:
    """
    Virtual gate line supporting robust bidirectional crossing detection with
    signed-distance hysteresis and cooldowns to eliminate boundary jitter.
    """
    def __init__(self, name: str, p1: Tuple[int, int], p2: Tuple[int, int], in_label: str = "IN", out_label: str = "OUT", buffer_dist: float = 16.0):
        self.name = name
        self.p1 = np.array(p1, dtype=np.float32)
        self.p2 = np.array(p2, dtype=np.float32)
        self.in_label = in_label
        self.out_label = out_label
        self.buffer_dist = float(buffer_dist)

        # Line vector and normal
        self.line_vec = self.p2 - self.p1
        self.length = max(1.0, float(np.linalg.norm(self.line_vec)))
        self.unit_line = self.line_vec / self.length
        # Normal pointing to the "positive / IN" side
        self.normal = np.array([-self.unit_line[1], self.unit_line[0]], dtype=np.float32)

        # State tracking: track_id -> side (-1 = OUT side, +1 = IN side, 0 = buffer)
        self.track_states: Dict[int, int] = {}
        self.last_cross_frame: Dict[int, int] = {}

        self.in_count = 0
        self.out_count = 0

    def signed_distance(self, pt: Tuple[int, int]) -> Tuple[float, float]:
        """
        Calculates signed perpendicular distance to line and projection parameter t.
        t in [0, 1] means the point lies between the line segment endpoints.
        """
        p = np.array(pt, dtype=np.float32)
        v = p - self.p1
        dist = float(np.dot(v, self.normal))
        t = float(np.dot(v, self.unit_line) / self.length)
        return dist, t

    def update(self, active_tracks: List[dict], frame_idx: int) -> dict:
        """
        Updates line crossing state for all active tracks.
        """
        for track in active_tracks:
            tid = track["id"]
            foot = track["foot"]
            dist, t = self.signed_distance(foot)

            # Check if person is horizontally within or near the gate segment (-0.1 to 1.1)
            if -0.1 <= t <= 1.1:
                if dist > self.buffer_dist:
                    current_side = 1    # Solidly on IN side
                elif dist < -self.buffer_dist:
                    current_side = -1   # Solidly on OUT side
                else:
                    current_side = 0    # In hysteresis buffer zone

                if current_side != 0:
                    if tid in self.track_states:
                        prev_side = self.track_states[tid]
                        # Only trigger if crossed completely from one side to the other
                        if prev_side != 0 and prev_side != current_side:
                            cooldown = frame_idx - self.last_cross_frame.get(tid, -999)
                            if cooldown > 25:   # 1 second debounce
                                if prev_side == -1 and current_side == 1:
                                    self.in_count += 1
                                    self.last_cross_frame[tid] = frame_idx
                                elif prev_side == 1 and current_side == -1:
                                    self.out_count += 1
                                    self.last_cross_frame[tid] = frame_idx
                        self.track_states[tid] = current_side
                    else:
                        self.track_states[tid] = current_side

        return {
            "name": self.name,
            "p1": (int(self.p1[0]), int(self.p1[1])),
            "p2": (int(self.p2[0]), int(self.p2[1])),
            "in_count": self.in_count,
            "out_count": self.out_count,
            "in_label": self.in_label,
            "out_label": self.out_label,
            "net_flow": self.in_count - self.out_count
        }


class DirectionalFlowAnalyzer:
    """
    Computes movement vectors, velocities, compass headings, and dominant flow.
    """
    def __init__(self, sample_interval: int = 10, min_speed_px: float = 8.0):
        self.sample_interval = sample_interval
        self.min_speed_px = min_speed_px

    def analyze(self, active_tracks: List[dict]) -> Tuple[List[dict], dict]:
        """
        Analyzes velocity and heading for all active tracks.

        Returns:
            track_vectors: List of dicts with velocity, angle, heading, arrow coords.
            flow_summary: Aggregate compass flow distribution (% North, % South, etc.).
        """
        track_vectors = []
        heading_counts = {"North": 0, "South": 0, "East": 0, "West": 0, "Stationary": 0}

        for track in active_tracks:
            trail = track.get("trail", [])
            tid = track["id"]
            foot = track["foot"]

            if len(trail) >= 4:
                # Compare current point with position k frames ago
                k = min(len(trail), self.sample_interval)
                prev_foot = trail[-k]
                dx = foot[0] - prev_foot[0]
                dy = foot[1] - prev_foot[1]
                speed = math.hypot(dx, dy)

                if speed >= self.min_speed_px:
                    # Heading classification (y increases downward in image coordinates)
                    if abs(dx) > abs(dy):
                        heading = "East" if dx > 0 else "West"
                    else:
                        heading = "South" if dy > 0 else "North"
                    heading_counts[heading] += 1

                    # Normalized arrow endpoint (length 24px)
                    norm = max(1e-5, speed)
                    arrow_tip = (
                        int(foot[0] + (dx / norm) * 24),
                        int(foot[1] + (dy / norm) * 24)
                    )
                    track_vectors.append({
                        "id": tid,
                        "foot": foot,
                        "arrow_tip": arrow_tip,
                        "speed": speed,
                        "heading": heading,
                        "is_moving": True
                    })
                else:
                    heading_counts["Stationary"] += 1
                    track_vectors.append({
                        "id": tid,
                        "foot": foot,
                        "arrow_tip": foot,
                        "speed": speed,
                        "heading": "Stationary",
                        "is_moving": False
                    })
            else:
                heading_counts["Stationary"] += 1

        total_moving = sum(heading_counts[h] for h in ["North", "South", "East", "West"])
        dominant_heading = "None"
        if total_moving > 0:
            dominant_heading = max(["North", "South", "East", "West"], key=lambda h: heading_counts[h])

        flow_summary = {
            "counts": heading_counts,
            "total_moving": total_moving,
            "dominant": dominant_heading
        }
        return track_vectors, flow_summary


class HeatmapAccumulator:
    """
    Maintains a 2D spatial occupancy surface with Gaussian splats and temporal decay.
    """
    def __init__(self, frame_w: int, frame_h: int, scale: float = 0.5, decay: float = 0.992):
        self.orig_w = frame_w
        self.orig_h = frame_h
        self.scale = scale
        self.grid_w = max(1, int(frame_w * scale))
        self.grid_h = max(1, int(frame_h * scale))
        self.decay = decay
        self.grid = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)

    def update(self, active_tracks: List[dict]):
        """Fades previous accumulation and splats active person foot locations."""
        self.grid *= self.decay
        splat_radius = max(6, int(18 * self.scale))

        for track in active_tracks:
            foot = track["foot"]
            gx = int(foot[0] * self.scale)
            gy = int(foot[1] * self.scale)
            if 0 <= gx < self.grid_w and 0 <= gy < self.grid_h:
                cv2.circle(self.grid, (gx, gy), splat_radius, 1.0, -1)

    def render_overlay(self, frame: np.ndarray, alpha: float = 0.40) -> np.ndarray:
        """Renders the smoothed color-mapped heatmap blended with the input frame."""
        # 1. Gaussian smoothing for continuous organic contours
        smoothed = cv2.GaussianBlur(self.grid, (31, 31), 11)
        # 2. Normalize to 0-255
        norm = cv2.normalize(smoothed, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        # 3. Apply Colormap
        color_map = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        # 4. Upsample to full resolution
        color_full = cv2.resize(color_map, (self.orig_w, self.orig_h), interpolation=cv2.INTER_LINEAR)
        norm_full = cv2.resize(norm, (self.orig_w, self.orig_h), interpolation=cv2.INTER_LINEAR)

        # 5. Blend only non-zero heat regions to keep cool areas natural
        out = frame.copy()
        mask = (norm_full > 25).astype(np.uint8)
        out[mask > 0] = cv2.addWeighted(frame, 1.0 - alpha, color_full, alpha, 0)[mask > 0]
        return out

    def save_standalone(self, output_path: str):
        """Saves a standalone high-resolution cumulative heatmap image."""
        smoothed = cv2.GaussianBlur(self.grid, (41, 41), 15)
        norm = cv2.normalize(smoothed, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        color_map = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        color_full = cv2.resize(color_map, (self.orig_w, self.orig_h), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(output_path, color_full)


class SurgeDetector:
    """
    Detects sudden crowd formation (surges) or rapid dispersal using rolling window dN/dt.
    """
    def __init__(self, window_size: int = 30, surge_thresh: int = 6, dispersal_thresh: int = -6):
        self.history = deque(maxlen=window_size)
        self.surge_thresh = surge_thresh
        self.dispersal_thresh = dispersal_thresh

    def update(self, current_count: int) -> dict:
        self.history.append(current_count)
        delta = 0
        status = "STABLE"

        if len(self.history) >= 20:
            delta = self.history[-1] - self.history[0]
            if delta >= self.surge_thresh:
                status = "SURGE (Rapid Inflow)"
            elif delta <= self.dispersal_thresh:
                status = "DISPERSAL (Rapid Outflow)"

        return {
            "status": status,
            "delta": delta,
            "is_event": status != "STABLE"
        }


class CrowdFlowManager:
    """
    Unified manager for counting lines, directional vectors, heatmap, and surge tracking.
    """
    def __init__(self, frame_w: int, frame_h: int, config_path: Optional[str] = None, video_filename: Optional[str] = None):
        self.lines: List[CountingLine] = []
        self._load_counting_lines(config_path, video_filename)

        self.flow_analyzer = DirectionalFlowAnalyzer(sample_interval=10, min_speed_px=8.0)
        self.heatmap = HeatmapAccumulator(frame_w, frame_h, scale=0.5, decay=0.992)
        self.surge_detector = SurgeDetector(window_size=30, surge_thresh=6, dispersal_thresh=-6)

    def _load_counting_lines(self, config_path: Optional[str], video_filename: Optional[str]):
        default_file = os.path.join(os.path.dirname(__file__), "config", "default_lines.json")
        cfg_to_use = config_path if (config_path and os.path.exists(config_path)) else default_file

        if os.path.exists(cfg_to_use):
            try:
                with open(cfg_to_use, "r") as f:
                    data = json.load(f)

                key = os.path.basename(video_filename) if video_filename else None
                if key and key in data:
                    line_list = data[key]
                elif "crowd.mp4" in data:
                    line_list = data["crowd.mp4"]
                else:
                    line_list = list(data.values())[0]

                for item in line_list:
                    line = CountingLine(
                        name=item["name"],
                        p1=item["p1"],
                        p2=item["p2"],
                        in_label=item.get("in_label", "IN"),
                        out_label=item.get("out_label", "OUT")
                    )
                    self.lines.append(line)
                print(f"[CrowdFlowManager] Loaded {len(self.lines)} virtual counting lines.")
                return
            except Exception as e:
                print(f"[Warning] Failed to load counting lines JSON: {e}")

        # Fallback default line
        self.lines = [CountingLine("Concourse Gate", (280, 650), (1680, 650), "Southbound", "Northbound")]

    def update(self, active_tracks: List[dict], frame_idx: int) -> dict:
        """Executes full Phase 4 analytics for current frame."""
        line_results = [line.update(active_tracks, frame_idx) for line in self.lines]
        track_vectors, flow_summary = self.flow_analyzer.analyze(active_tracks)
        self.heatmap.update(active_tracks)
        surge_info = self.surge_detector.update(len(active_tracks))

        return {
            "lines": line_results,
            "vectors": track_vectors,
            "flow": flow_summary,
            "surge": surge_info
        }
