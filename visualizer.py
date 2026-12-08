"""
Visualization Module for Crowd Detection, Tracking, Density, and Flow Analytics
Supports:
- Phase 1: Pure Detection
- Phase 2: Multi-Object Tracking (persistent IDs, foot trails)
- Phase 3: Configurable ROI Polygons, Apparent Density, and Crowd Levels
- Phase 4: Virtual Counting Lines, Movement Vectors, Heatmap Overlays, and Surge Telemetry
- Phase 5: Incident Alert Rendering (flashing ROI borders, severity ticker panel, CRITICAL HUD border)
"""

from typing import List, Tuple
import time
import cv2
import numpy as np



def get_track_color(track_id: int) -> Tuple[int, int, int]:
    """Generates a deterministic vivid BGR color unique to each tracking ID."""
    np.random.seed(int(track_id) * 137)
    color = np.random.randint(60, 255, size=3)
    return int(color[0]), int(color[1]), int(color[2])


def draw_tracks(frame: np.ndarray, active_tracks: List[dict], draw_trails: bool = True):
    """Renders tracked individuals with bounding boxes, ID badges, and foot trajectory trails."""
    for track in active_tracks:
        track_id = track["id"]
        x1, y1, x2, y2 = track["box"]
        foot = track["foot"]
        color = get_track_color(track_id)

        # 1. Movement Trajectory Trail
        if draw_trails and "trail" in track:
            pts = track["trail"]
            if len(pts) > 1:
                for i in range(1, len(pts)):
                    thickness = 2
                    cv2.line(frame, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)

        # 2. Foot Contact Point Indicator
        cv2.circle(frame, foot, 3, color, -1, cv2.LINE_AA)

        # 3. Person Bounding Box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # 4. Discrete Tracking ID Badge
        label = f"ID: {track_id}"
        font_scale = 0.40
        thickness = 1
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

        badge_y = max(y1 - 3, label_h + 3)
        badge_bg_pt1 = (x1, badge_y - label_h - 2)
        badge_bg_pt2 = (x1 + label_w + 4, badge_y + 2)

        cv2.rectangle(frame, badge_bg_pt1, badge_bg_pt2, (10, 10, 10), -1)
        cv2.putText(
            frame,
            label,
            (x1 + 2, badge_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA
        )


def draw_rois(frame: np.ndarray, roi_results: List[dict]):
    """Renders subtle semi-transparent tinted polygons, solid perimeter borders, and live zone badges."""
    overlay = frame.copy()
    for roi in roi_results:
        poly = roi["polygon"]
        color = roi["color"]
        cv2.fillPoly(overlay, [poly], color)

    alpha = 0.16
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    for roi in roi_results:
        poly = roi["polygon"]
        color = roi["color"]
        cv2.polylines(frame, [poly], True, color, 2, cv2.LINE_AA)

        badge_text = f"{roi['name']}: {roi['count']} [{roi['level']}]"
        font_scale = 0.52
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_DUPLEX, font_scale, 1)

        bx = max(15, roi["centroid_x"] - tw // 2)
        by = max(th + 15, roi["top_y"] + 25)

        cv2.rectangle(frame, (bx - 6, by - th - 6), (bx + tw + 6, by + 6), (15, 15, 15), -1)
        cv2.rectangle(frame, (bx - 6, by - th - 6), (bx + tw + 6, by + 6), color, 1)
        cv2.putText(frame, badge_text, (bx, by), cv2.FONT_HERSHEY_DUPLEX, font_scale, color, 1, cv2.LINE_AA)


def draw_flow_lines(frame: np.ndarray, line_results: List[dict]):
    """
    Renders virtual counting lines (tripwires) with gate badges and crossing counts.
    """
    for line in line_results:
        p1 = line["p1"]
        p2 = line["p2"]
        line_color = (0, 220, 255)  # Bright cyan/yellow gate line

        # 1. Draw Gate Tripwire Line
        cv2.line(frame, p1, p2, line_color, 3, cv2.LINE_AA)
        cv2.circle(frame, p1, 6, line_color, -1, cv2.LINE_AA)
        cv2.circle(frame, p2, 6, line_color, -1, cv2.LINE_AA)

        # 2. Gate Badge in the Center of the Line
        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2

        badge_text = f"GATE [{line['name']}]: {line['in_label']}={line['in_count']} | {line['out_label']}={line['out_count']}"
        font_scale = 0.50
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_DUPLEX, font_scale, 1)

        bx = max(15, mid_x - tw // 2)
        by = max(th + 10, mid_y - 12)

        cv2.rectangle(frame, (bx - 8, by - th - 6), (bx + tw + 8, by + 6), (15, 15, 15), -1)
        cv2.rectangle(frame, (bx - 8, by - th - 6), (bx + tw + 8, by + 6), line_color, 2)
        cv2.putText(frame, badge_text, (bx, by), cv2.FONT_HERSHEY_DUPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_flow_vectors(frame: np.ndarray, track_vectors: List[dict]):
    """Renders small directional arrows on moving pedestrians indicating movement heading."""
    for vec in track_vectors:
        if vec.get("is_moving", False):
            foot = vec["foot"]
            tip = vec["arrow_tip"]
            cv2.arrowedLine(frame, foot, tip, (0, 255, 255), 2, tipLength=0.35)


def draw_phase4_hud(
    frame: np.ndarray,
    active_count: int,
    cumulative_count: int,
    fps: float,
    frame_idx: int,
    total_frames: int,
    tracker_name: str,
    model_name: str,
    imgsz: int,
    roi_results: List[dict],
    line_results: List[dict],
    flow_summary: dict,
    surge_info: dict
):
    """
    Renders Unified Phase 4 Telemetry HUD:
    - Active & Cumulative Headcount
    - Processing FPS & Frame Counter
    - Gate Crossing Totals (IN / OUT)
    - Dominant Flow Direction & Velocity
    - Surge / Dispersal Indicator
    - Per-ROI Status Breakdown
    """
    hud_x, hud_y = 20, 20
    hud_w = 460
    base_h = 175
    roi_item_h = 24
    hud_h = base_h + (len(roi_results) * roi_item_h)

    overlay = frame.copy()
    cv2.rectangle(overlay, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (18, 18, 18), -1)
    alpha = 0.84
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    # Surge border alert if active event
    border_color = (0, 0, 255) if surge_info.get("is_event", False) else (0, 200, 255)
    cv2.rectangle(frame, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), border_color, 2)

    # Line 1: Active & Cumulative Headcount
    cv2.putText(frame, f"Active: {active_count}", (hud_x + 18, hud_y + 34), cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Cumulative: {cumulative_count}", (hud_x + 225, hud_y + 34), cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 220, 0), 2, cv2.LINE_AA)

    # Line 2: FPS & Frame Counter
    total_str = f"{total_frames}" if total_frames > 0 else "Live"
    cv2.putText(frame, f"FPS: {fps:.1f}  |  Frame: {frame_idx}/{total_str}", (hud_x + 18, hud_y + 64), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # Line 3: Flow & Surge State
    dominant = flow_summary.get("dominant", "None")
    moving_cnt = flow_summary.get("total_moving", 0)
    cv2.putText(frame, f"Flow: {dominant} ({moving_cnt} moving)", (hud_x + 18, hud_y + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 255), 1, cv2.LINE_AA)

    surge_status = surge_info.get("status", "STABLE")
    surge_color = (0, 255, 0) if surge_status == "STABLE" else (0, 0, 255)
    cv2.putText(frame, f"Rate: {surge_status}", (hud_x + 240, hud_y + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.50, surge_color, 1, cv2.LINE_AA)

    # Line 4: Gate Crossings Summary
    gate_str = "Gates: "
    if line_results:
        g = line_results[0]
        gate_str += f"IN={g['in_count']} | OUT={g['out_count']} (Net: {g['net_flow']:+d})"
    else:
        gate_str += "None active"
    cv2.putText(frame, gate_str, (hud_x + 18, hud_y + 118), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    # Line 5: Tracker & Model Info
    cv2.putText(frame, f"Tracker: {tracker_name.upper()} | {model_name} @ {imgsz}px", (hud_x + 18, hud_y + 144), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 200, 200), 1, cv2.LINE_AA)

    # Divider Line
    div_y = hud_y + 156
    cv2.line(frame, (hud_x + 15, div_y), (hud_x + hud_w - 15, div_y), (70, 70, 70), 1)

    # Per-ROI Breakdown
    curr_y = div_y + 20
    for roi in roi_results:
        cv2.putText(frame, f"{roi['name']}:", (hud_x + 18, curr_y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 230, 230), 1, cv2.LINE_AA)
        status_str = f"{roi['count']:2d} [{roi['level']}]"
        cv2.putText(frame, status_str, (hud_x + 300, curr_y), cv2.FONT_HERSHEY_DUPLEX, 0.50, roi["color"], 1, cv2.LINE_AA)
        curr_y += roi_item_h


# --- Backward Compatibility Helpers for Earlier Phases ---

def draw_phase3_hud(frame, active_count, cumulative_count, fps, frame_idx, total_frames, tracker_name, model_name, imgsz, roi_results):
    draw_phase4_hud(frame, active_count, cumulative_count, fps, frame_idx, total_frames, tracker_name, model_name, imgsz, roi_results, [], {"dominant": "None", "total_moving": 0}, {"status": "STABLE", "is_event": False})

def draw_phase2_hud(frame, active_count, cumulative_count, fps, frame_idx, total_frames, tracker_name, model_name, imgsz):
    draw_phase3_hud(frame, active_count, cumulative_count, fps, frame_idx, total_frames, tracker_name, model_name, imgsz, roi_results=[])

def draw_detections(frame: np.ndarray, boxes: np.ndarray, scores: np.ndarray, color=(0, 255, 0)):
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{score:.2f}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        badge_y = max(y1 - 3, lh + 3)
        cv2.rectangle(frame, (x1, badge_y - lh - 2), (x1 + lw + 4, badge_y + 2), (0, 0, 0), -1)
        cv2.putText(frame, label, (x1 + 2, badge_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

def draw_hud(frame: np.ndarray, person_count: int, fps: float, frame_idx: int, total_frames: int, model_name: str, imgsz: int):
    hud_x, hud_y = 20, 20
    hud_w, hud_h = 360, 110
    overlay = frame.copy()
    cv2.rectangle(overlay, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (0, 200, 255), 1)

    cv2.putText(frame, f"People Detected: {person_count}", (hud_x + 15, hud_y + 35), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    total_str = f"{total_frames}" if total_frames > 0 else "Live"
    cv2.putText(frame, f"FPS: {fps:.1f}  |  Frame: {frame_idx}/{total_str}", (hud_x + 15, hud_y + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Model: {model_name} @ {imgsz}px", (hud_x + 15, hud_y + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# Phase 5: Incident Alert Rendering
# ─────────────────────────────────────────────────────────────────────────────

# Severity visual config: (BGR border color, BGR text color, BGR fill color)
_SEVERITY_STYLE = {
    "CRITICAL": ((0, 0, 255),   (255, 80,  80),  (60, 0, 0)),
    "WARNING":  ((0, 160, 255), (255, 200, 80),  (40, 25, 0)),
    "INFO":     ((200, 200, 0), (220, 220, 100), (20, 20, 0)),
}


def draw_alerts(
    frame: np.ndarray,
    active_alerts: list,
    roi_results: List[dict],
    frame_idx: int,
    max_ticker_items: int = 5,
):
    """
    Phase 5 alert renderer. Two visual layers:

    1. Flashing polygon borders on affected ROI zones (CRITICAL=fast, WARNING=slow).
    2. Right-side alert ticker panel — scrolling list of active incidents with
       severity color-coding and elapsed frame counters.

    Args:
        frame:             Frame to render onto (modified in-place).
        active_alerts:     List of Alert objects currently ACTIVE.
        roi_results:       ROI result dicts (for polygon lookup by zone name).
        frame_idx:         Current frame index (used for flash timing).
        max_ticker_items:  Max alerts shown in ticker at once.
    """
    if not active_alerts:
        return

    h, w = frame.shape[:2]

    # ── 1. Flashing Zone Borders ──────────────────────────────────────────
    # Build lookup of zone_name → polygon from roi_results
    zone_poly = {roi["name"]: roi["polygon"] for roi in roi_results}

    for alert in active_alerts:
        if alert.zone_name == "*" or alert.zone_name not in zone_poly:
            continue

        sev = alert.severity.value if hasattr(alert.severity, "value") else str(alert.severity)
        border_col, _, _ = _SEVERITY_STYLE.get(sev, _SEVERITY_STYLE["WARNING"])

        # Flash: CRITICAL blinks at 4 Hz (8 frames on/off), WARNING at 2 Hz
        blink_period = 8 if sev == "CRITICAL" else 16
        visible = (frame_idx % blink_period) < (blink_period // 2)

        if visible:
            poly = zone_poly[alert.zone_name]
            # Thick outer flashing border
            cv2.polylines(frame, [poly], True, border_col, 5, cv2.LINE_AA)
            # Glow inner ring (softer)
            cv2.polylines(frame, [poly], True,
                          tuple(min(255, c + 60) for c in border_col), 2, cv2.LINE_AA)

    # ── 2. Alert Ticker Panel (right side) ───────────────────────────────
    ticker_items = active_alerts[-max_ticker_items:]  # Most recent N

    item_h     = 52
    panel_w    = 480
    panel_h    = len(ticker_items) * item_h + 36
    panel_x    = w - panel_w - 14
    panel_y    = 14

    # Panel background
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x - 6, panel_y - 6),
                  (panel_x + panel_w + 6, panel_y + panel_h + 6), (12, 12, 12), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)

    # Panel header
    cv2.rectangle(frame, (panel_x - 6, panel_y - 6),
                  (panel_x + panel_w + 6, panel_y + 28), (30, 30, 80), -1)
    cv2.putText(frame, f"⚠  ACTIVE ALERTS  ({len(active_alerts)})",
                (panel_x + 4, panel_y + 16),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 220, 80), 1, cv2.LINE_AA)

    # Panel border
    cv2.rectangle(frame, (panel_x - 6, panel_y - 6),
                  (panel_x + panel_w + 6, panel_y + panel_h + 6), (180, 180, 0), 1)

    # Each alert row
    row_y = panel_y + 38
    for alert in ticker_items:
        sev = alert.severity.value if hasattr(alert.severity, "value") else str(alert.severity)
        border_col, text_col, fill_col = _SEVERITY_STYLE.get(sev, _SEVERITY_STYLE["WARNING"])

        atype = alert.alert_type.value if hasattr(alert.alert_type, "value") else str(alert.alert_type)
        elapsed = frame_idx - alert.trigger_frame

        # Row background tint
        cv2.rectangle(frame, (panel_x - 4, row_y - 2),
                      (panel_x + panel_w + 4, row_y + item_h - 4), fill_col, -1)
        cv2.rectangle(frame, (panel_x - 4, row_y - 2),
                      (panel_x + panel_w + 4, row_y + item_h - 4), border_col, 1)

        # Severity badge
        badge_label = sev[:4]
        cv2.putText(frame, badge_label, (panel_x + 4, row_y + 16),
                    cv2.FONT_HERSHEY_DUPLEX, 0.46, border_col, 1, cv2.LINE_AA)

        # Alert type + zone
        type_str = f"[{atype}] {alert.zone_name}"
        cv2.putText(frame, type_str, (panel_x + 52, row_y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, text_col, 1, cv2.LINE_AA)

        # Message (truncated to fit)
        msg = alert.message
        if len(msg) > 60:
            msg = msg[:57] + "..."
        cv2.putText(frame, msg, (panel_x + 4, row_y + 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)

        row_y += item_h

    # ── 3. Full-frame CRITICAL border flash ───────────────────────────────
    has_critical = any(
        (a.severity.value if hasattr(a.severity, "value") else str(a.severity)) == "CRITICAL"
        for a in active_alerts
    )
    if has_critical:
        blink_on = (frame_idx % 8) < 4
        if blink_on:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 220), 6)

