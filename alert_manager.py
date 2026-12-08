"""
Phase 5: Crowd Intelligence & Configurable Incident Alerts Module
AI-Based Crowd Detection and Intelligence System

Alert Architecture:
------------------
1. AlertRule  — Static configuration: type, zone, thresholds, severity, cooldown.
2. Alert      — Live incident instance: rule, severity, frame, message, state machine.
3. AlertManager — Evaluates ROI results + gate results + surge info each frame,
                   manages alert lifecycle (ACTIVE → ACKNOWLEDGED → RESOLVED),
                   exports JSON log at end of session.

Alert Types Supported:
  - OVERCROWDING   : ROI count exceeds HIGH threshold for sustained N frames
  - DWELL_TIME     : Individual track stationary in an ROI for > T seconds
  - GATE_IMBALANCE : IN/OUT ratio or absolute net-flow exceeds threshold
  - SURGE          : SurgeDetector reports rapid population inflow/outflow event
"""

import json
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional, Tuple


# ─────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────

class AlertType(str, Enum):
    OVERCROWDING   = "OVERCROWDING"
    DWELL_TIME     = "DWELL_TIME"
    GATE_IMBALANCE = "GATE_IMBALANCE"
    SURGE          = "SURGE"


class Severity(str, Enum):
    INFO     = "INFO"
    WARNING  = "WARNING"
    CRITICAL = "CRITICAL"


class AlertState(str, Enum):
    ACTIVE       = "ACTIVE"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    RESOLVED     = "RESOLVED"


# ─────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────

@dataclass
class AlertRule:
    """Immutable configuration for a single alert condition."""
    alert_type:     AlertType
    zone_name:      str          # ROI zone name or gate name ("*" = global)
    severity:       Severity
    # Type-specific thresholds
    sustained_frames: int  = 30  # OVERCROWDING: frames zone must stay HIGH
    dwell_seconds:    float= 10.0 # DWELL_TIME: seconds before triggering
    net_flow_thresh:  int  = 20   # GATE_IMBALANCE: absolute net-flow threshold
    cooldown_frames:  int  = 150  # Frames before the same rule can fire again
    enabled:          bool = True


@dataclass
class Alert:
    """A live incident instance with full lifecycle tracking."""
    rule:         AlertRule
    severity:     Severity
    alert_type:   AlertType
    zone_name:    str
    trigger_frame: int
    trigger_time:  float    # wall-clock time (time.time())
    message:      str
    state:        AlertState = AlertState.ACTIVE
    resolve_frame: Optional[int] = None
    count:        int = 0   # Snapshot value at trigger time

    def to_log_dict(self, fps: float = 25.0) -> dict:
        """Serializes alert to a JSON-compatible dict for log export."""
        return {
            "alert_type":    self.alert_type.value,
            "severity":      self.severity.value,
            "zone":          self.zone_name,
            "trigger_frame": self.trigger_frame,
            "trigger_time_s": round(self.trigger_frame / max(fps, 1.0), 2),
            "resolve_frame": self.resolve_frame,
            "state":         self.state.value,
            "count":         self.count,
            "message":       self.message,
        }


# ─────────────────────────────────────────────
# Alert Manager
# ─────────────────────────────────────────────

class AlertManager:
    """
    Evaluates crowd state each frame and manages alert lifecycle.

    Feed each frame with:
        alert_manager.update(roi_results, flow_data, active_tracks, frame_idx)

    At end of session:
        alert_manager.export_log(output_path, fps)
    """

    def __init__(self, config_path: Optional[str] = None, video_filename: Optional[str] = None, fps: float = 25.0):
        self.fps = fps
        self.rules: List[AlertRule] = []
        self.active_alerts: List[Alert] = []      # Currently ACTIVE alerts
        self.alert_history: List[Alert] = []      # All alerts ever fired (for log export)

        # State for sustained/dwell tracking
        self._overc_frame_counts: Dict[str, int] = defaultdict(int)  # zone_name → consecutive HIGH frames
        self._last_fired_frame: Dict[str, int]   = {}                # rule_key → last trigger frame
        self._dwell_entry_frame: Dict[Tuple[int,str], int] = {}      # (track_id, zone_name) → entry frame

        self._load_rules(config_path, video_filename)

    # ── Configuration Loading ────────────────────────────────────────────

    def _load_rules(self, config_path: Optional[str], video_filename: Optional[str]):
        """Loads alert rules from JSON config, falling back to sensible defaults."""
        default_file = os.path.join(os.path.dirname(__file__), "config", "default_alerts.json")
        cfg_to_use = config_path if (config_path and os.path.exists(config_path)) else default_file

        if os.path.exists(cfg_to_use):
            try:
                with open(cfg_to_use, "r") as f:
                    data = json.load(f)

                key = os.path.basename(video_filename) if video_filename else None
                if key and key in data:
                    rule_list = data[key]
                elif "crowd.mp4" in data:
                    rule_list = data["crowd.mp4"]
                else:
                    rule_list = list(data.values())[0]

                for item in rule_list:
                    if not item.get("enabled", True):
                        continue
                    rule = AlertRule(
                        alert_type       = AlertType(item["alert_type"]),
                        zone_name        = item.get("zone_name", "*"),
                        severity         = Severity(item.get("severity", "WARNING")),
                        sustained_frames = int(item.get("sustained_frames", 30)),
                        dwell_seconds    = float(item.get("dwell_seconds", 10.0)),
                        net_flow_thresh  = int(item.get("net_flow_thresh", 20)),
                        cooldown_frames  = int(item.get("cooldown_frames", 150)),
                        enabled          = True,
                    )
                    self.rules.append(rule)
                print(f"[AlertManager] Loaded {len(self.rules)} alert rules from '{cfg_to_use}'.")
                return
            except Exception as e:
                print(f"[Warning] Failed to load alert config: {e}. Using defaults.")

        # Hard-coded defaults
        self._apply_default_rules()

    def _apply_default_rules(self):
        """Applies universal fallback alert rules."""
        self.rules = [
            AlertRule(AlertType.OVERCROWDING,   "*",              Severity.CRITICAL, sustained_frames=25, cooldown_frames=200),
            AlertRule(AlertType.SURGE,          "*",              Severity.WARNING,  cooldown_frames=120),
            AlertRule(AlertType.GATE_IMBALANCE, "Concourse Gate", Severity.INFO,    net_flow_thresh=15, cooldown_frames=300),
        ]
        print(f"[AlertManager] Using {len(self.rules)} default alert rules.")

    # ── Main Update ──────────────────────────────────────────────────────

    def update(
        self,
        roi_results:   List[dict],
        flow_data:     dict,
        active_tracks: List[dict],
        frame_idx:     int,
    ) -> List[Alert]:
        """
        Evaluates all rules for the current frame.

        Args:
            roi_results:   List of zone dicts returned by CrowdDensityManager.update()
            flow_data:     Dict returned by CrowdFlowManager.update() — keys: lines, surge, flow, vectors
            active_tracks: List of track dicts (id, foot, trail, box)
            frame_idx:     Current frame index (1-based)

        Returns:
            List of currently ACTIVE alerts (for this frame's rendering).
        """
        surge_info  = flow_data.get("surge", {}) if flow_data else {}
        line_results = flow_data.get("lines", []) if flow_data else []

        for rule in self.rules:
            if rule.alert_type == AlertType.OVERCROWDING:
                self._check_overcrowding(rule, roi_results, frame_idx)
            elif rule.alert_type == AlertType.SURGE:
                self._check_surge(rule, surge_info, len(active_tracks), frame_idx)
            elif rule.alert_type == AlertType.GATE_IMBALANCE:
                self._check_gate_imbalance(rule, line_results, frame_idx)
            elif rule.alert_type == AlertType.DWELL_TIME:
                self._check_dwell_time(rule, roi_results, active_tracks, frame_idx)

        # Auto-resolve ACTIVE alerts whose condition is no longer true
        self._resolve_stale_alerts(roi_results, surge_info, line_results, frame_idx)

        return [a for a in self.active_alerts if a.state == AlertState.ACTIVE]

    # ── Rule Checkers ────────────────────────────────────────────────────

    def _check_overcrowding(self, rule: AlertRule, roi_results: List[dict], frame_idx: int):
        for roi in roi_results:
            zone = roi["name"]
            if rule.zone_name != "*" and rule.zone_name != zone:
                continue

            if roi["level"] == "HIGH":
                self._overc_frame_counts[zone] += 1
            else:
                self._overc_frame_counts[zone] = 0

            if self._overc_frame_counts[zone] >= rule.sustained_frames:
                rule_key = f"OVERCROWDING:{zone}"
                if self._on_cooldown(rule_key, rule.cooldown_frames, frame_idx):
                    continue
                # Don't re-fire if already an active alert for this zone
                if any(a.state == AlertState.ACTIVE and a.zone_name == zone and a.alert_type == AlertType.OVERCROWDING
                       for a in self.active_alerts):
                    continue
                msg = f"OVERCROWDING in '{zone}': {roi['count']} people (>{roi['count']} sustained {self._overc_frame_counts[zone]} frames)"
                self._fire_alert(rule, AlertType.OVERCROWDING, zone, frame_idx, roi["count"], msg)

    def _check_surge(self, rule: AlertRule, surge_info: dict, total_count: int, frame_idx: int):
        if not surge_info.get("is_event", False):
            return
        rule_key = "SURGE:*"
        if self._on_cooldown(rule_key, rule.cooldown_frames, frame_idx):
            return
        if any(a.state == AlertState.ACTIVE and a.alert_type == AlertType.SURGE for a in self.active_alerts):
            return
        status = surge_info.get("status", "EVENT")
        delta  = surge_info.get("delta", 0)
        msg = f"CROWD {status}: Δ{delta:+d} people in last {30} frames (total active: {total_count})"
        self._fire_alert(rule, AlertType.SURGE, "*", frame_idx, total_count, msg)

    def _check_gate_imbalance(self, rule: AlertRule, line_results: List[dict], frame_idx: int):
        for line in line_results:
            zone = line["name"]
            if rule.zone_name != "*" and rule.zone_name != zone:
                continue
            net = abs(line.get("net_flow", 0))
            if net < rule.net_flow_thresh:
                continue
            rule_key = f"GATE_IMBALANCE:{zone}"
            if self._on_cooldown(rule_key, rule.cooldown_frames, frame_idx):
                continue
            if any(a.state == AlertState.ACTIVE and a.zone_name == zone and a.alert_type == AlertType.GATE_IMBALANCE
                   for a in self.active_alerts):
                continue
            msg = (f"GATE IMBALANCE at '{zone}': "
                   f"IN={line['in_count']} {line['in_label']} / OUT={line['out_count']} {line['out_label']} "
                   f"(Net: {line['net_flow']:+d})")
            self._fire_alert(rule, AlertType.GATE_IMBALANCE, zone, frame_idx, net, msg)

    def _check_dwell_time(self, rule: AlertRule, roi_results: List[dict], active_tracks: List[dict], frame_idx: int):
        """Alerts when a specific person stays inside an ROI for > dwell_seconds."""
        dwell_frames = int(rule.dwell_seconds * self.fps)

        # Build set of active track IDs per zone
        zone_ids: Dict[str, set] = defaultdict(set)
        for roi in roi_results:
            zone = roi["name"]
            if rule.zone_name != "*" and rule.zone_name != zone:
                continue
            for tid in roi.get("ids", []):
                zone_ids[zone].add(tid)

        # Update dwell entry frames
        current_keys = set()
        for zone, ids in zone_ids.items():
            for tid in ids:
                key = (tid, zone)
                current_keys.add(key)
                if key not in self._dwell_entry_frame:
                    self._dwell_entry_frame[key] = frame_idx

        # Remove stale dwell entries
        stale = [k for k in self._dwell_entry_frame if k not in current_keys]
        for k in stale:
            del self._dwell_entry_frame[k]

        # Check dwellers
        for (tid, zone), entry_frame in list(self._dwell_entry_frame.items()):
            elapsed_frames = frame_idx - entry_frame
            if elapsed_frames >= dwell_frames:
                rule_key = f"DWELL_TIME:{zone}:{tid}"
                # Use the per-person cooldown — only fire once per cooldown window
                if self._on_cooldown(rule_key, rule.cooldown_frames, frame_idx):
                    continue
                # Don't fire if already an active dwell alert for this person-zone
                if any(a.state == AlertState.ACTIVE and a.alert_type == AlertType.DWELL_TIME
                       and a.zone_name == zone and a.count == tid
                       for a in self.active_alerts):
                    # Still mark cooldown so we don't keep re-checking
                    self._last_fired_frame[rule_key] = frame_idx
                    continue
                elapsed_s = elapsed_frames / max(self.fps, 1.0)
                msg = f"DWELL: Track ID {tid} stationary in '{zone}' for {elapsed_s:.0f}s"
                self._fire_alert(rule, AlertType.DWELL_TIME, zone, frame_idx, tid, msg)

    # ── Lifecycle Helpers ────────────────────────────────────────────────

    def _fire_alert(self, rule: AlertRule, alert_type: AlertType, zone: str, frame_idx: int, count, msg: str):
        """Creates and registers a new ACTIVE alert."""
        alert = Alert(
            rule          = rule,
            severity      = rule.severity,
            alert_type    = alert_type,
            zone_name     = zone,
            trigger_frame = frame_idx,
            trigger_time  = time.time(),
            message       = msg,
            state         = AlertState.ACTIVE,
            count         = count,
        )
        self.active_alerts.append(alert)
        self.alert_history.append(alert)
        rule_key = f"{alert_type.value}:{zone}"
        self._last_fired_frame[rule_key] = frame_idx
        sev_tag = {"INFO": "ℹ", "WARNING": "⚠", "CRITICAL": "🔴"}.get(rule.severity.value, "!")
        print(f"[ALERT] {sev_tag} [{rule.severity.value}] Frame {frame_idx}: {msg}")

    def _on_cooldown(self, rule_key: str, cooldown_frames: int, frame_idx: int) -> bool:
        """Returns True if this rule key was fired within the cooldown window."""
        last = self._last_fired_frame.get(rule_key, -99999)
        return (frame_idx - last) < cooldown_frames

    def _resolve_stale_alerts(self, roi_results: List[dict], surge_info: dict, line_results: List[dict], frame_idx: int):
        """Resolves ACTIVE alerts whose triggering condition has cleared."""
        roi_levels = {roi["name"]: roi["level"] for roi in roi_results}

        for alert in self.active_alerts:
            if alert.state != AlertState.ACTIVE:
                continue
            should_resolve = False

            if alert.alert_type == AlertType.OVERCROWDING:
                level = roi_levels.get(alert.zone_name, "LOW")
                if level != "HIGH":
                    should_resolve = True

            elif alert.alert_type == AlertType.SURGE:
                if not surge_info.get("is_event", False):
                    should_resolve = True

            elif alert.alert_type == AlertType.GATE_IMBALANCE:
                # Gate imbalance resolves after cooldown period (it's a one-time event)
                if (frame_idx - alert.trigger_frame) > alert.rule.cooldown_frames:
                    should_resolve = True

            elif alert.alert_type == AlertType.DWELL_TIME:
                # Auto-resolve when person leaves the zone (dwell entry removed)
                if (frame_idx - alert.trigger_frame) > alert.rule.cooldown_frames:
                    should_resolve = True

            if should_resolve:
                alert.state = AlertState.RESOLVED
                alert.resolve_frame = frame_idx

        # Prune resolved alerts from active list
        self.active_alerts = [a for a in self.active_alerts if a.state != AlertState.RESOLVED]

    # ── Summary & Export ─────────────────────────────────────────────────

    def get_active_alerts(self) -> List[Alert]:
        """Returns only currently ACTIVE alerts."""
        return [a for a in self.active_alerts if a.state == AlertState.ACTIVE]

    def export_log(self, output_path: str, fps: float = 25.0):
        """Writes full alert history to a JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        log_data = {
            "total_alerts": len(self.alert_history),
            "alerts": [a.to_log_dict(fps) for a in self.alert_history]
        }
        with open(output_path, "w") as f:
            json.dump(log_data, f, indent=2)
        print(f"[AlertManager] Alert log saved → {output_path} ({len(self.alert_history)} events)")

    def print_summary(self):
        """Prints a console summary of all fired alerts."""
        print(f"\n{'─'*60}")
        print(f" ALERT SUMMARY: {len(self.alert_history)} total incidents")
        print(f"{'─'*60}")
        counts = defaultdict(int)
        for a in self.alert_history:
            counts[(a.severity.value, a.alert_type.value)] += 1
        for (sev, atype), cnt in sorted(counts.items()):
            print(f"  [{sev}] {atype}: {cnt} incident(s)")
        print(f"{'─'*60}")
