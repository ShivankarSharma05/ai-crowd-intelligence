"""
Phase 5: Crowd Intelligence & Configurable Incident Alerts Pipeline
AI-Based Crowd Detection and Intelligence System

Usage:
    python main.py
    python main.py --input input/crowd.mp4
    python main.py --input input/mot20_02.mp4
    python main.py --heatmap   # Render real-time spatial heatmap overlay
    python main.py --tracker botsort
    python main.py --no-alerts # Disable Phase 5 alert system
"""

import os
import sys
import time
import argparse
import cv2

from tracker import PersonTracker
from detector import PersonDetector
from roi_manager import CrowdDensityManager
from flow_analytics import CrowdFlowManager
from alert_manager import AlertManager
from visualizer import (
    draw_tracks,
    draw_rois,
    draw_flow_lines,
    draw_flow_vectors,
    draw_phase4_hud,
    draw_alerts,
    draw_detections,
    draw_hud
)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Phase 4: Movement and Crowd Flow Analytics")
    parser.add_argument("--input", type=str, default="input/crowd.mp4", help="Path to input video file")
    parser.add_argument("--model", type=str, default="yolo11s.pt", help="Path to YOLO weights")
    parser.add_argument("--tracker", type=str, choices=["bytetrack", "botsort"], default="bytetrack", help="Tracker algorithm")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference resolution")
    parser.add_argument("--trail-len", type=int, default=30, help="Movement trajectory history length")
    parser.add_argument("--roi-config", type=str, default=None, help="Custom ROI JSON config")
    parser.add_argument("--lines-config", type=str, default=None, help="Custom Counting Lines JSON config")
    parser.add_argument("--heatmap", action="store_true", help="Overlay real-time spatial heatmap onto video")
    parser.add_argument("--no-roi", action="store_true", help="Disable ROI density zones")
    parser.add_argument("--no-lines", action="store_true", help="Disable virtual gate counting lines")
    parser.add_argument("--no-vectors", action="store_true", help="Disable movement velocity direction arrows")
    parser.add_argument("--no-trail", action="store_true", help="Disable trajectory trails")
    parser.add_argument("--detection-only", action="store_true", help="Run Phase 1 pure detection mode")
    parser.add_argument("--output", type=str, default=None, help="Output video path")
    parser.add_argument("--no-show", action="store_true", help="Run in headless benchmark mode without GUI window")
    parser.add_argument("--no-alerts", action="store_true", help="Disable Phase 5 alert system")
    parser.add_argument("--alerts-config", type=str, default=None, help="Custom alert rules JSON config path")
    return parser.parse_args()


def main():
    args = parse_arguments()

    if not os.path.exists(args.input):
        print(f"[Error] Input video file not found at: {args.input}")
        sys.exit(1)

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"[Error] Failed to open video: {args.input}")
        sys.exit(1)

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS)
    if fps_src <= 0 or fps_src > 120:
        fps_src = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    mode_title = "CROWD INTELLIGENCE & INCIDENT ALERTS"
    if args.detection_only:
        mode_title = "DETECTION ONLY"

    print("=" * 70)
    print(f"AI CROWD INTELLIGENCE — PHASE 5: {mode_title}")
    print("=" * 70)
    print(f" Input Video         : {args.input}")
    print(f" Video Resolution    : {frame_width} x {frame_height}")
    print(f" Source Video FPS    : {fps_src:.1f}")
    print(f" Total Frame Count   : {total_frames}")
    print(f" Model Weights       : {args.model}")
    print(f" Inference Size      : {args.imgsz}px")
    print(f" Confidence Thresh   : {args.conf}")
    if not args.detection_only:
        print(f" Tracker Algorithm   : {args.tracker.upper()}")
        print(f" Real-Time Heatmap   : {'ON' if args.heatmap else 'OFF (Press \"h\" to toggle)'}")
        print(f" Alert System        : {'DISABLED' if args.no_alerts else 'ENABLED (Phase 5)'}")
    print("=" * 70)

    # Output file paths
    os.makedirs("output", exist_ok=True)
    base_name = os.path.splitext(os.path.basename(args.input))[0]
    if args.output is None:
        if args.detection_only:
            output_path = os.path.join("output", f"{base_name}_phase1_detect.mp4")
        else:
            output_path = os.path.join("output", f"{base_name}_phase5_alerts.mp4")
    else:
        output_path = args.output
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    heatmap_img_path = os.path.join("output", f"{base_name}_phase5_heatmap.jpg")
    alert_log_path   = os.path.join("output", f"{base_name}_alerts.json")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps_src, (frame_width, frame_height))
    print(f" Output Video Path   : {output_path}")

    # Initialize components
    if args.detection_only:
        detector = PersonDetector(model_path=args.model, conf_thresh=args.conf, imgsz=args.imgsz)
        tracker = None
        roi_manager = None
        flow_manager = None
        alert_manager = None
    else:
        detector = None
        tracker = PersonTracker(
            model_path=args.model,
            tracker_type=args.tracker,
            conf_thresh=args.conf,
            imgsz=args.imgsz,
            trail_len=args.trail_len
        )
        roi_manager = CrowdDensityManager(
            config_path=args.roi_config,
            video_filename=args.input
        ) if not args.no_roi else None

        flow_manager = CrowdFlowManager(
            frame_w=frame_width,
            frame_h=frame_height,
            config_path=args.lines_config,
            video_filename=args.input
        )

        alert_manager = AlertManager(
            config_path=args.alerts_config,
            video_filename=args.input,
            fps=fps_src
        ) if not args.no_alerts else None

    # Interactive GUI setup
    window_name = f"Crowd Intelligence - Phase 5 ({args.tracker.upper()}) ['q'=Quit, 'h'=Heatmap]"
    if not args.no_show:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

    show_heatmap = args.heatmap
    frame_idx = 0
    fps_smooth = 0.0
    start_total_time = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("\n[Info] End of video stream reached.")
                break

            frame_idx += 1
            t_start = time.perf_counter()

            if args.detection_only:
                boxes, scores = detector.detect(frame)
                t_infer = time.perf_counter() - t_start
                instant_fps = 1.0 / t_infer if t_infer > 0 else 0.0
                active_count = len(boxes)
                cum_count = active_count

                draw_detections(frame, boxes, scores, color=(0, 255, 0))
                draw_hud(frame, active_count, fps_smooth, frame_idx, total_frames, os.path.basename(args.model), args.imgsz)
                flow_data = None
                roi_results = []
            else:
                active_tracks = tracker.update(frame)
                t_infer = time.perf_counter() - t_start
                instant_fps = 1.0 / t_infer if t_infer > 0 else 0.0
                active_count = len(active_tracks)
                cum_count = tracker.total_unique_count

                # Update Flow Analytics
                flow_data = flow_manager.update(active_tracks, frame_idx)

                # Update ROIs
                roi_results = roi_manager.update(active_tracks) if roi_manager else []

                # Phase 5: Evaluate Alert Rules
                active_alerts = []
                if alert_manager:
                    active_alerts = alert_manager.update(roi_results, flow_data, active_tracks, frame_idx)

                # Optional Real-Time Heatmap Blend
                if show_heatmap:
                    frame = flow_manager.heatmap.render_overlay(frame, alpha=0.38)

                # 1. Render ROIs
                if roi_manager:
                    draw_rois(frame, roi_results)

                # 2. Render Virtual Gate Counting Lines
                if not args.no_lines and flow_data:
                    draw_flow_lines(frame, flow_data["lines"])

                # 3. Render Movement Velocity Vectors
                if not args.no_vectors and flow_data:
                    draw_flow_vectors(frame, flow_data["vectors"])

                # 4. Render Tracks and Foot Trails
                draw_tracks(frame, active_tracks, draw_trails=(not args.no_trail))

                # 5. Render Unified Phase 4 Telemetry HUD
                draw_phase4_hud(
                    frame=frame,
                    active_count=active_count,
                    cumulative_count=cum_count,
                    fps=fps_smooth,
                    frame_idx=frame_idx,
                    total_frames=total_frames,
                    tracker_name=args.tracker,
                    model_name=os.path.basename(args.model),
                    imgsz=args.imgsz,
                    roi_results=roi_results,
                    line_results=flow_data["lines"] if flow_data else [],
                    flow_summary=flow_data["flow"] if flow_data else {},
                    surge_info=flow_data["surge"] if flow_data else {}
                )

                # 6. Phase 5: Render Alert Overlays (flashing borders + ticker)
                if active_alerts:
                    draw_alerts(frame, active_alerts, roi_results, frame_idx)


            # Smooth FPS using Exponential Moving Average
            if fps_smooth == 0.0:
                fps_smooth = instant_fps
            else:
                fps_smooth = 0.90 * fps_smooth + 0.10 * instant_fps

            # Write frame to video
            writer.write(frame)

            # Interactive Display
            if not args.no_show:
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    print("\n[Info] User pressed 'q'. Exiting gracefully...")
                    break
                elif key == ord('h'):
                    show_heatmap = not show_heatmap
                    print(f"[Info] Heatmap overlay toggled: {'ON' if show_heatmap else 'OFF'}")

            # Console log every 50 frames
            if frame_idx % 50 == 0 or frame_idx == total_frames:
                gate_str = ""
                if flow_data and flow_data["lines"]:
                    g = flow_data["lines"][0]
                    gate_str = f" | {g['name']}: IN={g['in_count']} OUT={g['out_count']}"
                dom_str = f" | Flow: {flow_data['flow']['dominant']}" if flow_data else ""
                print(f"[Analytics] Frame {frame_idx:4d}/{total_frames} | Active: {active_count:3d} | Cum: {cum_count:3d}{gate_str}{dom_str} | FPS: {fps_smooth:4.1f}")

    except KeyboardInterrupt:
        print("\n[Info] Interrupted by user (Ctrl+C). Cleaning up...")

    finally:
        cap.release()
        writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

        # Save standalone cumulative heatmap image
        if flow_manager:
            flow_manager.heatmap.save_standalone(heatmap_img_path)

        # Export alert log JSON
        if alert_manager:
            alert_manager.export_log(alert_log_path, fps=fps_src)
            alert_manager.print_summary()

        elapsed_total = time.perf_counter() - start_total_time
        avg_fps = frame_idx / elapsed_total if elapsed_total > 0 else 0.0

        print("\n" + "=" * 70)
        print("PHASE 5 CROWD INTELLIGENCE & INCIDENT ALERTS — EXECUTION SUMMARY")
        print("=" * 70)
        print(f" Frames Processed        : {frame_idx} / {total_frames}")
        print(f" Total Execution Time    : {elapsed_total:.2f} seconds")
        print(f" Overall Processing FPS  : {avg_fps:.1f}")
        if not args.detection_only:
            print(f" Active People at End    : {active_count}")
            print(f" Total Unique People     : {cum_count}")
            if flow_manager:
                print("-" * 70)
                print(" VIRTUAL GATE CROSSINGS:")
                for line in flow_manager.lines:
                    print(f"  • {line.name:<24}: {line.in_label}={line.in_count} | {line.out_label}={line.out_count} (Net: {line.in_count - line.out_count:+d})")
                print("-" * 70)
                print(" DIRECTIONAL FLOW DISTRIBUTION:")
                for h_name, h_cnt in flow_data["flow"]["counts"].items():
                    print(f"  • {h_name:<14}: {h_cnt} people")
                print(f"  • Dominant Direction: {flow_data['flow']['dominant']}")
            if roi_manager:
                print("-" * 70)
                print(" ROI DENSITY SUMMARY:")
                for z_stat in roi_manager.get_summary():
                    print(f"  • {z_stat['name']:<24}: Peak = {z_stat['peak_count']:2d} | Final = {z_stat['current_count']:2d}")
            if alert_manager:
                print("-" * 70)
                print(f" ALERT INCIDENTS FIRED   : {len(alert_manager.alert_history)}")
                print(f" Alert Log Path          : {alert_log_path}")
        print("-" * 70)
        print(f" Output Video Location   : {output_path}")
        print(f" Standalone Heatmap Path : {heatmap_img_path}")
        if os.path.exists(output_path):
            file_mb = os.path.getsize(output_path) / (1024 * 1024)
            print(f" Output Video File Size  : {file_mb:.2f} MB")
        print("=" * 70)


if __name__ == "__main__":
    main()