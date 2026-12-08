"""
Streamlit UI for AI-Based Crowd Detection, Tracking & Incident Intelligence
Upload any unseen video and run real-time Phase 5 prediction.

Run with:
    venv\Scripts\streamlit.exe run app.py
"""

import os
import json
import time
import subprocess
import tempfile
import cv2
import imageio_ffmpeg
import streamlit as st

from tracker import PersonTracker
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
)

st.set_page_config(
    page_title="AI Crowd Intelligence — Unseen Video Predictor",
    page_icon="🎥",
    layout="wide",
)

st.title("🎥 AI Crowd Intelligence & Incident Prediction")
st.caption("Upload any unseen video to run YOLO11 + ByteTrack/BoT-SORT + Density ROIs + Flow Analytics + Incident Alerts.")

# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Model & Pipeline Settings")

    available_models = [m for m in ["yolo11s.pt", "yolo11n.pt", "yolo11m.pt"] if os.path.exists(m)]
    if not available_models:
        available_models = ["yolo11s.pt"]

    model_path = st.selectbox("Detection Model", available_models, index=0)
    tracker_name = st.selectbox("Tracker Algorithm", ["bytetrack", "botsort"], index=0)
    conf_thresh = st.slider("Confidence Threshold", 0.10, 0.70, 0.25, 0.05)
    imgsz = st.select_slider("Inference Resolution (px)", options=[640, 960, 1280], value=1280)

    st.divider()
    st.subheader("Analytics & Overlays")
    show_heatmap = st.checkbox("Real-Time Heatmap Overlay", value=False)
    enable_rois = st.checkbox("ROI Density Zones", value=True)
    enable_lines = st.checkbox("Virtual Counting Gates", value=True)
    enable_vectors = st.checkbox("Movement Velocity Vectors", value=True)
    enable_trails = st.checkbox("Foot Trails", value=True)
    enable_alerts = st.checkbox("Phase 5 Incident Alerts", value=True)
    live_preview = st.checkbox("Show Live Frame Preview", value=True)

# ---------------------------------------------------------------------------
# Video Input Selection
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload an unseen video (.mp4, .avi, .mov, .mkv)",
    type=["mp4", "avi", "mov", "mkv"],
)

os.makedirs("output", exist_ok=True)
os.makedirs(os.path.join("output", "ui_uploads"), exist_ok=True)


def run_prediction(video_path: str, base_name: str):
    """Run the full Phase 5 pipeline on the given video and stream progress to Streamlit."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error(f"Could not open video: {video_path}")
        return None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_video_path = os.path.join("output", f"{base_name}_phase5_alerts.mp4")
    heatmap_img_path = os.path.join("output", f"{base_name}_phase5_heatmap.jpg")
    alert_log_path = os.path.join("output", f"{base_name}_alerts.json")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video_path, fourcc, fps_src, (width, height))

    with st.status("Initializing AI models & analytics...", expanded=True) as status:
        tracker = PersonTracker(
            model_path=model_path,
            tracker_type=tracker_name,
            conf_thresh=conf_thresh,
            imgsz=imgsz,
        )
        roi_manager = (
            CrowdDensityManager(config_path="config/default_rois.json", video_filename=video_path)
            if enable_rois
            else None
        )
        flow_manager = CrowdFlowManager(
            frame_w=width,
            frame_h=height,
            config_path="config/default_lines.json",
            video_filename=video_path,
        )
        alert_manager = (
            AlertManager(
                config_path="config/default_alerts.json",
                video_filename=video_path,
                fps=fps_src,
            )
            if enable_alerts
            else None
        )
        status.update(label="Models loaded! Processing video frames...", state="running")

        progress_bar = st.progress(0)
        kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
        m_frame = kpi_col1.empty()
        m_active = kpi_col2.empty()
        m_unique = kpi_col3.empty()
        m_fps = kpi_col4.empty()

        preview_placeholder = st.empty()

        frame_idx = 0
        fps_smooth = 0.0
        peak_active = 0
        start_total = time.perf_counter()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                t_start = time.perf_counter()

                active_tracks = tracker.update(frame)
                t_infer = time.perf_counter() - t_start
                instant_fps = 1.0 / t_infer if t_infer > 0 else 0.0
                fps_smooth = instant_fps if fps_smooth == 0.0 else (0.90 * fps_smooth + 0.10 * instant_fps)

                active_count = len(active_tracks)
                peak_active = max(peak_active, active_count)
                cum_count = tracker.total_unique_count

                flow_data = flow_manager.update(active_tracks, frame_idx)
                roi_results = roi_manager.update(active_tracks) if roi_manager else []
                active_alerts = (
                    alert_manager.update(roi_results, flow_data, active_tracks, frame_idx)
                    if alert_manager
                    else []
                )

                if show_heatmap:
                    frame = flow_manager.heatmap.render_overlay(frame, alpha=0.38)
                if roi_manager:
                    draw_rois(frame, roi_results)
                if enable_lines and flow_data:
                    draw_flow_lines(frame, flow_data["lines"])
                if enable_vectors and flow_data:
                    draw_flow_vectors(frame, flow_data["vectors"])

                draw_tracks(frame, active_tracks, draw_trails=enable_trails)
                draw_phase4_hud(
                    frame=frame,
                    active_count=active_count,
                    cumulative_count=cum_count,
                    fps=fps_smooth,
                    frame_idx=frame_idx,
                    total_frames=total_frames,
                    tracker_name=tracker_name,
                    model_name=os.path.basename(model_path),
                    imgsz=imgsz,
                    roi_results=roi_results,
                    line_results=flow_data["lines"] if flow_data else [],
                    flow_summary=flow_data["flow"] if flow_data else {},
                    surge_info=flow_data["surge"] if flow_data else {},
                )
                if alert_manager:
                    draw_alerts(frame, active_alerts, roi_results, frame_idx)

                writer.write(frame)

                # Update UI every 10 frames (or on last frame)
                if frame_idx % 10 == 0 or (total_frames > 0 and frame_idx == total_frames):
                    if total_frames > 0:
                        progress_bar.progress(min(frame_idx / total_frames, 1.0))
                    m_frame.metric("Frame", f"{frame_idx}/{total_frames or '?'}")
                    m_active.metric("Active People", active_count)
                    m_unique.metric("Total Unique", cum_count)
                    m_fps.metric("Inference FPS", f"{fps_smooth:.1f}")

                    if live_preview:
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        preview_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)
        finally:
            cap.release()
            writer.release()
            flow_manager.heatmap.save_standalone(heatmap_img_path)
            if alert_manager:
                alert_manager.export_log(alert_log_path, fps=fps_src)

        # Re-encode to H.264 (yuv420p) so st.video plays directly in the browser
        if os.path.exists(out_video_path):
            status.update(label="Encoding video for browser playback...", state="running")
            h264_path = out_video_path.replace(".mp4", "_h264.mp4")
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                ffmpeg_exe, "-y", "-i", out_video_path,
                "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                "-preset", "fast", "-movflags", "+faststart",
                h264_path,
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode == 0 and os.path.exists(h264_path):
                os.replace(h264_path, out_video_path)

        elapsed = time.perf_counter() - start_total
        status.update(label=f"Completed {frame_idx} frames in {elapsed:.1f}s!", state="complete")

    return {
        "video_path": out_video_path,
        "heatmap_path": heatmap_img_path,
        "alert_log_path": alert_log_path if alert_manager else None,
        "frames": frame_idx,
        "elapsed": elapsed,
        "avg_fps": frame_idx / elapsed if elapsed > 0 else 0.0,
        "peak_active": peak_active,
        "total_unique": cum_count,
        "alert_count": len(alert_manager.alert_history) if alert_manager else 0,
    }


if uploaded_file is not None:
    save_path = os.path.join("output", "ui_uploads", uploaded_file.name)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.info(f"Ready to process: **{uploaded_file.name}** ({uploaded_file.size / (1024*1024):.2f} MB)")

    if st.button("🚀 Run Crowd Prediction", type="primary"):
        base_name = os.path.splitext(uploaded_file.name)[0]
        results = run_prediction(save_path, base_name)

        if results:
            st.success("Prediction complete!")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Unique People", results["total_unique"])
            c2.metric("Peak Active Crowd", results["peak_active"])
            c3.metric("Overall FPS", f"{results['avg_fps']:.1f}")
            c4.metric("Incidents Fired", results["alert_count"])

            tab1, tab2, tab3 = st.tabs(["🎬 Annotated Video", "🔥 Cumulative Heatmap", "🚨 Incident Alert Log"])

            with tab1:
                if os.path.exists(results["video_path"]):
                    with open(results["video_path"], "rb") as vf:
                        video_bytes = vf.read()
                    st.video(video_bytes)
                    st.download_button(
                        "Download Annotated Video",
                        data=video_bytes,
                        file_name=os.path.basename(results["video_path"]),
                        mime="video/mp4",
                    )

            with tab2:
                if os.path.exists(results["heatmap_path"]):
                    st.image(results["heatmap_path"], caption="Cumulative Spatial Density Heatmap", use_container_width=True)
                    with open(results["heatmap_path"], "rb") as hf:
                        st.download_button(
                            "Download Heatmap Image",
                            data=hf.read(),
                            file_name=os.path.basename(results["heatmap_path"]),
                            mime="image/jpeg",
                        )

            with tab3:
                if results["alert_log_path"] and os.path.exists(results["alert_log_path"]):
                    with open(results["alert_log_path"], "r", encoding="utf-8") as af:
                        alert_data = json.load(af)
                    if alert_data:
                        st.dataframe(alert_data, use_container_width=True)
                    else:
                        st.info("No incident alerts were triggered during this video.")
                    st.download_button(
                        "Download Alert Log (JSON)",
                        data=json.dumps(alert_data, indent=2),
                        file_name=os.path.basename(results["alert_log_path"]),
                        mime="application/json",
                    )
                else:
                    st.info("Alert system was disabled for this run.")
