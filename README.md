# AI-Based Crowd Detection and Intelligence System

A modular, real-time computer vision system built for campus emergency monitoring, crowd intelligence, and density analysis.

---

## Current Status: Phase 4 — Movement & Crowd Flow Analytics

### Phase Objectives
* **Virtual Tripwires / Gate Counting Lines:** Bidirectional crossing detection with signed-distance hysteresis and debounce cooldowns.
* **Movement Vectors & Flow Directions:** Computes pedestrian velocities, headings (North, South, East, West), and directional arrows.
* **Spatial Accumulation Heatmap:** Dynamic 2D Gaussian density accumulation with temporal decay ($0.992$). Toggleable in real time (press `'h'`) and exported as a standalone high-resolution report image at end of run.
* **Surge / Dispersal Indicator:** Monitors rolling $\frac{\Delta N}{\Delta t}$ rate of change to flag sudden crowd formation or abrupt outflow.
* **Integrated HUD:** Displays Active/Cumulative counts, FPS, Gate IN/OUT counts, Dominant Flow direction, Surge state, and per-ROI breakdown.

---

### Project Structure
```
crowd_detection_phase1/
├── venv/                           # Python 3.12 environment (CUDA RTX 4050 accelerated)
├── input/
│   ├── crowd.mp4                   # 1080p concourse video (751 frames)
│   ├── mot20_01.mp4                # 1080p station benchmark video (429 frames)
│   └── mot20_02.mp4                # 1080p corridor benchmark video (500 frames)
├── config/
│   ├── default_rois.json           # Configurable polygon coordinates and thresholds
│   └── default_lines.json          # Configurable virtual counting tripwire gates
├── output/                         # Processed output videos and analytics
│   ├── crowd_phase4_flow.mp4       # Phase 4 flow analytics video
│   ├── crowd_phase4_heatmap.jpg    # Standalone cumulative spatial heatmap
│   ├── mot20_02_phase4_flow.mp4
│   └── mot20_02_phase4_heatmap.jpg
├── detector.py                     # Pure YOLO person detector (Phase 1)
├── tracker.py                      # Multi-Object Tracker (ByteTrack / BoT-SORT) (Phase 2)
├── roi_manager.py                  # ROIZone & CrowdDensityManager (Phase 3)
├── flow_analytics.py               # CountingLine, FlowAnalyzer, Heatmap, Surge (Phase 4)
├── visualizer.py                   # Multi-phase telemetry HUD, vectors, gates, heatmaps
├── main.py                         # Unified pipeline runner with full CLI controls
├── requirements.txt                # Dependencies
└── README.md                       # System documentation
```

---

### How to Run

1. **Activate Virtual Environment:**
   ```powershell
   .\venv\Scripts\activate
   ```

2. **Run Live Interactive Phase 4 Analytics (Default on `crowd.mp4`):**
   ```powershell
   python main.py
   ```
   * **`q` or `ESC`:** Quit playback cleanly.
   * **`h`:** Toggle live spatial heatmap overlay ON/OFF in real time!

3. **Run on MOT20 Benchmark Video:**
   ```powershell
   python main.py --input input/mot20_02.mp4
   ```

4. **Launch with Real-Time Heatmap Enabled from Start:**
   ```powershell
   python main.py --heatmap
   ```

5. **Headless Benchmark Mode (Fast):**
   ```powershell
   python main.py --no-show
   ```
