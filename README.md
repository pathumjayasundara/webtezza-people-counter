![People Flow Counter: animated figures crossing a counting line](assets/banner.svg)

# 🚶 People Detection, Tracking & Bidirectional Counting

Counts people crossing a line **IN** and **OUT** in short videos, on free CPU hosting.

**[▶ Live app](https://webtezza-people-counter-4q3adhssp2by9xhojnwrt8.streamlit.app/)** · **[Source code](https://github.com/pathumjayasundara/webtezza-people-counter)**

## ✨ Features
- MP4 upload (up to 15 s, 25 MB) with clear errors for invalid files
- Annotated video: boxes, tracking IDs, foot points, counting line, IN arrow, live IN/OUT counts
- Line presets or custom coordinates, with a preview before running
- Crossing event log (CSV), annotated video download, performance report
- Fresh tracker and counters on every run

## ⚙️ How it works
```mermaid
flowchart LR
    A[MP4 upload] --> B[YOLOv8n<br/>person detection]
    B --> C[ByteTrack<br/>IDs]
    C --> D[Counting rules]
    D --> E[Annotated H.264 video<br/>+ event log]
```

## 🚀 Setup
Requires Python 3.11 or newer (the hosted app runs 3.14).
```
git clone https://github.com/pathumjayasundara/webtezza-people-counter
cd webtezza-people-counter
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
python test_counting.py     # counting rule tests
```
Model weights download on first run.

**How to use:** upload an MP4, choose a line preset or enter A and B as percentages of the frame, check the IN arrow in the preview (use **Flip IN direction** if needed), then press **Run counting**.

## 📦 Dependencies
| Package | Purpose |
|---|---|
| ultralytics, torch, torchvision (CPU) | YOLOv8 detection and ByteTrack |
| lap | Track assignment |
| opencv-python-headless, numpy | Video reading and drawing |
| imageio-ffmpeg | H.264 encoding for browser playback |
| streamlit, pandas, psutil | Web UI, event table, performance report |

`packages.txt` lists the Linux system libraries (`libgl1`, `libglib2.0-0`).

## 🧠 Model and tracker
| Choice | Setting | Reason |
|---|---|---|
| Detector | YOLOv8n, person class only | Fast and light on CPU (s and m are optional, using more RAM) |
| Tracker | ByteTrack, `track_buffer=60` | Low overhead; keeps lost IDs longer |
| Inference | confidence 0.25, IoU 0.50, image size 416 | Balance of speed and detection |

## 📏 Counting rules
1. **Foot point:** bottom-center of the box, `((x1+x2)/2, y2)`.
2. **Signed distance** to line A→B, in pixels: `d = ((Bx−Ax)(Py−Ay) − (By−Ay)(Px−Ax)) / |AB|`. The sign gives the side.
3. **Deadband:** a side counts only when `|d| > max(8, 1.5% of the frame diagonal)`.
4. **Confirmation:** the new side must hold for `max(3, int(fps×0.27))` sightings in a row.
5. **Segment check:** the crossing point, found with `alpha = d1/(d1−d2)`, must project within −0.02 to 1.02 of A-B.
6. **Cooldown:** `max(5, int(fps×0.3))` frames per person. A side change waits until it ends.
7. **Occlusion guard:** a box shorter than 75% of its usual height is ignored for up to about 1 s.
8. **ID switches:** a new ID inherits a track lost under 0.8 s ago within 4% of the diagonal.

Turning back before confirming the other side counts nothing. Entering and then leaving counts 1 IN and 1 OUT. State is kept per person, so simultaneous and opposite crossings are independent.

## 🧪 Test summary
Expected counts are manual counts made by watching each clip against the same line. Common settings: YOLOv8n, confidence 0.25.

| Clip | Expected IN / OUT | App IN / OUT | Settings | Run on |
|---|---|---|---|---|
| 1: crowded indoor walkway, 1280×720, ~10.6 s | __ / __ | 8 / 7 | image size 480, line 10,72 → 90,72 | Hosted app |
| 2: CCTV street scene, 1280×720, first 15 s | __ / __ | 4 / 1 | image size 416, line 10,60 → 90,60 | Local, 1 CPU core |

**Observations**
- Clip 1 is sensitive to settings. With image size 416, a line at 72% gave 7 / 6 and a line at 60% gave 4 / 1 (local runs).
- Clip 2 begins with a title card, so only part of the 15 s contains people.

**Failures found on clip 1 during development**

| Case | Effect on totals | Status |
|---|---|---|
| ID 12: box bottom dipped over the line | +1 false IN, +1 false OUT | Fixed by confirmation |
| ID 273: lower body hidden mid-track | +1 false OUT | Fixed by occlusion guard |
| ID 273: first seen with lower body hidden | +1 false IN | **Still open** |

## ⏱️ Performance and environment
| Item | Value (hosted app, clip 1, image size 480) |
|---|---|
| Processing time | 15.5 s for 310 frames (20 FPS) |
| Hosting | Streamlit Community Cloud, CPU inference |
| Environment | Linux x86_64, Python 3.14.11 |
| Host reported by the app | 16 CPU cores, 135.1 GB RAM (shared host, not all available to the app) |
| Peak process memory | 887 MB |

## ⚠️ Known limitations
- Crowds hide feet and fragment IDs, which can add or miss counts.
- People visible only briefly after crossing are missed, because confirmation needs several frames.
- A person first detected close to the line, or lost before confirming a side, may not be counted.
- ID inheritance can pick the wrong person when people are very close.
- A moving camera shifts the scene relative to the fixed line.
- Videos over 1280 px on the long side are downscaled.

## 📁 Project structure
```
app.py              UI and video processing
counting.py         counting rules (no OpenCV or YOLO imports)
test_counting.py    tests for the rules
DEPLOYMENT.md       hosting steps
assets/             README banner
requirements.txt    Python packages
packages.txt        system libraries
.streamlit/         upload limit and theme
```

## 🤝 AI tools and external code
- **AI:** Claude wrote the Streamlit code, counting module, tests and this documentation, adapting ideas from my earlier Flask/React project. It also analysed my test videos to find false counts.
- **External:** Ultralytics YOLOv8 and ByteTrack (AGPL-3.0), Streamlit, OpenCV, FFmpeg via imageio-ffmpeg.
- **My work:** deployed the app, ran the tests with different line and model settings, and provided the videos and event logs used for debugging.
