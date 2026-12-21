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

## 🚀 Quick start
```
pip install -r requirements.txt
streamlit run app.py
python test_counting.py     # counting rule tests
```
The hosted app runs Python 3.14. `packages.txt` lists the Linux system libraries. Model weights download on first run.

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
| Clip | Manual IN / OUT | App IN / OUT | Time, speed | Notes |
|---|---|---|---|---|
| 1: crowded walkway, 1280×720, ~10 s | _ / _ | 7 / 6 | 28.3 s, 11 FPS | Line 10,72 → 90,72 |
| 2: | _ / _ | _ / _ | | |

**Failures found on clip 1**

| Case | Effect on totals | Status |
|---|---|---|
| ID 12: box bottom dipped over the line | +1 false IN, +1 false OUT | Fixed by confirmation |
| ID 273: lower body hidden mid-track | +1 false OUT | Fixed by occlusion guard |
| ID 273: first seen with lower body hidden | +1 false IN | **Still open** |

Hosting: Streamlit Community Cloud, CPU inference, peak process memory about 0.75–1.3 GB across runs.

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
requirements.txt    Python packages
packages.txt        system libraries
.streamlit/         upload limit and theme
```

## 🤝 AI tools and external code
- **AI:** Claude wrote the Streamlit code, counting module, tests and this documentation, adapting ideas from my earlier Flask/React project. It also analysed my test videos to find false counts.
- **External:** Ultralytics YOLOv8 and ByteTrack (AGPL-3.0), Streamlit, OpenCV, FFmpeg via imageio-ffmpeg.
- **My work:** deployed the app, ran the tests with different line and model settings, and provided the videos and event logs used for debugging.
