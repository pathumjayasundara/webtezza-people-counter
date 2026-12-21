# People Detection, Tracking & Bidirectional Counting

## Setup
Python 3.11 or 3.12. `pip install -r requirements.txt`, then `streamlit run app.py`.
`yolov8n.pt` downloads on first run. Dependencies are in `requirements.txt`; `packages.txt` holds Linux system libraries.

## Model and tracker
YOLOv8n (COCO, person class only) for CPU speed and low memory. ByteTrack with `persist=True`, confidence 0.25 (adjustable), `iou=0.50`, `imgsz=416` (320 to 640), `track_buffer=60` for occlusion (default yaml as fallback). yolov8s/m are optional and use more RAM.

## Counting logic
- Reference point: bottom-center `((x1+x2)/2, y2)`.
- Signed distance: `d = ((Bx-Ax)(Py-Ay) - (By-Ay)(Px-Ax)) / |AB|`. The division makes `d` pixels, so it compares correctly with the deadband.
- Deadband: `eps = max(8, hysteresis% × diagonal)`. A side is confirmed only when `|d| > eps`.
- A count is a change from one confirmed side to the other. Turning back before that counts nothing.
- Fast movement: crossing point interpolated with `alpha = d1/(d1-d2)`.
- Segment check: the crossing point's projection must be within -0.02 to 1.02.
- Cooldown: `max(5, int(fps × 0.3))` frames per track. The confirmed side is not updated during cooldown, so a real return is counted when cooldown ends, if the person is still visible.
- ID switches: a new ID inherits a track lost under 0.8 s ago within 12% of the diagonal.
- Lost tracks are pruned after `max(0.8 s, 60 frames)`, so an ID the tracker can still revive keeps its state.
- Reset: every run clears the predictor, callbacks and counters. The model is cached, and a lock makes concurrent users take turns.
- Simultaneous and opposite crossings are independent because state is per track.

## Known limitations and effect on counts
- Occlusion or cut-off feet moves the bottom of the box, which can miss or falsely add a crossing.
- A track first seen inside the deadband, or lost before clearing it, is not counted (undercount).
- ID inheritance can pick the wrong person in crowds (wrong direction or extra count).
- A long disappearance creates a new ID with no history (undercount).
- With a 0.25 threshold, ByteTrack gets few low-confidence boxes, so partly hidden people drop more often.
- Videos over 1280 px on the long side are downscaled.

## Test summary (fill in from your own runs)
| Clip | Expected IN / OUT (manual, frame by frame) | Actual IN / OUT | Time, FPS | Observations |
|---|---|---|---|---|
| 1: | / | / | | |
| 2: | / | / | | |

## AI tools and external code disclosure
- AI tools: Claude (rewrite into Streamlit, counting logic, documentation); add any others: ____
- External code and models: Ultralytics YOLOv8 and ByteTrack (AGPL-3.0), Streamlit, OpenCV, FFmpeg via imageio-ffmpeg.
- What I wrote, changed and verified myself: ____

Deployment: `DEPLOYMENT.md`. Live changes: `LIVE_VERIFICATION_CHEATSHEET.md`.
