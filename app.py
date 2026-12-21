"""People detection, tracking and bidirectional line counting (Streamlit, CPU)."""
import gc, math, os, platform, re, shutil, subprocess, tempfile, threading, time

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
import psutil
import streamlit as st

from counting import TRACK_BUFFER, make_config, reference_point, update_tracks

TRACKER = "bytetrack.yaml"          # [TRACKER]
MAX_MB, MAX_SEC, MAX_SIDE = 25, 15.0, 1280
PRESETS = {                         # Ax, Ay, Bx, By in %. IN side is to the right of travel A->B on screen
    "Horizontal: top to bottom is IN": (10, 60, 90, 60),
    "Horizontal: bottom to top is IN": (90, 60, 10, 60),
    "Vertical: left to right is IN": (50, 90, 50, 10),
    "Custom": None,
}
COORDS = ("Ax", "Ay", "Bx", "By")


# ---------------- drawing and video ----------------
def draw_arrow(img, a, b, in_sign):
    """Counting line A->B plus an arrow pointing to the IN side."""
    pa, pb = tuple(map(int, a)), tuple(map(int, b))
    cv2.line(img, pa, pb, (0, 255, 255), 3)
    for label, pt in (("A", pa), ("B", pb)):
        cv2.putText(img, label, pt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    length = math.dist(a, b)
    nx, ny = -(b[1] - a[1]) / length * in_sign, (b[0] - a[0]) / length * in_sign
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    size = 0.1 * min(img.shape[:2])
    tip = (int(mid[0] + nx * size), int(mid[1] + ny * size))
    cv2.arrowedLine(img, (int(mid[0]), int(mid[1])), tip, (0, 255, 0), 3, tipLength=0.35)
    cv2.putText(img, "IN", tip, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


def transcode_h264(src, dst):
    """H.264 yuv420p for browsers. Returns the mp4v source if ffmpeg fails."""
    try:
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", src,
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                        "-preset", "veryfast", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", dst],
                       check=True, capture_output=True, timeout=180)
        return dst
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return src


def read_info(path):
    """Validate the clip and return (first_frame, fps)."""
    cap = cv2.VideoCapture(path)
    try:
        ok, first = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()
    if not ok:
        raise ValueError("Cannot decode this file. Please upload a valid MP4.")
    fps = fps if 1 <= fps <= 120 else 30.0
    if frames / fps > MAX_SEC + 0.1:
        raise ValueError(f"Video is {frames / fps:.1f} s; the limit is {MAX_SEC:.0f} s.")
    h, w = first.shape[:2]
    if min(h, w) < 64 or max(h, w) > 1920:
        raise ValueError(f"Unsupported size {w}x{h}: use 64 to 1920 px per side (720p recommended).")
    return first, fps


def resize(img):
    scale = min(1.0, MAX_SIDE / max(img.shape[:2]))
    return img if scale == 1 else cv2.resize(img, None, fx=scale, fy=scale)


@st.cache_resource(max_entries=1, show_spinner="Loading model...")
def load_model(model_path):
    """Cached weights plus a lock: tracker state lives on the model, so runs must take turns."""
    from ultralytics import YOLO
    return YOLO(model_path), threading.Lock()


def tracker_config(workdir):
    """Copy of the default tracker yaml with a longer track_buffer; default on any failure."""
    try:
        from ultralytics.utils import ROOT
        text = (ROOT / "cfg" / "trackers" / TRACKER).read_text()
        text, n = re.subn(r"track_buffer:\s*\d+", f"track_buffer: {TRACK_BUFFER}", text)
        if not n:
            return TRACKER
        path = os.path.join(workdir, "tracker.yaml")
        with open(path, "w") as f:
            f.write(text)
        return path
    except (ImportError, OSError):
        return TRACKER


def process_video(path, workdir, model_path, line, flip, hysteresis_pct, conf, imgsz, progress):
    start = time.time()
    first, fps = read_info(path)
    first = resize(first)
    h, w = first.shape[:2]
    cfg = make_config(first.shape, fps, line, flip, hysteresis_pct)
    model, lock = load_model(model_path)
    tracker = tracker_config(workdir)
    state, log, peak, n = {"IN": 0, "OUT": 0, "tracks": {}}, [], 0, 0
    raw = os.path.join(workdir, "raw.mp4")
    cap = cv2.VideoCapture(path)
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    out = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    lock.acquire()
    try:
        model.predictor = None          # fresh tracker for every video
        model.reset_callbacks()         # no stacked tracker callbacks on the cached model
        if not out.isOpened():
            raise RuntimeError("Could not create the output video.")
        while n <= MAX_SEC * fps + 1:
            ok, img = cap.read()
            if not ok:
                break
            img = resize(img)
            res = model.track(img, persist=True, tracker=tracker, classes=[0], conf=conf,     # [CONF]
                              iou=0.50, imgsz=imgsz, device="cpu", verbose=False)[0]
            dets = []
            if res.boxes.id is not None:
                dets = list(zip(res.boxes.id.int().tolist(), res.boxes.xyxy.tolist()))
            log += update_tracks(state, dets, n, cfg)
            for tid, box in dets:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 120, 0), 2)
                cv2.putText(img, f"ID {tid}", (x1, max(20, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 120, 0), 2)
                cv2.circle(img, tuple(map(int, reference_point(box))), 4, (0, 0, 255), -1)
            draw_arrow(img, cfg["a"], cfg["b"], cfg["in_sign"])
            hud = f"IN: {state['IN']}  OUT: {state['OUT']}"
            cv2.putText(img, hud, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 5)
            cv2.putText(img, hud, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            out.write(img)
            n += 1
            peak = max(peak, psutil.Process().memory_info().rss)
            progress.progress(min(n / total, 1.0) * 0.95, f"Processing frame {n}/{total}")
    finally:
        cap.release()
        out.release()
        model.predictor = None
        lock.release()
    progress.progress(0.97, "Encoding H.264...")
    final = transcode_h264(raw, os.path.join(workdir, "out.mp4"))
    with open(final, "rb") as f:
        video = f.read()
    secs = time.time() - start
    del model                           # drop this run's reference
    gc.collect()
    progress.progress(1.0, "Done")
    return {"video": video, "IN": state["IN"], "OUT": state["OUT"], "log": log,
            "stats": {"Processing time (s)": round(secs, 1), "Processed FPS": round(n / secs, 1),
                      "Resolution": f"{w}x{h}", "Video FPS": round(fps, 2), "Frames": n,
                      "CPU cores": os.cpu_count(),
                      "Peak process RAM (MB)": round(peak / 1e6),
                      "System RAM (GB)": round(psutil.virtual_memory().total / 1e9, 1),
                      "Environment": f"{platform.system()} {platform.machine()}, "
                                     f"Python {platform.python_version()}, CPU inference"}}


# ---------------- UI ----------------
def main():
    st.set_page_config(page_title="People Counter", page_icon="🚶", layout="wide")
    st.title("🚶 People Flow Counter")
    st.caption("YOLO detection · ByteTrack tracking · bidirectional line counting")
    for k, v in zip(COORDS, PRESETS[next(iter(PRESETS))]):
        st.session_state.setdefault(k, v)

    def apply_preset():
        values = PRESETS[st.session_state["preset"]]
        if values:
            st.session_state.update(zip(COORDS, values))

    def to_custom():
        st.session_state["preset"] = "Custom"

    with st.sidebar:
        st.subheader("Detection")
        choice = st.selectbox("Model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "Custom path"])   # [MODEL]
        model_path = st.text_input("Weights file", "yolov8n.pt") if choice == "Custom path" else choice
        conf = st.slider("Confidence", 0.10, 0.80, 0.25, 0.05)                      # [CONF]
        imgsz = st.selectbox("Image size", [320, 416, 480, 640], index=1)           # [IMGSZ]
        st.divider()
        st.subheader("Counting line")
        st.selectbox("Line preset", list(PRESETS), key="preset", on_change=apply_preset)
        st.caption("Counting line, % of frame (0,0 = top-left)")
        line = [st.number_input(k, 0, 100, key=k, on_change=to_custom) for k in COORDS]
        flip = st.checkbox("Flip IN direction")
        hyst = st.slider("Hysteresis (% of diagonal)", 0.5, 5.0, 1.5, 0.1)          # [TUNE]
    # A .pt file can run code when loaded: allow official names or files shipped with the app only
    if not (re.fullmatch(r"yolo[\w-]+\.pt", model_path) or
            (model_path.endswith(".pt") and os.path.isfile(model_path))):
        st.error("Use an official name such as yolo11n.pt, or a .pt file included in the repository.")
        return
    up = st.file_uploader(f"MP4, up to {MAX_SEC:.0f} s and {MAX_MB} MB", type=["mp4"])
    if up is None:
        st.session_state.pop("result", None)
        return
    if up.size > MAX_MB * 1024 * 1024:
        st.error(f"File is larger than {MAX_MB} MB.")
        return

    key = (up.file_id, model_path, tuple(line), flip, hyst, conf, imgsz)
    if st.session_state.get("key") != key:          # new video or settings: drop old results
        st.session_state.pop("result", None)
        st.session_state["key"] = key

    workdir = tempfile.mkdtemp()
    try:
        path = os.path.join(workdir, "input.mp4")
        with open(path, "wb") as f:
            f.write(up.getbuffer())
        first, fps = read_info(path)
        first = resize(first)
        cfg = make_config(first.shape, fps, line, flip, hyst)
        draw_arrow(first, cfg["a"], cfg["b"], cfg["in_sign"])
        st.image(cv2.cvtColor(first, cv2.COLOR_BGR2RGB), caption="Check the line and IN arrow")
        if st.button("Run counting", type="primary"):
            st.session_state.pop("result", None)
            st.session_state["result"] = process_video(
                path, workdir, model_path, line, flip, hyst, conf, imgsz, st.progress(0.0, "Loading model..."))
    except Exception as e:
        st.error(f"Could not process the video: {e}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        gc.collect()

    r = st.session_state.get("result")
    if r:
        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.container(border=True).metric("IN", r["IN"])
        c2.container(border=True).metric("OUT", r["OUT"])
        c3.container(border=True).metric("Total crossings", r["IN"] + r["OUT"])
        video_tab, events_tab, perf_tab = st.tabs(["Annotated video", "Crossing events", "Performance"])
        with video_tab:
            st.video(r["video"])
            st.download_button("Download annotated video", r["video"], "annotated.mp4", "video/mp4")
        with events_tab:
            df = pd.DataFrame(r["log"], columns=["track_id", "direction", "frame", "time_s"])
            st.dataframe(df, hide_index=True)
            st.download_button("Download CSV", df.to_csv(index=False), "crossings.csv", "text/csv")
        with perf_tab:
            st.table(pd.DataFrame({"Value": {k: str(v) for k, v in r["stats"].items()}}))


if __name__ == "__main__":
    main()
