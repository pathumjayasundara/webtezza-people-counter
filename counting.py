"""Line-crossing rules. Pure Python (no OpenCV, YOLO or Streamlit) so they can be tested."""
import math

TRACK_BUFFER = 60    # [TRACKER] frames a lost track is kept


# ---------------- geometry ----------------
def signed_distance(a, b, p):
    """Cross product (Bx-Ax)(Py-Ay)-(By-Ay)(Px-Ax), divided by |AB| so it is in PIXELS
    and can be compared with the pixel deadband. The sign is the side of the line."""
    cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    return cross / math.dist(a, b)


def segment_projection(a, b, p):
    """Position of p along AB: 0 at A, 1 at B."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    return ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)


def reference_point(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, y2)      # [REF] bottom-center, approximates the feet


# ---------------- counting ----------------
def update_tracks(state, detections, frame, cfg):
    """detections = [(track_id, box)]. Returns the crossings completed on this frame."""
    a, b, tracks, events = cfg["a"], cfg["b"], state["tracks"], []
    current = {tid for tid, _ in detections}
    for tid, box in detections:
        p = reference_point(box)
        d = signed_distance(a, b, p)
        if tid not in tracks:
            # ID-switch mitigation: inherit a track lost < 0.8 s ago within 4% of the diagonal
            lost = [(math.dist(t["p"], p), old) for old, t in tracks.items()
                    if old not in current and 0 < frame - t["seen"] <= cfg["lost_frames"]]
            lost = [x for x in lost if x[0] <= cfg["match_px"]]
            tracks[tid] = tracks.pop(min(lost)[1]) if lost else {
                "side": 0, "p": p, "d": d, "cross": None, "counted_at": -10**9, "seen": frame}
        t = tracks[tid]

        # Occlusion: a box that suddenly gets much shorter has lost its feet, so its bottom
        # is not trusted. After about 1 s the new height is accepted as real.
        height = box[3] - box[1]
        usual = t.get("h", height)
        if height < 0.75 * usual and t.get("short", 0) < cfg["fps"]:    # [TUNE] occlusion
            t["short"] = t.get("short", 0) + 1
            t["seen"] = frame
            continue
        t["short"], t["h"] = 0, 0.8 * usual + 0.2 * height

        # Path crossed the infinite line since the last sighting: interpolate where
        if (t["d"] > 0) != (d > 0):
            alpha = t["d"] / (t["d"] - d)               # alpha = d1 / (d1 - d2)
            t["cross"] = (t["p"][0] + alpha * (p[0] - t["p"][0]),
                          t["p"][1] + alpha * (p[1] - t["p"][1]))
        t.update(p=p, d=d, seen=frame)

        # Hysteresis: inside the deadband nothing changes
        side = 1 if d > cfg["eps"] else -1 if d < -cfg["eps"] else 0
        if side == 0 or side == t["side"]:
            t["pending"] = 0
            continue
        if t["side"] == 0:                              # first confident side: no count
            t["side"] = side
            continue
        # Confirmation: the new side must hold for several sightings in a row, so a box
        # bottom that dips over the line for a moment (occlusion) is not a crossing
        t["pending"] = t.get("pending", 0) + 1
        if t["pending"] < cfg["confirm"]:
            continue
        # Cooldown: keep the old side, so a real return is delayed, not lost
        if frame - t["counted_at"] < cfg["cooldown"]:
            continue
        t["side"] = side                                # completed side-to-side transition
        # Count only if the path went through the segment, not around its ends
        if t["cross"] and -0.02 <= segment_projection(a, b, t["cross"]) <= 1.02:
            direction = "IN" if side == cfg["in_sign"] else "OUT"       # [DIR]
            state[direction] += 1
            t["counted_at"] = frame
            events.append({"track_id": tid, "direction": direction, "frame": frame,
                           "time_s": round(frame / cfg["fps"], 2)})
    # Prune dead tracks, keeping them at least as long as the tracker can revive the same ID
    keep = max(cfg["lost_frames"], TRACK_BUFFER)
    for tid in [i for i, t in tracks.items() if i not in current and frame - t["seen"] > keep]:
        del tracks[tid]
    return events


def make_config(shape, fps, line, flip, hysteresis_pct):
    h, w = shape[:2]
    a = (line[0] / 100 * w, line[1] / 100 * h)
    b = (line[2] / 100 * w, line[3] / 100 * h)
    diag = math.hypot(w, h)
    if math.dist(a, b) < 0.05 * diag:
        raise ValueError("Counting line is too short: make it at least 5% of the frame diagonal.")
    return {"a": a, "b": b, "fps": fps, "in_sign": -1 if flip else 1,
            "eps": max(8.0, hysteresis_pct / 100 * diag),       # [TUNE] deadband
            "cooldown": max(5, int(fps * 0.3)),                 # [TUNE] cooldown
            "confirm": max(3, int(fps * 0.27)),                  # [TUNE] confirmation
            "lost_frames": int(fps * 0.8), "match_px": 0.04 * diag}
