# Live verification
Geometry, `make_config` and `[REF]`, `[DIR]`, `[TUNE]` are in `counting.py`; the rest is in `app.py`. Find each tag with Ctrl+F, edit, save, rerun.

| Change | Function / tag | Edit |
|---|---|---|
| Bbox center | `reference_point`, `[REF]` | `return ((x1 + x2) / 2, (y1 + y2) / 2)` |
| Flip IN/OUT | sidebar checkbox; in code `make_config` `"in_sign"` | `1 if flip else -1` |
| Confidence | `main`, `[CONF]` | sidebar slider, or its default `0.25` |
| Image size | `main`, `[IMGSZ]` | sidebar, or `index=1` (416) |
| BoT-SORT | top of `app.py`, `[TRACKER]` | `TRACKER = "botsort.yaml"` |
| YOLO model | `main`, `[MODEL]` | sidebar dropdown |
| Deadband | `make_config`, `[TUNE]` | sidebar slider, or the floor `8.0` |
| Cooldown | `make_config`, `[TUNE]` | `max(5, int(fps * 0.3))` |

## Explanations
- **Signed distance:** cross product of AB and AP divided by the length of AB, in pixels. Image y points down, so positive means to the right of travel from A to B as seen on screen. For a left-to-right line, positive is below.
- **Turn-back:** a count needs a confirmed side (beyond the deadband) and then the opposite confirmed side. Approaching and returning never does both.
- **Cooldown:** after a count, the same track cannot count again for about 0.3 s. Its side is left unchanged, so a real return still visible afterwards counts once.
- **Interpolation:** `alpha = d1/(d1-d2)` is how far between two sightings the path met the line.
- **Segment check:** that point must project between -0.02 and 1.02 along AB, so walking around the end does not count.
