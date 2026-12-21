"""Run: python test_counting.py"""
from counting import make_config, update_tracks

CFG = make_config((720, 1280), 30, (10, 60, 90, 60), False, 1.5)   # line at y = 432


def run(*people):
    """Each person is a list of foot heights (y), one per frame. Returns (IN, OUT)."""
    state = {"IN": 0, "OUT": 0, "tracks": {}}
    for frame in range(max(map(len, people))):
        boxes = [(i, (300 * i, ys[frame] - 100, 300 * i + 40, ys[frame]))
                 for i, ys in enumerate(people, 1) if frame < len(ys)]
        update_tracks(state, boxes, frame, CFG)
    return state["IN"], state["OUT"]


DOWN = list(range(300, 600, 10))
CASES = {
    "one way": (run(DOWN), (1, 0)),
    "enter then exit": (run(DOWN + DOWN[::-1]), (1, 1)),
    "turns back": (run(list(range(300, 440, 10)) + list(range(440, 300, -10))), (0, 0)),
    "jitter on line": (run([425, 440] * 20), (0, 0)),
    "fast movement": (run([300] + [600] * 10), (1, 0)),
    "brief dip over line": (run([400] * 5 + [460] * 6 + [400] * 10), (0, 0)),
    "opposite directions together": (run(DOWN, DOWN[::-1]), (1, 1)),
}

if __name__ == "__main__":
    for name, (got, want) in CASES.items():
        print(f"{'PASS' if got == want else 'FAIL'}  {name}: {got}")
    raise SystemExit(any(got != want for got, want in CASES.values()))
