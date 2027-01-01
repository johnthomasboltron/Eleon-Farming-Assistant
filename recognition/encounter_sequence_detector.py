from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent.parent

TEMPLATE_PATH = (
    ROOT / "screenshots/reference_events/"
    "encounter_emblem_template.png"
)

EVENTS = {
    "CONFIRMED ENCOUNTER": (
        ROOT / "screenshots/reference_events/"
        "confirmed_encounter_001"
    ),
    "ORDINARY GAMEPLAY 1": (
        ROOT / "screenshots/live_candidates/"
        "event_20261231_125214_164374"
    ),
    "ORDINARY GAMEPLAY 2": (
        ROOT / "screenshots/live_candidates/"
        "event_20261231_125225_147391"
    ),
}

MIN_PEAK_SCORE = 0.45
MIN_RISE = 0.35
MIN_FALL = 0.35


def load_template():
    template = cv2.imread(
        str(TEMPLATE_PATH),
        cv2.IMREAD_GRAYSCALE
    )

    if template is None:
        raise FileNotFoundError(TEMPLATE_PATH)

    return template


def analyze_event(folder, template):
    frames = sorted(folder.glob("frame_*.png"))
    scores = []

    for path in frames:
        frame = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if frame is None:
            continue

        if (
            template.shape[0] > frame.shape[0]
            or template.shape[1] > frame.shape[1]
        ):
            continue

        result = cv2.matchTemplate(
            frame,
            template,
            cv2.TM_CCOEFF_NORMED
        )

        scores.append(float(np.max(result)))

    if not scores:
        return None

    values = np.array(scores)
    peak_index = int(np.argmax(values))
    peak = float(values[peak_index])

    before = values[:peak_index]
    after = values[peak_index + 1:]

    before_avg = (
        float(np.mean(before)) if len(before) else 0.0
    )
    after_avg = (
        float(np.mean(after)) if len(after) else 0.0
    )

    return {
        "frames": len(scores),
        "peak_frame": peak_index + 1,
        "peak": peak,
        "rise": peak - before_avg,
        "fall": peak - after_avg,
    }


def main():
    print("EFA - POSITIVE / NEGATIVE SEQUENCE TEST")
    print("=" * 48)

    template = load_template()

    for name, folder in EVENTS.items():
        print(f"\n{name}")
        print("-" * 48)

        if not folder.exists():
            print("Event folder not found.")
            continue

        result = analyze_event(folder, template)

        if result is None:
            print("No readable frames.")
            continue

        detected = (
            result["peak"] >= MIN_PEAK_SCORE
            and result["rise"] >= MIN_RISE
            and result["fall"] >= MIN_FALL
        )

        print(f"Frames: {result['frames']}")
        print(f"Peak frame: {result['peak_frame']}")
        print(f"Peak similarity: {result['peak']:.4f}")
        print(f"Rise: {result['rise']:.4f}")
        print(f"Fall: {result['fall']:.4f}")
        print(
            "Sequence result: "
            + ("PATTERN DETECTED" if detected else "NO PATTERN")
        )


if __name__ == "__main__":
    main()