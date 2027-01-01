import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TEMPLATE_PATH = (
    ROOT / "screenshots" / "reference_events"
    / "encounter_emblem_template.png"
)

ENCOUNTER_DIR = (
    ROOT / "screenshots" / "reference_events"
    / "confirmed_encounter_001"
)

NORMAL_EVENTS = [
    ROOT / "screenshots" / "live_candidates"
    / "event_20261231_125214_164374",

    ROOT / "screenshots" / "live_candidates"
    / "event_20261231_125225_147391",
]

THRESHOLD = 0.65


def get_score(image_path, template):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    if (
        image.shape[0] < template.shape[0]
        or image.shape[1] < template.shape[1]
    ):
        return None

    result = cv2.matchTemplate(
        image,
        template,
        cv2.TM_CCOEFF_NORMED
    )

    return cv2.minMaxLoc(result)[1]


def evaluate_group(name, folders, template):
    scores = []

    print(f"\n{name}")
    print("-" * 45)

    for folder in folders:
        for frame in sorted(folder.glob("frame_*.png")):
            score = get_score(frame, template)

            if score is not None:
                scores.append(score)

    if not scores:
        print("No usable frames.")
        return

    print(f"Frames checked: {len(scores)}")
    print(f"Highest score: {max(scores):.4f}")
    print(f"Average score: {sum(scores) / len(scores):.4f}")
    print(
        f"Above threshold: "
        f"{sum(score >= THRESHOLD for score in scores)}"
    )


def main():
    template = cv2.imread(
        str(TEMPLATE_PATH),
        cv2.IMREAD_GRAYSCALE
    )

    if template is None:
        print("ERROR: Template not found.")
        return

    print("\nEFA - POSITIVE / NEGATIVE TEMPLATE TEST")
    print("=" * 45)

    evaluate_group(
        "CONFIRMED ENCOUNTER",
        [ENCOUNTER_DIR],
        template
    )

    evaluate_group(
        "ORDINARY GAMEPLAY",
        NORMAL_EVENTS,
        template
    )

    print(f"\nExperimental threshold: {THRESHOLD}")


if __name__ == "__main__":
    main()