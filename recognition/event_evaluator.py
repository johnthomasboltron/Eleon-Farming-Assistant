
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVENT_DIR = PROJECT_ROOT / "screenshots" / "live_candidates"


def evaluate_event(event_path):
    metadata_path = event_path / "event.json"

    if not metadata_path.exists():
        return None

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    duration = metadata.get("duration_seconds", 0)
    motion_scores = metadata.get("motion_scores", [])

    average_motion = metadata.get(
        "average_motion",
        sum(motion_scores) / len(motion_scores) if motion_scores else 0
    )

    peak_motion = metadata.get(
        "peak_motion",
        max(motion_scores) if motion_scores else 0
    )
    frame_count = metadata.get("frame_count", 0)

    checks = {
        "enough_frames": frame_count >= 5,
        "sustained_activity": duration >= 0.5,
        "motion_present": average_motion >= 0.025,
        "motion_peak_present": peak_motion >= 0.05
    }

    passed = sum(checks.values())

    if passed == len(checks):
        status = "REVIEW_CANDIDATE"
    else:
        status = "LOW_CONFIDENCE_CANDIDATE"

    return {
        "event": event_path.name,
        "status": status,
        "checks_passed": passed,
        "checks_total": len(checks),
        "checks": checks
    }


def main():
    print("\nEFA - EVENT EVALUATION REPORT")
    print("=" * 45)

    events = sorted(EVENT_DIR.glob("event_*"))

    for event_path in events:
        if not event_path.is_dir():
            continue

        result = evaluate_event(event_path)

        if result is None:
            continue

        print(f"\nEvent: {result['event']}")
        print(f"Status: {result['status']}")
        print(
            f"Checks: {result['checks_passed']}/"
            f"{result['checks_total']}"
        )

        for name, passed in result["checks"].items():
            print(f"  {'PASS' if passed else 'FAIL'} | {name}")


if __name__ == "__main__":
    main()
