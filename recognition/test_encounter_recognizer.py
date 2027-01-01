from pathlib import Path

from encounter_recognizer import EncounterRecognizer


ROOT = Path(__file__).resolve().parent.parent

EVENTS = {
    "CONFIRMED ENCOUNTER":
        ROOT / "screenshots/reference_events/confirmed_encounter_001",

    "ORDINARY GAMEPLAY 1":
        ROOT / "screenshots/live_candidates/event_20261231_125214_164374",

    "ORDINARY GAMEPLAY 2":
        ROOT / "screenshots/live_candidates/event_20261231_125225_147391",
}


def main():
    recognizer = EncounterRecognizer()

    print("EFA - REUSABLE ENCOUNTER RECOGNIZER")
    print("=" * 45)

    for name, folder in EVENTS.items():
        result = recognizer.analyze_folder(folder)

        print(f"\n{name}")
        print("-" * 45)
        print(f"Status: {result['status']}")
        print(f"Detected: {result['detected']}")
        print(f"Frames: {result['frames_analyzed']}")

        if "peak_similarity" in result:
            print(
                f"Peak similarity: "
                f"{result['peak_similarity']:.4f}"
            )
            print(f"Rise: {result['rise']:.4f}")
            print(f"Fall: {result['fall']:.4f}")


if __name__ == "__main__":
    main()