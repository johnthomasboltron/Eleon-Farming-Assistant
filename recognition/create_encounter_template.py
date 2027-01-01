import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SOURCE = (
    ROOT / "screenshots" / "reference_events"
    / "confirmed_encounter_001" / "frame_019.png"
)

OUTPUT = (
    ROOT / "screenshots" / "reference_events"
    / "encounter_emblem_template.png"
)


def main():
    image = cv2.imread(str(SOURCE))

    if image is None:
        print("ERROR: Reference frame not found.")
        return

    print("Select the central star emblem.")
    print("Exclude as much surrounding sparkle as possible.")
    print("Press ENTER or SPACE to confirm; ESC to cancel.")

    x, y, width, height = cv2.selectROI(
        "Select Encounter Emblem",
        image,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    if width == 0 or height == 0:
        print("Selection cancelled.")
        return

    template = image[y:y + height, x:x + width]

    cv2.imwrite(str(OUTPUT), template)

    print("\nTEMPLATE CREATED")
    print(f"Position: x={x}, y={y}")
    print(f"Size: {width} x {height}")
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()