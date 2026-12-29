import cv2
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REGION_DIR = (
    PROJECT_ROOT
    / "screenshots"
    / "samples"
    / "encounter_regions"
)


def view_regions():

    image_files = sorted(REGION_DIR.glob("*.png"))

    if not image_files:
        print("No encounter regions found.")
        return

    print(f"Found {len(image_files)} cropped images.")

    index = 0

    while True:

        frame = cv2.imread(str(image_files[index]))

        if frame is None:
            print("Could not load image.")
            break

        display = cv2.resize(
            frame,
            None,
            fx=0.8,
            fy=0.8
        )

        cv2.putText(
            display,
            f"Image {index + 1}/{len(image_files)}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("EFA - Encounter Region Viewer", display)

        print(
            f"\rViewing {index + 1}/{len(image_files)} "
            f"| A = Previous | D = Next | ESC = Exit",
            end=""
        )

        key = cv2.waitKey(0) & 0xFF

        if key == ord("d"):
            index = (index + 1) % len(image_files)

        elif key == ord("a"):
            index = (index - 1) % len(image_files)

        elif key == 27:
            break

    cv2.destroyAllWindows()
    print("\nViewer closed.")


if __name__ == "__main__":
    view_regions()