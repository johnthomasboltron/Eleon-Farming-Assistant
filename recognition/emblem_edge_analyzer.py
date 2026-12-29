import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    ROOT / "screenshots" / "samples"
    / "symbol_crops" / "batch_test"
    / "encounter_region_07_crop.png"
)

OUTPUT_DIR = (
    ROOT / "screenshots" / "samples"
    / "symbol_debug"
)


def analyze_edges():

    image = cv2.imread(str(INPUT_PATH))

    if image is None:
        print("Could not load emblem crop.")
        return

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Reduce small image noise.
    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # Detect visual boundaries.
    edges = cv2.Canny(
        blurred,
        40,
        100
    )

    # Prepare an overlay for inspection.
    overlay = image.copy()

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 100:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        candidates.append(
            (area, x, y, w, h, contour)
        )

    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    print("\n================================")
    print(" EFA - EDGE DETECTION ANALYZER")
    print("================================")

    print(f"Total contours: {len(contours)}")
    print(f"Significant contours: {len(candidates)}")

    for index, item in enumerate(candidates[:15], start=1):

        area, x, y, w, h, contour = item

        cv2.drawContours(
            overlay,
            [contour],
            -1,
            (0, 255, 0),
            2
        )

        print(
            f"Contour {index}: "
            f"Area={area:.0f} | "
            f"Position=({x}, {y}) | "
            f"Size={w}x{h}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "emblem_edges.png"),
        edges
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "emblem_edge_overlay.png"),
        overlay
    )

    print("--------------------------------")
    print("Saved edge map and overlay.")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    analyze_edges()
