
import cv2
import numpy as np
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    PROJECT_ROOT
    / "screenshots"
    / "samples"
    / "symbol_crops"
    / "batch_test_02"
)

THRESHOLD = 120
MIN_AREA = 1000
MAX_AREA = 20000

EXPECTED_RADII = [72.7, 95.3, 95.3, 120.8, 120.8]
RADIUS_TOLERANCE = 12

SATURATION_THRESHOLD = 40
GRAY_MAX_COLORED_PERCENT = 5

MIN_ELIGIBLE_FRAMES = 3
CONSENSUS_THRESHOLD = 0.80


def get_components(image):
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(
        gray, THRESHOLD, 255, cv2.THRESH_BINARY
    )

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(binary, 8)
    )

    components = []

    for component_id in range(1, count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])

        if MIN_AREA <= area <= MAX_AREA:
            components.append({
                "id": component_id,
                "area": area,
                "x": float(centroids[component_id][0]),
                "y": float(centroids[component_id][1])
            })

    components.sort(
        key=lambda component: component["area"],
        reverse=True
    )

    return components, labels


def analyze_common_geometry(components):
    if len(components) != 5:
        return False, False, None, True

    center_x = np.mean([c["x"] for c in components])
    center_y = np.mean([c["y"] for c in components])

    distances = []

    for component in components:
        dx = component["x"] - center_x
        dy = component["y"] - center_y
        distances.append(math.sqrt(dx ** 2 + dy ** 2))

    distances.sort()

    largest_area = components[0]["area"]
    secondary_areas = [c["area"] for c in components[1:]]

    area_valid = (
        6500 <= largest_area <= 9000
        and all(2000 <= area <= 3000 for area in secondary_areas)
    )

    geometry_valid = all(
        abs(actual - expected) <= RADIUS_TOLERANCE
        for actual, expected in zip(distances, EXPECTED_RADII)
    )

    edge_warning = any(
        c["x"] < 25 or c["x"] > 575
        or c["y"] < 25 or c["y"] > 575
        for c in components
    )

    return area_valid, geometry_valid, distances, edge_warning


def analyze_frame(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    components, labels = get_components(image)

    if len(components) != 5:
        return "INCOMPLETE"

    color_percentages = []

    for component in components:
        pixels = hsv[labels == component["id"]]
        colored = pixels[:, 1] > SATURATION_THRESHOLD

        color_percentages.append(
            (np.count_nonzero(colored) / len(pixels)) * 100
        )

    grayscale_evidence = (
        np.mean(color_percentages) <= GRAY_MAX_COLORED_PERCENT
    )

    area_valid, geometry_valid, _, edge_warning = (
        analyze_common_geometry(components)
    )

    if (
        area_valid
        and geometry_valid
        and grayscale_evidence
        and not edge_warning
    ):
        return "COMMON"

    return "REVIEW"


def analyze_encounter():
    image_files = sorted(INPUT_DIR.glob("*.png"))

    if not image_files:
        print("No symbol crops found.")
        return

    results = []

    print("\n========================================")
    print(" EFA - ENCOUNTER EVIDENCE ANALYZER")
    print("========================================")
    print(f"Frames in sequence: {len(image_files)}")

    for index, image_path in enumerate(image_files, start=1):
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"FRAME {index}: COULD NOT LOAD")
            continue

        result = analyze_frame(image)
        results.append(result)

        print(f"FRAME {index}: {result}")

    eligible = sum(r != "INCOMPLETE" for r in results)
    common = sum(r == "COMMON" for r in results)
    incomplete = sum(r == "INCOMPLETE" for r in results)
    review = sum(r == "REVIEW" for r in results)

    consensus = common / eligible if eligible else 0

    print("\n========================================")
    print(" ENCOUNTER CONSENSUS")
    print("========================================")
    print(f"Total frames:       {len(results)}")
    print(f"Eligible frames:    {eligible}")
    print(f"Common matches:     {common}")
    print(f"Incomplete frames:  {incomplete}")
    print(f"Other/review:       {review}")
    print(f"Common consensus:   {consensus * 100:.1f}%")

    if (
        eligible >= MIN_ELIGIBLE_FRAMES
        and consensus >= CONSENSUS_THRESHOLD
    ):
        print("\nENCOUNTER RESULT: COMMON CANDIDATE")
    elif eligible < MIN_ELIGIBLE_FRAMES:
        print("\nENCOUNTER RESULT: INSUFFICIENT EVIDENCE")
    else:
        print("\nENCOUNTER RESULT: UNKNOWN / NEEDS REVIEW")

    print("\nANALYSIS COMPLETED")


if __name__ == "__main__":
    analyze_encounter()
