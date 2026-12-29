import cv2
import numpy as np
import math
from pathlib import Path

INPUT_DIR = Path("screenshots/samples/symbol_crops/batch_test_02")

THRESHOLD = 120
MIN_AREA = 1000
MAX_AREA = 20000

EXPECTED_RADII = [72.7, 95.3, 95.3, 120.8, 120.8]
RADIUS_TOLERANCE = 12

print("\nEFA - COMMON PATTERN VALIDATOR")
print("=" * 45)

image_paths = sorted(INPUT_DIR.glob("*.png"))

passed = 0
no_decision = 0
review = 0

for image_path in image_paths:
    image = cv2.imread(str(image_path))

    if image is None:
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, binary = cv2.threshold(
        blurred, THRESHOLD, 255, cv2.THRESH_BINARY
    )

    count, labels, stats, centers = (
        cv2.connectedComponentsWithStats(binary, 8)
    )

    components = []

    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])

        if MIN_AREA <= area <= MAX_AREA:
            components.append({
                "area": area,
                "x": float(centers[i][0]),
                "y": float(centers[i][1])
            })

    components.sort(
        key=lambda component: component["area"],
        reverse=True
    )

    print(f"\nIMAGE: {image_path.name}")
    print("-" * 45)

    if len(components) < 5:
        print(
            f"NO DECISION: Only {len(components)} "
            "components detected. Emblem may be incomplete."
        )
        no_decision += 1
        continue

    if len(components) > 5:
        print(
            f"REVIEW: Found {len(components)} components, "
            "expected 5."
        )
        review += 1
        continue

    center_x = np.mean([c["x"] for c in components])
    center_y = np.mean([c["y"] for c in components])

    distances = []

    for component in components:
        dx = component["x"] - center_x
        dy = component["y"] - center_y
        distance = math.sqrt(dx ** 2 + dy ** 2)
        distances.append(distance)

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

    print(f"Component areas: {[c['area'] for c in components]}")
    print(f"Radial distances: {[round(d, 1) for d in distances]}")
    print(f"Area check: {'PASS' if area_valid else 'FAIL'}")
    print(f"Geometry check: {'PASS' if geometry_valid else 'FAIL'}")

    if edge_warning:
        print("WARNING: A component is near the crop boundary.")

    if area_valid and geometry_valid and not edge_warning:
        print("RESULT: COMMON PATTERN MATCH")
        passed += 1
    else:
        print("RESULT: NEEDS REVIEW")
        review += 1

print("\n" + "=" * 45)
print("BATCH SUMMARY")
print("-" * 45)
print(f"Frames analyzed: {len(image_paths)}")
print(f"Pattern matches: {passed}")
print(f"No decision: {no_decision}")
print(f"Needs review: {review}")
print("\nVALIDATION COMPLETED")
