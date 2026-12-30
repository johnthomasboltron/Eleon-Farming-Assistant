
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    ROOT / "screenshots" / "samples"
    / "symbol_crops" / "batch_test"
)

OUTPUT_PATH = (
    ROOT / "screenshots" / "samples"
    / "radial_diagnostic.png"
)

MIN_AREA = 1000
MAX_AREA = 20000
MAX_RADIUS = 300
REFERENCE_FRAME = "encounter_region_07_crop.png"


def analyze_frame(image_path, create_visual=False):

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"\n{image_path.name}: Could not load image.")
        return

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, threshold = cv2.threshold(
        gray, 120, 255, cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    components = [
        c for c in contours
        if MIN_AREA <= cv2.contourArea(c) <= MAX_AREA
    ]

    components = sorted(
        components,
        key=cv2.contourArea,
        reverse=True
    )[:5]

    print(f"\nIMAGE: {image_path.name}")

    if len(components) != 5:
        print(f"INCOMPLETE: {len(components)} components detected.")
        return

    combined_mask = np.zeros(gray.shape, dtype=np.uint8)

    cv2.drawContours(
        combined_mask,
        components,
        -1,
        255,
        thickness=cv2.FILLED
    )

    moments = cv2.moments(combined_mask)

    if moments["m00"] == 0:
        print("ERROR: Could not calculate center.")
        return

    center_x = moments["m10"] / moments["m00"]
    center_y = moments["m01"] / moments["m00"]

    distances = []

    for degree in range(360):

        angle = np.radians(degree)

        dx = np.cos(angle)
        dy = np.sin(angle)

        radius = np.arange(0, MAX_RADIUS, 0.5)

        xs = np.rint(center_x + radius * dx).astype(int)
        ys = np.rint(center_y + radius * dy).astype(int)

        valid = (
            (xs >= 0) & (xs < combined_mask.shape[1]) &
            (ys >= 0) & (ys < combined_mask.shape[0])
        )

        xs = xs[valid]
        ys = ys[valid]
        valid_radius = radius[valid]

        hits = combined_mask[ys, xs] > 0

        distances.append(
            float(valid_radius[hits].max())
            if np.any(hits) else 0.0
        )

    distances = np.array(distances)

    padded = np.concatenate([
        distances[-5:],
        distances,
        distances[:5]
    ])

    smoothed = np.convolve(
        padded,
        np.ones(11) / 11,
        mode="valid"
    )

    peaks = []

    for i in range(360):

        previous = smoothed[(i - 1) % 360]
        current = smoothed[i]
        following = smoothed[(i + 1) % 360]

        if current > previous and current >= following:
            peaks.append((i, current))

    selected = []

    for angle, distance in sorted(
        peaks,
        key=lambda item: item[1],
        reverse=True
    ):

        if all(
            min(
                abs(angle - existing[0]),
                360 - abs(angle - existing[0])
            ) >= 25
            for existing in selected
        ):
            selected.append((angle, distance))

    selected.sort(key=lambda item: item[0])

    print(f"Center: ({center_x:.2f}, {center_y:.2f})")
    print(f"Detected radial peaks: {len(selected)}")

    for index, (angle, distance) in enumerate(selected, 1):
        print(
            f"Peak {index}: "
            f"Angle={angle} degrees, "
            f"Distance={distance:.2f}"
        )

    if create_visual:

        diagnostic = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        # Outline the five selected components.
        cv2.drawContours(
            diagnostic,
            components,
            -1,
            (0, 255, 0),
            2
        )

        center = (
            int(round(center_x)),
            int(round(center_y))
        )

        # Mark the calculated center.
        cv2.circle(
            diagnostic,
            center,
            6,
            (255, 0, 0),
            -1
        )

        # Draw the selected radial peaks.
        for index, (angle, distance) in enumerate(selected, 1):

            radians = np.radians(angle)

            endpoint = (
                int(round(center_x + distance * np.cos(radians))),
                int(round(center_y + distance * np.sin(radians)))
            )

            cv2.line(
                diagnostic,
                center,
                endpoint,
                (0, 0, 255),
                2
            )

            cv2.circle(
                diagnostic,
                endpoint,
                6,
                (0, 165, 255),
                -1
            )

            label_position = (
                endpoint[0] + 8,
                endpoint[1] - 8
            )

            cv2.putText(
                diagnostic,
                f"P{index}: {angle} deg",
                label_position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA
            )

        cv2.putText(
            diagnostic,
            "BLUE = CENTER | GREEN = COMPONENTS",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            diagnostic,
            "RED = RADIAL PEAKS",
            (10, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA
        )

        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cv2.imwrite(str(OUTPUT_PATH), diagnostic)

        print(f"\nDiagnostic image saved: {OUTPUT_PATH}")


def main():

    image_paths = sorted(INPUT_DIR.glob("*.png"))

    print("\nEFA - RADIAL DIAGNOSTIC ANALYZER")
    print("================================")

    if not image_paths:
        print("No images found.")
        return

    reference = next(
        (
            path for path in image_paths
            if path.name == REFERENCE_FRAME
        ),
        None
    )

    if reference is None:
        print(f"Reference frame not found: {REFERENCE_FRAME}")
        return

    analyze_frame(reference, create_visual=True)

    print("\nRADIAL DIAGNOSTIC COMPLETED")


if __name__ == "__main__":
    main()
