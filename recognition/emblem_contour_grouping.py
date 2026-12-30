"""
EFA - EMBLEM CONTOUR GROUPING

Phase 4: Experimental grouping of emblem fragments.

Uses K5 edge-assembly candidates from the existing
grayscale contour assembler.

Groups central, sufficiently large candidates into
a combined diagnostic mask.

Does not:
- Use rarity-specific color segmentation.
- Classify rarity.
- Modify production masks.
- Modify existing classifiers.
- Automatically approve a production boundary.
"""

from pathlib import Path

import cv2
import numpy as np


SOURCE_DIR = Path(
    "screenshots/samples/reference_templates/source_images"
)

OUTPUT_DIR = Path(
    "screenshots/samples/reference_templates/"
    "contour_grouping_previews"
)

REFERENCES = {
    "COMMON": "common_source.jpeg",
    "RARE": "rare_source.jpeg",
    "LEGENDARY": "legendary_source.jpeg",
    "MYTHIC": "mythic_source.jpeg",
}

ROI_X1 = 0.30
ROI_X2 = 0.70
ROI_Y1 = 0.15
ROI_Y2 = 0.85

CANNY_LOWER = 50
CANNY_UPPER = 150

CLOSING_KERNEL = 5

# Initial experimental filters.
# These are diagnostic thresholds, not final rules.
MIN_CANDIDATE_AREA = 1000
MAX_CENTER_DISTANCE_RATIO = 0.28


def load_roi(path):

    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {path}"
        )

    height, width = image.shape[:2]

    x1 = int(width * ROI_X1)
    x2 = int(width * ROI_X2)

    y1 = int(height * ROI_Y1)
    y2 = int(height * ROI_Y2)

    return image[y1:y2, x1:x2].copy()


def create_edges(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    return cv2.Canny(
        blurred,
        CANNY_LOWER,
        CANNY_UPPER
    )


def create_candidates(edges):

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (CLOSING_KERNEL, CLOSING_KERNEL)
    )

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    return closed, contours


def describe_candidate(contour, index, center):

    area = float(
        cv2.contourArea(contour)
    )

    x, y, width, height = (
        cv2.boundingRect(contour)
    )

    moments = cv2.moments(contour)

    if moments["m00"] != 0:

        cx = (
            moments["m10"] /
            moments["m00"]
        )

        cy = (
            moments["m01"] /
            moments["m00"]
        )

    else:

        cx = x + width / 2
        cy = y + height / 2

    distance = float(
        np.hypot(
            cx - center[0],
            cy - center[1]
        )
    )

    return {
        "index": index,
        "contour": contour,
        "area": area,
        "bbox": (x, y, width, height),
        "center": (cx, cy),
        "distance": distance,
        "aspect": (
            width / height
            if height else 0
        )
    }


def select_candidates(records, image_shape):

    height, width = image_shape[:2]

    center = (
        width / 2,
        height / 2
    )

    max_distance = (
        np.hypot(width, height) *
        MAX_CENTER_DISTANCE_RATIO
    )

    selected = []
    rejected = []

    for record in records:

        reasons = []

        if record["area"] < MIN_CANDIDATE_AREA:
            reasons.append("AREA_TOO_SMALL")

        if record["distance"] > max_distance:
            reasons.append("TOO_FAR_FROM_CENTER")

        if reasons:
            rejected.append(
                (record, reasons)
            )
        else:
            selected.append(record)

    return selected, rejected, center, max_distance


def build_grouped_mask(image_shape, selected):

    height, width = image_shape[:2]

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    for record in selected:

        cv2.drawContours(
            mask,
            [record["contour"]],
            -1,
            255,
            thickness=cv2.FILLED
        )

    return mask


def measure_mask(mask):

    foreground = (
        mask > 0
    )

    area = int(
        np.count_nonzero(foreground)
    )

    if area == 0:

        return {
            "area": 0,
            "bbox": None,
            "fill_ratio": 0.0,
            "components": 0
        }

    ys, xs = np.where(foreground)

    x1 = int(xs.min())
    x2 = int(xs.max())

    y1 = int(ys.min())
    y2 = int(ys.max())

    bbox_width = x2 - x1 + 1
    bbox_height = y2 - y1 + 1

    bbox_area = (
        bbox_width * bbox_height
    )

    component_count, _ = (
        cv2.connectedComponents(
            mask,
            connectivity=8
        )
    )

    return {
        "area": area,
        "bbox": (
            x1,
            y1,
            bbox_width,
            bbox_height
        ),
        "fill_ratio": (
            area / bbox_area
            if bbox_area else 0
        ),
        "components": component_count - 1
    }


def save_outputs(name, image, selected, mask):

    preview = image.copy()

    for record in selected:

        cv2.drawContours(
            preview,
            [record["contour"]],
            -1,
            (0, 255, 0),
            2
        )

        x, y, width, height = (
            record["bbox"]
        )

        cv2.putText(
            preview,
            str(record["index"]),
            (x, max(y - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    cv2.imwrite(
        str(
            OUTPUT_DIR /
            f"{name.lower()}_grouped_mask.png"
        ),
        mask
    )

    cv2.imwrite(
        str(
            OUTPUT_DIR /
            f"{name.lower()}_grouped_overlay.png"
        ),
        preview
    )


def analyze_reference(name, filename):

    image = load_roi(
        SOURCE_DIR / filename
    )

    edges = create_edges(image)

    _, contours = create_candidates(edges)

    height, width = image.shape[:2]

    center = (
        width / 2,
        height / 2
    )

    records = []

    for index, contour in enumerate(contours):

        records.append(
            describe_candidate(
                contour,
                index,
                center
            )
        )

    records.sort(
        key=lambda item: item["area"],
        reverse=True
    )

    selected, rejected, center, max_distance = (
        select_candidates(
            records,
            image.shape
        )
    )

    grouped_mask = build_grouped_mask(
        image.shape,
        selected
    )

    measurements = measure_mask(
        grouped_mask
    )

    save_outputs(
        name,
        image,
        selected,
        grouped_mask
    )

    print()
    print("=" * 68)
    print(f"REFERENCE: {name}")
    print("=" * 68)

    print(f"ROI dimensions: {width} x {height}")
    print(f"ROI center: {center}")
    print(
        f"Maximum center distance: "
        f"{max_distance:.1f}"
    )

    print(f"\nTotal candidates: {len(records)}")
    print(f"Selected candidates: {len(selected)}")
    print(f"Rejected candidates: {len(rejected)}")

    print("\nSELECTED CANDIDATES")

    for record in selected:

        print(
            f"  #{record['index']:02d} "
            f"Area={record['area']:.1f} "
            f"Distance={record['distance']:.1f} "
            f"Aspect={record['aspect']:.3f} "
            f"BBox={record['bbox']}"
        )

    print("\nREJECTED CANDIDATES")

    for record, reasons in rejected:

        print(
            f"  #{record['index']:02d} "
            f"Area={record['area']:.1f} "
            f"Distance={record['distance']:.1f} "
            f"Reason={', '.join(reasons)}"
        )

    print("\nGROUPED MASK MEASUREMENTS")

    print(
        f"  Foreground area: "
        f"{measurements['area']}"
    )

    print(
        f"  Bounding box: "
        f"{measurements['bbox']}"
    )

    print(
        f"  Fill ratio: "
        f"{measurements['fill_ratio']:.4f}"
    )

    print(
        f"  Connected components: "
        f"{measurements['components']}"
    )

    print(
        f"\nSaved diagnostic masks for {name}."
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("EFA - EMBLEM CONTOUR GROUPING")
    print("=" * 68)

    print("Source: grayscale Canny edges")
    print(f"Closing kernel: {CLOSING_KERNEL}")
    print(
        f"Minimum candidate area: "
        f"{MIN_CANDIDATE_AREA}"
    )
    print(
        f"Center distance ratio: "
        f"{MAX_CENTER_DISTANCE_RATIO}"
    )

    print("Classification: DISABLED")
    print("Production masks: NOT GENERATED")
    print("Existing classifiers modified: NO")

    for name, filename in REFERENCES.items():

        analyze_reference(
            name,
            filename
        )

    print()
    print("=" * 68)
    print("CONTOUR GROUPING EXPERIMENT COMPLETE")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 68)


if __name__ == "__main__":
    main()
