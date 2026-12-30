"""
EFA - STRUCTURAL EMBLEM LOCALIZER

Phase 2: Candidate-to-mask conversion.

Uses grayscale edge evidence only.
Does not classify rarity or modify existing classifiers.

Generated masks are experimental candidates, not
confirmed production emblem masks.
"""

from pathlib import Path

import cv2
import numpy as np


SOURCE_DIR = Path(
    "screenshots/samples/reference_templates/source_images"
)

OUTPUT_DIR = Path(
    "screenshots/samples/reference_templates/"
    "structural_localization_previews"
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

CANNY_SETTINGS = [
    (30, 90),
    (50, 150),
    (70, 210),
]

MIN_AREA_RATIO = 0.015
MAX_AREA_RATIO = 0.75


def load_roi(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Could not load: {image_path}"
        )

    height, width = image.shape[:2]

    x1 = int(width * ROI_X1)
    x2 = int(width * ROI_X2)
    y1 = int(height * ROI_Y1)
    y2 = int(height * ROI_Y2)

    return image[y1:y2, x1:x2].copy()


def build_edge_map(gray, lower, upper):

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        lower,
        upper
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    return edges, closed


def calculate_candidate_score(
    contour,
    image_width,
    image_height
):

    area = cv2.contourArea(contour)

    image_area = image_width * image_height

    area_ratio = (
        area / image_area
        if image_area > 0
        else 0
    )

    if not (
        MIN_AREA_RATIO
        <= area_ratio
        <= MAX_AREA_RATIO
    ):
        return None

    x, y, width, height = cv2.boundingRect(
        contour
    )

    if width <= 0 or height <= 0:
        return None

    perimeter = cv2.arcLength(
        contour,
        True
    )

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    solidity = (
        area / hull_area
        if hull_area > 0
        else 0
    )

    aspect_ratio = width / height

    center_x = x + width / 2
    center_y = y + height / 2

    dx = (
        center_x - image_width / 2
    ) / image_width

    dy = (
        center_y - image_height / 2
    ) / image_height

    center_distance = float(
        np.sqrt(dx * dx + dy * dy)
    )

    center_score = max(
        0.0,
        1.0 - center_distance / 0.5
    )

    solidity_score = min(
        max(solidity, 0.0),
        1.0
    )

    aspect_score = min(
        aspect_ratio,
        1 / aspect_ratio
    )

    score = (
        center_score * 0.45
        + solidity_score * 0.35
        + aspect_score * 0.20
    )

    return {
        "score": score,
        "area": area,
        "area_ratio": area_ratio,
        "bbox": (x, y, width, height),
        "solidity": solidity,
        "aspect_ratio": aspect_ratio,
        "perimeter": perimeter,
        "center_distance": center_distance,
        "contour": contour,
    }


def find_candidates(edge_map):

    height, width = edge_map.shape

    contours, _ = cv2.findContours(
        edge_map,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        result = calculate_candidate_score(
            contour,
            width,
            height
        )

        if result is not None:
            candidates.append(result)

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return candidates


def create_candidate_mask(shape, contour):

    mask = np.zeros(
        shape,
        dtype=np.uint8
    )

    cv2.drawContours(
        mask,
        [contour],
        -1,
        255,
        thickness=cv2.FILLED
    )

    return mask


def save_outputs(
    name,
    roi,
    edges,
    closed,
    candidates,
    settings
):

    setting_name = (
        f"{settings[0]}_{settings[1]}"
    )

    prefix = (
        f"{name.lower()}_canny_{setting_name}"
    )

    edge_path = OUTPUT_DIR / f"{prefix}_edges.png"
    cv2.imwrite(str(edge_path), edges)

    closed_path = OUTPUT_DIR / f"{prefix}_closed.png"
    cv2.imwrite(str(closed_path), closed)

    if not candidates:

        print("  Mask: NOT GENERATED")

        return

    candidate = candidates[0]
    contour = candidate["contour"]

    mask = create_candidate_mask(
        roi.shape[:2],
        contour
    )

    mask_path = OUTPUT_DIR / f"{prefix}_mask.png"

    cv2.imwrite(
        str(mask_path),
        mask
    )

    overlay = roi.copy()

    green_layer = np.zeros_like(roi)
    green_layer[:, :] = (0, 255, 0)

    selected = mask > 0

    overlay[selected] = cv2.addWeighted(
        roi[selected],
        0.45,
        green_layer[selected],
        0.55,
        0
    )

    cv2.drawContours(
        overlay,
        [contour],
        -1,
        (0, 255, 255),
        2
    )

    overlay_path = (
        OUTPUT_DIR / f"{prefix}_overlay.png"
    )

    cv2.imwrite(
        str(overlay_path),
        overlay
    )

    print("  Mask: GENERATED")
    print(f"  Mask area: {np.count_nonzero(mask)} pixels")
    print(f"  Saved: {mask_path.name}")
    print(f"  Saved: {overlay_path.name}")


def analyze_reference(name, filename):

    roi = load_roi(SOURCE_DIR / filename)

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    print()
    print("=" * 65)
    print(f"REFERENCE: {name}")
    print("=" * 65)

    for settings in CANNY_SETTINGS:

        lower, upper = settings

        edges, closed = build_edge_map(
            gray,
            lower,
            upper
        )

        candidates = find_candidates(closed)

        print(f"\nCANNY {lower}/{upper}")
        print(f"Candidate count: {len(candidates)}")

        if not candidates:
            print("  Status: NO_CANDIDATE")

        for index, candidate in enumerate(
            candidates[:5],
            start=1
        ):

            x, y, width, height = (
                candidate["bbox"]
            )

            print(
                f"  #{index} "
                f"Score={candidate['score']:.3f} "
                f"Area={candidate['area_ratio']:.3f} "
                f"Solidity={candidate['solidity']:.3f} "
                f"Aspect={candidate['aspect_ratio']:.3f} "
                f"BBox=({x}, {y}, {width}, {height})"
            )

        save_outputs(
            name,
            roi,
            edges,
            closed,
            candidates,
            settings
        )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("EFA - STRUCTURAL EMBLEM LOCALIZER")
    print("=" * 65)
    print("Phase 2: Candidate-to-mask conversion")
    print("Color segmentation: DISABLED")
    print("Existing classifiers modified: NO")

    for name, filename in REFERENCES.items():

        analyze_reference(
            name,
            filename
        )

    print()
    print("=" * 65)
    print("LOCALIZATION MASK EXPERIMENT COMPLETE")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
