
"""
EFA - RARITY SHAPE CLASSIFIER

Extracts structural shape descriptors from the
central emblem region.

Does not treat connected-component count or
radial peaks as actual star-point counts.

Descriptors are diagnostic until calibrated
against labeled rarity references.
"""

import cv2
import numpy as np


MIN_COMPONENT_AREA = 100

ROI_MARGIN_X = 0.15
ROI_MARGIN_Y = 0.15

MIN_GRAY_THRESHOLD = 45
MIN_SATURATION = 55
MIN_COLOR_VALUE = 35


def create_emblem_mask(image):

    height, width = image.shape[:2]

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Focus on the central emblem and reduce
    # interference from surrounding particles.
    x1 = int(width * ROI_MARGIN_X)
    x2 = int(width * (1 - ROI_MARGIN_X))

    y1 = int(height * ROI_MARGIN_Y)
    y2 = int(height * (1 - ROI_MARGIN_Y))

    roi = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    roi[y1:y2, x1:x2] = 255

    # Detect bright grayscale emblem regions.
    gray_roi = gray[y1:y2, x1:x2]

    otsu_threshold, _ = cv2.threshold(
        gray_roi,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    gray_threshold = max(
        MIN_GRAY_THRESHOLD,
        otsu_threshold
    )

    gray_mask = gray >= gray_threshold

    # Detect colored emblem regions.
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    color_mask = (
        (saturation >= MIN_SATURATION) &
        (value >= MIN_COLOR_VALUE)
    )

    combined = (
        gray_mask | color_mask
    ).astype(np.uint8) * 255

    combined = cv2.bitwise_and(
        combined,
        roi
    )

    return combined


def extract_components(mask):

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    components = []

    for index in range(1, count):

        area = int(
            stats[index, cv2.CC_STAT_AREA]
        )

        if area < MIN_COMPONENT_AREA:
            continue

        x = int(stats[index, cv2.CC_STAT_LEFT])
        y = int(stats[index, cv2.CC_STAT_TOP])

        width = int(stats[index, cv2.CC_STAT_WIDTH])
        height = int(stats[index, cv2.CC_STAT_HEIGHT])

        component_mask = (
            labels == index
        ).astype(np.uint8) * 255

        contours, _ = cv2.findContours(
            component_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            continue

        contour = max(
            contours,
            key=cv2.contourArea
        )

        perimeter = cv2.arcLength(
            contour,
            True
        )

        contour_area = cv2.contourArea(
            contour
        )

        hull = cv2.convexHull(contour)

        hull_area = cv2.contourArea(hull)

        solidity = (
            contour_area / hull_area
            if hull_area > 0
            else 0.0
        )

        components.append({
            "area": area,
            "bbox": [x, y, width, height],
            "centroid": [
                round(float(centroids[index][0]), 2),
                round(float(centroids[index][1]), 2)
            ],
            "aspect_ratio": round(
                width / height,
                4
            ) if height else 0.0,
            "perimeter": round(
                float(perimeter),
                2
            ),
            "solidity": round(
                float(solidity),
                4
            )
        })

    return components


def calculate_hu_moments(mask):

    moments = cv2.moments(
        mask,
        binaryImage=True
    )

    hu = cv2.HuMoments(
        moments
    ).flatten()

    descriptors = []

    for value in hu:

        if abs(value) < 1e-30:
            descriptors.append(0.0)
        else:
            transformed = (
                -np.sign(value) *
                np.log10(abs(value))
            )

            descriptors.append(
                round(float(transformed), 6)
            )

    return descriptors


def extract_shape_features(image):

    if image is None:
        raise ValueError("Invalid image.")

    emblem_mask = create_emblem_mask(image)

    components = extract_components(
        emblem_mask
    )

    if not components:

        return {
            "status": "NO_SILHOUETTE",
            "component_count": 0,
            "components": [],
            "emblem_mask": None,
            "largest_component_ratio": 0.0
        }

    # Measure how much of the detected mask is
    # dominated by its largest connected component.
    component_areas = [
        component["area"]
        for component in components
    ]

    total_component_area = sum(component_areas)

    largest_component_ratio = (
        max(component_areas) / total_component_area
        if total_component_area > 0
        else 0.0
    )

    # Aggregate component boundaries.
    ys, xs = np.where(
        emblem_mask > 0
    )

    left = int(xs.min())
    right = int(xs.max())

    top = int(ys.min())
    bottom = int(ys.max())

    bbox_width = right - left + 1
    bbox_height = bottom - top + 1

    total_area = int(
        np.count_nonzero(emblem_mask)
    )

    bbox_area = bbox_width * bbox_height

    return {
        "status": "SHAPE_DESCRIPTOR_COMPLETE",

        "component_count": len(components),

        "bounding_box": [
            left,
            top,
            bbox_width,
            bbox_height
        ],

        "aspect_ratio": round(
            bbox_width / bbox_height,
            4
        ) if bbox_height else 0.0,

        "fill_ratio": round(
            total_area / bbox_area,
            4
        ) if bbox_area else 0.0,

        "total_component_area": total_area,

        "largest_component_ratio": round(
            largest_component_ratio,
            4
        ),

        "components": components,

        "hu_moments": calculate_hu_moments(
            emblem_mask
        ),

        "emblem_mask": emblem_mask
    }


if __name__ == "__main__":

    print("EFA - STRUCTURAL SHAPE DESCRIPTOR")
    print("Radial peak counting retired.")
    print("Component geometry and Hu moments enabled.")
