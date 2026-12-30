"""
EFA - EMBLEM CONTOUR ASSEMBLER

Phase 3: Experimental contour assembly.

Tests whether nearby grayscale edge fragments can
be connected into enclosed emblem regions.

This is a diagnostic experiment only.

Does not:
- Use rarity-specific color segmentation.
- Classify rarity.
- Modify production masks.
- Modify existing classifiers.
- Automatically select a production boundary.
"""

from pathlib import Path

import cv2
import numpy as np


SOURCE_DIR = Path(
    "screenshots/samples/reference_templates/source_images"
)

OUTPUT_DIR = Path(
    "screenshots/samples/reference_templates/"
    "contour_assembly_previews"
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

# Test progressively wider connections between
# nearby edge fragments.
CLOSING_KERNELS = [5, 9, 13]

MIN_CONTOUR_AREA = 300
MAX_PREVIEW_CANDIDATES = 12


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


def close_edge_gaps(edges, kernel_size):

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    return cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )


def extract_candidates(closed):

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < MIN_CONTOUR_AREA:
            continue

        x, y, width, height = (
            cv2.boundingRect(contour)
        )

        if width < 20 or height < 20:
            continue

        candidates.append({
            "contour": contour,
            "area": float(area),
            "bbox": (
                x,
                y,
                width,
                height
            ),
            "aspect": (
                width / height
                if height > 0
                else 0
            )
        })

    candidates.sort(
        key=lambda item: item["area"],
        reverse=True
    )

    return candidates


def save_candidate_mask(
    image,
    candidate,
    name,
    kernel_size,
    index
):

    height, width = image.shape[:2]

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    cv2.drawContours(
        mask,
        [candidate["contour"]],
        -1,
        255,
        thickness=cv2.FILLED
    )

    overlay = image.copy()

    cv2.drawContours(
        overlay,
        [candidate["contour"]],
        -1,
        (0, 255, 0),
        2
    )

    x, y, box_width, box_height = (
        candidate["bbox"]
    )

    cv2.rectangle(
        overlay,
        (x, y),
        (x + box_width, y + box_height),
        (0, 255, 255),
        1
    )

    prefix = (
        f"{name.lower()}_"
        f"k{kernel_size}_"
        f"candidate_{index:02d}"
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{prefix}_mask.png"),
        mask
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{prefix}_overlay.png"),
        overlay
    )


def save_overview(
    image,
    candidates,
    name,
    kernel_size
):

    preview = image.copy()

    for index, candidate in enumerate(
        candidates[:MAX_PREVIEW_CANDIDATES]
    ):

        contour = candidate["contour"]

        color = (
            0,
            255 - min(index * 15, 200),
            0
        )

        cv2.drawContours(
            preview,
            [contour],
            -1,
            color,
            2
        )

        x, y, width, height = (
            candidate["bbox"]
        )

        cv2.putText(
            preview,
            str(index + 1),
            (x, max(y - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1
        )

    filename = (
        f"{name.lower()}_"
        f"k{kernel_size}_overview.png"
    )

    cv2.imwrite(
        str(OUTPUT_DIR / filename),
        preview
    )


def analyze_setting(name, image, edges, kernel_size):

    closed = close_edge_gaps(
        edges,
        kernel_size
    )

    candidates = extract_candidates(
        closed
    )

    print()
    print(
        f"  Closing kernel: {kernel_size}x{kernel_size}"
    )

    print(
        f"  Candidate count: {len(candidates)}"
    )

    cv2.imwrite(
        str(
            OUTPUT_DIR /
            f"{name.lower()}_k{kernel_size}_closed.png"
        ),
        closed
    )

    save_overview(
        image,
        candidates,
        name,
        kernel_size
    )

    for index, candidate in enumerate(
        candidates[:MAX_PREVIEW_CANDIDATES],
        start=1
    ):

        print(
            f"    #{index:02d} "
            f"Area={candidate['area']:.1f} "
            f"Aspect={candidate['aspect']:.3f} "
            f"BBox={candidate['bbox']}"
        )

        save_candidate_mask(
            image,
            candidate,
            name,
            kernel_size,
            index
        )

    if not candidates:
        print("    No qualifying candidates.")

    return candidates


def analyze_reference(name, filename):

    image = load_roi(
        SOURCE_DIR / filename
    )

    edges = create_edges(image)

    cv2.imwrite(
        str(
            OUTPUT_DIR /
            f"{name.lower()}_source_edges.png"
        ),
        edges
    )

    print()
    print("=" * 70)
    print(f"REFERENCE: {name}")
    print("=" * 70)

    results = {}

    for kernel_size in CLOSING_KERNELS:

        results[kernel_size] = analyze_setting(
            name,
            image,
            edges,
            kernel_size
        )

    return results


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("EFA - EMBLEM CONTOUR ASSEMBLER")
    print("=" * 70)

    print("Evidence: grayscale edges")
    print("Canny: 50/150")
    print("Closing kernels:", CLOSING_KERNELS)
    print("Color segmentation: DISABLED")
    print("Production masks: NOT GENERATED")
    print("Automatic candidate selection: DISABLED")

    for name, filename in REFERENCES.items():

        analyze_reference(
            name,
            filename
        )

    print()
    print("=" * 70)
    print("CONTOUR ASSEMBLY EXPERIMENT COMPLETE")
    print(f"Previews: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
