import cv2
import numpy as np


def analyze_image(frame):

    if frame is None:
        raise ValueError("No image provided.")

    # Get image dimensions
    height, width, channels = frame.shape

    # Convert image to grayscale
    grayscale = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Calculate average brightness
    average_brightness = np.mean(grayscale)

    print("\nIMAGE ANALYSIS")
    print("------------------------")
    print(f"Width: {width}px")
    print(f"Height: {height}px")
    print(f"Channels: {channels}")
    print(f"Average brightness: {average_brightness:.2f}")

    return grayscale

def analyze_colors(frame):

    if frame is None:
        raise ValueError("No image provided.")

    # Calculate average BGR color values.
    average_color = np.mean(frame, axis=(0, 1))

    blue, green, red = average_color

    print("\nCOLOR ANALYSIS")
    print("------------------------")
    print(f"Average Blue:  {blue:.2f}")
    print(f"Average Green: {green:.2f}")
    print(f"Average Red:   {red:.2f}")

    return average_color

def filter_color(frame, lower_bound, upper_bound):

    if frame is None:
        raise ValueError("No image provided.")

    # Convert BGR image to HSV.
    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    # Create color mask.
    mask = cv2.inRange(
        hsv,
        np.array(lower_bound),
        np.array(upper_bound)
    )

    # Apply mask to original image.
    filtered = cv2.bitwise_and(
        frame,
        frame,
        mask=mask
    )

    return mask, filtered

def extract_detection_region(frame):

    if frame is None:
        raise ValueError("No image provided.")

    height, width = frame.shape[:2]

    # Focus on the middle 50% of the screen.
    top = int(height * 0.25)
    bottom = int(height * 0.75)

    # Keep the entire horizontal movement path.
    left = 0
    right = width

    detection_region = frame[
        top:bottom,
        left:right
    ]

    return detection_region

if __name__ == "__main__":

    from screenshot import capture_screenshot

    frame = capture_screenshot()

        # Extract the encounter detection region.
    detection_region = extract_detection_region(frame)

    cv2.imshow(
        "EFA - Detection Region",
        detection_region
    )

    grayscale = analyze_image(frame)

    analyze_colors(frame)

        # Blue color detection test.
    blue_mask, blue_filtered = filter_color(
        frame,
        [90, 80, 50],
        [130, 255, 255]
    )

        # Gold/yellow color detection test.
    gold_mask, gold_filtered = filter_color(
        frame,
        [15, 80, 80],
        [35, 255, 255]
    )

    cv2.imshow(
        "EFA - Blue Color Mask",
        blue_mask
    )

    cv2.imshow(
        "EFA - Blue Filtered Image",
        blue_filtered
    )

    cv2.imshow(
        "EFA - Grayscale Preview",
        grayscale
    )

    cv2.imshow(
        "EFA - Gold Color Mask",
        gold_mask
    )

    cv2.imshow(
        "EFA - Gold Filtered Image",
        gold_filtered
    )

    print("\nPress any key to close the preview.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()