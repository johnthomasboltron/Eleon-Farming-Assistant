import cv2
import numpy as np

from PIL import ImageGrab
from pathlib import Path
from datetime import datetime


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCREENSHOT_DIR = PROJECT_ROOT / "screenshots"

# Create screenshot folder if it doesn't exist
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)


def capture_screenshot():

    # Capture the entire screen
    screenshot = ImageGrab.grab()

    # Convert screenshot into OpenCV format
    frame = cv2.cvtColor(
        np.array(screenshot),
        cv2.COLOR_RGB2BGR
    )

    # Generate a timestamped filename
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    filename = f"efa_capture_{timestamp}.png"
    save_path = SCREENSHOT_DIR / filename

    # Save screenshot
    success = cv2.imwrite(str(save_path), frame)

    if not success:
        raise RuntimeError("Could not save screenshot.")

    print("Screenshot captured successfully!")
    print(f"Resolution: {frame.shape[1]} x {frame.shape[0]}")
    print(f"Saved to: {save_path}")

    return frame

def preview_screenshot(frame):

    height, width = frame.shape[:2]

    print("\nIMAGE INFORMATION")
    print("-----------------")
    print(f"Width: {width}px")
    print(f"Height: {height}px")
    print(f"Channels: {frame.shape[2]}")

    # Resize only for preview if the image is too large.
    max_width = 1200
    max_height = 800

    scale = min(
        max_width / width,
        max_height / height,
        1.0
    )

    if scale < 1.0:
        preview = cv2.resize(
            frame,
            None,
            fx=scale,
            fy=scale
        )
    else:
        preview = frame

    cv2.imshow("EFA - Screenshot Preview", preview)

    print("\nPress any key inside the preview window to close it.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":

    frame = capture_screenshot()

    preview_screenshot(frame)