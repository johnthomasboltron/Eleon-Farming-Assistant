import cv2
import numpy as np

from PIL import ImageGrab
from pathlib import Path
from datetime import datetime
import time


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

CAPTURE_DIR = PROJECT_ROOT / "screenshots" / "live_capture"

CAPTURE_DIR.mkdir(parents=True, exist_ok=True)


def live_capture(duration=10, fps=5):

    interval = 1 / fps
    total_frames = duration * fps

    session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    session_dir = CAPTURE_DIR / f"session_{session_timestamp}"
    session_dir.mkdir(parents=True, exist_ok=True)

    print("\n================================")
    print(" EFA - LIVE SCREEN CAPTURE")
    print("================================")

    print("\nSwitch to Roblox!")
    
    for countdown in range(5, 0, -1):
        print(f"Starting in {countdown}...")
        time.sleep(1)

    print("\nCAPTURE STARTED!")

    captured = 0

    for frame_number in range(total_frames):

        start_time = time.time()

        # Capture the current screen
        screenshot = ImageGrab.grab()

        frame = cv2.cvtColor(
            np.array(screenshot),
            cv2.COLOR_RGB2BGR
        )

        # Unique filename for every frame
        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        filename = f"efa_frame_{timestamp}.png"

        save_path = session_dir / filename

        success = cv2.imwrite(
            str(save_path),
            frame
        )

        if success:
            captured += 1

        print(
            f"Captured frame {captured}/{total_frames}"
        )

        elapsed = time.time() - start_time

        time.sleep(max(0, interval - elapsed))

    print("\n================================")
    print(" CAPTURE COMPLETED")
    print("================================")

    print(f"Frames saved: {captured}")
    print(f"Location: {session_dir}")


if __name__ == "__main__":

    live_capture()
