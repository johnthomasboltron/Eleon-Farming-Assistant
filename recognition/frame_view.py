import cv2
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CAPTURE_DIR = PROJECT_ROOT / "screenshots" / "live_capture"


def get_capture_sessions():
    sessions = []

    # Include older captures saved directly in live_capture
    old_frames = sorted(CAPTURE_DIR.glob("*.png"))

    if old_frames:
        sessions.append(("Old captures", old_frames))

    # Include timestamped session folders
    session_folders = sorted(
        CAPTURE_DIR.glob("session_*"),
        key=lambda folder: folder.stat().st_mtime,
        reverse=True
    )

    for folder in session_folders:
        if folder.is_dir():
            frames = sorted(folder.glob("*.png"))

            if frames:
                sessions.append((folder.name, frames))

    return sessions


def open_frame_viewer():
    sessions = get_capture_sessions()

    if not sessions:
        print("No captured frames found.")
        return

    print("\n================================")
    print(" EFA - CAPTURE SESSION SELECTOR")
    print("================================")

    for index, (name, frames) in enumerate(sessions, start=1):
        print(f"{index}. {name} ({len(frames)} frames)")

    while True:
        choice = input("\nChoose a session number: ")

        if choice.isdigit() and 1 <= int(choice) <= len(sessions):
            break

        print("Invalid choice. Try again.")

    session_name, image_files = sessions[int(choice) - 1]

    current_index = 0

    print(f"\nLoaded: {session_name}")
    print(f"Frames: {len(image_files)}")
    print("Controls:")
    print("A / Left Arrow = Previous frame")
    print("D / Right Arrow = Next frame")
    print("ESC = Exit")

    while True:
        image_path = image_files[current_index]
        frame = cv2.imread(str(image_path))

        if frame is None:
            print(f"Could not load: {image_path}")
            break

        height, width = frame.shape[:2]

        # Resize the image to fit the preview window
        max_width = 1200
        max_height = 800

        scale = min(
            max_width / width,
            max_height / height,
            1.0
        )

        display = cv2.resize(
            frame,
            None,
            fx=scale,
            fy=scale
        )

        cv2.putText(
            display,
            f"Frame {current_index + 1}/{len(image_files)}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("EFA - Frame Viewer", display)

        key = cv2.waitKey(0) & 0xFF

        if key == 27:
            break
        elif key in [ord("d"), 83]:
            current_index = min(
                current_index + 1,
                len(image_files) - 1
            )
        elif key in [ord("a"), 81]:
            current_index = max(current_index - 1, 0)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    open_frame_viewer()
