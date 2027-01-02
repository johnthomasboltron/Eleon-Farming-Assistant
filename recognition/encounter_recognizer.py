"""
EFA - ENCOUNTER RECOGNIZER
Reusable passive visual recognition module.
"""

from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent.parent

DEFAULT_TEMPLATE = (
    ROOT / "screenshots/reference_events/"
    "encounter_emblem_template.png"
)


class EncounterRecognizer:

    def __init__(
        self,
        template_path=DEFAULT_TEMPLATE,
        min_peak=0.45,
        min_rise=0.35,
        min_fall=0.35,
    ):
        self.template = cv2.imread(
            str(template_path),
            cv2.IMREAD_GRAYSCALE
        )

        if self.template is None:
            raise FileNotFoundError(template_path)

        self.min_peak = min_peak
        self.min_rise = min_rise
        self.min_fall = min_fall

    def score_frame(self, frame):
        if frame is None:
            return None

        if len(frame.shape) == 3:
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

        th, tw = self.template.shape
        h, w = frame.shape

        if th > h or tw > w:
            return None

        result = cv2.matchTemplate(
            frame,
            self.template,
            cv2.TM_CCOEFF_NORMED
        )

        return float(np.max(result))

    def locate_match(self, frame):
        """Return the strongest template match and its bounding box."""

        if frame is None:
            return None

        if len(frame.shape) == 3:
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

        th, tw = self.template.shape
        h, w = frame.shape

        if th > h or tw > w:
            return None

        result = cv2.matchTemplate(
            frame,
            self.template,
            cv2.TM_CCOEFF_NORMED
        )

        _, max_score, _, max_location = cv2.minMaxLoc(result)

        x, y = max_location

        return {
            "score": float(max_score),
            "bbox": [x, y, tw, th]
        }

    def analyze_scores(self, scores):
        scores = [
            float(s) for s in scores
            if s is not None and np.isfinite(s)
        ]

        if len(scores) < 3:
            return {
                "status": "INSUFFICIENT_FRAMES",
                "detected": False,
                "frames_analyzed": len(scores),
            }

        values = np.array(scores)

        peak_index = int(np.argmax(values))
        peak = float(values[peak_index])

        before = values[:peak_index]
        after = values[peak_index + 1:]

        before_avg = (
            float(np.mean(before)) if len(before) else 0.0
        )

        after_avg = (
            float(np.mean(after)) if len(after) else 0.0
        )

        rise = peak - before_avg
        fall = peak - after_avg

        detected = (
            peak >= self.min_peak
            and rise >= self.min_rise
            and fall >= self.min_fall
        )

        return {
            "status": (
                "POSSIBLE_ENCOUNTER"
                if detected else "NO_SEQUENCE_MATCH"
            ),
            "detected": detected,
            "frames_analyzed": len(scores),
            "peak_frame": peak_index + 1,
            "peak_similarity": peak,
            "rise": rise,
            "fall": fall,
        }

    def analyze_frames(self, frames):
        """Analyze an in-memory sequence of screenshots."""

        scores = []

        for frame in frames:
            score = self.score_frame(frame)

            if score is not None:
                scores.append(score)

        return self.analyze_scores(scores)
    
    def analyze_local_windows(self, scores, window_size=12):
        """Detect localized encounter patterns."""

        scores = [
            float(s) for s in scores
            if s is not None and np.isfinite(s)
        ]

        if len(scores) < window_size:
            return {
                "status": "INSUFFICIENT_FRAMES",
                "detected": False,
            }

        best_result = None
        best_strength = -float("inf")

        for start in range(len(scores) - window_size + 1):
            window = scores[start:start + window_size]

            peak_index = int(np.argmax(window))
            peak = window[peak_index]

            if peak_index < 3 or peak_index >= window_size - 3:
                continue

            before = np.mean(window[peak_index - 3:peak_index])
            after = np.mean(window[peak_index + 1:peak_index + 4])

            rise = float(peak - before)
            fall = float(peak - after)

            detected = (
                peak >= self.min_peak
                and rise >= 0.20
                and fall >= 0.20
            )

            strength = min(rise, fall)

            if detected and strength > best_strength:
                best_strength = strength
                best_result = {
                    "detected": True,
                    "peak_similarity": float(peak),
                    "rise": rise,
                    "fall": fall,
                    "peak_frame": start + peak_index + 1,
                }

        if best_result is None:
            return {
                "status": "NO_SEQUENCE_MATCH",
                "detected": False,
            }

        return {
            "status": "POSSIBLE_ENCOUNTER",
            **best_result,
        }

    def analyze_folder(self, folder):
        folder = Path(folder)
        paths = sorted(folder.glob("frame_*.png"))

        scores = []

        for path in paths:
            frame = cv2.imread(str(path))

            if frame is not None:
                scores.append(self.score_frame(frame))

        return self.analyze_scores(scores)