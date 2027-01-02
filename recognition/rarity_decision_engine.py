
"""
EFA - RARITY DECISION ENGINE

Evaluates rarity evidence and returns an explicit
classification status.

Color-based rarity identification remains provisional.
Shape evidence is diagnostic until independently validated.
"""

try:
    from .rarity_profiles import (
        RARITY_PROFILES,
        UNKNOWN_PROFILE
    )
except ImportError:
    from rarity_profiles import (
        RARITY_PROFILES,
        UNKNOWN_PROFILE
    )


MIN_COLOR_CONFIDENCE = 0.35


def decide_rarity(color_result, shape_result=None):

    # 1. Validate input.
    if not isinstance(color_result, dict):
        return {
            "status": "REJECTED",
            "rarity": "UNKNOWN",
            "confidence": 0.0,
            "reason": "Invalid color evidence input.",
            "evidence": []
        }

    color_family = color_result.get(
        "color_family",
        "unknown"
    )

    try:
        color_confidence = float(
            color_result.get("confidence", 0.0)
        )
    except (TypeError, ValueError):
        color_confidence = 0.0

    if not 0.0 <= color_confidence <= 1.0:
        return {
            "status": "REJECTED",
            "rarity": "UNKNOWN",
            "confidence": 0.0,
            "reason": "Color confidence is outside the valid range.",
            "evidence": []
        }

    # 2. Reject missing or unusable color evidence.
    if color_family == "unknown":
        return {
            "status": "UNKNOWN",
            "rarity": "UNKNOWN",
            "confidence": 0.0,
            "reason": UNKNOWN_PROFILE["reason"],
            "evidence": []
        }

    if color_confidence < MIN_COLOR_CONFIDENCE:
        return {
            "status": "UNKNOWN",
            "rarity": "UNKNOWN",
            "confidence": round(color_confidence, 3),
            "reason": "Color confidence is below the required threshold.",
            "evidence": []
        }

    # 3. Match the color family to one rarity profile.
    matches = [
        rarity
        for rarity, profile in RARITY_PROFILES.items()
        if profile["color_family"] == color_family
    ]

    if len(matches) != 1:
        return {
            "status": "UNKNOWN",
            "rarity": "UNKNOWN",
            "confidence": 0.0,
            "reason": "Color evidence does not identify one unique profile.",
            "evidence": [
                f"Color family: {color_family}"
            ]
        }

    rarity = matches[0]

    # 4. Record the evidence and its limitations.
    evidence = [
        f"Color family: {color_family}",
        f"Color confidence: {color_confidence:.3f}",
        "Rarity mapping: provisional color-profile match."
    ]

    if shape_result:
        evidence.append(
            "Shape analysis: diagnostic only; "
            "not independently validated."
        )

    return {
        "status": "CLASSIFIED",
        "rarity": rarity,
        "confidence": round(color_confidence, 3),
        "reason": (
            "Unique rarity profile matched using provisional "
            "color evidence. Emblem localization and shape "
            "validation remain pending."
        ),
        "evidence": evidence
    }


if __name__ == "__main__":

    print("EFA - RARITY DECISION ENGINE")
    print("=" * 45)

    tests = {
        "Valid Common": {
            "color_family": "gray",
            "confidence": 1.0
        },
        "Low confidence": {
            "color_family": "blue",
            "confidence": 0.2
        },
        "Unknown color": {
            "color_family": "unknown",
            "confidence": 0.0
        },
        "Invalid confidence": {
            "color_family": "gold",
            "confidence": 1.5
        }
    }

    for name, color_result in tests.items():

        result = decide_rarity(color_result)

        print(f"\n{name}")
        print(f"Status: {result['status']}")
        print(f"Rarity: {result['rarity']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Reason: {result['reason']}")

    print("\nDECISION ENGINE TESTS COMPLETED")
