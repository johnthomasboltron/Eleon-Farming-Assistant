
"""
EFA - RARITY DECISION ENGINE

Combines color evidence with known rarity profiles.

Shape evidence is retained for diagnostics but is
not treated as verified point-count evidence.
"""

from rarity_profiles import (
    RARITY_PROFILES,
    UNKNOWN_PROFILE
)


MIN_COLOR_CONFIDENCE = 0.35


def decide_rarity(color_result, shape_result=None):

    color_family = color_result.get(
        "color_family",
        "unknown"
    )

    color_confidence = float(
        color_result.get("confidence", 0.0)
    )

    if color_family == "unknown":

        return {
            "rarity": "UNKNOWN",
            "confidence": 0.0,
            "reason": UNKNOWN_PROFILE["reason"],
            "evidence": []
        }

    if color_confidence < MIN_COLOR_CONFIDENCE:

        return {
            "rarity": "UNKNOWN",
            "confidence": 0.0,
            "reason": "Color confidence is below the required threshold.",
            "evidence": []
        }

    matches = [
        rarity
        for rarity, profile in RARITY_PROFILES.items()
        if profile["color_family"] == color_family
    ]

    if len(matches) != 1:

        return {
            "rarity": "UNKNOWN",
            "confidence": 0.0,
            "reason": "Color evidence does not identify one unique profile.",
            "evidence": []
        }

    rarity = matches[0]

    evidence = [
        f"Color family: {color_family}",
        f"Color confidence: {color_confidence:.3f}"
    ]

    if shape_result:

        evidence.append(
            "Shape analysis: diagnostic only; "
            "not yet validated for classification."
        )

    return {
        "rarity": rarity,
        "confidence": round(color_confidence, 3),
        "reason": (
            "Unique rarity profile matched by color evidence. "
            "Shape validation is still pending."
        ),
        "evidence": evidence
    }


if __name__ == "__main__":

    print("EFA - RARITY DECISION ENGINE")

    test_color = {
        "color_family": "gray",
        "confidence": 1.0
    }

    result = decide_rarity(test_color)

    print("\nTest result:")
    print(result)
