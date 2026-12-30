
"""
EFA - RARITY PROFILES

Reference definitions for encounter rarity classification.

These profiles describe known visual characteristics.
They are not yet calibrated detection thresholds.
"""

RARITY_PROFILES = {
    "COMMON": {
        "expected_points": 4,
        "color_family": "gray",
        "shape_design": "four-pointed central emblem",
    },

    "RARE": {
        "expected_points": 5,
        "color_family": "blue",
        "shape_design": "five-pointed emblem",
    },

    "LEGENDARY": {
        "expected_points": 8,
        "color_family": "yellow_gold",
        "shape_design": "eight-pointed angular emblem",
    },

    "MYTHIC": {
        "expected_points": 8,
        "color_family": "cyan_purple",
        "shape_design": "distinctive eight-pointed angular emblem",
    },
}

# Shiny is deliberately NOT included in RARITY_PROFILES.
# It describes the actual Eleon, not its encounter rarity.

SHINY_PROFILE = {
    "target": "actual_eleon",
    "visual_cue": "star_particles_and_aura",
    "classification": "separate_property",
}

UNKNOWN_PROFILE = {
    "name": "UNKNOWN",
    "reason": "insufficient_or_conflicting_visual_evidence",
}


def get_rarity_profile(rarity):
    """
    Retrieve a rarity's reference profile.
    """

    rarity = rarity.upper()

    if rarity not in RARITY_PROFILES:
        raise ValueError(
            f"Unknown rarity profile: {rarity}"
        )

    return RARITY_PROFILES[rarity]


def list_rarities():
    """
    Return all supported encounter rarity names.
    """

    return list(RARITY_PROFILES.keys())


if __name__ == "__main__":

    print("\n========================================")
    print(" EFA - RARITY REFERENCE PROFILES")
    print("========================================")

    for rarity, profile in RARITY_PROFILES.items():

        print(f"\n{rarity}")
        print(f"Expected points: {profile['expected_points']}")
        print(f"Color family: {profile['color_family']}")
        print(f"Shape design: {profile['shape_design']}")

    print("\nSHINY")
    print(SHINY_PROFILE)

    print("\nUNKNOWN")
    print(UNKNOWN_PROFILE)

    print("\nPROFILE DEFINITIONS LOADED")
