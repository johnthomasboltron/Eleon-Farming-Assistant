import json
from pathlib import Path
from datetime import datetime

DATA_FILE = Path(__file__).parent / "encounters.json"

RARITIES = [
    "Silver",
    "Blue",
    "Legendary",
    "Mythical",
    "Shiny",
    "Enraged"
]

ROUTES = ["Overgrown", "Bloombright"]


def default_data():
    return {
        "historical_runs": {
            "Overgrown": 213,
            "Bloombright": 37
        },
        "encounters": {
            route: {rarity: 0 for rarity in RARITIES}
            for route in ROUTES
        },
        "history": []
    }


def load_data():
    if not DATA_FILE.exists():
        data = default_data()
        save_data(data)
        return data

    try:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))

        # Add missing fields without deleting existing statistics.
        if "historical_runs" not in data:
            data["historical_runs"] = default_data()["historical_runs"]

        if "encounters" not in data:
            data["encounters"] = default_data()["encounters"]

        if "history" not in data:
            data["history"] = []

        # Ensure all routes and rarities exist.
        for route in ROUTES:
            data["encounters"].setdefault(
                route,
                {rarity: 0 for rarity in RARITIES}
            )

            for rarity in RARITIES:
                data["encounters"][route].setdefault(rarity, 0)

        save_data(data)
        return data

    except (json.JSONDecodeError, OSError):
        raise RuntimeError(
            "Could not read encounters.json. "
            "Check whether the file contains valid JSON."
        )


def save_data(data):
    DATA_FILE.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )


def record_encounter(route, rarity):
    if route not in ROUTES:
        raise ValueError("Unknown route")

    if rarity not in RARITIES:
        raise ValueError("Unknown rarity")

    data = load_data()

    # Update the route's total count.
    data["encounters"][route][rarity] += 1

    # Save the individual encounter.
    entry = {
        "route": route,
        "rarity": rarity,
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        )
    }

    data["history"].append(entry)

    save_data(data)

    print(f"{route}: {rarity} recorded!")


if __name__ == "__main__":
    print(json.dumps(load_data(), indent=4))
