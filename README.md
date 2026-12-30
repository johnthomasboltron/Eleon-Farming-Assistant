# Eleon Farming Assistant (EFA)

A Python-based computer vision assistant for Eleon, focused on encounter image analysis, emblem detection, rarity recognition research, and encounter statistics.

## Overview

Eleon Farming Assistant (EFA) is a desktop project that explores how computer vision can help players identify and analyze Eleon encounters.

The project uses image processing techniques to inspect encounter visuals, detect emblem boundaries, and build toward a more reliable rarity recognition system.

## Current Features

- Screenshot capture and image processing
- Encounter-region extraction
- Emblem cropping and inspection
- OpenCV edge and contour detection experiments
- Batch image analysis
- Desktop dashboard
- Encounter statistics tracking


## Recognition Goals

EFA is being developed to identify four encounter rarity classes:

| Rarity | Known Emblem Design | Known Color |
|---|---|---|
| Common | Reference emblem design | Silver / Gray |
| Rare | 5-point star | Blue |
| Legendary | 8-point design | Gold / Yellow |
| Mythic | Distinct 8-point design | Cyan / Purple |

Rarity recognition will combine emblem geometry and color.

### Common Geometry Baseline

Initial contour analysis has been performed on two separate Common encounters.

Observed measurements from the current 600x600 symbol crops:

- Combined convex hull: approximately 7 polygon vertices.
- Hull area: approximately 68,200–68,600 pixels in stable frames.
- Bounding box: approximately 306–313 pixels wide and 359–367 pixels tall.
- Circularity: approximately 0.856–0.859.

These measurements are experimental reference values, not universal shape definitions. The seven hull vertices do not represent the actual number of star points.

### Remaining Recognition Work

- Validate the geometric features of Rare emblems.
- Identify distinguishing shape features between Legendary and Mythic.
- Validate color thresholds using real encounter samples.
- Improve handling of incomplete animation frames and background effects.
- Test recognition across multiple independent encounters.

### Shiny Detection

Shiny is treated as a separate Eleon property, not an encounter rarity class.

It will be identified through the star particles or aura surrounding the actual Eleon.

Recognition and classification remain experimental and require further validation using real encounter samples.


## Technologies

- Python
- OpenCV
- NumPy
- Pillow
- CustomTkinter

## Project Structure

```text
Eleon-Farming-Assistant/
├── dashboard/
├── efa_statistics/
├── recognition/
├── main.py
└── .gitignore
```

## Development Status

EFA is currently under active development.

The current focus is improving emblem localization and contour analysis before implementing and validating rarity classification and live visual detection.

## Disclaimer

This project is an independent, fan-made tool and is not affiliated with or endorsed by the developers of Eleon or Roblox.
