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

EFA is being developed to distinguish:

- Common
- Rare
- Legendary
- Mythic
- Shiny Eleons

Rarity recognition will consider emblem geometry and color. Shiny detection is treated separately, using the visual effects surrounding the Eleon.

**Note:** Recognition and classification are still experimental and require further validation using real encounter samples.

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
