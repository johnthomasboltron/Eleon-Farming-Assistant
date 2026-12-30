@'
from pathlib import Path
from PIL import Image, ImageDraw

SOURCE_DIR = Path(
    "screenshots/samples/reference_templates/source_images"
)

OUTPUT_DIR = Path(
    "screenshots/samples/reference_templates/crop_previews"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REFERENCES = {
    "COMMON": "common_source.jpeg",
    "RARE": "rare_source.jpeg",
    "LEGENDARY": "legendary_source.jpeg",
    "MYTHIC": "mythic_source.jpeg",
}

# Candidate central region, expressed as image proportions.
LEFT = 0.25
RIGHT = 0.75
TOP = 0.15
BOTTOM = 0.85

previews = []

for name, filename in REFERENCES.items():
    image = Image.open(SOURCE_DIR / filename).convert("RGB")

    width, height = image.size

    crop = image.crop((
        int(width * LEFT),
        int(height * TOP),
        int(width * RIGHT),
        int(height * BOTTOM),
    ))

    output_path = OUTPUT_DIR / f"{name.lower()}_candidate.png"
    crop.save(output_path)

    crop.thumbnail((500, 420))
    previews.append((name, crop.copy()))

    print(f"Saved: {output_path.name} | {crop.size}")

# Build comparison sheet.
cell_width = 520
cell_height = 470

sheet = Image.new(
    "RGB",
    (cell_width * 2, cell_height * 2),
    "#182333"
)

draw = ImageDraw.Draw(sheet)

for index, (name, crop) in enumerate(previews):
    x = (index % 2) * cell_width
    y = (index // 2) * cell_height

    draw.text((x + 10, y + 10), name, fill="white")
    sheet.paste(crop, (x + 10, y + 40))

sheet_path = OUTPUT_DIR / "candidate_comparison.png"
sheet.save(sheet_path)

print("\nComparison saved:", sheet_path)


'@ | Set-Content -Encoding UTF8 "recognition/reference_crop_preview.py"