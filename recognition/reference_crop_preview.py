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

LEFT, RIGHT = 0.25, 0.75
TOP, BOTTOM = 0.15, 0.85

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

    crop.save(OUTPUT_DIR / f"{name.lower()}_candidate.png")
    crop.thumbnail((500, 420))
    previews.append((name, crop.copy()))

    print(f"{name}: {crop.size}")

sheet = Image.new("RGB", (1040, 940), "#182333")
draw = ImageDraw.Draw(sheet)

for index, (name, crop) in enumerate(previews):
    x = (index % 2) * 520
    y = (index // 2) * 470

    draw.text((x + 10, y + 10), name, fill="white")
    sheet.paste(crop, (x + 10, y + 40))

sheet.save(OUTPUT_DIR / "candidate_comparison.png")
print("Comparison image created successfully.")
