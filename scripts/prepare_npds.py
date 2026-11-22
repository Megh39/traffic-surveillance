
import json
from pathlib import Path
from collections import Counter

SOURCE_DIR = Path("data/iurs_npd")
OUTPUT_DIR = Path("data/processed_npds")

SPLITS = ["train", "valid", "test"]
MIN_BOX_SIZE = 2.0


def prepare_split(split):
    source_file = SOURCE_DIR / split / "_annotations.coco.json"
    output_folder = OUTPUT_DIR / split
    output_folder.mkdir(parents=True, exist_ok=True)

    with open(source_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    images = {
        image["id"]: image
        for image in data["images"]
    }

    normalized_annotations = []
    clipped_count = 0
    rejected_count = 0
    category_counts = Counter()

    for annotation in data["annotations"]:
        image = images.get(annotation["image_id"])

        if image is None:
            rejected_count += 1
            continue

        x, y, width, height = annotation["bbox"]

        image_width = image["width"]
        image_height = image["height"]

        # Original bounding-box boundaries
        x1 = x
        y1 = y
        x2 = x + width
        y2 = y + height

        # Clip boundaries to image dimensions
        clipped_x1 = max(0.0, min(float(image_width), x1))
        clipped_y1 = max(0.0, min(float(image_height), y1))
        clipped_x2 = max(0.0, min(float(image_width), x2))
        clipped_y2 = max(0.0, min(float(image_height), y2))

        new_width = clipped_x2 - clipped_x1
        new_height = clipped_y2 - clipped_y1

        was_clipped = (
            clipped_x1 != x1
            or clipped_y1 != y1
            or clipped_x2 != x2
            or clipped_y2 != y2
        )

        if new_width < MIN_BOX_SIZE or new_height < MIN_BOX_SIZE:
            rejected_count += 1
            continue

        if was_clipped:
            clipped_count += 1

        # Normalize every annotation to one class
        normalized = annotation.copy()
        normalized["bbox"] = [
            clipped_x1,
            clipped_y1,
            new_width,
            new_height,
        ]
        normalized["category_id"] = 1

        normalized_annotations.append(normalized)
        category_counts[1] += 1

    # Keep one category definition
    output_data = {
        "info": data.get("info", {}),
        "licenses": data.get("licenses", []),
        "images": data["images"],
        "annotations": normalized_annotations,
        "categories": [
            {
                "id": 1,
                "name": "Number-Plate",
                "supercategory": "none",
            }
        ],
    }

    output_file = output_folder / "_annotations.coco.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(output_data, file, indent=2)

    print(f"\n{'=' * 45}")
    print(f"SPLIT: {split.upper()}")
    print(f"{'=' * 45}")
    print("Images:", len(data["images"]))
    print("Original annotations:", len(data["annotations"]))
    print("Retained annotations:", len(normalized_annotations))
    print("Clipped annotations:", clipped_count)
    print("Rejected annotations:", rejected_count)
    print("Output:", output_file)

    return len(normalized_annotations)


def main():
    print("NPDS DATASET PREPARATION")
    print("=" * 45)

    total_annotations = 0

    for split in SPLITS:
        total_annotations += prepare_split(split)

    print(f"\n{'=' * 45}")
    print("PREPARATION COMPLETE")
    print("Total retained annotations:", total_annotations)
    print("Output directory:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
