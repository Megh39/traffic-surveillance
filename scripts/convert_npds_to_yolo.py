
import json
import shutil
from pathlib import Path

SOURCE_IMAGES = Path("data/iurs_npd")
SOURCE_ANNOTATIONS = Path("data/processed_npds")
OUTPUT_DIR = Path("data/npds_yolo")

SPLITS = ["train", "valid", "test"]
MIN_BOX_SIZE = 2.0


def convert_split(split):
    print(f"\nProcessing {split.upper()}...")

    annotation_file = (
        SOURCE_ANNOTATIONS / split / "_annotations.coco.json"
    )

    image_output = OUTPUT_DIR / "images" / split
    label_output = OUTPUT_DIR / "labels" / split

    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    with open(annotation_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    images = {
        image["id"]: image
        for image in data["images"]
    }

    annotations_by_image = {
        image_id: []
        for image_id in images
    }

    for annotation in data["annotations"]:
        annotations_by_image[annotation["image_id"]].append(
            annotation
        )

    converted_images = 0
    converted_annotations = 0
    rejected_annotations = 0

    for image_id, image in images.items():
        filename = Path(image["file_name"])

        source_path = SOURCE_IMAGES / split / filename
        destination_path = image_output / filename

        if not source_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {source_path}"
            )

        destination_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy2(source_path, destination_path)

        image_width = float(image["width"])
        image_height = float(image["height"])

        label_path = (
            label_output / filename.with_suffix(".txt")
        )

        label_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        label_lines = []

        for annotation in annotations_by_image[image_id]:
            x, y, width, height = annotation["bbox"]

            x1 = max(0.0, min(image_width, float(x)))
            y1 = max(0.0, min(image_height, float(y)))

            x2 = max(
                0.0,
                min(image_width, float(x + width))
            )
            y2 = max(
                0.0,
                min(image_height, float(y + height))
            )

            box_width = x2 - x1
            box_height = y2 - y1

            if (
                box_width < MIN_BOX_SIZE
                or box_height < MIN_BOX_SIZE
            ):
                rejected_annotations += 1
                continue

            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0

            normalized_x = center_x / image_width
            normalized_y = center_y / image_height
            normalized_width = box_width / image_width
            normalized_height = box_height / image_height

            label_lines.append(
                f"0 {normalized_x:.8f} "
                f"{normalized_y:.8f} "
                f"{normalized_width:.8f} "
                f"{normalized_height:.8f}"
            )

            annotation["bbox"] = [
                x1,
                y1,
                box_width,
                box_height,
            ]
            annotation["area"] = box_width * box_height

            converted_annotations += 1

        with open(label_path, "w", encoding="utf-8") as file:
            file.write("\n".join(label_lines))

        converted_images += 1

    # Keep the processed COCO annotations internally consistent.
    with open(annotation_file, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

    print("Images copied:", converted_images)
    print("Annotations converted:", converted_annotations)
    print("Rejected annotations:", rejected_annotations)
    print("Image directory:", image_output)
    print("Label directory:", label_output)


def create_dataset_yaml():
    yaml_path = OUTPUT_DIR / "dataset.yaml"
    absolute_path = OUTPUT_DIR.resolve().as_posix()

    yaml_content = (
        f"path: {absolute_path}\n"
        "train: images/train\n"
        "val: images/valid\n"
        "test: images/test\n"
        "\n"
        "names:\n"
        "  0: number_plate\n"
    )

    with open(yaml_path, "w", encoding="utf-8") as file:
        file.write(yaml_content)

    print("\nDataset configuration created:", yaml_path)


def main():
    print("NPDS-v2 YOLO DATASET CONVERSION")
    print("=" * 45)

    for split in SPLITS:
        convert_split(split)

    create_dataset_yaml()

    print("\nCONVERSION COMPLETE")
    print("Dataset directory:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
