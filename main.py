from pathlib import Path

from src.vision_lib.geometry_service import GeometryService

geometry = GeometryService()


def process_labels(label_path):
    path = Path(label_path)
    if not path.exists():
        print(f"WARN: Folder {label_path} not found.")
        return

    txt_files = list(path.glob("*.txt"))
    print(f"Processing {len(txt_files)} files in: {label_path}")

    for txt_file in txt_files:
        with open(txt_file, "r") as f:
            lines = f.readlines()

        new_lines = []
        for line in lines:
            obb_line = geometry.get_obb_from_yolo(line)
            if obb_line:
                new_lines.append(obb_line)

        with open(txt_file, "w") as f:
            f.write("\n".join(new_lines))


def main():
    base_path = Path("coco")

    folders_to_process = ["labels/train2017", "labels/val2017"]

    for folder in folders_to_process:
        full_path = base_path / folder
        process_labels(full_path)

    print("Conversion completed successfully!")


if __name__ == "__main__":
    main()
