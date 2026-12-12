"""Combine all .txt label files in data/labels into a single file and report statistics."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS_DIR = REPO_ROOT / "data" / "labels"
OUTPUT_FILE = REPO_ROOT / "data" / "combined_labels.txt"
CENTERS_FILE = REPO_ROOT / "data" / "combined_label_centers.txt"
IMAGE_SIZE = 512  # tiles are IMAGE_SIZE x IMAGE_SIZE pixels


def label_center_px(values: list[str], image_size: int = IMAGE_SIZE) -> tuple[int, int]:
    """Return the (x, y) center pixel of a YOLO label line.

    YOLO format is: class x_center y_center width height, all as fractions of the
    image size. The class (index 0) is ignored; the center is x_center/y_center * size.
    """
    x_center, y_center = float(values[1]), float(values[2])
    return round(x_center * image_size), round(y_center * image_size)


def combine_labels(labels_dir: Path, output_file: Path, centers_file: Path) -> dict[str, int]:
    """Write every non-empty line from each .txt file in labels_dir to output_file,
    and write the center pixel of each label to centers_file as:
    <label file name> <x_center_px> <y_center_px>

    Returns a mapping of file name -> number of non-empty lines in that file.
    """
    counts: dict[str, int] = {}
    with output_file.open("w", encoding="utf-8") as out, centers_file.open("w", encoding="utf-8") as centers:
        for txt_file in sorted(labels_dir.glob("*.txt")):
            n = 0
            with txt_file.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        out.write(line + "\n")
                        cx, cy = label_center_px(line.split())
                        centers.write(f"{txt_file.stem} {cx} {cy}\n")
                        n += 1
            counts[txt_file.name] = n
    return counts


if __name__ == "__main__":
    counts = combine_labels(LABELS_DIR, OUTPUT_FILE, CENTERS_FILE)
    print(f"Wrote label center pixels to {CENTERS_FILE}")

    total_lines = sum(counts.values())
    non_empty = [n for n in counts.values() if n > 0]
    n_empty = len(counts) - len(non_empty)
    mean_non_empty = total_lines / len(non_empty) if non_empty else 0.0

    print(f"Combined {len(counts)} label files into {OUTPUT_FILE}")
    print(f"Total lines: {total_lines}")
    print(f"Files with lines: {len(non_empty)}")
    print(f"Files with 0 lines: {n_empty}")
    print(f"Mean lines per file (files with lines only): {mean_non_empty:.2f}")
