import json
import math
import random
import re
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from focoos import (
    DatasetLayout,
    DatasetSplitType,
    ModelManager,
    RuntimeType,
    Task,
    TrainerArgs,
)
from focoos.data import AutoDataset, get_default_by_task

# 1. Hardware Auto-Detection (CUDA GPU -> Apple Silicon MPS -> CPU)
if torch.cuda.is_available():
    DEVICE = "cuda"
    NUM_GPUS = 1
elif torch.backends.mps.is_available():
    # Note: RT-DETR ops may fall back to CPU on MPS; change to "cpu" if you hit op errors
    DEVICE = "mps"
    NUM_GPUS = 0
else:
    DEVICE = "cpu"
    NUM_GPUS = 0

print(f"Running on device: {DEVICE} (num_gpus={NUM_GPUS})")

# 2. Paths & Settings
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = PROJECT_ROOT / "data" / "export" / "labels"   # Contains both .tif and .txt files
DATASET_DIR = PROJECT_ROOT / "data" / "training_focoos"   # Output folder in Roboflow COCO layout
MODEL_NAME = "fai-detr-m-coco"                # Lighter STDC-2 backbone (best for CPU/Mac)
IMG_SIZE = 512
EPOCHS = 15
BATCH_SIZE = 8 if DEVICE == "mps" else 4      # Smaller batch size to avoid CPU RAM spikes
MAX_EMPTY_RATIO = 0.20                        # Cap empty images at 20% of a split
RANDOM_SEED = 42

# 3. Helpers
def get_spatial_key(path: Path):
    nums = [int(n) for n in re.findall(r"\d+", path.stem)]
    return nums if nums else [0]

def get_valid_annotations(tif_path: Path):
    txt_src = SOURCE_DIR / f"{tif_path.stem}.txt"
    if not txt_src.exists():
        return []
    boxes = []
    for line in txt_src.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 5:
            cls_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
            boxes.append((cls_id, xc, yc, bw, bh))
    return boxes

def filter_empty_images(files: list[Path], max_empty_ratio: float = 0.20, seed: int = 42) -> list[Path]:
    non_empty = []
    empty = []
    for f in files:
        if get_valid_annotations(f):
            non_empty.append(f)
        else:
            empty.append(f)

    total = len(files)
    if total == 0 or not empty:
        return files

    current_empty_ratio = len(empty) / total
    if current_empty_ratio <= max_empty_ratio:
        return files

    # Keep enough empty images so empty / (non_empty + empty_kept) <= max_empty_ratio
    if non_empty:
        max_empty_allowed = int((max_empty_ratio / (1.0 - max_empty_ratio)) * len(non_empty))
    else:
        max_empty_allowed = max(1, int(total * max_empty_ratio))

    rng = random.Random(seed)
    kept_empty = rng.sample(empty, min(len(empty), max_empty_allowed))

    # Re-sort spatially so geographic order is preserved
    filtered = sorted(non_empty + kept_empty, key=get_spatial_key)
    return filtered

tif_files = sorted(SOURCE_DIR.glob("*.tif"), key=get_spatial_key)
if not tif_files:
    raise FileNotFoundError(f"No .tif files found in {SOURCE_DIR}")

# 4. Spatial Split: 70% train (West), 15% val (Middle), 15% test (East)
n = len(tif_files)
raw_splits = {
    "train": tif_files[:int(0.70 * n)],
    "valid": tif_files[int(0.70 * n):int(0.85 * n)],
    "test":  tif_files[int(0.85 * n):],
}

# Filter empty images if they exceed 20%
# Tip: If you want valid/test to reflect real-world empty density, only filter "train"
splits = {}
for split_name, files in raw_splits.items():
    filtered_files = filter_empty_images(files, max_empty_ratio=MAX_EMPTY_RATIO, seed=RANDOM_SEED)
    splits[split_name] = filtered_files
    print(f"[{split_name}] Kept {len(filtered_files)}/{len(files)} images after empty-frame filtering")

# 5. Convert .tif -> 8-bit RGB .png and build COCO _annotations.coco.json per split
if DATASET_DIR.exists():
    shutil.rmtree(DATASET_DIR)  # Prevent stale images from previous runs

for split_name, files in splits.items():
    split_dir = DATASET_DIR / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    coco_data = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "door", "supercategory": "door"}],
    }
    ann_id = 1

    for img_id, tif_path in enumerate(files, start=1):
        with Image.open(tif_path) as img:
            arr = np.array(img)
            if arr.ndim == 3 and arr.shape[2] > 3:
                arr = arr[:, :, :3]
            if arr.dtype != np.uint8:
                arr_min, arr_max = arr.min(), arr.max()
                arr = (
                    ((arr - arr_min) / (arr_max - arr_min) * 255).astype(np.uint8)
                    if arr_max > arr_min
                    else np.zeros_like(arr, dtype=np.uint8)
                )

            h, w = arr.shape[:2]
            png_name = f"{tif_path.stem}.png"
            Image.fromarray(arr).save(split_dir / png_name)

        coco_data["images"].append({
            "id": img_id,
            "file_name": png_name,
            "width": w,
            "height": h,
        })

        for cls_id, xc, yc, bw, bh in get_valid_annotations(tif_path):
                    abs_w = bw * w
                    abs_h = bh * h
                    x_min = max(0.0, (xc - bw / 2.0) * w)
                    y_min = max(0.0, (yc - bh / 2.0) * h)
                    x_max = min(float(w), (xc + bw / 2.0) * w)
                    y_max = min(float(h), (yc + bh / 2.0) * h)
                    abs_w = x_max - x_min
                    abs_h = y_max - y_min
                    if abs_w <= 1.0 or abs_h <= 1.0:
                        continue

                    coco_data["annotations"].append({
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cls_id + 1,  # 1-based COCO category ID
                        "bbox": [x_min, y_min, abs_w, abs_h],
                        "area": abs_w * abs_h,
                        "iscrowd": 0,
                    })
                    ann_id += 1

    print(
                f"[{split_name}] {len(coco_data['images'])} images, "
                f"{len(coco_data['annotations'])} annotations"
    )

    (split_dir / "_annotations.coco.json").write_text(json.dumps(coco_data, indent=2))

# 6. Load datasets via Focoos AutoDataset
task = Task.DETECTION
auto_dataset = AutoDataset(
    dataset_name=str(DATASET_DIR.resolve()),
    task=task,
    layout=DatasetLayout.ROBOFLOW_COCO,
)

train_augs, val_augs = get_default_by_task(task, IMG_SIZE, advanced=True)
train_dataset = auto_dataset.get_split(augs=train_augs, split=DatasetSplitType.TRAIN)
val_dataset = auto_dataset.get_split(augs=val_augs, split=DatasetSplitType.VAL)

# Replace line 161 with this to load your actual geographic "test" split:
TEST_WRAPPER_DIR = PROJECT_ROOT / "data" / "training_focoos_test_eval"
if TEST_WRAPPER_DIR.exists():
    shutil.rmtree(TEST_WRAPPER_DIR)
TEST_WRAPPER_DIR.mkdir(parents=True, exist_ok=True)
(TEST_WRAPPER_DIR / "valid").symlink_to((DATASET_DIR / "test").resolve(), target_is_directory=True)

test_auto_dataset = AutoDataset(
    dataset_name=str(TEST_WRAPPER_DIR.resolve()),
    task=task,
    layout=DatasetLayout.ROBOFLOW_COCO,
)
test_dataset = test_auto_dataset.get_split(augs=val_augs, split=DatasetSplitType.VAL)



# 7. Train on detected device
model = ModelManager.get(MODEL_NAME)

iters_per_epoch = max(1, math.ceil(len(splits["train"]) / BATCH_SIZE))
max_iters = iters_per_epoch * EPOCHS

args = TrainerArgs(
    run_name="door_exp1",
    output_dir="runs/focoos",
    device=DEVICE,
    num_gpus=NUM_GPUS,
    batch_size=BATCH_SIZE,
    max_iters=max_iters,
    eval_period=iters_per_epoch * 3,             # Evaluate every 3 epochs (5 total evals)
    learning_rate=1e-4,
    workers=0 if DEVICE in ("cpu", "mps") else 4,
    sync_to_hub=False,
)

model.train(args, train_dataset, val_dataset)

# 8. Evaluate on the unseen geographic TEST split
best_model = ModelManager.get("runs/focoos/door_exp1")
metrics = best_model.eval(args, test_dataset)
print("\nFinal Test Metrics:", metrics)

# 9. Export for fast CPU / Mac inference & run sample detection
export_dir = Path("runs/focoos/door_exp1/exported")
infer_model = best_model.export(
    runtime_type=RuntimeType.ONNX_CPU,  # Cross-platform CPU & Apple Silicon ONNX runtime
    out_dir=str(export_dir),
    image_size=IMG_SIZE,
    overwrite=True,
)

sample_test_img = DATASET_DIR / "test" / f"{splits['test'][0].stem}.png"
result = infer_model.infer(str(sample_test_img), threshold=0.5, annotate=True)

for det in result.detections:
    print(f"Detected: {det.label} | Conf: {det.conf:.3f} | BBox: {det.bbox}")

Image.fromarray(result.image).save("runs/focoos/door_exp1/sample_detection.png")
