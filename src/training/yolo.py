import os
import re
import shutil
from pathlib import Path
import numpy as np
from PIL import Image

# Keep Ultralytics 100% offline
os.environ["YOLO_OFFLINE"] = "true"
os.environ["WANDB_DISABLED"] = "true"

from ultralytics import YOLO

# 1. Paths matching your exact workspace structure
SOURCE_DIR = Path("data/export/labels")       # Contains both .tif and .txt files
DATASET_DIR = Path("data/training")           # Output folder for train/val/test
WEIGHTS_PATH = Path("src/training/yolo11s.pt")
YAML_PATH = Path("data/training/doors.yaml")

# 2. Helper to extract spatial X/column coordinate so we split geographically
def get_spatial_key(path: Path):
    nums = [int(n) for n in re.findall(r"\d+", path.stem)]
    return nums if nums else [0]

# Find all .tif files and sort spatially
tif_files = sorted(SOURCE_DIR.glob("*.tif"), key=get_spatial_key)
if not tif_files:
    raise FileNotFoundError(f"No .tif files found in {SOURCE_DIR}")

# 3. Spatial Split: 70% train (West), 15% val (Middle), 15% test (East)
n = len(tif_files)
splits = {
    "train": tif_files[:int(0.70 * n)],
    "val":   tif_files[int(0.70 * n):int(0.85 * n)],
    "test":  tif_files[int(0.85 * n):]
}

print(f"Found {n} tiles -> Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])}")

# 4. Convert .tif -> 8-bit RGB .png and copy matching .txt labels
for split_name, files in splits.items():
    img_out_dir = DATASET_DIR / "images" / split_name
    lbl_out_dir = DATASET_DIR / "labels" / split_name
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    for tif_path in files:
        # Convert TIF to 8-bit RGB PNG
        with Image.open(tif_path) as img:
            arr = np.array(img)
            if arr.ndim == 3 and arr.shape[2] > 3:
                arr = arr[:, :, :3]  # Drop alpha/NIR band if present
            if arr.dtype != np.uint8:
                arr_min, arr_max = arr.min(), arr.max()
                arr = ((arr - arr_min) / (arr_max - arr_min) * 255).astype(np.uint8) if arr_max > arr_min else np.zeros_like(arr, dtype=np.uint8)
            
            Image.fromarray(arr).save(img_out_dir / f"{tif_path.stem}.png")

        # Copy matching .txt label file (or create empty file if background tile)
        txt_src = SOURCE_DIR / f"{tif_path.stem}.txt"
        txt_dst = lbl_out_dir / f"{tif_path.stem}.txt"
        if txt_src.exists():
            shutil.copy(txt_src, txt_dst)
        else:
            txt_dst.touch()

# 5. Automatically write data/training/doors.yaml
yaml_content = f"""path: {DATASET_DIR.resolve().as_posix()}
train: images/train
val: images/val
test: images/test

names:
  0: door
"""
YAML_PATH.write_text(yaml_content)
print(f"Saved config to {YAML_PATH}")

# 6. Train YOLO11s on CPU
model = YOLO(str(WEIGHTS_PATH))
model.train(
    data=str(YAML_PATH),
    imgsz=512,
    #device="cpu",
    epochs=60,
    batch=8,
    workers=4,
    amp=False,
    cache=True,
    degrees=15.0,
    hsv_v=0.4,
    hsv_s=0.4,
    fliplr=0.5,
    flipud=0.0,
    perspective=0.0,
    close_mosaic=10,
    project="runs",
    name="door_exp1"
)

# 7. Evaluate on the unseen geographic TEST split
best_model = YOLO("runs/detect/runs/door_exp1/weights/best.pt")
metrics = best_model.val(data=str(YAML_PATH), split="test", imgsz=512, device="cpu")
print(f"\nFinal Test mAP50: {metrics.box.map50:.4f}")