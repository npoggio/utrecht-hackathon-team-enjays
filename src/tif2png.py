from pathlib import Path
import numpy as np
from PIL import Image

input_dir = Path("raw_tifs")          # Folder containing your .tif files
output_dir = Path("converted_pngs")   # Output folder for .png files
output_dir.mkdir(parents=True, exist_ok=True)

for tif_path in input_dir.glob("*.tif"):
    with Image.open(tif_path) as img:
        arr = np.array(img)

        # 1. Keep only the first 3 channels (RGB) if 4-band (RGBN / RGBA)
        if arr.ndim == 3 and arr.shape[2] > 3:
            arr = arr[:, :, :3]

        # 2. Scale 16-bit data down to 8-bit (0-255) cleanly if needed
        if arr.dtype != np.uint8:
            arr_min, arr_max = arr.min(), arr.max()
            if arr_max > arr_min:
                arr = ((arr - arr_min) / (arr_max - arr_min) * 255).astype(np.uint8)
            else:
                arr = np.zeros_like(arr, dtype=np.uint8)

        # 3. Save as lossless PNG with the exact same filename
        out_path = output_dir / f"{tif_path.stem}.png"
        Image.fromarray(arr).save(out_path)

print("Conversion complete!")