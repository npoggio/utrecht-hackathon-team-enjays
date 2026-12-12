#!/usr/bin/env python3
"""Evaluate a door model on a labelled test set of 512x512 tiles (YOLO .txt labels).

Two results:
  1. Ultralytics' standard validation (precision, recall, mAP50, mAP50-95), comparable
     to the numbers printed during training.
  2. A threshold table: for each confidence threshold, true positives (doors found),
     false positives (wrong detections), false negatives (doors missed), precision,
     recall and F1. A detection is correct if it overlaps an unmatched labelled door
     with IoU >= --iou (default 0.5); each labelled door can be matched once.

Images and their .txt labels may sit in the same folder (as in data/test_set/test_out).

Usage (from the repo root):
  .venv/Scripts/python.exe src/evaluate_model.py
  .venv/Scripts/python.exe src/evaluate_model.py --model path/to/other.pt --test-dir data/test_set/test_out
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")

import numpy as np
import pandas as pd
from ultralytics import YOLO

from door_pipeline import MODEL_PATH, model_imgsz

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = REPO_ROOT / "data" / "test_set" / "test_out"
IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
THRESHOLDS = [0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8]


def read_labels(txt, w, h):
    """YOLO label file -> Nx4 array of xyxy boxes in pixels."""
    if not txt.exists():
        return np.zeros((0, 4))
    rows = [list(map(float, l.split()[1:5])) for l in txt.read_text().splitlines() if l.strip()]
    if not rows:
        return np.zeros((0, 4))
    a = np.array(rows)
    xc, yc, bw, bh = a[:, 0] * w, a[:, 1] * h, a[:, 2] * w, a[:, 3] * h
    return np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], axis=1)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def match(pred_boxes, pred_conf, gt, iou_thr):
    """Greedy matching, most confident prediction first. Returns a bool 'is TP' per prediction."""
    order = np.argsort(-pred_conf)
    ious = iou_matrix(pred_boxes[order], gt)
    taken = np.zeros(len(gt), bool)
    tp = np.zeros(len(pred_boxes), bool)
    for k, i in enumerate(order):
        if len(gt) == 0:
            break
        cand = np.where(~taken & (ious[k] >= iou_thr))[0]
        if len(cand):
            j = cand[np.argmax(ious[k, cand])]
            taken[j] = True
            tp[i] = True
    return tp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(MODEL_PATH))
    ap.add_argument("--test-dir", default=str(TEST_DIR))
    ap.add_argument("--iou", type=float, default=0.5, help="IoU needed to count a detection as correct")
    ap.add_argument("--imgsz", type=int, help="model input size; default: the size the model was trained at")
    ap.add_argument("--detail-threshold", type=float, default=0.25,
                    help="threshold for the per-image breakdown (default 0.25, the pipeline default)")
    ap.add_argument("--out", help="folder for the results CSVs (default: <test-dir>/../eval_<model name>)")
    args = ap.parse_args()

    test_dir = Path(args.test_dir).resolve()
    model = YOLO(args.model)
    imgsz = args.imgsz or model_imgsz(model)
    images = sorted(p for p in test_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    out_dir = Path(args.out) if args.out else test_dir.parent / f"eval_{Path(args.model).parent.parent.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Model {args.model} (input {imgsz}px) on {len(images)} images in {test_dir}\n")

    # --- 1. Ultralytics standard validation -------------------------------------
    yaml_path = out_dir / "test_data.yaml"
    yaml_path.write_text(f"path: {test_dir.as_posix()}\ntrain: .\nval: .\ntest: .\nnames:\n  0: door\n")
    metrics = model.val(data=str(yaml_path), split="test", imgsz=imgsz, batch=16, plots=False,
                        project=str(out_dir), name="ultralytics_val", exist_ok=True, verbose=False)
    std = dict(precision=metrics.box.mp, recall=metrics.box.mr,
               mAP50=metrics.box.map50, mAP50_95=metrics.box.map)

    # --- 2. Own threshold sweep ---------------------------------------------------
    rows = []  # one row per prediction
    n_gt = 0
    per_image = []
    for start in range(0, len(images), 16):
        batch = images[start:start + 16]
        for path, r in zip(batch, model.predict([str(p) for p in batch], imgsz=imgsz,
                                                conf=min(THRESHOLDS), verbose=False)):
            h, w = r.orig_shape
            gt = read_labels(path.with_suffix(".txt"), w, h)
            n_gt += len(gt)
            boxes = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            per_image.append((path.name, gt, boxes, conf))

    table = []
    for t in THRESHOLDS:
        tp = fp = 0
        for _, gt, boxes, conf in per_image:
            keep = conf >= t
            is_tp = match(boxes[keep], conf[keep], gt, args.iou)
            tp += int(is_tp.sum())
            fp += int((~is_tp).sum())
        fn = n_gt - tp
        p = tp / (tp + fp) if tp + fp else float("nan")
        rcl = tp / n_gt if n_gt else float("nan")
        f1 = 2 * p * rcl / (p + rcl) if tp else 0.0
        table.append(dict(threshold=t, detections=tp + fp, TP=tp, FP=fp, FN=fn,
                          precision=p, recall=rcl, F1=f1))
    table = pd.DataFrame(table)

    # Per-image detail at the chosen threshold, to look at mistakes.
    detail = []
    for name, gt, boxes, conf in per_image:
        keep = conf >= args.detail_threshold
        is_tp = match(boxes[keep], conf[keep], gt, args.iou)
        detail.append(dict(image=name, labelled=len(gt), detections=int(keep.sum()),
                           TP=int(is_tp.sum()), FP=int((~is_tp).sum()), FN=len(gt) - int(is_tp.sum())))
    detail = pd.DataFrame(detail)

    table.to_csv(out_dir / "threshold_table.csv", index=False)
    detail.to_csv(out_dir / f"per_image_at_{args.detail_threshold}.csv", index=False)

    print("\n=== Ultralytics standard metrics ===")
    for k, v in std.items():
        print(f"  {k:10s} {v:.3f}")
    print(f"\n=== Threshold table ({n_gt} labelled doors, {len(images)} images, IoU >= {args.iou}) ===")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    best = table.loc[table.F1.idxmax()]
    print(f"\nBest F1 {best.F1:.3f} at threshold {best.threshold}")
    print(f"Results written to {out_dir}")


if __name__ == "__main__":
    main()
