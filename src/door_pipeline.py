#!/usr/bin/env python3
"""End-to-end door pipeline: oblique image -> door detections -> 3DBAG building + coordinates.

For each selected image in the oblique GeoPackage:
  1. download the full-resolution image (cached in data/tmp),
  2. cut it into 512x512 overlapping tiles (same grid as the training tiles),
  3. run the YOLO door model on every tile,
  4. shift tile boxes to full-image pixels and drop duplicates from tile overlaps (NMS),
  5. cast a ray through each door's pixel and intersect it with 3DBAG LoD2.2
     (functions from projection_batch.py),
  6. write one row per door with its building id, BAG address, RD New / NAP and WGS84 coordinates.

Examples (from the repo root):
  .venv/Scripts/python.exe src/door_pipeline.py --names 2026_03_19_02_A_12048120336_R_hrl
  .venv/Scripts/python.exe src/door_pipeline.py --limit 2 --sign both
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import torch
from torchvision.ops import nms
from ultralytics import YOLO

import projection_batch as pb
from bag_addresses import add_addresses
from tiling import get_static_overlapping_grid

REPO_ROOT = Path(__file__).resolve().parent.parent
GPKG_PATH = REPO_ROOT / "data" / "obliek_hackathon2026.gpkg"
GPKG_LAYER = "obliek_hackathon2026"
MODEL_PATH = REPO_ROOT / "runs" / "detect" / "runs" / "door_exp1" / "weights" / "best.pt"
IMAGE_CACHE = REPO_ROOT / "data" / "tmp"
OUTPUT_DIR = REPO_ROOT / "data" / "output"
BAG_CACHE = REPO_ROOT / "data" / "3dbag_cache"

TILE_SIZE = 512   # must match training
TILE_OVERLAP = 50  # same overlap used to make data/export
BATCH_SIZE = 16


# --- 1. Images -----------------------------------------------------------------

def load_cameras(path=GPKG_PATH, layer=GPKG_LAYER):
    return gpd.read_file(path, layer=layer)


def get_image(row, cache_dir=IMAGE_CACHE):
    """Return the full image as a BGR uint8 array, downloading it once into cache_dir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{row.BESTANDSNAAM}.tif"
    if not path.exists():
        print(f"  downloading {row.BESTANDSNAAM} (~70-90 MB)...", flush=True)
        response = requests.get(row.PRESIGNED_URL, timeout=600)
        response.raise_for_status()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(response.content)
        tmp.replace(path)
    # IMREAD_COLOR gives 3-channel BGR uint8, the same layout cv2 used when the
    # training tiles were written and that Ultralytics expects for numpy input.
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Could not read {path}")
    return img


# --- 2-4. Tile, detect, map to full-image pixels -------------------------------

def detect_doors(img, model, conf=0.25, nms_iou=0.5):
    """Run the model over overlapping tiles and return detections in full-image pixels.

    Columns: x1, y1, x2, y2 (box), conf, u, v (box centre: the pixel we raycast),
    tile_x0, tile_y0 (top-left of the tile the box came from).
    """
    h, w = img.shape[:2]
    tiles = get_static_overlapping_grid((w, h), (TILE_SIZE, TILE_SIZE), TILE_OVERLAP)

    rows = []
    for start in range(0, len(tiles), BATCH_SIZE):
        batch = tiles[start:start + BATCH_SIZE]
        crops = [img[y0:y1, x0:x1] for x0, x1, y0, y1 in batch]
        results = model.predict(crops, imgsz=TILE_SIZE, conf=conf, verbose=False)
        for (x0, _, y0, _), r in zip(batch, results):
            for (bx1, by1, bx2, by2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                # local tile pixels -> global image pixels
                rows.append(dict(x1=bx1 + x0, y1=by1 + y0, x2=bx2 + x0, y2=by2 + y0,
                                 conf=c, tile_x0=x0, tile_y0=y0))
        print(f"\r  tiles {min(start + BATCH_SIZE, len(tiles))}/{len(tiles)}", end="", flush=True)
    print()

    dets = pd.DataFrame(rows, columns=["x1", "y1", "x2", "y2", "conf", "tile_x0", "tile_y0"])
    if dets.empty:
        return dets.assign(u=[], v=[])

    # Doors in the overlap strip are seen by two (or four) tiles: keep the best box.
    keep = nms(torch.tensor(dets[["x1", "y1", "x2", "y2"]].values, dtype=torch.float32),
               torch.tensor(dets["conf"].values, dtype=torch.float32), nms_iou)
    dets = dets.iloc[keep.numpy()].reset_index(drop=True)
    dets["u"] = (dets.x1 + dets.x2) / 2
    dets["v"] = (dets.y1 + dets.y2) / 2
    return dets


def save_overlay(img, dets, path, max_width=4000):
    """Downscaled copy of the image with detection boxes, for a visual check."""
    scale = max_width / img.shape[1]
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for d in dets.itertuples():
        p1 = (int(d.x1 * scale), int(d.y1 * scale))
        p2 = (int(d.x2 * scale), int(d.y2 * scale))
        cv2.rectangle(small, p1, p2, (0, 0, 255), 2)
        cv2.putText(small, f"{d.conf:.2f}", (p1[0], p1[1] - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 85])


# --- 5-6. Raycast into 3DBAG -----------------------------------------------------

def geolocate_detections(dets, camera, signs, session, building_cache,
                         zmin=pb.DEFAULT_ZMIN, zmax=pb.DEFAULT_ZMAX):
    """Raycast every detection; return one result row per (detection, sign)."""
    pose = [float(camera[c]) for c in pb.POSE_COLUMNS]
    out_rows = []
    for i, det in enumerate(dets.itertuples(index=False)):
        for s in signs:
            out = det._asdict()
            out.update(image_id=camera["BESTANDSNAAM"], raster_sign=s)
            try:
                C, d = pb.construct_ray(det.u, det.v, *pose, s)
                bbox = pb.search_bbox(C, d, zmin, zmax)
                if bbox not in building_cache:
                    pages = pb.fetch_pages(bbox, BAG_CACHE, session)
                    count, matched = pb.feature_counts(pages)
                    building_cache[bbox] = (list(pb.surfaces(pages)), count, matched)
                polygons, count, matched = building_cache[bbox]
                out.update(pb.geolocate(C, d, polygons, zmin, zmax))
                out.update(bbox=str(bbox), features_loaded=count, features_matched=matched)
            except Exception as e:
                out.update(status="error", error=str(e))
            out_rows.append(out)
        print(f"\r  raycast {i + 1}/{len(dets)}", end="", flush=True)
    print()
    return out_rows


def write_outputs(results, out_dir):
    df = pd.DataFrame(results)
    lead = ["image_id", "raster_sign", "status", "building_id", "surface",
            "rd_x", "rd_y", "nap_z", "latitude", "longitude", "conf", "u", "v"]
    df = df[[c for c in lead if c in df] + [c for c in df if c not in lead]]
    if "building_id" in df:
        df = add_addresses(df)  # BAG addresses via PDOK, cached per building
    # Everything, including no_hit / roof hits / errors, for debugging.
    df.to_csv(out_dir / "doors_all.csv", index=False)

    # Accepted doors: the ray hit a wall that faces the camera.
    hits = df[df["status"] == "wall_candidate"]
    csv_path = out_dir / "doors.csv"
    hits.to_csv(csv_path, index=False)
    gpkg_path = out_dir / "doors.gpkg"
    if not hits.empty:
        gdf = gpd.GeoDataFrame(hits, crs=28992,
                               geometry=gpd.points_from_xy(hits.rd_x, hits.rd_y, hits.nap_z))
        gdf.to_file(gpkg_path, layer="doors", driver="GPKG")
    return df, hits, csv_path, gpkg_path if not hits.empty else None


# --- CLI -------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pick = ap.add_mutually_exclusive_group()
    pick.add_argument("--names", nargs="+", help="BESTANDSNAAM values to process")
    pick.add_argument("--limit", type=int, default=1, help="process the first N images (default 1)")
    ap.add_argument("--model", default=str(MODEL_PATH))
    ap.add_argument("--conf", type=float, default=0.5, help="detection confidence threshold")
    ap.add_argument("--nms-iou", type=float, default=0.5)
    ap.add_argument("--sign", choices=["-1", "1", "both"], default="-1",
                    help="raster axis sign for construct_ray; -1 gave 191/203 wall hits vs 8/203 "
                         "for +1 in the 2026-12-12 baseline")
    ap.add_argument("--max-detections", type=int,
                    help="only raycast the N most confident detections per image (for quick tests)")
    ap.add_argument("--skip-raycast", action="store_true", help="stop after detection")
    ap.add_argument("--out", default=str(OUTPUT_DIR))
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cameras = load_cameras()
    if args.names:
        selected = cameras[cameras.BESTANDSNAAM.isin(args.names)]
        missing = set(args.names) - set(selected.BESTANDSNAAM)
        if missing:
            raise SystemExit(f"Not in the GeoPackage: {sorted(missing)}")
    else:
        selected = cameras.head(args.limit)

    model = YOLO(args.model)
    signs = [-1, 1] if args.sign == "both" else [int(args.sign)]
    session = pb.make_session()
    building_cache = {}
    results, all_dets = [], []

    for n, (_, camera) in enumerate(selected.iterrows(), 1):
        name = camera.BESTANDSNAAM
        print(f"[{n}/{len(selected)}] {name}")
        img = get_image(camera)

        dets = detect_doors(img, model, args.conf, args.nms_iou)
        print(f"  {len(dets)} doors detected")
        save_overlay(img, dets, out_dir / f"{name}_detections.jpg")
        all_dets.append(dets.assign(image_id=name))

        if args.skip_raycast or dets.empty:
            continue
        if args.max_detections:
            dets = dets.nlargest(args.max_detections, "conf")
        results += geolocate_detections(dets, camera, signs, session, building_cache)

    pd.concat(all_dets).to_csv(out_dir / "detections_pixels.csv", index=False)
    print(f"Wrote pixel detections to {out_dir / 'detections_pixels.csv'}")
    if results:
        df, hits, csv_path, gpkg_path = write_outputs(results, out_dir)
        print(df.groupby(["raster_sign", "status"]).size().to_string())
        print(f"Kept {len(hits)} of {len(df)} rows (wall hits) -> {csv_path}"
              + (f" and {gpkg_path}" if gpkg_path else "") + f"; all rows in {out_dir / 'doors_all.csv'}")


if __name__ == "__main__":
    main()
