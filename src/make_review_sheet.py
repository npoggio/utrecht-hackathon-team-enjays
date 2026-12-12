#!/usr/bin/env python3
"""Build an Excel review sheet for a random sample of pipeline doors.

For each sampled door the sheet shows a crop of the oblique photo around the
detection box, plus clickable Street View / Google Maps / BAG viewer links at the
door's location, and dropdowns to mark:
  A. is it really a door in the photo?           (checks the model)
  B. is it on the right building and wall?       (checks the geometry)
A Summary sheet turns the marks into precision numbers.

Usage (from the repo root):
  .venv/Scripts/python.exe src/make_review_sheet.py data/output/v2_baseline --n 40
"""
import argparse
import math
from pathlib import Path

import cv2
import geopandas as gpd
import pandas as pd
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_CACHE = REPO_ROOT / "data" / "tmp"
GPKG_PATH = REPO_ROOT / "data" / "obliek_hackathon2026.gpkg"

CROP_CONTEXT = 4   # crop side = CROP_CONTEXT x the box's longest side
CROP_MIN = 200     # ...but at least this many pixels
THUMB = 220        # size of the crop shown in Excel, in pixels


def crop_door(img, r):
    """Square crop around the detection box, with the box drawn in red."""
    cx, cy = r.u, r.v
    side = max(CROP_MIN, CROP_CONTEXT * max(r.x2 - r.x1, r.y2 - r.y1))
    h, w = img.shape[:2]
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    crop = img[y0:y1, x0:x1].copy()
    cv2.rectangle(crop, (int(r.x1 - x0), int(r.y1 - y0)), (int(r.x2 - x0), int(r.y2 - y0)),
                  (0, 0, 255), 2)
    scale = THUMB / max(crop.shape[:2])
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def heading_deg(cam_x, cam_y, x, y):
    """Compass heading from the camera towards the hit, so Street View faces the wall."""
    return math.degrees(math.atan2(x - cam_x, y - cam_y)) % 360


def links(r, heading):
    lat, lon = r.latitude, r.longitude
    bag_id = str(r.building_id).rsplit(".", 1)[-1]
    return {
        "Street View": (f"https://www.google.com/maps/@?api=1&map_action=pano"
                        f"&viewpoint={lat:.6f},{lon:.6f}&heading={heading:.0f}&pitch=5&fov=80"),
        "Google Maps": f"https://www.google.com/maps/search/?api=1&query={lat:.7f},{lon:.7f}",
        "BAG viewer": f"https://bagviewer.kadaster.nl/lvbag/bag-viewer/?objectId={bag_id}",
    }


def address_label(r):
    """'Street 12 1234AB', or a note when the building has no address / was not looked up."""
    if "nearest_address" not in r or pd.isna(r.get("n_addresses")):
        return "(not looked up)"
    if r.n_addresses == 0 or pd.isna(r.nearest_address):
        return "(no address: shed/garage/annex?)"
    return f"{r.nearest_address} {r.postcode or ''}".strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="pipeline output folder containing doors.csv")
    ap.add_argument("--n", type=int, default=40, help="number of doors to sample")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    doors = pd.read_csv(run_dir / "doors.csv")
    sample = doors.sample(min(args.n, len(doors)), random_state=args.seed).reset_index(drop=True)
    cameras = gpd.read_file(GPKG_PATH).set_index("BESTANDSNAAM")

    crop_dir = run_dir / "review_crops"
    crop_dir.mkdir(exist_ok=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "Review"
    headers = ["#", "Photo crop (red box = detection)", "A: door in photo?", "B: right building & wall?",
               "Both correct", "Notes", "Street View", "Google Maps", "BAG viewer",
               "Nearest address (search this in BAG / 3DBAG)", "Addresses in building", "conf", "building_id", "latitude", "longitude", "rd_x", "rd_y", "nap_z",
               "image_id", "u", "v", "Google Maps URL (copy)"]
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="305496")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "C2"

    yes_no = DataValidation(type="list", formula1='"yes,no,unsure"', allow_blank=True)
    ws.add_data_validation(yes_no)

    img_cache = {}
    for i, r in sample.iterrows():
        row = i + 2
        if r.image_id not in img_cache:
            img_cache.clear()  # keep at most one ~450 MB image in memory
            img_cache[r.image_id] = cv2.imread(str(IMAGE_CACHE / f"{r.image_id}.tif"), cv2.IMREAD_COLOR)
        crop_path = crop_dir / f"{i + 1:03d}.png"
        cv2.imwrite(str(crop_path), crop_door(img_cache[r.image_id], r))

        cam = cameras.loc[r.image_id]
        link = links(r, heading_deg(cam.X, cam.Y, r.rd_x, r.rd_y))
        ws.append([i + 1, None, None, None,
                   f'=IF(OR(C{row}="",D{row}=""),"",IF(AND(C{row}="yes",D{row}="yes"),"yes","no"))',
                   None, "Street View ↗", f"{r.latitude:.6f}, {r.longitude:.6f} ↗", "BAG viewer ↗",
                   address_label(r), None if pd.isna(r.get("n_addresses")) else int(r.n_addresses),
                   round(r.conf, 3), r.building_id, round(r.latitude, 6), round(r.longitude, 6),
                   round(r.rd_x, 2), round(r.rd_y, 2), round(r.nap_z, 2),
                   r.image_id, round(r.u), round(r.v), link["Google Maps"]])
        for col, name in zip("GHI", ["Street View", "Google Maps", "BAG viewer"]):
            ws[f"{col}{row}"].hyperlink = link[name]
            ws[f"{col}{row}"].style = "Hyperlink"
        yes_no.add(f"C{row}:D{row}")
        ws.add_image(XLImage(str(crop_path)), f"B{row}")
        ws.row_dimensions[row].height = THUMB * 0.75 + 4  # points
        for c in ws[row]:
            c.alignment = Alignment(vertical="center", wrap_text=c.column_letter == "F")

    widths = {"A": 5, "B": THUMB / 7 + 2, "C": 12, "D": 14, "E": 10, "F": 30, "G": 13, "H": 22,
              "I": 13, "J": 32, "K": 11, "L": 7, "M": 32, "N": 11, "O": 11, "P": 11, "Q": 11,
              "R": 7, "S": 36, "T": 7, "U": 7, "V": 70}
    for col, wdt in widths.items():
        ws.column_dimensions[col].width = wdt

    last = len(sample) + 1
    s = wb.create_sheet("Summary")
    rows = [
        ("Doors sampled", f"=COUNTA(Review!A2:A{last})"),
        ("Reviewed (A and B filled)", f'=COUNTIF(Review!E2:E{last},"yes")+COUNTIF(Review!E2:E{last},"no")'),
        ("", ""),
        ("A: real door in photo (yes / answered)",
         f'=IFERROR(COUNTIF(Review!C2:C{last},"yes")/(COUNTIF(Review!C2:C{last},"yes")+COUNTIF(Review!C2:C{last},"no")),"")'),
        ("B: right building & wall (yes / answered)",
         f'=IFERROR(COUNTIF(Review!D2:D{last},"yes")/(COUNTIF(Review!D2:D{last},"yes")+COUNTIF(Review!D2:D{last},"no")),"")'),
        ("Overall precision: both correct", f'=IFERROR(COUNTIF(Review!E2:E{last},"yes")/B2,"")'),
        ("", ""),
        ("'unsure' answers are left out of the A and B rates.", ""),
        ("Run folder", str(run_dir)),
        ("Sample", f"{len(sample)} of {len(doors)} doors, random seed {args.seed}"),
    ]
    for label, value in rows:
        s.append([label, value])
    for ref in ("B4", "B5", "B6"):
        s[ref].number_format = "0%"
    for ref in ("A4", "A5", "A6"):
        s[ref].font = Font(bold=True)
    s.column_dimensions["A"].width = 48
    s.column_dimensions["B"].width = 40

    h = wb.create_sheet("How to review")
    for line in [
        "For each row:",
        "A. Look at the crop (red box). Is it a door, i.e. an entrance at ground level? Window, garage, shop window, shadow = no.",
        "B. Click Street View (it opens facing the wall from the camera's direction; drag if needed).",
        "   Is there a door at that spot on that building? Use BAG viewer to check which building the id is.",
        "   Mark B 'yes' only if the location is right. If A was 'no', judge B as: is the point on the wall where the box was?",
        "Pick yes / no / unsure from the dropdowns. 'Both correct' and the Summary sheet update automatically.",
        "Notes: write what it actually was (window, garage, wrong building, tree...) - this tells us what to fix.",
    ]:
        h.append([line])
    h.column_dimensions["A"].width = 120

    out = run_dir / "door_review.xlsx"
    wb.save(out)
    print(f"Wrote {out} ({len(sample)} doors, crops in {crop_dir})")


if __name__ == "__main__":
    main()
