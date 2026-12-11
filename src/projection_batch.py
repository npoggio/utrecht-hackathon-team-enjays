#!/usr/bin/env python3
"""Batch geolocation of full-resolution oblique-image pixels using 3DBAG LoD2.2.

For every detected pixel (image_id, u, v) we:
  1. build a viewing ray from the camera pose,
  2. download (or load) the 3DBAG buildings the ray can pass over,
  3. intersect the ray with every LoD2.2 surface and keep the nearest hit.

See README for CLI and assumptions. All ray geometry is in RD/NAP metres.
"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from requests.adapters import HTTPAdapter
from shapely.geometry import Point, Polygon
from urllib3.util.retry import Retry

# --- Constants -------------------------------------------------------------

API_URL = 'https://api.3dbag.nl/collections/pand/items'
RD_TO_WGS84 = Transformer.from_crs(28992, 4326, always_xy=True)  # RD New -> lat/lon

# Camera: original image size and focal length expressed in pixels.
IMAGE_WIDTH = 14192
IMAGE_HEIGHT = 10640
FOCAL_LENGTH_MM = 112
PIXEL_SIZE_MM = 0.00376
FOCAL_LENGTH_PX = FOCAL_LENGTH_MM / PIXEL_SIZE_MM

# Default elevation range (NAP metres) in which we accept hits.
DEFAULT_ZMIN = -20
DEFAULT_ZMAX = 150

# How many levels of nesting sit between a geometry's "boundaries" and its
# individual polygons (each polygon is itself a list of rings).
SURFACE_DEPTH = {
    'MultiSurface': 1,
    'CompositeSurface': 1,
    'Solid': 2,
    'MultiSolid': 3,
    'CompositeSolid': 3,
}

POSE_COLUMNS = ['X', 'Y', 'Z', 'OMEGA', 'PHI', 'KAPPA']


# --- 1. Camera ray ---------------------------------------------------------

def rotation_matrix(omega, phi, kappa):
    """R = Rx(omega) @ Ry(phi) @ Rz(kappa), angles in degrees."""
    w, p, k = np.deg2rad([omega, phi, kappa])
    rx = np.array([[1, 0, 0],
                   [0, np.cos(w), -np.sin(w)],
                   [0, np.sin(w), np.cos(w)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)],
                   [0, 1, 0],
                   [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(k), -np.sin(k), 0],
                   [np.sin(k), np.cos(k), 0],
                   [0, 0, 1]])
    return rx @ ry @ rz


def construct_ray(u, v, X, Y, Z, omega, phi, kappa, s,
                  width=IMAGE_WIDTH, height=IMAGE_HEIGHT):
    """Return (camera centre, unit direction) for pixel (u, v).

    `s` (+1 or -1) flips the raster axes, since the image-to-camera
    sign convention is not known for certain.
    """
    if s not in (-1, 1):
        raise ValueError('s must be -1 or +1')
    if not np.isfinite([u, v, X, Y, Z, omega, phi, kappa]).all():
        raise ValueError('Invalid camera parameters or pixel outside original image')
    if not (0 <= u < width and 0 <= v < height):
        raise ValueError('Invalid camera parameters or pixel outside original image')

    # Pixel offset from the image centre, in focal-length units.
    # Note: camera x comes from the row (v) and camera y from the column (u).
    du = (u - (width - 1) / 2) / FOCAL_LENGTH_PX
    dv = (v - (height - 1) / 2) / FOCAL_LENGTH_PX
    direction_cam = np.array([s * dv, s * du, -1.0])

    direction = rotation_matrix(omega, phi, kappa) @ direction_cam
    centre = np.array([X, Y, Z], dtype=float)
    return centre, direction / np.linalg.norm(direction)


# --- 2. Fetch buildings ----------------------------------------------------

def search_bbox(C, d, zmin=DEFAULT_ZMIN, zmax=DEFAULT_ZMAX, pad=20, grid=100):
    """2D bounding box of the ray segment between zmax and zmin.

    The box is padded and snapped outward to a `grid`-metre grid, so nearby
    rays share the same box (and therefore the same cached download).
    """
    if d[2] >= -1e-8:
        raise ValueError('Ray does not point downward')
    if zmin >= zmax or C[2] <= zmin:
        raise ValueError('Invalid elevation range')

    # Where the ray crosses zmax (or the camera itself, if it is below zmax)...
    top = C + max(0, (zmax - C[2]) / d[2]) * d
    # ...and where it crosses zmin.
    bottom = C + (zmin - C[2]) / d[2] * d

    lower = np.minimum(top[:2], bottom[:2]) - pad
    upper = np.maximum(top[:2], bottom[:2]) + pad
    lower = np.floor(lower / grid) * grid
    upper = np.ceil(upper / grid) * grid
    return tuple(np.r_[lower, upper].astype(int).tolist())  # (xmin, ymin, xmax, ymax)


def fetch_pages(bbox, cache, session):
    """Download every result page for `bbox`, using an on-disk JSON cache."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(str((API_URL, bbox)).encode()).hexdigest()[:20]
    path = cache / f'{key}.json'
    if path.exists():
        return json.loads(path.read_text())

    url = API_URL
    params = {'bbox': ','.join(map(str, bbox)), 'limit': 100}
    pages = []
    seen_urls = set()
    while url:
        response = session.get(url, params=params, timeout=90)
        response.raise_for_status()
        if response.url in seen_urls:
            raise RuntimeError('API pagination loop')
        seen_urls.add(response.url)

        page = response.json()
        pages.append(page)

        next_href = next((link['href'] for link in page.get('links', [])
                          if link.get('rel') == 'next'), None)
        url = urljoin(response.url, next_href) if next_href else None
        params = None  # the "next" link already carries the query

    count, matched = feature_counts(pages)
    # Some API responses count more matches than returned features without next links.
    if isinstance(matched, int) and count < matched:
        print(f'WARNING: API returned {count} features for {matched} matches; '
              'coverage not confirmed.')

    # Write to a temp file first so an interrupted run never leaves a broken cache.
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(pages))
    tmp.replace(path)
    return pages


def feature_counts(pages):
    """(number of unique features returned, number the API says matched)."""
    returned = len({f['id'] for page in pages for f in page.get('features', [])})
    matched = pages[0].get('numberMatched')
    return returned, matched


# --- 3. Decode CityJSON surfaces --------------------------------------------

def walk_polygons(bounds, values, depth, vertices, semantic_defs):
    """Recursively yield (semantic label, list of rings as Nx3 arrays).

    `bounds` and `values` are nested in parallel; at depth 0, `bounds` is one
    polygon (outer ring + holes) and `values` its index into `semantic_defs`.
    """
    if depth == 0:
        if isinstance(values, int) and 0 <= values < len(semantic_defs):
            label = semantic_defs[values].get('type', 'Unknown')
        else:
            label = 'Unknown'
        if bounds and len(bounds[0]) >= 3:
            yield label, [vertices[ring] for ring in bounds]
        return

    for i, child in enumerate(bounds):
        child_values = values[i] if isinstance(values, list) and i < len(values) else None
        yield from walk_polygons(child, child_values, depth - 1, vertices, semantic_defs)


def decode_vertices(feature, page):
    """Turn CityJSON's integer vertices into real RD/NAP coordinates."""
    meta = page.get('metadata', {})
    transform = feature.get('transform', meta.get('transform', page.get('transform')))
    if transform is None:
        raise ValueError('Missing CityJSON transform; cannot decode API vertices safely')
    scale = np.asarray(transform['scale'])
    translate = np.asarray(transform['translate'])
    return np.asarray(feature['vertices'], float) * scale + translate


def surfaces(pages):
    """Yield (building id, part id, semantic type, rings) for every LoD2.2 polygon."""
    for page in pages:
        for feature in page.get('features', []):
            vertices = decode_vertices(feature, page)
            for part_id, city_object in feature['CityObjects'].items():
                for geom in city_object.get('geometry', []):
                    if str(geom.get('lod')) != '2.2':
                        continue
                    depth = SURFACE_DEPTH.get(geom['type'])
                    if depth is None:
                        continue
                    semantics = geom.get('semantics', {})
                    polygons = walk_polygons(geom['boundaries'], semantics.get('values'),
                                             depth, vertices, semantics.get('surfaces', []))
                    for label, rings in polygons:
                        yield feature['id'], part_id, label, rings


# --- 4. Ray / polygon intersection -----------------------------------------

def intersect_polygon(C, d, rings):
    """Intersect ray (C, d) with one polygon.

    Fits a best-fit plane with SVD (CityJSON polygons are often slightly
    non-planar), intersects the ray with that plane, then checks in 2D plane
    coordinates whether the hit lies inside the polygon.

    Returns (distance, point, incidence angle, front_facing, plane residual),
    or None if there is no hit or the polygon is degenerate.
    """
    outer = rings[0]
    origin = outer.mean(axis=0)
    _, singular_values, vt = np.linalg.svd(outer - origin, full_matrices=False)
    if len(singular_values) < 2 or singular_values[1] < 1e-8:
        return None  # points are (nearly) collinear

    normal = vt[-1]
    cos_angle = float(normal @ d)
    if abs(cos_angle) < 1e-10:
        return None  # ray parallel to the plane

    t = float(normal @ (origin - C) / cos_angle)
    if t <= 0:
        return None  # plane is behind the camera
    hit = C + t * d

    # Project into 2D plane coordinates and test containment (2 mm tolerance).
    plane_axes = vt[:2].T
    to_2d = lambda pts: (pts - origin) @ plane_axes
    holes = [to_2d(ring) for ring in rings[1:] if len(ring) >= 3]
    polygon = Polygon(to_2d(outer), holes)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    if polygon.is_empty or not polygon.buffer(0.002).covers(Point(to_2d(hit))):
        return None

    # Normal from the ring's winding order (outward if the shell is consistently
    # oriented). The surface faces the camera if that normal points against the ray.
    centred = outer - origin
    winding_normal = np.sum(np.cross(centred, np.roll(centred, -1, axis=0)), axis=0)
    if np.linalg.norm(winding_normal) > 1e-10:
        front_facing = float(winding_normal @ d) < 0
    else:
        front_facing = None

    incidence_deg = float(np.degrees(np.arccos(np.clip(abs(cos_angle), 0, 1))))
    residual = float(np.max(np.abs(centred @ normal)))
    return t, hit, incidence_deg, front_facing, residual


def classify_hit(surface_type, front_facing, incidence_deg, residual):
    if surface_type != 'WallSurface':
        return 'non_wall_hit'
    if front_facing is True and incidence_deg < 75 and residual < 0.1:
        return 'wall_candidate'
    return 'review_wall'


def geolocate(C, d, polygons, zmin=DEFAULT_ZMIN, zmax=DEFAULT_ZMAX):
    """Return the nearest surface the ray hits, as a result dict."""
    hits = []
    for building_id, part_id, surface_type, rings in polygons:
        result = intersect_polygon(C, d, rings)
        if result is None:
            continue
        point = result[1]
        if zmin <= point[2] <= zmax:
            hits.append((*result, building_id, part_id, surface_type))

    if not hits:
        return {'status': 'no_hit'}

    (t, point, incidence_deg, front_facing, residual,
     building_id, part_id, surface_type) = min(hits, key=lambda h: h[0])
    lon, lat = RD_TO_WGS84.transform(*point[:2])
    return dict(
        status=classify_hit(surface_type, front_facing, incidence_deg, residual),
        rd_x=point[0], rd_y=point[1], nap_z=point[2],
        latitude=lat, longitude=lon,
        distance_m=t,
        building_id=building_id, part_id=part_id, surface=surface_type,
        incidence_deg=incidence_deg,
        front_facing=front_facing,
        plane_residual_m=residual,
    )


# --- CLI ---------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--detections', required=True,
                    help='CSV columns image_id,u,v; optional extra columns retained')
    ap.add_argument('--cameras', required=True,
                    help='CSV or GeoPackage with image identifier and X,Y,Z,OMEGA,PHI,KAPPA')
    ap.add_argument('--camera-id', default='image_id',
                    help='Camera column matching detections image_id exactly')
    ap.add_argument('--layer', help='GeoPackage layer name if needed')
    ap.add_argument('--sign', choices=['-1', '1', 'both'], required=True)
    ap.add_argument('--output', default='entrances.csv')
    ap.add_argument('--cache', default='3dbag_cache')
    ap.add_argument('--local-json',
                    help='Use supplied CityJSON API response (or array of responses) '
                         'instead of fetching; limited coverage')
    ap.add_argument('--zmin', type=float, default=DEFAULT_ZMIN)
    ap.add_argument('--zmax', type=float, default=DEFAULT_ZMAX)
    args = ap.parse_args()
    if args.zmin >= args.zmax:
        ap.error('zmin must be below zmax')
    return ap, args


def load_detections(ap, path):
    detections = pd.read_csv(path, dtype={'image_id': str})
    if not {'image_id', 'u', 'v'} <= set(detections):
        ap.error('Detections must have image_id,u,v')
    return detections


def load_cameras(ap, path, id_column, layer=None):
    """Load camera poses indexed by image id, with pose columns renamed to upper case."""
    if path.lower().endswith('.gpkg'):
        import geopandas as gpd
        cameras = gpd.read_file(path, **({'layer': layer} if layer else {}))
    else:
        cameras = pd.read_csv(path, dtype={id_column: str})

    upper_to_original = {str(col).upper(): col for col in cameras.columns}
    if id_column not in cameras or not all(c in upper_to_original for c in POSE_COLUMNS):
        ap.error('Missing camera ID or pose columns')
    cameras = cameras.rename(columns={upper_to_original[c]: c for c in POSE_COLUMNS})

    cameras[id_column] = cameras[id_column].astype(str)
    if cameras[id_column].duplicated().any():
        ap.error('Duplicate camera identifiers; choose a unique image ID column')
    return cameras.set_index(id_column)


def make_session():
    retry = Retry(total=3, backoff_factor=1,
                  status_forcelist=[429, 500, 502, 503, 504],
                  respect_retry_after_header=True)
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=retry))
    return session


def load_local_json(path):
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    return data if isinstance(data, list) else [data]


def main():
    ap, args = parse_args()
    detections = load_detections(ap, args.detections)
    cameras = load_cameras(ap, args.cameras, args.camera_id, args.layer)
    session = make_session()
    local_pages = load_local_json(args.local_json)
    using_local = local_pages is not None
    signs = [-1, 1] if args.sign == 'both' else [int(args.sign)]

    # Buildings already decoded, keyed by bbox (or 'local' for --local-json).
    building_cache = {}
    results = []

    for i, row in detections.iterrows():
        for s in signs:
            out = dict(row)
            out.update(detection_index=i, raster_sign=s)
            try:
                camera = cameras.loc[str(row['image_id'])]
                pose = [float(camera[c]) for c in POSE_COLUMNS]
                C, d = construct_ray(float(row.u), float(row.v), *pose, s)
                bbox = search_bbox(C, d, args.zmin, args.zmax)

                key = 'local' if using_local else bbox
                if key not in building_cache:
                    pages = local_pages if using_local else fetch_pages(bbox, args.cache, session)
                    count, matched = feature_counts(pages)
                    complete = isinstance(matched, int) and count >= matched and not using_local
                    building_cache[key] = (list(surfaces(pages)), count, matched, complete)
                polygons, count, matched, complete = building_cache[key]

                out.update(geolocate(C, d, polygons, args.zmin, args.zmax))
                out.update(bbox=str(bbox),
                           features_loaded=count,
                           features_matched=matched,
                           api_coverage_confirmed=complete,
                           local_subset=using_local)
            except Exception as e:
                out.update(status='error', error=str(e))
            results.append(out)
        print(f'{i + 1}/{len(detections)} detections processed', flush=True)

    pd.DataFrame(results).to_csv(args.output, index=False)
    print(f'Wrote {len(results)} rows to {args.output}')


if __name__ == '__main__':
    main()