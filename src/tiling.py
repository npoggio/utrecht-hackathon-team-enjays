"""Split a large image into fixed-size overlapping tiles.

Copied from src/data_viewing/oblique.ipynb (the function used to make the training
tiles in data/export), so inference tiles are cut exactly the same way.
"""
from typing import List, Tuple

BBox = Tuple[int, int, int, int]


def _axis_slices_fixed(
    length: int,
    tile_size: int,
    min_overlap: int,
) -> List[Tuple[int, int]]:
    """Compute (start, end) intervals along one axis using a fixed `tile_size`."""
    if length < 1:
        raise ValueError("Image dimension length must be at least 1.")
    if tile_size < 1:
        raise ValueError("tile_size must be at least 1.")
    if min_overlap < 0:
        raise ValueError("min_overlap must be non-negative.")

    # Single tile covers the full axis if image is smaller than or equal to tile_size
    if length <= tile_size:
        return [(0, length)]

    max_step = tile_size - min_overlap
    if max_step < 1:
        raise ValueError(
            "min_overlap must be strictly less than tile_size so tiles advance."
        )

    # Start positions from 0 up to the final edge-aligned tile (length - tile_size)
    last_start = length - tile_size
    starts: List[int] = [0]

    while starts[-1] < last_start:
        next_start = min(starts[-1] + max_step, last_start)
        starts.append(next_start)

    # If the last step jumped very close to the previous start, merge/adjust the
    # second-to-last tile backward so overlap stays at least `min_overlap`
    if len(starts) >= 2:
        prev_start = starts[-2]
        final_start = starts[-1]
        actual_overlap = (prev_start + tile_size) - final_start
        if actual_overlap < min_overlap:
            adjusted_prev = max(0, final_start - (tile_size - min_overlap))
            starts[-2] = adjusted_prev

    return [(s, s + tile_size) for s in starts]


def get_static_overlapping_grid(
    image_dims: Tuple[int, int],
    tile_size: Tuple[int, int],
    min_overlap: int = 0,
) -> List[BBox]:
    """
    Divide an image of (width, height) into static (tile_w, tile_h) boxes
    (x0, x1, y0, y1) with at least `min_overlap` pixels of overlap between
    adjacent tiles and full edge coverage.
    """
    width, height = image_dims
    tile_w, tile_h = tile_size

    x_slices = _axis_slices_fixed(width, tile_w, min_overlap)
    y_slices = _axis_slices_fixed(height, tile_h, min_overlap)

    return [(x0, x1, y0, y1) for y0, y1 in y_slices for x0, x1 in x_slices]
