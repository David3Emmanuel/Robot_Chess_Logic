"""
square_classifier.py -- Per-square occupancy classifier for Robot Chess.

Receives a flat, top-down board image (output of warp_board_to_flat) and
classifies each of the 64 squares as occupied (1) or empty (0).

Current approach: thresholded pixel-variance inside each square crop.
A square with high variance in grayscale contains edges / texture -> piece.
A plain square is mostly uniform -> empty.

When you train a proper CNN or calibrate the threshold on your real board,
only this module changes. The rest of the pipeline stays the same.
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

#: Number of squares per side.
BOARD_SIZE = 8

#: Fraction of the square to use as the inner ROI (avoids edge artefacts).
INNER_CROP_FRACTION = 0.6

#: Pixel-variance threshold that separates "piece present" from "empty".
#: Tune this value against your real board images.
VARIANCE_THRESHOLD = 180.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_squares(
    flat_board: np.ndarray,
    board_size: int = BOARD_SIZE,
) -> list[np.ndarray]:
    """
    Slice a flat, square top-down board image into 64 individual square crops.

    The board is assumed to be already perspective-corrected (output of
    warp_board_to_flat).  Squares are returned in row-major order: rank 8
    file A first (index 0) through rank 1 file H last (index 63), matching
    the chess-board convention used in game.py.

    Parameters
    ----------
    flat_board : np.ndarray
        BGR or grayscale image, assumed square (H == W).
    board_size : int
        Number of squares per side (8 for standard chess).

    Returns
    -------
    list of np.ndarray
        64 BGR (or grayscale) crops, each of shape (sq_h, sq_w, ...).
    """
    h, w = flat_board.shape[:2]
    sq_h = h // board_size
    sq_w = w // board_size

    squares = []
    for row in range(board_size):
        for col in range(board_size):
            y0 = row * sq_h
            y1 = y0 + sq_h
            x0 = col * sq_w
            x1 = x0 + sq_w
            squares.append(flat_board[y0:y1, x0:x1])

    return squares


def classify_square(
    square_img: np.ndarray,
    threshold: float = VARIANCE_THRESHOLD,
    crop_fraction: float = INNER_CROP_FRACTION,
) -> int:
    """
    Classify a single square crop as occupied (1) or empty (0).

    Uses pixel-variance in grayscale as a proxy for piece presence.
    A piece introduces edges and texture; an empty square is flat.

    Parameters
    ----------
    square_img : np.ndarray
        BGR or grayscale crop from extract_squares().
    threshold : float
        Variance above this value -> occupied.
    crop_fraction : float
        Inner-crop ratio to ignore border artefacts from the warping.

    Returns
    -------
    int -- 1 (piece present) or 0 (empty).
    """
    if square_img is None or square_img.size == 0:
        return 0

    # Convert to grayscale if needed
    if square_img.ndim == 3:
        gray = cv2.cvtColor(square_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = square_img

    # Crop the inner region to reduce border noise
    h, w = gray.shape
    margin_h = int(h * (1 - crop_fraction) / 2)
    margin_w = int(w * (1 - crop_fraction) / 2)
    inner = gray[margin_h: h - margin_h, margin_w: w - margin_w]

    if inner.size == 0:
        inner = gray  # fallback: use full crop

    variance = float(np.var(inner))
    return 1 if variance > threshold else 0


def classify_board(
    flat_board: np.ndarray,
    board_size: int = BOARD_SIZE,
    threshold: float = VARIANCE_THRESHOLD,
    crop_fraction: float = INNER_CROP_FRACTION,
) -> list[list[int]]:
    """
    Classify all 64 squares of a flat board image and return an 8x8 grid.

    Parameters
    ----------
    flat_board : np.ndarray
        Perspective-corrected board image (output of warp_board_to_flat).
    board_size : int
        Squares per side (8).
    threshold : float
        Per-square variance threshold (see classify_square).
    crop_fraction : float
        Inner-crop fraction (see classify_square).

    Returns
    -------
    list[list[int]]
        8x8 presence grid; grid[0][0] is rank-8 file-A (a8), matching the
        convention in game.py / board_to_presence_grid.
    """
    squares = extract_squares(flat_board, board_size)
    grid = []
    for row in range(board_size):
        row_vals = []
        for col in range(board_size):
            idx = row * board_size + col
            row_vals.append(classify_square(squares[idx], threshold, crop_fraction))
        grid.append(row_vals)
    return grid


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    FLAT_PATH = "./debug/test_homography_warp.jpg"
    if not os.path.exists(FLAT_PATH):
        print(f"No flat board image found at {FLAT_PATH}.")
        print("Run board_detector.py first to generate debug/test_homography_warp.jpg")
    else:
        img = cv2.imread(FLAT_PATH)
        grid = classify_board(img)
        print("Presence grid (row 0 = rank 8):")
        for row in grid:
            print("".join(str(v) for v in row))
