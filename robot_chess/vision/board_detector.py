"""
board_detector.py -- Chessboard corner detection and homography for Robot Chess.

Production path
---------------
  find_chessboard_corners()         <- OpenCV checkerboard detector (existing)
  estimate_board_outer_corners()    <- extrapolate the 4 outer board corners (existing)
  detect_corners_and_homography()   <- **stub** -- replace this when your new board arrives

Stub contract
-------------
  detect_corners_and_homography(frame) must return:

    corners : np.ndarray, shape (4, 2), dtype float32
        Board outer corners in image space, ordered
        [top-left, top-right, bottom-right, bottom-left].

    H : np.ndarray, shape (3, 3), dtype float64
        Homography matrix that maps image coords -> a square output view.
        Computed with cv2.getPerspectiveTransform / cv2.findHomography.

    None, None  -- if detection fails.

Everything else in the pipeline (warping, square extraction, classification)
calls detect_corners_and_homography() and never cares HOW corners were found.
"""

import os
import cv2
import numpy as np

DEBUG_DIR = "./debug"

# Output size for the top-down board view (pixels)
BOARD_OUTPUT_SIZE = 640


def _ensure_debug_dir():
    os.makedirs(DEBUG_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Internal helpers (used by the current OpenCV-based path)
# ---------------------------------------------------------------------------

def find_chessboard_corners(frame, pattern_size=(7, 7), debug=False, tag="frame"):
    """
    Detect the internal grid corners of a chessboard using OpenCV's
    built-in checkerboard detector.

    pattern_size = (cols-1, rows-1) of INTERNAL corners. For a standard
    8x8 board (8 squares per side), that's 7x7 internal intersections.

    Best run on an empty board -- pieces occlude the pattern and will
    likely break detection in the squares/rows they sit on.

    Returns
    -------
    np.ndarray, shape (N, 2) of subpixel-refined (x, y) corner points,
    ordered row-major from OpenCV's internal convention, or None if not found.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    found, corners = cv2.findChessboardCorners(
        gray, pattern_size,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if debug:
        _ensure_debug_dir()
        vis = frame.copy()
        if found:
            cv2.drawChessboardCorners(vis, pattern_size, corners, found)
        else:
            cv2.putText(vis, "NOT FOUND", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.imwrite(f"{DEBUG_DIR}/{tag}_chessboard_corners.jpg", vis)

    if not found:
        return None

    corners = cv2.cornerSubPix(
        gray, corners, (11, 11), (-1, -1),
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    )
    return corners.reshape(-1, 2)


def estimate_board_outer_corners(inner_corners, pattern_size=(7, 7)):
    """
    Given the internal grid corners (from find_chessboard_corners),
    extrapolate the 4 OUTER corners of the physical board by extending
    one square-width beyond the outermost detected grid intersections.

    Parameters
    ----------
    inner_corners : np.ndarray, shape (N, 2)
        From find_chessboard_corners, in row-major order (pattern_size[0]
        columns per row, pattern_size[1] rows).
    pattern_size : tuple (cols-1, rows-1)
        Internal corners used in detection.

    Returns
    -------
    np.ndarray, shape (4, 2) -- [top-left, top-right, bottom-right, bottom-left],
    or None if input is invalid.
    """
    if inner_corners is None:
        return None

    cols, rows = pattern_size
    grid = inner_corners.reshape(rows, cols, 2)

    # Estimate average square size in each direction from the known grid
    col_vec = (grid[0, -1] - grid[0, 0]) / (cols - 1)   # step per column
    row_vec = (grid[-1, 0] - grid[0, 0]) / (rows - 1)    # step per row

    # Inner corners already exclude the outermost half-square border,
    # so the outer board edge is one full step further out in each direction.
    top_left     = grid[0, 0]  - col_vec - row_vec
    top_right    = grid[0, -1] + col_vec - row_vec
    bottom_right = grid[-1, -1] + col_vec + row_vec
    bottom_left  = grid[-1, 0]  - col_vec + row_vec

    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


# ---------------------------------------------------------------------------
# Public stub -- REPLACE the body of this function when the new board arrives
# ---------------------------------------------------------------------------

def detect_corners_and_homography(
    frame: np.ndarray,
    pattern_size: tuple[int, int] = (7, 7),
    output_size: int = BOARD_OUTPUT_SIZE,
    debug: bool = False,
    tag: str = "frame",
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """
    Detect the four outer corners of the chessboard in *frame* and compute
    the homography matrix H that maps those corners to a square top-down view.

    THIS IS A STUB.  The current implementation delegates to the OpenCV
    checkerboard detector (find_chessboard_corners -> estimate_board_outer_corners).
    When your new, smaller board arrives, replace ONLY the corner-finding logic
    inside this function.  The rest of the pipeline -- warp_board_to_flat(),
    extract_squares(), square_classifier -- all consume the (corners, H) pair
    returned here and need no changes.

    Parameters
    ----------
    frame : np.ndarray
        BGR image from the camera.
    pattern_size : (cols-1, rows-1)
        Number of *internal* corners.  7x7 for a standard 8x8 board.
    output_size : int
        Side length of the square output view in pixels.
    debug : bool
        Write intermediate images to DEBUG_DIR when True.
    tag : str
        Filename prefix for debug images.

    Returns
    -------
    corners : np.ndarray, shape (4, 2), dtype float32
        Detected outer corners [TL, TR, BR, BL] in image-pixel coordinates.
    H : np.ndarray, shape (3, 3), dtype float64
        Perspective-transform (homography) from image to flat board view.

    Returns (None, None) if detection fails.

    -----------------------------------------------------------------------
    TODO: Replace the body below with your new board-specific detector.
          The function signature and return contract must stay the same.
    -----------------------------------------------------------------------
    """
    # ------------------------------------------------------------------ #
    #  STUB IMPLEMENTATION -- swap this block for your real detector      #
    # ------------------------------------------------------------------ #
    inner = find_chessboard_corners(frame, pattern_size, debug=debug, tag=tag)
    corners = estimate_board_outer_corners(inner, pattern_size)
    # ------------------------------------------------------------------ #

    if corners is None:
        return None, None

    # Destination: axis-aligned square of side `output_size`
    n = float(output_size)
    dst = np.array([
        [0,   0  ],
        [n-1, 0  ],
        [n-1, n-1],
        [0,   n-1],
    ], dtype=np.float32)

    H, _ = cv2.findHomography(corners, dst, method=0)

    if debug:
        _ensure_debug_dir()
        warped = cv2.warpPerspective(frame, H, (output_size, output_size))
        cv2.imwrite(f"{DEBUG_DIR}/{tag}_homography_warp.jpg", warped)

        vis = frame.copy()
        for (x, y), label in zip(corners, ["TL", "TR", "BR", "BL"]):
            x, y = int(x), int(y)
            cv2.circle(vis, (x, y), 8, (0, 0, 255), -1)
            cv2.putText(vis, label, (x + 12, y - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        pts = np.array(corners, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 0), thickness=3)
        cv2.imwrite(f"{DEBUG_DIR}/{tag}_corners_overlay.jpg", vis)

    return corners, H


# ---------------------------------------------------------------------------
# Drawing utility (kept for debug / visualisation scripts)
# ---------------------------------------------------------------------------

def draw_corner_overlay(frame, corners, labels=None, color=(0, 255, 0), point_color=(0, 0, 255)):
    """Draw a quadrilateral outline + labelled corner points on a copy of the frame."""
    overlay = frame.copy()

    if corners is None:
        cv2.putText(overlay, "No corners detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        return overlay

    pts = np.array(corners, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=3)

    if labels is None:
        labels = ["TL", "TR", "BR", "BL"]

    for (x, y), label in zip(corners, labels):
        x, y = int(x), int(y)
        cv2.circle(overlay, (x, y), 8, point_color, -1)
        cv2.putText(overlay, label, (x + 12, y - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, point_color, 2)

    return overlay


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    IMAGE_PATH   = "assets/image_copy.png"
    PATTERN_SIZE = (7, 7)

    frame = cv2.imread(IMAGE_PATH)
    if frame is None:
        raise FileNotFoundError(f"Could not read {IMAGE_PATH}")

    corners, H = detect_corners_and_homography(frame, PATTERN_SIZE, debug=True, tag="test")

    if corners is None:
        print("Board not detected.")
    else:
        print("Outer corners:")
        print(corners)
        print("\nHomography matrix H:")
        print(H)
