import os
import cv2
import numpy as np

DEBUG_DIR = "./debug"


def _ensure_debug_dir():
    os.makedirs(DEBUG_DIR, exist_ok=True)


def find_chessboard_corners(frame, pattern_size=(7, 7), debug=False, tag="frame"):
    """
    Detect the internal grid corners of a chessboard using OpenCV's
    built-in checkerboard detector.

    pattern_size = (cols-1, rows-1) of INTERNAL corners. For a standard
    8x8 board (8 squares per side), that's 7x7 internal intersections.

    Best run on an empty board — pieces occlude the pattern and will
    likely break detection in the squares/rows they sit on.

    Returns:
        Nx2 array of subpixel-refined (x, y) corner points, ordered
        row-major from OpenCV's internal convention, or None if not found.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    found, corners = cv2.findChessboardCorners(
        gray, pattern_size,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE #+ cv2.CALIB_CB_FAST_CHECK
    )
    
    # found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags=cv2.CALIB_CB_EXHAUSTIVE)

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

    Args:
        inner_corners: Nx2 array from find_chessboard_corners, in the
            row-major order OpenCV returns (pattern_size[0] columns
            per row, pattern_size[1] rows).
        pattern_size: (cols-1, rows-1) internal corners used in detection.

    Returns:
        4x2 array of outer board corners: [top-left, top-right,
        bottom-right, bottom-left], or None if input is invalid.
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
    top_left = grid[0, 0] - col_vec - row_vec
    top_right = grid[0, -1] + col_vec - row_vec
    bottom_right = grid[-1, -1] + col_vec + row_vec
    bottom_left = grid[-1, 0] - col_vec + row_vec

    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def draw_corner_overlay(frame, corners, labels=None, color=(0, 255, 0), point_color=(0, 0, 255)):
    """Draws a quadrilateral outline + labeled corner points on a copy of the frame."""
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


if __name__ == "__main__":
    IMAGE_PATH = "assets/image_copy.png"  # update to your empty-board test photo
    PATTERN_SIZE = (7, 7)      # internal corners for a standard 8x8 board

    frame = cv2.imread(IMAGE_PATH)
    if frame is None:
        raise FileNotFoundError(f"Could not read {IMAGE_PATH}")

    inner_corners = find_chessboard_corners(frame, PATTERN_SIZE, debug=True, tag="test")

    if inner_corners is None:
        print("Chessboard pattern not found.")
    else:
        print(f"Found {len(inner_corners)} internal corners.")
        outer_corners = estimate_board_outer_corners(inner_corners, PATTERN_SIZE)
        print("Estimated outer board corners:")
        print(outer_corners)

        overlay = draw_corner_overlay(frame, outer_corners)
        _ensure_debug_dir()
        cv2.imwrite(f"{DEBUG_DIR}/test_outer_corners.jpg", overlay)
