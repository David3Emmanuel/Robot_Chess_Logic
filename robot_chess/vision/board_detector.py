"""
board_detector.py -- Chessboard corner detection and homography for Robot Chess.

Detection strategy
------------------
The board has a clear boundary visible even with pieces. Two detectors are
tried in order:

  1. (Primary)  Hough-line outer-boundary: Canny + HoughLinesP, group lines
                by angle, pick the two outermost per group, intersect for 4
                corners. Works on any board with a clear rectangular outline.

  2. (Fallback) Bright-surface contour: mask the light playing surface, run
                morphological closing to bridge dark squares, fit a quad to
                the largest contour.

detect_corners_and_homography() is the single entry point called by the
pipeline. When the new smaller board arrives, replace ONLY the body of that
function. The signature and (corners, H) return contract must not change.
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
# Corner ordering utility
# ---------------------------------------------------------------------------

def order_corners(pts: np.ndarray) -> np.ndarray:
    """
    Re-order 4 points as [top-left, top-right, bottom-right, bottom-left].

    Works for any convex quadrilateral.
    """
    pts  = pts.reshape(4, 2).astype(np.float32)
    s    = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]     # TL: smallest x+y
    ordered[2] = pts[np.argmax(s)]     # BR: largest  x+y
    ordered[1] = pts[np.argmin(diff)]  # TR: smallest y-x
    ordered[3] = pts[np.argmax(diff)]  # BL: largest  y-x
    return ordered


# ---------------------------------------------------------------------------
# Detector 1: Hough-line outer-boundary intersection
# ---------------------------------------------------------------------------

def _filter_border_segments(segments, frame_shape, margin=8):
    """
    Drop segments that sit on the image border (letterbox bars, sensor edge).

    A segment is considered a border artifact if both endpoints are within
    *margin* pixels of the same image edge.
    """
    h, w = frame_shape[:2]
    kept = []
    for x1, y1, x2, y2 in segments:
        on_top    = max(y1, y2) <= margin
        on_bottom = min(y1, y2) >= h - margin
        on_left   = max(x1, x2) <= margin
        on_right  = min(x1, x2) >= w - margin
        if not (on_top or on_bottom or on_left or on_right):
            kept.append((x1, y1, x2, y2))
    return kept


def _fit_line_abc(points: np.ndarray) -> tuple | None:
    """Fit an (a, b, c) line (a*x + b*y = c) to a point cloud."""
    points = np.array(points, dtype=np.float32)
    if len(points) < 2:
        return None
    vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    a = -float(vy)
    b =  float(vx)
    c = a * float(x0) + b * float(y0)
    return (a, b, c)


def _line_intersection(l1: tuple, l2: tuple) -> np.ndarray | None:
    """Return the (x, y) intersection of two (a, b, c) lines."""
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-6:
        return None  # parallel
    x = (c1 * b2 - c2 * b1) / det
    y = (a1 * c2 - a2 * c1) / det
    return np.array([x, y], dtype=np.float32)


def _outer_two_lines(segments: list) -> list[tuple]:
    """
    Given a list of segments all roughly in one direction (e.g. all near-horizontal),
    return the two outermost (a, b, c) boundary lines.

    Strategy:
    1. Compute the group's representative direction from the MEDIAN segment angle.
    2. Project all endpoints onto the perpendicular (normal) of that direction.
    3. Find the extreme bands (outermost 10%, min 15px).
    4. FORCE both output lines to be PARALLEL to the median direction -- only
       the perpendicular offset (intercept) is determined from the data.

    Forcing parallelism is the critical fix: when the extreme band has only a
    few points (e.g. the board edge is partially off-screen), a free fitLine
    through those points can be wildly rotated, causing intersections that land
    thousands of pixels off-screen. Since both board edges ARE parallel, this
    constraint is always valid and gives stable results even with 1 extreme point.
    """
    if len(segments) < 2:
        return []

    pts = np.array(
        [(x, y) for x1, y1, x2, y2 in segments for x, y in [(x1, y1), (x2, y2)]],
        dtype=np.float64,
    )

    # Median segment angle -> representative direction unit vector
    seg_angles_rad = np.array([
        np.arctan2(y2 - y1, x2 - x1)
        for x1, y1, x2, y2 in segments
    ])
    med_angle = float(np.median(seg_angles_rad))
    direction = np.array([np.cos(med_angle), np.sin(med_angle)], dtype=np.float64)
    normal    = np.array([-direction[1], direction[0]], dtype=np.float64)

    # (a, b) for the shared direction: line equation is a*x + b*y = c
    # normal IS (a, b) already normalised
    a, b = normal[0], normal[1]

    # Project all endpoints onto the normal axis
    centroid = pts.mean(axis=0)
    offsets  = (pts - centroid) @ normal

    span = offsets.max() - offsets.min()
    if span < 20:
        return []  # degenerate

    band     = max(span * 0.10, 15.0)
    near_min = pts[offsets <= offsets.min() + band]
    near_max = pts[offsets >= offsets.max() - band]

    # Force lines to be parallel to the median direction.
    # Line equation: a*x + b*y = c
    # For each boundary, c is the mean of (a*x + b*y) over the extreme-band
    # points in ORIGINAL (non-centroid-relative) coordinates.
    c_min = float(np.mean(near_min @ normal))
    c_max = float(np.mean(near_max @ normal))

    return [(a, b, c_min), (a, b, c_max)]


def _detect_via_hough_lines(
    frame: np.ndarray,
    canny_lo: int = 50,
    canny_hi: int = 150,
    hough_thresh: int = 80,
    min_line_len: int = 60,
    max_line_gap: int = 30,
    debug: bool = False,
    tag: str = "frame",
) -> np.ndarray | None:
    """
    Detect board corners via Canny + HoughLinesP.

    1. Detect line segments.
    2. Filter image-border artifacts.
    3. Split into two perpendicular angle groups.
    4. Find the two outermost lines in each group.
    5. Intersect the 4 pairs -> 4 corners.

    Returns np.ndarray shape (4, 2) ordered [TL, TR, BR, BL], or None.
    """
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, canny_lo, canny_hi)

    raw = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=hough_thresh,
        minLineLength=min_line_len,
        maxLineGap=max_line_gap,
    )
    if raw is None:
        return None

    segments = _filter_border_segments(
        [tuple(l.ravel()) for l in raw],
        frame.shape,
    )
    if len(segments) < 4:
        return None

    # --- Angle classification ---
    angles = np.array([
        np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        for x1, y1, x2, y2 in segments
    ])
    hist, bin_edges = np.histogram(angles, bins=18, range=(0, 180))
    dominant_angle  = bin_edges[np.argmax(hist)] + 5

    group_a, group_b = [], []
    for seg, ang in zip(segments, angles):
        diff = abs(ang - dominant_angle) % 180
        if diff < 20 or diff > 160:
            group_a.append(seg)
        elif abs(diff - 90) < 20:
            group_b.append(seg)

    if debug:
        _ensure_debug_dir()
        cv2.imwrite(f"{DEBUG_DIR}/{tag}_hl_01_edges.jpg", edges)
        vis = frame.copy()
        for x1, y1, x2, y2 in group_a:
            cv2.line(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        for x1, y1, x2, y2 in group_b:
            cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.imwrite(f"{DEBUG_DIR}/{tag}_hl_02_grouped.jpg", vis)

    lines_a = _outer_two_lines(group_a)
    lines_b = _outer_two_lines(group_b)

    if len(lines_a) < 2 or len(lines_b) < 2:
        return None

    # Intersect the 4 pairs: a0xb0, a0xb1, a1xb1, a1xb0
    p00 = _line_intersection(lines_a[0], lines_b[0])
    p01 = _line_intersection(lines_a[0], lines_b[1])
    p11 = _line_intersection(lines_a[1], lines_b[1])
    p10 = _line_intersection(lines_a[1], lines_b[0])

    if any(c is None for c in (p00, p01, p11, p10)):
        return None

    corners = order_corners(np.array([p00, p01, p11, p10]))

    if debug:
        _ensure_debug_dir()
        vis = frame.copy()
        for (x, y), lbl in zip(corners, ["TL", "TR", "BR", "BL"]):
            ix, iy = int(x), int(y)
            cv2.circle(vis, (ix, iy), 10, (0, 0, 255), -1)
            cv2.putText(vis, lbl, (ix + 12, iy - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        pts = corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], True, (0, 255, 0), 3)
        cv2.imwrite(f"{DEBUG_DIR}/{tag}_hl_03_corners.jpg", vis)

    return corners


# ---------------------------------------------------------------------------
# Detector 2: Bright-surface contour (fallback)
# ---------------------------------------------------------------------------

def _detect_via_bright_surface(
    frame: np.ndarray,
    value_thresh: int = 130,
    min_area_fraction: float = 0.05,
    max_area_fraction: float = 0.90,
    debug: bool = False,
    tag: str = "frame",
) -> np.ndarray | None:
    """
    Find board corners by isolating the bright playing surface.

    Masks pixels brighter than *value_thresh* in HSV V channel, runs a large
    morphological closing to bridge the dark squares, then fits a quad to
    the largest resulting contour.

    The *max_area_fraction* guard rejects contours that span the entire image
    (image-border false positives).
    """
    h, w = frame.shape[:2]
    image_area = h * w

    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, value_thresh]), np.array([180, 255, 255]))

    # Closing kernel must be larger than the dark chess squares (~80-100px)
    # to bridge them into one solid region
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (120, 120))
    k_open  = cv2.getStructuringElement(cv2.MORPH_RECT, (20,  20))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open)

    if debug:
        _ensure_debug_dir()
        cv2.imwrite(f"{DEBUG_DIR}/{tag}_bs_01_mask.jpg", mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    candidates = [
        c for c in contours
        if min_area_fraction * image_area <= cv2.contourArea(c) <= max_area_fraction * image_area
    ]
    if not candidates:
        return None

    largest = max(candidates, key=cv2.contourArea)

    # Use convex hull + a larger epsilon to get a cleaner 4-corner approximation
    hull  = cv2.convexHull(largest)
    peri  = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.04 * peri, True)

    if len(approx) == 4:
        corners = approx.reshape(4, 2).astype(np.float32)
    elif len(approx) > 4:
        # Too many vertices -- fall back to the minimum-area bounding box
        rect    = cv2.minAreaRect(hull)
        corners = cv2.boxPoints(rect).astype(np.float32)
    else:
        return None  # < 4 vertices: degenerate

    # Final guard: reject if any corner is on the image boundary (< 5px from edge)
    margin = 5
    if any(x < margin or x > w - margin or y < margin or y > h - margin
           for x, y in corners):
        return None

    corners = order_corners(corners)

    if debug:
        vis = frame.copy()
        pts = corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], True, (0, 255, 0), 3)
        for (x, y), lbl in zip(corners, ["TL", "TR", "BR", "BL"]):
            cv2.circle(vis, (int(x), int(y)), 8, (0, 0, 255), -1)
            cv2.putText(vis, lbl, (int(x)+12, int(y)-12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imwrite(f"{DEBUG_DIR}/{tag}_bs_02_corners.jpg", vis)

    return corners


# ---------------------------------------------------------------------------
# 3-corner recovery
# ---------------------------------------------------------------------------

def _reconstruct_missing_corner(
    corners: np.ndarray,
    frame_shape: tuple,
    offscreen_margin: int = 20,
) -> tuple[np.ndarray, int | None]:
    """
    If exactly one corner is outside the visible image area, reconstruct it
    from the other three using the parallelogram (diagonal-bisection) property:

        TL + BR = TR + BL   (diagonals share the same midpoint)

    So any missing corner M = its two edge-neighbours summed, minus the opposite:

        TL = TR + BL - BR
        TR = TL + BR - BL
        BR = TL + BL - TR   (note: corrected -- opposite of BR is TL)
        BL = TR + BR - TR   (wrong) -- see table below

    Correct derivation from TL + BR = TR + BL:
        TL = TR + BL - BR
        TR = TL + BR - BL
        BR = TR + BL - TL
        BL = TL + BR - TR

    Parameters
    ----------
    corners : np.ndarray, shape (4, 2), dtype float32
        Ordered [TL, TR, BR, BL].
    frame_shape : tuple
        (height, width, ...) of the source frame.
    offscreen_margin : int
        A corner is considered off-screen if it is more than this many pixels
        outside the image boundary.

    Returns
    -------
    corners : np.ndarray, shape (4, 2)
        Corners with the missing one reconstructed.
    missing_idx : int | None
        Index (0=TL, 1=TR, 2=BR, 3=BL) of the reconstructed corner, or None
        if no corner was off-screen (or more than one was -- reconstruction
        is not attempted in that case).
    """
    h, w = frame_shape[:2]
    m = offscreen_margin

    def is_offscreen(pt):
        x, y = pt
        return x < -m or x > w + m or y < -m or y > h + m

    off = [i for i, pt in enumerate(corners) if is_offscreen(pt)]

    if len(off) != 1:
        # Nothing to fix, or too many missing for reliable reconstruction
        return corners, None

    idx = off[0]
    tl, tr, br, bl = corners

    # Reconstruction formulas derived from TL + BR = TR + BL
    reconstructed = {
        0: tr + bl - br,   # TL
        1: tl + br - bl,   # TR
        2: tr + bl - tl,   # BR
        3: tl + br - tr,   # BL
    }[idx]

    corners = corners.copy()
    corners[idx] = reconstructed
    return corners, idx


# ---------------------------------------------------------------------------
# ArUco-based detector (Primary for new board)
# ---------------------------------------------------------------------------

def _detect_via_aruco(
    frame: np.ndarray,
    debug: bool = False,
    tag: str = "frame",
) -> tuple[np.ndarray, int | None] | tuple[None, None]:
    """
    Detect board corners via ArUco markers on the A3 printed board.

    Requires at least 3 markers to be visible. Reconstructs the 4th marker if missing.
    Returns (corners, reconstructed_idx) or (None, None).
    """
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    aruco_corners, ids, rejected = detector.detectMarkers(frame)

    if ids is None or len(ids) < 3:
        return None, None

    marker_centers = {}
    for idx, cid in zip(ids.flatten(), aruco_corners):
        marker_centers[idx] = np.mean(cid[0], axis=0)

    all_ids = {0, 1, 2, 3}
    detected_ids = set(marker_centers.keys())
    missing_ids = all_ids - detected_ids

    reconstructed_idx = None
    if len(missing_ids) == 1:
        missing_id = missing_ids.pop()
        if missing_id == 3:   # TL
            marker_centers[3] = marker_centers[2] + marker_centers[0] - marker_centers[1]
            reconstructed_idx = 0
        elif missing_id == 2: # TR
            marker_centers[2] = marker_centers[3] + marker_centers[1] - marker_centers[0]
            reconstructed_idx = 1
        elif missing_id == 1: # BR
            marker_centers[1] = marker_centers[2] + marker_centers[0] - marker_centers[3]
            reconstructed_idx = 2
        elif missing_id == 0: # BL
            marker_centers[0] = marker_centers[3] + marker_centers[1] - marker_centers[2]
            reconstructed_idx = 3
    elif len(missing_ids) > 1:
        return None, None

    # Canonical marker centers in 3508x4961 A3 template
    can_markers = np.array([
        [347.5, 1073.5],  # 3: TL
        [3158.5, 1073.5], # 2: TR
        [3158.5, 3884.5], # 1: BR
        [347.5, 3884.5]   # 0: BL
    ], dtype=np.float32)

    # Reordered detected marker centers: 3 (TL), 2 (TR), 1 (BR), 0 (BL)
    det_markers = np.array([
        marker_centers[3],
        marker_centers[2],
        marker_centers[1],
        marker_centers[0]
    ], dtype=np.float32)

    # Compute homography from canonical marker centers to detected ones
    H_can_to_cam, _ = cv2.findHomography(can_markers, det_markers)

    # Canonical chessboard outer corners
    can_board = np.array([
        [525.97, 1251.95], # TL
        [2982.07, 1251.93], # TR
        [2981.96, 3708.01], # BR
        [526.05, 3707.97]   # BL
    ], dtype=np.float32).reshape(-1, 1, 2)

    # Project to find board corners in camera frame
    det_board = cv2.perspectiveTransform(can_board, H_can_to_cam).reshape(4, 2)

    if debug:
        _ensure_debug_dir()
        vis = frame.copy()
        for idx in range(4):
            x, y = int(marker_centers[idx][0]), int(marker_centers[idx][1])
            color = (0, 255, 255) if idx in missing_ids else (0, 255, 0)
            cv2.circle(vis, (x, y), 10, color, -1)
            cv2.putText(vis, f"Marker {idx}", (x + 12, y - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imwrite(f"{DEBUG_DIR}/{tag}_aruco_markers_vis.jpg", vis)

    return det_board, reconstructed_idx


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def detect_corners_and_homography(
    frame: np.ndarray,
    pattern_size: tuple[int, int] = (7, 7),   # kept for API compatibility
    output_size: int = BOARD_OUTPUT_SIZE,
    debug: bool = False,
    tag: str = "frame",
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """
    Detect the four outer corners of the chessboard in *frame* and compute
    the homography matrix H that maps those corners to a square top-down view.

    Detection is tried in order:
      1. ArUco markers on the A3 printed board (primary)
      2. Hough-line outer-boundary intersection (fallback for legacy images)
      3. Bright-surface contour (fallback)

    Parameters
    ----------
    frame : np.ndarray
        BGR image from the camera.
    pattern_size : tuple
        Kept for API compatibility -- not used by current detectors.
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

    Returns (None, None) if all detectors fail.
    """
    corners = None
    reconstructed_idx = None

    # Try ArUco first
    corners, reconstructed_idx = _detect_via_aruco(frame, debug=debug, tag=tag)

    if corners is None:
        # Fall back to legacy Hough line detector
        corners = _detect_via_hough_lines(frame, debug=debug, tag=tag)

        if corners is None:
            # Fall back to legacy bright-surface contour detector
            corners = _detect_via_bright_surface(frame, debug=debug, tag=tag)

        if corners is None:
            return None, None

        # Reconstruct missing corner if exactly one is off-screen
        corners, reconstructed_idx = _reconstruct_missing_corner(
            corners, frame.shape, offscreen_margin=80
        )

    # Compute homography
    n   = float(output_size)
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
        labels = ["TL", "TR", "BR", "BL"]
        for i, ((x, y), label) in enumerate(zip(corners, labels)):
            ix, iy = int(x), int(y)
            # Yellow = reconstructed corner, red = directly detected
            colour = (0, 255, 255) if i == reconstructed_idx else (0, 0, 255)
            cv2.circle(vis, (ix, iy), 8, colour, -1)
            suffix = " (reconstructed)" if i == reconstructed_idx else ""
            cv2.putText(vis, label + suffix, (ix + 12, iy - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        pts = np.array(corners, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 0), thickness=3)
        cv2.imwrite(f"{DEBUG_DIR}/{tag}_corners_overlay.jpg", vis)

    return corners, H


# ---------------------------------------------------------------------------
# Drawing utility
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
    import sys

    IMAGE_PATH = sys.argv[1] if len(sys.argv) > 1 else "assets/image.png"

    frame = cv2.imread(IMAGE_PATH)
    if frame is None:
        raise FileNotFoundError(f"Could not read {IMAGE_PATH}")

    corners, H = detect_corners_and_homography(frame, debug=True, tag="test")

    if corners is None:
        print("Board not detected.")
    else:
        print("Outer corners [TL, TR, BR, BL]:")
        print(corners)
        print("\nHomography matrix H:")
        print(H)
        warped = cv2.warpPerspective(frame, H, (BOARD_OUTPUT_SIZE, BOARD_OUTPUT_SIZE))
        _ensure_debug_dir()
        cv2.imwrite(f"{DEBUG_DIR}/test_final_warp.jpg", warped)
        print(f"\nWarped board saved to {DEBUG_DIR}/test_final_warp.jpg")
