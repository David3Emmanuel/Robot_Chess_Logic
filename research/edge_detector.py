import os
import cv2
import numpy as np

DEBUG_DIR = "./debug"


def _ensure_debug_dir():
    os.makedirs(DEBUG_DIR, exist_ok=True)


def detect_raw_lines(frame, debug=False, tag=""):
    """
    Step 1: Detect raw line segments in a frame via Canny + Hough.

    Returns:
        list of (x1, y1, x2, y2) tuples, or [] if none found
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=90, minLineLength=70, maxLineGap=25
    )

    segments = [] if lines is None else [tuple(line) for line in lines.reshape(-1, 4)]

    if debug:
        _ensure_debug_dir()
        cv2.imwrite(f"{DEBUG_DIR}/{tag}_01_edges.jpg", edges)
        vis = frame.copy()
        for x1, y1, x2, y2 in segments:
            cv2.line(vis, (x1, y1), (x2, y2), (255, 0, 0), 5)
        cv2.imwrite(f"{DEBUG_DIR}/{tag}_02_raw_lines.jpg", vis)

    return segments


def classify_lines_by_angle(lines, frame=None, debug=False, tag=""):
    """
    Step 2: Split lines into two roughly-perpendicular direction groups.

    Args:
        lines: list of (x1, y1, x2, y2)

    Returns:
        (group_a, group_b) each a list of (x1, y1, x2, y2)
    """
    if not lines:
        return [], []

    angles = np.array([
        np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        for x1, y1, x2, y2 in lines
    ])

    hist, bin_edges = np.histogram(angles, bins=18, range=(0, 180))
    dominant_bin = np.argmax(hist)
    dominant_angle = bin_edges[dominant_bin] + 5

    group_a, group_b = [], []
    for line, angle in zip(lines, angles):
        diff = abs(angle - dominant_angle) % 180
        if diff < 20 or diff > 160:
            group_a.append(line)
        elif abs(diff - 90) < 20:
            group_b.append(line)

    if debug and frame is not None:
        _ensure_debug_dir()
        vis = frame.copy()
        for x1, y1, x2, y2 in group_a:
            cv2.line(vis, (x1, y1), (x2, y2), (0, 0, 255), 10)   # red = group A
        for x1, y1, x2, y2 in group_b:
            cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 255), 10)  # yellow = group B
        cv2.imwrite(f"{DEBUG_DIR}/{tag}_03_grouped_lines.jpg", vis)

    return group_a, group_b


def _line_from_points(points, iterations=500, inlier_thresh=3.0, min_inlier_ratio=0.15, debug_label=""):
    points = np.array(points, dtype=np.float64)
    n = len(points)
    if n < 2:
        return None

    best_inliers = None
    best_count = 0

    rng = np.random.default_rng()
    for _ in range(iterations):
        idx = rng.choice(n, size=2, replace=False)
        p1, p2 = points[idx]
        direction = p2 - p1
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            continue
        a, b = -direction[1] / norm, direction[0] / norm
        c = a * p1[0] + b * p1[1]

        dists = np.abs(points @ np.array([a, b]) - c)
        inlier_mask = dists < inlier_thresh
        count = inlier_mask.sum()

        if count > best_count:
            best_count = count
            best_inliers = inlier_mask

    print(f"[{debug_label}] n_points={n}, best_count={best_count}, "
          f"required={max(2, min_inlier_ratio * n):.1f}")

    if best_inliers is None or best_count < max(2, min_inlier_ratio * n):
        return None

    inlier_pts = points[best_inliers]
    vx, vy, x0, y0 = cv2.fitLine(inlier_pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    a, b = -vy, vx
    c = a * x0 + b * y0
    return (a, b, c)


def _simple_2cluster_split(offsets):
    """Manual 1D 2-means clustering (avoids sklearn dependency)."""
    offsets = np.array(offsets)
    c1, c2 = offsets.min(), offsets.max()
    labels = np.zeros(len(offsets), dtype=int)
    for _ in range(10):
        d1 = np.abs(offsets - c1)
        d2 = np.abs(offsets - c2)
        new_labels = (d2 < d1).astype(int)
        if new_labels.sum() == 0 or new_labels.sum() == len(new_labels):
            break
        labels = new_labels
        c1 = offsets[labels == 0].mean()
        c2 = offsets[labels == 1].mean()
    return labels, c1, c2


def fit_one_or_two_lines(segments, inlier_thresh=3.0, min_line_points=10,
                          min_inlier_ratio=0.15, min_separation=40.0):
    if len(segments) < 2:
        return []

    points = []
    for x1, y1, x2, y2 in segments:
        points.append((x1, y1))
        points.append((x2, y2))
    points = np.array(points, dtype=np.float64)

    line1 = _line_from_points(points, inlier_thresh=inlier_thresh, min_inlier_ratio=min_inlier_ratio)
    if line1 is None:
        return []

    a, b, c = line1
    dists_signed = points @ np.array([a, b]) - c
    dists_abs = np.abs(dists_signed)

    remaining = points[dists_abs >= min_separation]
    remaining_dists = dists_abs[dists_abs >= min_separation]

    if len(remaining) < min_line_points:
        return [line1]

    # Cluster remaining points by distance from line1; keep the farther
    # cluster (the opposite board edge), discarding the nearer one
    # (internal details like text, which sit closer to line1's side).
    labels, c1, c2 = _simple_2cluster_split(remaining_dists)
    far_label = 0 if c1 > c2 else 1
    far_points = remaining[labels == far_label]

    if len(far_points) < min_line_points:
        far_points = remaining  # fall back if the split is degenerate

    line2 = _line_from_points(far_points, inlier_thresh=inlier_thresh, min_inlier_ratio=min_inlier_ratio)
    return [line1, line2] if line2 else [line1]


def _draw_infinite_line(vis, line_abc, color, thickness=10):
    """Draw an (a,b,c) line across the full image extent for debug visualization."""
    a, b, c = line_abc
    h, w = vis.shape[:2]

    pts = []
    # Intersect with each image border and keep points that fall within bounds
    if abs(b) > 1e-6:
        for x in (0, w):
            y = (c - a * x) / b
            if -1e4 <= y <= 1e4:
                pts.append((x, int(y)))
    if abs(a) > 1e-6:
        for y in (0, h):
            x = (c - b * y) / a
            if -1e4 <= x <= 1e4:
                pts.append((int(x), y))

    if len(pts) >= 2:
        cv2.line(vis, pts[0], pts[1], color, thickness)


def detect_board_edges(frame, debug=False, tag="frame"):
    """
    Full pipeline: raw frame -> up to 4 candidate board edge lines.

    Each returned line is in implicit form a*x + b*y = c (see _line_from_points
    docstring for why). Debug overlays for every stage are saved to ./debug/
    when debug=True.

    Returns:
        dict: {
            'group_a': list of (a,b,c) lines (1 or 2),
            'group_b': list of (a,b,c) lines (1 or 2),
        }
    """
    raw_lines = detect_raw_lines(frame, debug=debug, tag=tag)
    group_a_segs, group_b_segs = classify_lines_by_angle(raw_lines, frame=frame, debug=debug, tag=tag)
    
    group_a_segs = _filter_image_border_artifacts(group_a_segs, frame.shape)
    group_b_segs = _filter_image_border_artifacts(group_b_segs, frame.shape)

    edges_a = find_outer_lines(group_a_segs)
    edges_b = find_outer_lines(group_b_segs)

    if debug:
        _ensure_debug_dir()
        vis = frame.copy()
        for line in edges_a:
            _draw_infinite_line(vis, line, (0, 0, 255))     # red
        for line in edges_b:
            _draw_infinite_line(vis, line, (0, 255, 255))   # yellow
        cv2.imwrite(f"{DEBUG_DIR}/{tag}_04_fitted_edges.jpg", vis)

    return {'group_a': edges_a, 'group_b': edges_b}


def _filter_image_border_artifacts(segments, frame_shape, border_margin=5):
    """
    Drop segments that lie essentially ON the image boundary (letterboxing,
    black bars, sensor edge artifacts) — these aren't real object edges and
    would otherwise dominate 'outermost line' selection.
    """
    h, w = frame_shape[:2]
    filtered = []
    for x1, y1, x2, y2 in segments:
        on_border = (
            (min(y1, y2) <= border_margin and max(y1, y2) <= border_margin) or
            (min(y1, y2) >= h - border_margin and max(y1, y2) >= h - border_margin) or
            (min(x1, x2) <= border_margin and max(x1, x2) <= border_margin) or
            (min(x1, x2) >= w - border_margin and max(x1, x2) >= w - border_margin)
        )
        if not on_border:
            filtered.append((x1, y1, x2, y2))
    return filtered


def find_outer_lines(segments, n_clusters=None):
    """
    Given segments all roughly in one direction (e.g. all near-vertical
    board+grid lines), find the two OUTERMOST lines — i.e. the board's
    actual left/right (or top/bottom) boundary — rather than whichever
    line has the most Hough support (which favors internal grid lines
    on a chessboard, since there are many more of them).
    """
    points = []
    for x1, y1, x2, y2 in segments:
        points.append((x1, y1))
        points.append((x2, y2))
    points = np.array(points, dtype=np.float64)

    if len(points) < 2:
        return []

    # Rough overall direction via total least squares on ALL points
    vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    normal = np.array([-vy, vx])
    offsets = (points - np.array([x0, y0])) @ normal

    # The board boundary sits at the min and max end of the offset range,
    # NOT at the densest cluster
    min_idx = np.argmin(offsets)
    max_idx = np.argmax(offsets)

    # Take a thin band of points near each extreme to fit a clean line,
    # rather than trusting a single extreme point
    span = offsets.max() - offsets.min()
    band = max(span * 0.05, 5.0)  # 5% of total span, minimum 5px

    near_min = points[offsets <= offsets.min() + band]
    near_max = points[offsets >= offsets.max() - band]

    line_min = _line_from_points(near_min, min_inlier_ratio=0.3) if len(near_min) >= 2 else None
    line_max = _line_from_points(near_max, min_inlier_ratio=0.3) if len(near_max) >= 2 else None

    return [l for l in (line_min, line_max) if l is not None]

frame = cv2.imread("assets/image.png")
edges = detect_board_edges(frame, debug=True, tag="chess")
print(f"Direction A: {len(edges['group_a'])} edge(s)")
print(f"Direction B: {len(edges['group_b'])} edge(s)")

def _line_x_at_y(line_abc, y):
    a, b, c = line_abc
    if abs(a) < 1e-6:
        return None
    return (c - b * y) / a
