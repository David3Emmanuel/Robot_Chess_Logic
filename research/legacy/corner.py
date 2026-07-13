import cv2
import numpy as np


def draw_corner_overlay(frame, corners, labels=None, color=(0, 255, 0), point_color=(0, 0, 255)):
    """
    Draws the detected board/object outline and corner points on a copy of the frame.

    Args:
        frame: original BGR image (numpy array)
        corners: 4x2 array of (x, y) points, ordered [top-left, top-right, bottom-right, bottom-left]
        labels: optional list of 4 strings to label each corner (defaults to TL/TR/BR/BL)
        color: outline color (BGR)
        point_color: corner dot color (BGR)

    Returns:
        overlay: copy of frame with outline, corner points, and labels drawn
    """
    overlay = frame.copy()

    if corners is None:
        cv2.putText(overlay, "No corners detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        return overlay

    pts = np.array(corners, dtype=np.int32).reshape(-1, 1, 2)

    # Draw the quadrilateral outline
    cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=3)

    if labels is None:
        labels = ["TL", "TR", "BR", "BL"]

    # Draw each corner point + label
    for (x, y), label in zip(corners, labels):
        x, y = int(x), int(y)
        cv2.circle(overlay, (x, y), 8, point_color, -1)
        cv2.putText(overlay, label, (x + 12, y - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, point_color, 2)

    return overlay


def find_board_corners(frame, debug=False):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    # Close small gaps in edges so the contour is a solid boundary
    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Assume the board/object is the largest contour by area
    largest = max(contours, key=cv2.contourArea)

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)

    if len(approx) != 4:
        # Fall back to a rotated bounding box if approx isn't a clean quad
        rect = cv2.minAreaRect(largest)
        approx = cv2.boxPoints(rect).astype(np.int32).reshape(-1, 1, 2)

    corners = approx.reshape(4, 2)

    if debug:
        vis = frame.copy()
        cv2.drawContours(vis, [approx], -1, (0, 255, 0), 3)
        for (x, y) in corners:
            cv2.circle(vis, (x, y), 8, (0, 0, 255), -1)
        cv2.imwrite("debug_corners.jpg", vis)

    return order_corners(corners)


def order_corners(pts):
    # Order as: top-left, top-right, bottom-right, bottom-left
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # top-left: smallest x+y
    rect[2] = pts[np.argmax(s)]   # bottom-right: largest x+y
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right: smallest y-x
    rect[3] = pts[np.argmax(diff)]  # bottom-left: largest y-x
    return rect


IMAGE_PATH = "assets/image_copy.png"
base_filename, ext = IMAGE_PATH.rsplit('.', 1)

frame = cv2.imread(IMAGE_PATH)
corners = find_board_corners(frame, debug=True)
overlay = draw_corner_overlay(frame, corners)
cv2.imwrite(f"{base_filename}_overlay.{ext}", overlay)