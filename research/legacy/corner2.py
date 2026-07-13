import cv2
import numpy as np

def detect_board_edges(frame, debug=False):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if debug:
        cv2.imwrite("debug_gray.jpg", gray)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    if debug:
        cv2.imwrite("debug_blurred.jpg", blurred)
    
    edges = cv2.Canny(blurred, 50, 150)
    if debug:
        cv2.imwrite("debug_edges.jpg", edges)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=80, minLineLength=100, maxLineGap=10
    )

    if debug and lines is not None:
        vis = frame.copy()
        print("Detected lines:", len(lines))
        print(lines[0])
        for line in lines:
            x1, y1, x2, y2 = line
            cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.imwrite("debug_lines.jpg", vis)

    return lines  # Nx1x4 array of (x1,y1,x2,y2), or None

def classify_lines_by_angle(lines):
    """Split detected lines into two roughly-perpendicular groups."""
    if lines is None:
        return [], []

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        angles.append(angle)

    angles = np.array(angles)
    # crude split: cluster around the two dominant angle modes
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

    return group_a, group_b

frame = cv2.imread("assets/image_copy.png")
lines = detect_board_edges(frame, debug=True)
group_a, group_b = classify_lines_by_angle(lines)

print("Group A lines:", group_a)
print("Group B lines:", group_b)

vis = frame.copy()
for line in group_a:
    x1, y1, x2, y2 = line
    cv2.line(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)  # Blue for group A
for line in group_b:
    x1, y1, x2, y2 = line
    cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green for group B
cv2.imwrite("debug_classified_lines.jpg", vis)