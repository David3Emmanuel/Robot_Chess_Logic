import cv2
import numpy as np


def find_board_by_frame_color(frame, debug=False):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Target the dark frame border color — tune these bounds to your board
    lower = np.array([0, 0, 0])
    upper = np.array([180, 255, 60])  # low brightness = dark frame
    mask = cv2.inRange(hsv, lower, upper)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)
    return approx


frame = cv2.imread("assets/image.png")
corners = find_board_by_frame_color(frame, debug=True)

vis = frame.copy()
if corners is not None:
    cv2.drawContours(vis, [corners], -1, (0, 255, 0), 3)
    for (x, y) in corners.reshape(-1, 2):
        cv2.circle(vis, (x, y), 8, (0, 0, 255), -1)

cv2.imwrite("debug/board_outline.jpg", vis)