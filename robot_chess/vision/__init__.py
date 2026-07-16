# Robot Chess Vision module
from .camera import Camera, CameraError
from .board_detector import (
    detect_corners_and_homography,
    find_chessboard_corners,
    estimate_board_outer_corners,
    draw_corner_overlay,
    BOARD_OUTPUT_SIZE,
)
from .square_classifier import (
    extract_squares,
    classify_square,
    classify_board,
    VARIANCE_THRESHOLD,
)
from .preprocessor import (
    warp_board_to_flat,
    BoardPreprocessor,
    LivePreprocessor,
    process_image_file,
)

__all__ = [
    # Camera
    "Camera",
    "CameraError",
    # Board detection
    "detect_corners_and_homography",
    "find_chessboard_corners",
    "estimate_board_outer_corners",
    "draw_corner_overlay",
    "BOARD_OUTPUT_SIZE",
    # Square classification
    "extract_squares",
    "classify_square",
    "classify_board",
    "VARIANCE_THRESHOLD",
    # Pipeline
    "warp_board_to_flat",
    "BoardPreprocessor",
    "LivePreprocessor",
    "process_image_file",
]
