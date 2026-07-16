# Robot Chess Vision module
from .camera import Camera, CameraError
from .board_detector import (
    detect_corners_and_homography,
    draw_corner_overlay,
    order_corners,
    _reconstruct_missing_corner as reconstruct_missing_corner,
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
    "draw_corner_overlay",
    "order_corners",
    "reconstruct_missing_corner",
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
