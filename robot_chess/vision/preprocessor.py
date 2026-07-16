"""
preprocessor.py -- Full computer-vision pipeline for Robot Chess.

Pipeline (top-level):
  Camera.read()
      -> detect_corners_and_homography()   [board_detector.py]
      -> warp_board_to_flat()              [this module]
      -> classify_board()                  [square_classifier.py]
      -> presence grid (8x8 list[list[int]])
      -> game.detect_move_from_presence()  [game.py]

The pipeline is exposed through two classes:

  BoardPreprocessor   -- single-shot pipeline (one frame at a time).
  LivePreprocessor    -- wraps a Camera and runs the pipeline in a loop,
                         calling a user-supplied callback on each new
                         presence grid.

Only board_detector.detect_corners_and_homography() is expected to change
as the hardware improves. Everything else in this file is board-agnostic.
"""

from __future__ import annotations

import time
import threading
import logging
from typing import Callable

import cv2
import numpy as np

from .board_detector import detect_corners_and_homography, draw_corner_overlay, BOARD_OUTPUT_SIZE
from .square_classifier import classify_board
from .camera import Camera, CameraError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Warping
# ---------------------------------------------------------------------------

def warp_board_to_flat(
    frame: np.ndarray,
    H: np.ndarray,
    output_size: int = BOARD_OUTPUT_SIZE,
) -> np.ndarray:
    """
    Apply homography H to *frame* and return a square top-down board image.

    Parameters
    ----------
    frame : np.ndarray
        Raw BGR camera frame.
    H : np.ndarray, shape (3, 3)
        Homography matrix from detect_corners_and_homography().
    output_size : int
        Side length of the output square in pixels.

    Returns
    -------
    np.ndarray, shape (output_size, output_size, 3)
        Perspective-corrected bird's-eye view of the board.
    """
    return cv2.warpPerspective(frame, H, (output_size, output_size))


# ---------------------------------------------------------------------------
# Single-shot pipeline
# ---------------------------------------------------------------------------

class BoardPreprocessor:
    """
    Stateless, single-frame computer-vision pipeline.

    Usage
    -----
    >>> proc = BoardPreprocessor()
    >>> grid, flat, corners = proc.process(frame)
    >>> # grid is an 8x8 list[list[int]] presence map
    """

    def __init__(
        self,
        pattern_size: tuple[int, int] = (7, 7),
        output_size: int = BOARD_OUTPUT_SIZE,
        variance_threshold: float = 180.0,
        debug: bool = False,
        debug_tag: str = "frame",
    ):
        self.pattern_size      = pattern_size
        self.output_size       = output_size
        self.variance_threshold = variance_threshold
        self.debug             = debug
        self.debug_tag         = debug_tag

    def process(
        self,
        frame: np.ndarray,
    ) -> tuple[list[list[int]], np.ndarray, np.ndarray] | tuple[None, None, None]:
        """
        Run the full pipeline on a single camera frame.

        Parameters
        ----------
        frame : np.ndarray
            Raw BGR frame from the camera.

        Returns
        -------
        grid : list[list[int]]
            8x8 presence map (1 = piece, 0 = empty).  Row 0 is rank 8.
        flat_board : np.ndarray
            Top-down perspective-corrected board image.
        corners : np.ndarray, shape (4, 2)
            Detected board corners in image-pixel space.

        Returns (None, None, None) if the board is not detected.
        """
        corners, H = detect_corners_and_homography(
            frame,
            pattern_size=self.pattern_size,
            output_size=self.output_size,
            debug=self.debug,
            tag=self.debug_tag,
        )

        if corners is None or H is None:
            logger.debug("Board not detected in frame.")
            return None, None, None

        flat_board = warp_board_to_flat(frame, H, self.output_size)
        grid = classify_board(flat_board, threshold=self.variance_threshold)

        return grid, flat_board, corners

    def debug_overlay(self, frame: np.ndarray) -> np.ndarray:
        """
        Return a BGR image with the detected corners drawn on top of *frame*.
        Useful for previewing camera alignment without running the full pipeline.
        """
        corners, _ = detect_corners_and_homography(
            frame,
            pattern_size=self.pattern_size,
            output_size=self.output_size,
        )
        return draw_corner_overlay(frame, corners)


# ---------------------------------------------------------------------------
# Live (streaming) pipeline
# ---------------------------------------------------------------------------

class LivePreprocessor:
    """
    Runs the CV pipeline continuously from a Camera in a background thread,
    calling *on_grid* whenever a new presence grid is produced.

    Parameters
    ----------
    camera : Camera
        Opened Camera instance.
    on_grid : Callable[[list[list[int]]], None]
        Called with the 8x8 presence grid every time a board is detected.
        Runs in the background thread -- keep it short or dispatch to another
        thread from inside the callback.
    interval_s : float
        Minimum seconds between pipeline runs (rate-limiter).  0 = as fast
        as frames arrive.
    show_preview : bool
        If True, display the raw frame + corner overlay in a cv2 window.
        Press 'q' to stop.
    pattern_size, output_size, variance_threshold, debug
        Forwarded to BoardPreprocessor.

    Usage
    -----
    >>> def on_grid(grid):
    ...     print(grid)
    >>> with Camera(0) as cam:
    ...     lp = LivePreprocessor(cam, on_grid, show_preview=True)
    ...     lp.run()      # blocks; press 'q' to quit
    """

    def __init__(
        self,
        camera: Camera,
        on_grid: Callable[[list[list[int]]], None],
        interval_s: float = 0.5,
        show_preview: bool = False,
        pattern_size: tuple[int, int] = (7, 7),
        output_size: int = BOARD_OUTPUT_SIZE,
        variance_threshold: float = 180.0,
        debug: bool = False,
    ):
        self._camera    = camera
        self._on_grid   = on_grid
        self._interval  = interval_s
        self._preview   = show_preview
        self._proc      = BoardPreprocessor(
            pattern_size=pattern_size,
            output_size=output_size,
            variance_threshold=variance_threshold,
            debug=debug,
        )
        self._stop_event = threading.Event()

    def run(self) -> None:
        """
        Block and run the pipeline loop until stop() is called or 'q' is pressed.
        """
        self._stop_event.clear()
        last_run = 0.0

        while not self._stop_event.is_set():
            try:
                frame = self._camera.read()
            except CameraError as exc:
                logger.error("Camera read failed: %s", exc)
                break

            now = time.monotonic()
            if now - last_run >= self._interval:
                grid, flat_board, corners = self._proc.process(frame)
                last_run = now

                if grid is not None:
                    try:
                        self._on_grid(grid)
                    except Exception:
                        logger.exception("on_grid callback raised an exception")

                if self._preview and flat_board is not None:
                    cv2.imshow("Flat Board", flat_board)

            if self._preview:
                overlay = self._proc.debug_overlay(frame)
                cv2.imshow("Camera Feed", overlay)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        cv2.destroyAllWindows()

    def stop(self) -> None:
        """Signal the run loop to exit on the next iteration."""
        self._stop_event.set()

    def run_in_thread(self) -> threading.Thread:
        """
        Start the pipeline loop in a daemon thread and return the Thread.
        Call stop() to terminate it.
        """
        t = threading.Thread(target=self.run, daemon=True)
        t.start()
        return t


# ---------------------------------------------------------------------------
# Convenience function for scripts / REPL use
# ---------------------------------------------------------------------------

def process_image_file(
    path: str,
    pattern_size: tuple[int, int] = (7, 7),
    output_size: int = BOARD_OUTPUT_SIZE,
    variance_threshold: float = 180.0,
    debug: bool = False,
) -> tuple[list[list[int]], np.ndarray, np.ndarray] | tuple[None, None, None]:
    """
    Run the full pipeline on a single image file.  Handy for offline testing.

    Returns the same (grid, flat_board, corners) triple as BoardPreprocessor.process().
    """
    frame = cv2.imread(path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {path!r}")

    proc = BoardPreprocessor(
        pattern_size=pattern_size,
        output_size=output_size,
        variance_threshold=variance_threshold,
        debug=debug,
        debug_tag="file",
    )
    return proc.process(frame)


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "assets/image_copy.png"
    grid, flat, corners = process_image_file(path, debug=True)

    if grid is None:
        print("Board not detected.")
    else:
        print("Presence grid (row 0 = rank 8, col 0 = file A):")
        for row in grid:
            print("".join(str(v) for v in row))

        import os
        os.makedirs("./debug", exist_ok=True)
        cv2.imwrite("./debug/preprocessor_flat.jpg", flat)
        print("\nFlat board image saved to ./debug/preprocessor_flat.jpg")
