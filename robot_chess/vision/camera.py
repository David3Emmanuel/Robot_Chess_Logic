"""
camera.py -- Camera capture abstraction for Robot Chess.

Wraps OpenCV's VideoCapture so the rest of the pipeline never touches
the raw capture object directly. Swap the backend here (webcam, RTSP,
Raspberry Pi camera, etc.) without touching anything else.
"""

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or a frame cannot be read."""


class Camera:
    """
    Thin wrapper around cv2.VideoCapture.

    Parameters
    ----------
    source : int | str
        Camera index (0 for default webcam) or a video file / RTSP URL.
    width, height : int | None
        Optional resolution hint. Applied via CAP_PROP_* before the first
        read; the driver may silently ignore values it does not support.
    """

    def __init__(self, source: int | str = 0, width: int | None = None, height: int | None = None):
        self._source = source
        self._cap = cv2.VideoCapture(source)

        if not self._cap.isOpened():
            raise CameraError(f"Could not open camera source: {source!r}")

        if width is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def read(self) -> np.ndarray:
        """
        Capture and return the next frame as a BGR ndarray.

        Raises CameraError if the grab fails (e.g. end-of-file or
        disconnected device).
        """
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise CameraError(f"Failed to read frame from source {self._source!r}")
        return frame

    def read_gray(self) -> np.ndarray:
        """Convenience: read a frame and convert it to grayscale."""
        return cv2.cvtColor(self.read(), cv2.COLOR_BGR2GRAY)

    def release(self) -> None:
        """Release the underlying VideoCapture handle."""
        if self._cap.isOpened():
            self._cap.release()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def width(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def fps(self) -> float:
        return self._cap.get(cv2.CAP_PROP_FPS)

    @property
    def is_open(self) -> bool:
        return self._cap.isOpened()

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()

    def __repr__(self) -> str:
        return f"Camera(source={self._source!r}, {self.width}x{self.height} @ {self.fps:.1f}fps)"
