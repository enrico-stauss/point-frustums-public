"""Logger-neutral logging of everything that is not a scalar (frames, layouts, model watching); see callbacks.py"""

from .callbacks import LogFrames, LogLayout, WatchModel
from .media import Frame, Frustums, Layout, TargetAssignment3D, Watch
from .writers import WRITERS, ExpmgrWriter, TensorBoardWriter, WandbWriter, Writer, log_media, writer_for

__all__ = [
    "WRITERS",
    "ExpmgrWriter",
    "Frame",
    "Frustums",
    "Layout",
    "LogFrames",
    "LogLayout",
    "TargetAssignment3D",
    "TensorBoardWriter",
    "WandbWriter",
    "Watch",
    "WatchModel",
    "Writer",
    "log_media",
    "writer_for",
]
