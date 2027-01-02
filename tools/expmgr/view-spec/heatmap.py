import numpy as np


def log_heatmap(log, step: int, key: str, array, caption: str = "") -> None:
    """A 2D array of values from 0 to 1 for the view heatmap. `log`: `run.log_artifact` or a store's `add_artifact`"""
    array = np.asarray(array)
    every = max(1, -(-max(array.shape) // 256))  # at most 256 x 256 bytes: a run has 64 MB for all keys and steps
    pixels = (255 * np.clip(np.nan_to_num(array[::every, ::every]), 0, 1)).astype("uint8")
    log("my-project/heatmap@v1", step, key, {"shape": pixels.shape, "caption": caption}, pixels.tobytes())
