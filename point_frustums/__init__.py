import os

import torch  # noqa: F401  # loads libtorch before the extension that links against it


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
__version__ = "0.0.0"


def _check_extension(extension_file: str, root_dir: str = ROOT_DIR) -> None:
    """
    Refuse an extension that was not built in this checkout. The editable install maps `point_frustums.*` to the main
    checkout, so a worktree without its own build silently loads the main checkout's `_C`, and runs the worktree's
    Python against older C++ code.
    """
    extension_dir = os.path.dirname(os.path.realpath(extension_file))
    if extension_dir != os.path.realpath(root_dir):
        raise EnvironmentError(
            f"The C++ extension was loaded from {extension_dir}, not from this checkout ({root_dir}). Build it here: "
            "`python setup.py build_ext --inplace`."
        )


# Import custom extensions
try:
    from point_frustums import _C
except ImportError as err:
    raise EnvironmentError(
        "The built C++/CUDA extensions could not be loaded. They should be present under `point_frustums/_C*.so` after "
        "installing the package."
    ) from err
_check_extension(_C.__file__)
