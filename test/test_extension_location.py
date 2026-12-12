import os

import pytest

import point_frustums


def test_extension_is_loaded_from_this_checkout():
    point_frustums._check_extension(point_frustums._C.__file__)


def test_extension_of_another_checkout_is_refused(tmp_path):
    other = tmp_path / "point_frustums" / "_C.so"
    other.parent.mkdir()
    other.touch()
    with pytest.raises(EnvironmentError, match="not from this checkout"):
        point_frustums._check_extension(str(other))


def test_symlinked_checkout_is_accepted(tmp_path):
    link = tmp_path / "checkout"
    os.symlink(point_frustums.ROOT_DIR, link)
    point_frustums._check_extension(point_frustums._C.__file__, root_dir=str(link))
