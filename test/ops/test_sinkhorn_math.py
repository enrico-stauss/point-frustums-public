"""Build and run the C++ tests of the shared Sinkhorn math (test/ops/csrc/test_sinkhorn_math.cpp)."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
COMPILER = os.environ.get("CXX") or shutil.which("c++")


@pytest.mark.skipif(COMPILER is None, reason="No C++ compiler")
def test_sinkhorn_math(tmp_path: Path):
    """Ensure that every function of sinkhorn_math.h passes its C++ test."""
    binary = tmp_path / "test_sinkhorn_math"
    source = ROOT / "test" / "ops" / "csrc" / "test_sinkhorn_math.cpp"
    include = ROOT / "point_frustums" / "ops" / "csrc"
    subprocess.run(
        [COMPILER, "-std=c++17", "-Wall", "-Werror", f"-I{include}", str(source), "-o", str(binary)], check=True
    )
    result = subprocess.run([str(binary)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout
