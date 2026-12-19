"""Build Script"""

import glob
import os
import platform
import warnings

import torch
from setuptools import Extension, setup
from torch.utils.cpp_extension import CUDA_HOME, ROCM_HOME, CppExtension, CUDAExtension

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT = "point_frustums"


def _macos_openmp_flags() -> tuple[list[str], list[str]]:
    """Detect libomp headers on macOS and link only against PyTorch's bundled libomp.dylib."""
    candidates = [
        os.environ.get("LIBOMP_PREFIX"),
        "/opt/homebrew/opt/libomp",
        "/usr/local/opt/libomp",
    ]
    include_dir = None
    for prefix in candidates:
        if prefix and os.path.isfile(os.path.join(prefix, "include", "omp.h")):
            include_dir = os.path.join(prefix, "include")
            break
    if include_dir is None:
        warnings.warn(
            "OpenMP header (omp.h) not found; building CPU ops single-threaded. "
            "Install libomp (e.g. `brew install libomp`) or set LIBOMP_PREFIX to enable OpenMP.",
            stacklevel=2,
        )
        return [], []

    torch_lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
    if not os.path.isfile(os.path.join(torch_lib_dir, "libomp.dylib")):
        warnings.warn(
            f"PyTorch's bundled libomp.dylib not found in {torch_lib_dir}; skipping OpenMP to avoid "
            "linking a second OpenMP runtime (OMP Error #15). CPU ops will run single-threaded.",
            stacklevel=2,
        )
        return [], []

    cxx_flags = ["-Xpreprocessor", "-fopenmp", f"-I{include_dir}"]
    link_flags = [f"-L{torch_lib_dir}", f"-Wl,-rpath,{torch_lib_dir}", "-lomp"]
    return cxx_flags, link_flags


def get_extensions() -> list[Extension]:
    """
    Get a list of extensions that shall be provided to the setup/build step.
    :return:
    """
    extensions_dir = os.path.join(PROJECT, "ops", "csrc")
    extensions_main = os.path.join(extensions_dir, "ext.cpp")

    # Gather .cpp sources (relative paths)
    extensions_sources = [
        os.path.relpath(p, BASE_DIR)
        for p in glob.glob(os.path.join(BASE_DIR, extensions_dir, "**", "*.cpp"), recursive=True)
    ]

    # Ensure no duplicates
    sources = [extensions_main] + [s for s in extensions_sources if not s.endswith("ext.cpp")]

    is_rocm_pytorch = bool((torch.version.hip is not None) and (ROCM_HOME is not None))

    extensions_sources_cuda = [
        os.path.relpath(p, BASE_DIR)
        # The recursive glob includes the top level of csrc: a second glob of it linked cuda_version.o twice
        for p in glob.glob(os.path.join(BASE_DIR, extensions_dir, "**", "*.cu"), recursive=True)
    ]
    extension = CppExtension

    extra_compile_args: dict[str, list[str]] = {"cxx": []}
    extra_link_args: list[str] = []
    define_macros = []

    system = platform.system()
    if system == "Windows":
        extra_compile_args["cxx"].append("/openmp")
    else:
        extra_compile_args["cxx"].append("-O3")
        if system == "Darwin":
            omp_cxx, omp_link = _macos_openmp_flags()
            extra_compile_args["cxx"].extend(omp_cxx)
            extra_link_args.extend(omp_link)
        else:
            extra_compile_args["cxx"].append("-fopenmp")
            extra_link_args.append("-fopenmp")

    if (torch.cuda.is_available() and ((CUDA_HOME is not None) or is_rocm_pytorch)) or os.getenv(
        "FORCE_CUDA", "0"
    ) == "1":
        extension = CUDAExtension
        sources += extensions_sources_cuda

        if not is_rocm_pytorch:
            define_macros += [("WITH_CUDA", None)]
            extra_compile_args["nvcc"] = [
                "-O3",
                "-DCUDA_HAS_FP16=1",
                "-D__CUDA_NO_HALF_OPERATORS__",
                "-D__CUDA_NO_HALF_CONVERSIONS__",
                "-D__CUDA_NO_HALF2_OPERATORS__",
            ]
        else:
            define_macros += [("WITH_HIP", None)]
            extra_compile_args["nvcc"] = ["-O3"]

        nvcc_flags_env = os.getenv("NVCC_FLAGS", "")
        if nvcc_flags_env:
            extra_compile_args["nvcc"].extend(nvcc_flags_env.split())

    include_dirs = [os.path.join(BASE_DIR, extensions_dir)]

    ext_modules = [
        extension(
            "point_frustums._C",
            sources,
            include_dirs=include_dirs,
            define_macros=define_macros,
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        )
    ]

    return ext_modules


# Build extensions only - all metadata is in pyproject.toml
setup(
    ext_modules=get_extensions(),
    cmdclass={"build_ext": torch.utils.cpp_extension.BuildExtension},
)
