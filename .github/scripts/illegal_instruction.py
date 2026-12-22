"""
TEMPORARY (investigation, removed before the merge): which instruction of which library the Windows runner refuses.

`illegal_instruction.py` prints the CPU and runs each case below in its own process; `illegal_instruction.py CASE` runs
one, with a handler that prints the module, the offset and the bytes of an illegal instruction.
"""

import ctypes
import os
import subprocess
import sys
from ctypes import wintypes

ILLEGAL = 0xC000001D
HANDLER = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))


class Record(ctypes.Structure):
    _fields_ = [("code", wintypes.DWORD), ("flags", wintypes.DWORD), ("record", ctypes.c_void_p),
                ("address", ctypes.c_void_p)]  # fmt: skip


@HANDLER
def report(pointers):
    record = ctypes.cast(pointers[0], ctypes.POINTER(Record)).contents
    if record.code == ILLEGAL:
        kernel32 = ctypes.WinDLL("kernel32")
        module, name = wintypes.HMODULE(), ctypes.create_unicode_buffer(600)
        # FROM_ADDRESS | UNCHANGED_REFCOUNT; no module: code generated at run time (oneDNN's and MKL's JIT)
        found = kernel32.GetModuleHandleExW(6, ctypes.c_void_p(record.address), ctypes.byref(module))
        if found:
            kernel32.GetModuleFileNameW(module, name, 600)
        where = f"{os.path.basename(name.value)}+{record.address - module.value:#x}" if found else "generated code"
        code = ctypes.string_at(record.address, 16).hex(" ")
        print(f"ILLEGAL at {where} bytes {code}", flush=True)
    return 0  # EXCEPTION_CONTINUE_SEARCH


def cpuid(leaf: int, subleaf: int = 0) -> tuple[int, ...]:
    """eax, ebx, ecx, edx of the CPUID instruction, by a few bytes of machine code"""
    # push rbx; mov eax,ecx; mov ecx,edx; cpuid; mov [r8],eax;
    #   mov [r8+4],ebx; mov [r8+8],ecx; mov [r8+12],edx; pop rbx; ret
    code = bytes.fromhex("5389c889d10fa241890041895804418948084189500c5bc3")
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.VirtualAlloc.restype = ctypes.c_void_p
    address = kernel32.VirtualAlloc(None, 4096, 0x3000, 0x40)
    ctypes.memmove(address, code, len(code))
    out = (ctypes.c_uint32 * 4)()
    call = ctypes.CFUNCTYPE(None, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p)(address)
    call(leaf, subleaf, ctypes.addressof(out))
    return tuple(out)


def run(case: str):
    import torch

    ctypes.WinDLL("kernel32").AddVectoredExceptionHandler(1, report)
    kind, dtype, size = case.split("-")
    x = torch.randn(int(size), 2 * int(size)).to(getattr(torch, dtype))
    if kind == "matmul":
        x @ x.T
    elif kind == "addmm":
        g = torch.ones(int(size), int(size), dtype=x.dtype)
        torch.addmm(g, g, g, beta=0.5, alpha=2.0)
    elif kind == "muon":
        p = torch.nn.Parameter(torch.randn(2 * int(size), int(size)))
        optimizer = torch.optim.Muon([p], lr=1e-2)
        for _ in range(5):
            p.grad = torch.randn_like(p)
            optimizer.step()
    print("done", flush=True)


def main():
    import torch

    get = "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"
    print("CPU", subprocess.run(["powershell", "-Command", get], capture_output=True, text=True).stdout.strip())
    print("torch", torch.__version__, torch.backends.cpu.get_cpu_capability())
    amx, palettes = bool(cpuid(7)[3] >> 24 & 1), cpuid(0x1D)[0]
    print(f"CPUID amx_tile {amx}, tile palettes {palettes}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"faulty={'yes' if amx and not palettes else 'no'}\n")
    environments = [{}, {"ONEDNN_MAX_CPU_ISA": "AVX512_CORE_FP16"}]
    cases = ["matmul-bfloat16-32", "addmm-bfloat16-32", "matmul-float16-32", "muon-float32-32"]
    for env in environments:
        for case in cases:
            result = subprocess.run([sys.executable, __file__, case], capture_output=True, text=True,
                                    env={**os.environ, **env, "ONEDNN_VERBOSE": "2"})  # fmt: skip
            code = result.returncode & 0xFFFFFFFF
            print(f"RESULT {env or 'default'} {case}: {'ok' if code == 0 else hex(code)}")
            lines = [x for x in result.stdout.splitlines() if "ILLEGAL" in x or "isa:" in x or ",exec," in x]
            for line in sorted({x.rsplit(",", 1)[0] if ",exec," in x else x for x in lines})[:6]:
                print("    ", line[:300])
            if code:
                print("    ", result.stderr[-400:].replace("\n", "\n     "))


if __name__ == "__main__":
    run(sys.argv[1]) if len(sys.argv) > 1 else main()
