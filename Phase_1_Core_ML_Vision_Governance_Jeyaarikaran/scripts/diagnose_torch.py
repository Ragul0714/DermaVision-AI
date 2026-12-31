"""
DermaVision AI — PyTorch DLL Diagnostic & Repair Utility for Windows.
=====================================================================
Diagnoses WinError 1114 when loading c10.dll and evaluates resolution paths:
1. MSVC runtime (vcruntime140_1.dll) presence
2. Anaconda base Library/bin path inheritance
3. OpenMP conflict resolution (KMP_DUPLICATE_LIB_OK)
4. LoadLibraryExW search flags and error reporting
5. Direct import verification
"""

import sys
import os
import ctypes
from pathlib import Path


def main() -> None:
    print("=" * 70)
    print("  DermaVision AI — PyTorch DLL Diagnostic Utility")
    print("=" * 70)
    print(f"Python version:    {sys.version}")
    print(f"Executable:        {sys.executable}")
    print(f"Prefix:            {sys.prefix}")
    print(f"Base prefix:       {sys.base_exec_prefix}")

    is_win = sys.platform == "win32"

    # 1. MSVC Runtime
    print("\n[1/6] Checking Microsoft Visual C++ Runtime DLLs...")
    if is_win:
        for dll in ["vcruntime140.dll", "msvcp140.dll", "vcruntime140_1.dll"]:
            try:
                ctypes.CDLL(dll)
                print(f"  ✓ {dll}: found and loadable")
            except Exception as e:
                print(f"  ✗ {dll}: FAILED TO LOAD ({e})")
    else:
        print("  - Non-Windows platform; skipping MSVC DLL check.")

    # 2. OpenMP Duplication Flag
    print("\n[2/6] Configuring OpenMP multi-runtime environment...")
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    print("  ✓ KMP_DUPLICATE_LIB_OK = TRUE")

    # 3. Base / Anaconda DLL Directory
    print("\n[3/6] Checking Anaconda Base Library/bin...")
    base_lib_bin = Path(sys.base_exec_prefix) / "Library" / "bin"
    if is_win and base_lib_bin.exists():
        try:
            os.add_dll_directory(str(base_lib_bin))
            print(f"  ✓ Added base DLL directory: {base_lib_bin}")
        except Exception as e:
            print(f"  ✗ Failed adding base DLL directory: {e}")
    else:
        print(f"  - No base Library/bin at {base_lib_bin}")

    # 4. Torch Library Directory
    print("\n[4/6] Checking torch/lib directory...")
    torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
    if is_win and torch_lib.exists():
        try:
            os.add_dll_directory(str(torch_lib))
            print(f"  ✓ Added torch/lib DLL directory: {torch_lib}")
        except Exception as e:
            print(f"  ✗ Failed adding torch/lib: {e}")

        c10_dll = torch_lib / "c10.dll"
        if c10_dll.exists():
            print(f"  ✓ c10.dll found on disk ({c10_dll.stat().st_size:,} bytes)")
        else:
            print(f"  ✗ c10.dll NOT found at {c10_dll}")
    else:
        print(f"  - Skipping Windows torch/lib check (platform={sys.platform})")

    # 5. Direct C10 Loading Test
    print("\n[5/6] Testing direct c10.dll load via Windows kernel32...")
    if is_win and torch_lib.exists() and (torch_lib / "c10.dll").exists():
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
        kernel32.LoadLibraryW.argtypes = [wintypes.LPCWSTR]
        kernel32.LoadLibraryW.restype = wintypes.HMODULE
        kernel32.LoadLibraryExW.argtypes = [wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD]
        kernel32.LoadLibraryExW.restype = wintypes.HMODULE
        c10_str = str(torch_lib / "c10.dll")

        # Try with default LoadLibraryW (following PATH & DLL directories)
        handle = kernel32.LoadLibraryW(c10_str)
        if handle:
            print(f"  ✓ LoadLibraryW(c10.dll) SUCCEEDED! Handle: {hex(handle)}")
        else:
            err = ctypes.get_last_error()
            print(f"  ✗ LoadLibraryW(c10.dll) FAILED: WinError {err} ({ctypes.FormatError(err).strip()})")

        # Try LoadLibraryExW with 0x00001100 (LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR)
        handle_ex = kernel32.LoadLibraryExW(c10_str, None, 0x00001100)
        if handle_ex:
            print(f"  ✓ LoadLibraryExW(c10.dll, 0x1100) SUCCEEDED! Handle: {hex(handle_ex)}")
        else:
            err_ex = ctypes.get_last_error()
            print(f"  ✗ LoadLibraryExW(c10.dll, 0x1100) FAILED: WinError {err_ex} ({ctypes.FormatError(err_ex).strip()})")

    # 6. Attempt Torch Import
    print("\n[6/6] Attempting to import torch in Python...")
    try:
        import torch
        print(f"  ✓ SUCCESS! torch {torch.__version__} imported successfully.")
        print(f"  ✓ CUDA Available:  {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  ✓ GPU Device:      {torch.cuda.get_device_name(0)}")
            print(f"  ✓ Device Count:    {torch.cuda.device_count()}")
        else:
            print("  - Running in CPU mode (no active CUDA device).")
        print("\nResult: PyTorch is operational!")
    except Exception as e:
        print(f"  ✗ FAILED to import torch: {type(e).__name__}: {e}")
        print("\nNext diagnostic step:")
        print("  If vcruntime140_1.dll failed, install Visual C++ Redistributable 2015-2022 x64:")
        print("  https://aka.ms/vs/17/release/vc_redist.x64.exe")
        print("  If CUDA driver mismatch, run: nvidia-smi to check driver compatibility.")
        print("  Or reinstall CPU-only PyTorch: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")

    print("=" * 70)


if __name__ == "__main__":
    main()

