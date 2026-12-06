from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import concurrent.futures
import importlib.util
import os
import subprocess
import sys
import sysconfig
import threading

try:
    multiplier = int(os.environ.get("EXL3_MUL1_MULT", ""), 0)
except ValueError:
    multiplier = None
if multiplier != 0x00DCD12D:
    raise SystemExit("EXL3_MUL1_MULT は 0x00DCD12D に設定してください")

if torch := importlib.util.find_spec("torch") is not None:
    from torch.utils import cpp_extension
    from torch import version as torch_version
    import torch as _torch_mod

extension_name = "exllamav3_ext"
precompile = "EXLLAMA_NOCOMPILE" not in os.environ
verbose = "EXLLAMA_VERBOSE" in os.environ
ext_debug = "EXLLAMA_EXT_DEBUG" in os.environ

if precompile and not torch:
    # Upstream prints and continues, which produces a SUCCESSFUL install
    # containing no extension at all (setup_kwargs is empty without torch) that
    # then fails at the first import. On ROCm it is worse: the backend probe
    # reads torch to decide, so a torch-less build also silently announces and
    # configures itself as CUDA.
    #
    # That is escalated to a hard failure for ROCm ONLY. A CUDA build keeps
    # upstream's exact behaviour -- this port's changes to shared code paths
    # should be invisible to anyone not building for ROCm.
    #
    # Detected without torch (which is the thing that is missing): an explicit
    # EXL3_BACKEND, or ROCm being installed on the machine at all.
    #
    # The usual cause is pip's build isolation: pyproject.toml's build-system
    # requirements cannot name a ROCm torch, so the isolated build env has none. Hence --no-build-isolation, which needs torch already installed in
    # the target env.
    _rocm_intended = (
        os.environ.get("EXL3_BACKEND", "").strip().lower() == "rocm"
        or os.path.isdir(os.environ.get("ROCM_PATH", "/opt/rocm"))
    )
    if not _rocm_intended:
        print("Cannot precompile unless torch is installed.")
        print("To explicitly JIT install run EXLLAMA_NOCOMPILE= pip install <xyz>")
    else:
        raise SystemExit(
            "exllamav3: torch is not importable, so no extension would be built\n"
            "and the install would succeed with nothing in it.\n"
            "\n"
            "ROCm was detected on this machine. Install torch from the ROCm index\n"
            "first, then build against it:\n"
            "\n"
            "    pip install --no-build-isolation .\n"
            "\n"
            "--no-build-isolation is required: pip otherwise builds in an isolated\n"
            "environment that has no torch, and a torch extension must be compiled\n"
            "against the same torch it will run against.\n"
            "\n"
            "To deliberately install the Python package without the extension, set\n"
            "EXLLAMA_NOCOMPILE=1."
        )

windows = os.name == "nt"

# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------
# EXL3_BACKEND=cuda|rocm forces a backend; otherwise it follows the installed
# torch. Explicit beats inferred so a ROCm build can be requested on a machine
# whose torch reports both, and so CI can pin it.

def _resolve_backend():
    explicit = os.environ.get("EXL3_BACKEND", "").strip().lower()
    if explicit and explicit not in ("cuda", "rocm", "auto"):
        raise SystemExit(f"EXL3_BACKEND must be 'cuda', 'rocm', or 'auto', got {explicit!r}")
    if not torch:
        return "cuda" if explicit in ("", "auto") else explicit
    is_hip = bool(getattr(torch_version, "hip", None))
    is_cuda = bool(getattr(torch_version, "cuda", None)) and not is_hip
    if explicit == "cuda":
        if not is_cuda:
            raise SystemExit("EXL3_BACKEND=cuda does not match the installed PyTorch build")
        return "cuda"
    if explicit == "rocm":
        if not is_hip:
            raise SystemExit("EXL3_BACKEND=rocm does not match the installed PyTorch build")
        return "rocm"
    if is_hip:
        return "rocm"
    if is_cuda:
        return "cuda"
    raise SystemExit(
        "Could not determine a GPU backend: the installed torch reports neither "
        "CUDA nor HIP. Install a CUDA or ROCm torch build, or set EXL3_BACKEND."
    )

# Resolved unconditionally, NOT gated on `precompile`. It used to read
# `_resolve_backend() if precompile else "cuda"`, which made EXLLAMA_NOCOMPILE
# silently override both EXL3_BACKEND and the installed torch -- a ROCm machine
# would configure and announce itself as a CUDA build. The gate was also
# redundant: _resolve_backend() already returns "cuda" when torch is missing,
# which is the only case it could have been guarding.
BACKEND = _resolve_backend()
IS_ROCM = BACKEND == "rocm"
if BACKEND == "cuda" and precompile and torch and not os.environ.get("TORCH_CUDA_ARCH_LIST"):
    if _torch_mod.cuda.is_available() and _torch_mod.cuda.device_count() > 0:
        _caps = sorted({
            f"{m}.{n}"
            for m, n in (
                _torch_mod.cuda.get_device_capability(i)
                for i in range(_torch_mod.cuda.device_count())
            )
        })
        if _caps:
            os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(_caps)
print(f"exllamav3: building for backend = {BACKEND}")

library_dir = "exllamav3"
sources_dir = os.path.join(library_dir, extension_name)
rocm_dir = os.path.join(sources_dir, "rocm")

# ---------------------------------------------------------------------------
# Source selection
# ---------------------------------------------------------------------------
ROCM_EXCLUDE = (
    "quant/comp_units/",
    "rope.cu",
    "quant/reconstruct.cu",
    "quant/quantize.cu",
    "hgemm_f16acc.cu",
    "hgemm.cu",
)

def _collect_sources():
    src = []
    for root, _, files in os.walk(sources_dir):
        rel_root = os.path.relpath(root, start=os.path.dirname(__file__) or ".")
        for file in files:
            path = os.path.join(rel_root, file)
            norm = path.replace(os.sep, "/")
            is_hip_only = file.endswith(".hip")
            is_cuda_src = file.endswith((".c", ".cpp", ".cu"))
            if not (is_hip_only or is_cuda_src):
                continue
            in_rocm_tree = "/rocm/" in norm or norm.endswith("/rocm")
            if IS_ROCM:
                if any(x in norm for x in ROCM_EXCLUDE):
                    continue
            else:
                # CUDA build never sees the ROCm tree or .hip files
                if in_rocm_tree or is_hip_only:
                    continue
            src.append(path)
    return sorted(src)

sources = _collect_sources()
if verbose:
    print(f"exllamav3: {len(sources)} sources for {BACKEND}")

# ---------------------------------------------------------------------------
# ROCm build
# ---------------------------------------------------------------------------

def _build_jobs():
    """Parallel hipcc jobs. MAX_JOBS overrides, matching torch/flash-attn convention.

    Bounded by RAM as well as cores: hipcc on these template-heavy TUs peaks around
    2 GB, and -fgpu-rdc keeps device IR live to link time, so a 32-thread machine
    with 16 GB would OOM long before it ran out of cores. Budgeting ~2.5 GB per job
    makes the default safe on small machines without throttling large ones.
    """
    env = os.environ.get("MAX_JOBS", "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            raise SystemExit(f"MAX_JOBS must be an integer, got {env!r}")
    cpu = os.cpu_count() or 1
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        by_mem = max(1, int(total / (2.5 * 1024 ** 3)))
    except (ValueError, OSError, AttributeError):
        by_mem = cpu
    return max(1, min(cpu, by_mem, 32))


# ---------------------------------------------------------------------------
# Minimum ROCm
# ---------------------------------------------------------------------------
# 7.2.4 is a hard floor, not a recommendation. ROCm changed materially between
# 7.1 and 7.2 in ways this port now depends on -- notably __shfl_*_sync exists
# and is default-on (rocm/hip_compat.hip.h overrides them rather than defining
# them, and sets HIP_DISABLE_WARP_SYNC_BUILTINS to win the race), and hipBLAS
# hgemm is usable. On an older ROCm those overrides land differently and the
# result compiles but computes the wrong thing, which is the worst failure mode
# available. Fail the build instead.
#
# Parsed from ROCM_PATH/.info/version, which is a bare "7.2.4". hipcc --version
# reports the HIP runtime version ("7.2.53211") on a different numbering, and
# torch.version.hip reports that same runtime number, so neither is comparable
# against a ROCm release version without a mapping table.
MIN_ROCM = (7, 2, 4)

def _rocm_version(rocm_path):
    info = os.path.join(rocm_path, ".info", "version")
    try:
        with open(info, encoding="utf8") as fp:
            raw = fp.read().strip()
    except OSError:
        return None, None
    # "7.2.4" or "7.2.4-12345"; take the numeric head
    head = raw.split("-")[0].strip()
    parts = head.split(".")
    try:
        return tuple(int(p) for p in parts[:3]), raw
    except ValueError:
        return None, raw

def _check_rocm_version():
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    ver, raw = _rocm_version(rocm_path)
    if ver is None:
        # Unreadable rather than old: warn and continue. Refusing to build on a
        # layout we simply do not recognise would be worse than letting a
        # knowledgeable user proceed.
        print(
            f"exllamav3: WARNING -- could not read a ROCm version from "
            f"{rocm_path}/.info/version"
            + (f" (found {raw!r})" if raw else "")
            + f"; this port requires ROCm >= {'.'.join(map(str, MIN_ROCM))}. "
            "Set EXL3_SKIP_ROCM_VERSION_CHECK=1 to silence.",
            file=sys.stderr,
        )
        return
    if ver < MIN_ROCM and not os.environ.get("EXL3_SKIP_ROCM_VERSION_CHECK"):
        raise SystemExit(
            f"exllamav3: ROCm {'.'.join(map(str, ver))} found at {rocm_path}, but this "
            f"port requires >= {'.'.join(map(str, MIN_ROCM))}.\n"
            "Older ROCm builds this extension successfully and then computes wrong "
            "results (the warp-sync intrinsic overrides in rocm/hip_compat.hip.h "
            "assume 7.2 semantics), so the build stops here rather than shipping "
            "silently-wrong kernels.\n"
            "Set EXL3_SKIP_ROCM_VERSION_CHECK=1 to override at your own risk."
        )
    print(f"exllamav3: ROCm {'.'.join(map(str, ver))}")


SUPPORTED_GPU_ARCHS = {
    # RDNA2 / RDNA3 / RDNA3.5 / RDNA4 consumer + workstation + APU parts this
    # port targets. gfx1030 (V620, Navi 21) has wave32 and fdot2 but NO WMMA:
    # the rocm/rdna_wmma.hip.h fragment API runs its SIMT fallback there.
    "gfx1030",
    "gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1200", "gfx1201",
}

def _resolve_offload_archs():
    """Pin --offload-arch so hipcc does not try to build for every installed GPU."""
    if env := os.environ.get("PYTORCH_ROCM_ARCH") or os.environ.get("GPU_ARCHS"):
        return [a.strip() for a in env.replace(",", " ").replace(";", " ").split() if a.strip()]
    try:
        out = subprocess.check_output(["rocminfo"], text=True, stderr=subprocess.DEVNULL)
        found = {
            ln.split()[1] for ln in out.splitlines()
            if ln.strip().startswith("Name:") and "gfx" in ln
        }
    except Exception:
        # No rocminfo (container/CI sysroot). Let hipcc auto-detect.
        return []
    supported = sorted(a for a in found if a in SUPPORTED_GPU_ARCHS)
    if not supported:
        raise SystemExit(
            f"No supported AMD GPU found. Detected {sorted(found) or 'none'}; "
            f"this port supports {sorted(SUPPORTED_GPU_ARCHS)}. "
            f"Set PYTORCH_ROCM_ARCH explicitly to override."
        )
    return supported


class HIPExtension(Extension):
    pass


class HIPBuildExtension(build_ext):
    """Compile with hipcc directly, bypassing torch's hipify-python.

    torch's CUDAExtension hipifies .cu sources under ROCm, rewriting them into
    *_hip.cpp / *_hip.cuh. That pass does not cover everything exllamav3 uses --
    it leaves cudaKernelNodeParams, CUDA_KERNEL_NODE_PARAMS and
    CUBLAS_STATUS_LICENSE_ERROR unmapped, and emits .cuh headers that get
    compiled by the host compiler where __align__ is undefined.

    Compiling the pristine sources with hipcc plus the shim avoids the rewrite
    entirely, so upstream files stay byte-identical to the CUDA branch.
    """

    def build_extensions(self):
        torch_path = os.path.dirname(_torch_mod.__file__)
        self._torch_path = torch_path
        self._torch_include = [
            os.path.join(torch_path, "include"),
            os.path.join(torch_path, "include", "torch", "csrc", "api", "include"),
            os.path.join(torch_path, "include", "TH"),
            os.path.join(torch_path, "include", "THC"),
        ]
        self._rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
        for ext in self.extensions:
            if isinstance(ext, HIPExtension):
                self._build_hip(ext)
            else:
                super().build_extension(ext)

    def _build_hip(self, ext):
        here = os.path.abspath(os.path.dirname(__file__) or ".")
        rocm_abs = os.path.join(here, rocm_dir)
        ext_abs = os.path.join(here, sources_dir)

        ext_path = self.get_ext_fullpath(ext.name)
        os.makedirs(os.path.dirname(ext_path), exist_ok=True)

        # Before anything is compiled: an old ROCm builds this fine and then
        # computes wrong results, so the failure has to happen here.
        _check_rocm_version()

        archs = _resolve_offload_archs()
        print(f"exllamav3: offload archs = {archs or '(hipcc auto-detect)'}")

        defines = [
            "-DUSE_ROCM=1",
            "-D__HIP_PLATFORM_AMD__=1",
            "-DHIPBLAS_V2",
            "-DHIPBLAS_USE_HIP_HALF",
            "-DCUDA_HAS_FP16=1",
            "-D__HIP_NO_HALF_OPERATORS__=1",
            "-D__HIP_NO_HALF_CONVERSIONS__=1",
            # HIP 7.x enables __shfl_*_sync by default with a 64-bit mask.
            # rocm/hip_compat.hip.h replaces them with wave32 mask-free macros;
            # disabling the builtins keeps those macros the single definition
            # rather than racing HIP's own declarations.
            "-DHIP_DISABLE_WARP_SYNC_BUILTINS=1",
            "-DTORCH_API_INCLUDE_EXTENSION_H",
            f"-DTORCH_EXTENSION_NAME={ext.name}",
        ]

        # EXL3-INT8 "mul24" format: a build with EXL3_MUL1_MULT=0xDCD12D reads and writes it instead of mul1
        mul1_mult = os.environ.get("EXL3_MUL1_MULT", "").strip()
        if mul1_mult:
            defines.append(f"-DEXL3_MUL1_MULT={int(mul1_mult, 0):#x}u")

        # Warnings from code we do not own, which otherwise fire by the thousand.
        quiet = [] if os.environ.get("EXLLAMA_VERBOSE_BUILD") == "1" else [
            "-Wno-unused-command-line-argument",
            "-Wno-deprecated-declarations",
            "-Wno-unused-variable",
            "-Wno-unused-function",
            "-Wno-unused-value",
            "-Wno-missing-field-initializers",
            "-Wno-#pragma-messages",
            "-Wno-pass-failed",
            "-Wno-c++20-extensions",
        ]

        includes = [f"-I{d}" for d in (
            os.path.join(rocm_abs, "cuda_shim"),   # must precede torch's include dir
            ext_abs,
            *self._torch_include,
            os.path.join(self._rocm_path, "include"),
            sysconfig.get_path("include"),
        )]

        # torch >= 2.14 headers use C++20 `requires` clauses and torch's own
        # cpp_extension passes -std=c++20; older torch headers compile fine
        # under c++20 too (ROCm clang is 17+), so track torch's requirement.
        torch_mm = tuple(int(x) for x in _torch_mod.__version__.split("+")[0].split(".")[:2])
        cxx_std = "-std=c++20" if torch_mm >= (2, 14) else "-std=c++17"
        common = [
            "-fPIC", cxx_std,
            "-O0" if ext_debug else "-O3",
            "-Wno-register",
            # Force-inject the compat layer ahead of every TU so upstream sources
            # need no #include edits.
            "-include", os.path.join(rocm_abs, "hip_compat.hip.h"),
        ] + quiet

        arch_flags = [f"--offload-arch={a}" for a in archs]
        hip_flags = common + arch_flags

        cpp_sources = [s for s in ext.sources if s.endswith((".c", ".cpp"))]
        gpu_sources = [s for s in ext.sources if s.endswith((".cu", ".hip"))]

        build_temp = self.build_temp
        os.makedirs(build_temp, exist_ok=True)
        objs = []

        # Host sources also go through hipcc: hip_compat.hip.h transitively pulls
        # <hip/hip_bf16.h>, which uses clang __builtin_elementwise_* intrinsics
        # that g++ does not implement.
        #
        # Compiled in parallel. The CUDA path gets this free from ninja via
        # torch's BuildExtension; this builder drives hipcc directly and so has to
        # do it itself. Serially this is ~25 min for ~117 sources on a 32-thread
        # box with 31 threads idle -- the single largest cost of a source install.
        #
        # Threads, not processes: each task is a subprocess.run that blocks on an
        # external compiler, so the GIL is released for essentially the whole task.
        jobs = _build_jobs()
        hipcc = os.path.join(self._rocm_path, "bin", "hipcc")
        work = []
        for group, flags, label in ((cpp_sources, common, "cpp"), (gpu_sources, hip_flags, "hip")):
            for src in group:
                obj = os.path.join(build_temp, src.replace(os.sep, "_") + ".o")
                os.makedirs(os.path.dirname(obj), exist_ok=True)
                work.append((label, src, obj, [hipcc, "-c", src, "-o", obj] + flags + includes + defines))

        # Object order is fixed here rather than by completion order, so the link
        # line is identical run to run regardless of how the pool interleaves.
        objs = [w[2] for w in work]
        print(f"exllamav3: compiling {len(work)} sources with {jobs} parallel job(s)", flush=True)

        done = [0]
        lock = threading.Lock()

        def _compile(item):
            label, src, obj, cmd = item
            proc = subprocess.run(cmd, capture_output = True, text = True)
            with lock:
                done[0] += 1
                if verbose:
                    print(f"[{label}] ({done[0]}/{len(work)}) {src}")
                    print("  " + " ".join(cmd))
                else:
                    print(f"[{label}] ({done[0]}/{len(work)}) {src}", flush=True)
                # Warnings are captured too, so surface them next to their source
                # rather than interleaved with whatever else was in flight.
                if proc.stderr and (verbose or proc.returncode != 0):
                    sys.stderr.write(proc.stderr)
            if proc.returncode != 0:
                raise RuntimeError(f"hipcc failed on {src}")

        if jobs > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers = jobs) as pool:
                futures = [pool.submit(_compile, w) for w in work]
                errors = [f.exception() for f in concurrent.futures.as_completed(futures)]
            errors = [e for e in errors if e]
            if errors:
                # One line, not a stack of tracebacks from every worker that died.
                raise SystemExit(f"exllamav3: build failed -- {errors[0]}")
        else:
            for w in work:
                _compile(w)

        lib_args = [
            f"-L{os.path.join(self._torch_path, 'lib')}",
            f"-L{os.path.join(self._rocm_path, 'lib')}",
        ]
        if python_lib := sysconfig.get_config_var("LIBDIR"):
            lib_args.append(f"-L{python_lib}")

        link_libs = [
            "-lc10", "-ltorch", "-ltorch_cpu", "-ltorch_hip", "-ltorch_python",
            "-lc10_hip", "-lamdhip64", "-lhipblas", "-lrocblas", "-lhiprand",
        ]

        # Device linking must see the same targets as compilation. Otherwise
        # hipcc links only the visible GPU's image out of multi-arch objects.
        cmd = ([hipcc, "-shared", *arch_flags, "-o", ext_path]
               + objs + lib_args + link_libs + ["-fPIC"])
        print(f"[link] {ext_path}", flush=True)
        if verbose:
            print("  " + " ".join(cmd))
        subprocess.check_call(cmd)


# ---------------------------------------------------------------------------
# CUDA build (unchanged from upstream)
# ---------------------------------------------------------------------------

extra_cflags = ["-DEXL3_MUL1_MULT=0x00DCD12Du"]
extra_cuda_cflags = [
    "-DEXL3_MUL1_MULT=0x00DCD12Du",
    "-lineinfo", "-O3", "--use_fast_math",
    "-Xcudafe", "--diag_suppress=177",
    "-Xcudafe", "--diag_suppress=20012",
]

if windows:
    # NOMINMAX: windows.h otherwise defines min/max function-like macros that break every
    # std::min/std::max call site parsed after it (WIN32_LEAN_AND_MEAN does not suppress them).
    # Defined globally so it holds regardless of include order in any TU.
    # No -std flags here: torch's cpp_extension appends its own (unconditionally on the Windows
    # nvcc path), and a second -std argument is a fatal nvcc error, not an override.
    extra_cflags += ["/Ox", "/Zc:preprocessor", "/DWIN32_LEAN_AND_MEAN", "/DNOMINMAX"]
    extra_cuda_cflags += ["-DWIN32_LEAN_AND_MEAN", "-DNOMINMAX", "-Xcompiler=/Zc:preprocessor"]
    if ext_debug:
        extra_cflags += ["/Zi"]
else:
    extra_cflags += ["-Ofast"]
    if ext_debug:
        extra_cflags += ["-ftime-report", "-DTORCH_USE_CUDA_DSA"]

if cuda_host_cxx := os.environ.get("CUDAHOSTCXX"):
    extra_cuda_cflags += ["-ccbin", cuda_host_cxx]

extra_compile_args = {
    "cxx": extra_cflags,
    "nvcc": extra_cuda_cflags,
}

if not (precompile and torch):
    setup_kwargs = {}
elif IS_ROCM:
    setup_kwargs = {
        "ext_modules": [HIPExtension(extension_name, sources=sources)],
        "cmdclass": {"build_ext": HIPBuildExtension},
    }
else:
    setup_kwargs = {
        "ext_modules": [
            cpp_extension.CUDAExtension(
                extension_name,
                sources,
                extra_compile_args=extra_compile_args,
                libraries=["cublas"] if windows else [],
            )
        ],
        "cmdclass": {"build_ext": cpp_extension.BuildExtension},
    }

# ---------------------------------------------------------------------------
setup(
    verbose=verbose,
    **setup_kwargs,
)
