"""Shared checks for the opt-in physical-device Qwen2 Q4_K_M runners."""
import ctypes as C
import os
import re

from vulkan_gguf_q8_live import require


def validate_library(path):
    # The CLI tries other installed libraries if the explicit candidate cannot
    # load. Check the named file and the native v2 contract before launching it.
    library = path.resolve()
    require(library.is_file(), f"candidate library is not a file: {library}")
    require("vulkan" in library.name.lower(), "candidate library name must identify Vulkan to the CLI loader")
    search = os.add_dll_directory(str(library.parent)) if os.name == "nt" else None
    try:
        lib = C.CDLL(str(library))
        for name in ("abi_version", "create_configured", "destroy", "reset_session",
                     "prefill_ids", "decode_next", "eval_logits"):
            getattr(lib, "be_engine_v2_" + name)
        version = lib.be_engine_v2_abi_version
        version.argtypes, version.restype = [], C.c_uint32
        require(version() == 2, "candidate library ABI version is not 2")
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"candidate library cannot load the required native ABI: {library}") from exc
    finally:
        if search:
            search.close()
    return library


def physical_env(library, device):
    # Generic engine override takes priority over BLOODENGINE_VULKAN_LIB in
    # the CLI. Set both, and also supply --engine-lib explicitly on each run.
    env = dict(os.environ, BE_VULKAN_CPU_ONLY="0", BE_VULKAN_DEVICE=str(device),
               BE_VULKAN_KV_FP16="0", BE_VULKAN_COOPMAT="0",
               BLOODENGINE_ENGINE_LIB=str(library), BLOODENGINE_VULKAN_LIB=str(library))
    if os.name == "nt":
        env["PATH"] = str(library.parent) + os.pathsep + env.get("PATH", "")
    return env


def require_physical_gpu(stderr, expected_loads=1):
    # vk_context.h emits this warning for every CPU Vulkan device when
    # BE_VULKAN_CPU_ONLY=0, regardless of the driver name (e.g. SwiftShader).
    lower = stderr.lower()
    require(not any(term in lower for term in ("no graphics card found", "llvmpipe", "software driver", "swiftshader")),
            "not an actual GPU run: software Vulkan device")
    loads = re.findall(r"^BloodEngine Vulkan: qwen2, GGUF Q4_K_M.* on .+, context \d+", stderr, re.MULTILINE)
    require(len(loads) == expected_loads, "not an actual GPU run: missing native Qwen2 Q4_K_M device load banner")
