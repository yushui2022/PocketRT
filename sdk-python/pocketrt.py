"""
PocketRT Python SDK — Zero-Dependency Single-File ctypes Binding
================================================================

Wraps ``libpocketrt.dylib`` (macOS) or ``libpocketrt.so`` (Linux / Android Termux)
using only the Python 3 standard library (`ctypes`, `dataclasses`, `json`, `os`).

Quickstart:
    from pocketrt import PocketEngine

    with PocketEngine("Qwen3-0.6B-Q8_0.gguf", max_context_tokens=8192) as engine:
        reply, metrics = engine.chat([
            {"role": "system", "content": "You are a concise on-device assistant."},
            {"role": "user", "content": "Name three advantages of edge AI."},
        ])
        print(reply, f"({metrics.effective_tokens_per_sec:.1f} tok/s)")
"""

from __future__ import annotations

import ctypes
import ctypes.util
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    byref,
    c_bool,
    c_char,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_int32,
    c_size_t,
    c_uint8,
    c_uint32,
    c_uint64,
    c_void_p,
)
from dataclasses import dataclass
from enum import IntEnum
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union


class PocketRTError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"PocketRT error ({status_code}): {message}")
        self.status_code = status_code


class PocketBackend(IntEnum):
    AUTO = 0
    CPU_REF = 1
    ARM_NEON = 2      # Clean-room MIT Arm64 NEON/SDOT/BFMMLA CPU backend (does not link Arm KleidiAI)
    KLEIDIAI_CPU = 2  # Deprecated legacy alias for ARM_NEON
    METAL = 3
    VULKAN = 4


class PocketMemoryTier(IntEnum):
    AUTO = 0
    STRICT_4GB = 1
    BALANCED_6GB = 2
    PRO_8GB = 3


class PocketKVQuant(IntEnum):
    AUTO = 0
    Q8_0 = 1
    Q4_0 = 2
    TURBO3 = 3
    K8V3 = 4
    TURBO3_2ZONE = 5  # Lossless FP16 Hot-Ring + Pinned Spans + Turbo3 Far-Pool w/ MIT Quest page sparsity


class PocketChatTemplate(IntEnum):
    AUTO = 0
    CHATML = 1
    LLAMA3 = 2
    GEMMA = 3
    PHI3 = 4
    MISTRAL = 5
    DEEPSEEK_R1 = 6
    SMOLVLM = 7


class PocketPoolingType(IntEnum):
    AUTO = 0
    MEAN = 1
    CLS = 2
    LAST = 3


class PocketPixelFormat(IntEnum):
    RGBA8888 = 0
    BGRA8888 = 1
    RGB888 = 2
    NV12 = 3


# ── C ABI Struct Mirrors (pocket_rt.h) ──────────────────────────────────────


class _CCapabilities(Structure):
    _fields_ = [
        ("total_physical_ram_bytes", c_uint64),
        ("recommended_tier", c_int),
        ("cpu_logical_cores", c_uint32),
        ("has_arm_neon", c_bool),
        ("has_arm_dotprod", c_bool),
        ("has_arm_i8mm", c_bool),
        ("has_apple_metal", c_bool),
        ("has_apple_coreml_ane", c_bool),
        ("has_vulkan_compute", c_bool),
        ("has_qualcomm_qnn_plugin", c_bool),
        ("device_name", c_char * 128),
    ]


class _CMemoryStats(Structure):
    _fields_ = [
        ("mmap_clean_weight_bytes", c_uint64),
        ("arena_capacity_bytes", c_uint64),
        ("arena_peak_used_bytes", c_uint64),
        ("kv_cache_allocated_bytes", c_uint64),
        ("os_phys_footprint_bytes", c_uint64),
        ("budget_limit_bytes", c_uint64),
        ("decode_heap_alloc_count", c_uint64),
    ]


class _CPerfMetrics(Structure):
    _fields_ = [
        ("vision_preprocess_ms", c_double),
        ("vision_encode_ms", c_double),
        ("prefill_ms", c_double),
        ("decode_ms", c_double),
        ("prompt_tokens", c_uint32),
        ("visual_tokens", c_uint32),
        ("visual_patches_total", c_uint32),
        ("visual_patches_cached", c_uint32),
        ("generated_tokens_total", c_uint32),
        ("jump_ahead_tokens_fast", c_uint32),
        ("model_forward_steps", c_uint32),
        ("effective_tokens_per_sec", c_double),
        ("single_step_tokens_per_sec", c_double),
        ("effective_bandwidth_gbps", c_double),
        ("speculative_tokens_drafted", c_uint32),
        ("speculative_tokens_accepted", c_uint32),
    ]


class _CEngineConfig(Structure):
    _fields_ = [
        ("struct_size", c_size_t),
        ("backend", c_int),
        ("vision_accel", c_int),
        ("memory_tier", c_int),
        ("max_context_tokens", c_uint32),
        ("max_image_slices", c_uint32),
        ("num_threads", c_uint32),
        ("max_dirty_ram_bytes", c_uint64),
        ("coreml_vit_bundle_path", c_char_p),
        ("qnn_plugin_lib_path", c_char_p),
        ("enable_template_patch_cache", c_bool),
        ("enable_prefix_kv_pinning", c_bool),
        ("mmproj_gguf_path", c_char_p),
        ("kv_quant", c_int),
        ("sliding_window_sink_tokens", c_uint32),
    ]


class _CImageView(Structure):
    _fields_ = [
        ("format", c_int),
        ("width", c_uint32),
        ("height", c_uint32),
        ("stride_bytes", c_uint32),
        ("plane0_data", POINTER(c_uint8)),
        ("plane1_data", POINTER(c_uint8)),
        ("plane1_stride_bytes", c_uint32),
        ("platform_native_handle", c_void_p),
    ]


class _CGenerationOptions(Structure):
    _fields_ = [
        ("struct_size", c_size_t),
        ("max_new_tokens", c_uint32),
        ("temperature", c_float),
        ("seed", c_int32),
        ("json_schema", c_char_p),
        ("enable_jump_ahead_fsm", c_bool),
        ("enable_speculative_decode", c_bool),
        ("speculative_draft_tokens", c_uint32),
        ("continue_conversation", c_bool),
        ("top_k", c_uint32),
        ("top_p", c_float),
        ("min_p", c_float),
        ("repeat_penalty", c_float),
        ("penalty_last_n", c_uint32),
    ]


class _CChatMessage(Structure):
    _fields_ = [
        ("role", c_char_p),
        ("content", c_char_p),
    ]


_TOKEN_CALLBACK_T = CFUNCTYPE(c_bool, c_char_p, c_uint32, c_bool, c_void_p)


# ── Public Telemetry Dataclasses ────────────────────────────────────────────


@dataclass(frozen=True)
class PocketMemoryStats:
    mmap_clean_weight_bytes: int
    arena_capacity_bytes: int
    arena_peak_used_bytes: int
    kv_cache_allocated_bytes: int
    os_phys_footprint_bytes: int
    budget_limit_bytes: int
    decode_heap_alloc_count: int


@dataclass(frozen=True)
class PocketPerfMetrics:
    vision_preprocess_ms: float
    vision_encode_ms: float
    prefill_ms: float
    decode_ms: float
    prompt_tokens: int
    visual_tokens: int
    visual_patches_total: int
    visual_patches_cached: int
    generated_tokens_total: int
    jump_ahead_tokens_fast: int
    model_forward_steps: int
    effective_tokens_per_sec: float
    single_step_tokens_per_sec: float
    effective_bandwidth_gbps: float
    speculative_tokens_drafted: int
    speculative_tokens_accepted: int

    @classmethod
    def _from_c(cls, m: _CPerfMetrics) -> "PocketPerfMetrics":
        return cls(
            vision_preprocess_ms=m.vision_preprocess_ms,
            vision_encode_ms=m.vision_encode_ms,
            prefill_ms=m.prefill_ms,
            decode_ms=m.decode_ms,
            prompt_tokens=int(m.prompt_tokens),
            visual_tokens=int(m.visual_tokens),
            visual_patches_total=int(m.visual_patches_total),
            visual_patches_cached=int(m.visual_patches_cached),
            generated_tokens_total=int(m.generated_tokens_total),
            jump_ahead_tokens_fast=int(m.jump_ahead_tokens_fast),
            model_forward_steps=int(m.model_forward_steps),
            effective_tokens_per_sec=m.effective_tokens_per_sec,
            single_step_tokens_per_sec=m.single_step_tokens_per_sec,
            effective_bandwidth_gbps=m.effective_bandwidth_gbps,
            speculative_tokens_drafted=int(m.speculative_tokens_drafted),
            speculative_tokens_accepted=int(m.speculative_tokens_accepted),
        )


# ── Dynamic Library Discovery & Binding ─────────────────────────────────────


def _find_library(explicit_path: Optional[Union[str, Path]] = None) -> Path:
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"PocketRT shared library not found at {p}")

    for env_key in ("POCKETRT_LIB_PATH", "POCKETRT_LIB"):
        env_p = os.environ.get(env_key)
        if env_p:
            p = Path(env_p).expanduser().resolve()
            if p.is_file():
                return p

    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib_name = f"libpocketrt{ext}"
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent
    candidates = [
        pkg_dir / "_pocketrt_lib" / lib_name,
        pkg_dir / lib_name,
        Path.cwd() / lib_name,
        Path.cwd() / "build-host" / lib_name,
        Path.cwd() / "build" / lib_name,
        repo_root / "build-host" / lib_name,
        repo_root / "build-apple" / "macos-arm64" / lib_name,
        repo_root / "build" / lib_name,
        repo_root / "build-rel" / lib_name,
        repo_root / "build-cmake" / lib_name,
        Path(sys.prefix) / "lib" / lib_name,
        Path("/opt/homebrew/lib") / lib_name,
        Path("/usr/local/lib") / lib_name,
        Path("/usr/lib") / lib_name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    sys_found = ctypes.util.find_library("pocketrt")
    if sys_found:
        sys_p = Path(sys_found)
        if sys_p.is_file():
            return sys_p

    raise FileNotFoundError(
        f"Could not locate {lib_name}. Build with `cmake -B build -DCMAKE_BUILD_TYPE=Release && "
        f"cmake --build build` or set POCKETRT_LIB_PATH=/path/to/{lib_name}."
    )


def _bind_cdll(lib_path: Optional[Union[str, Path]] = None) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_find_library(lib_path)))

    lib.prt_version_string.argtypes = []
    lib.prt_version_string.restype = c_char_p

    lib.prt_abi_version.argtypes = []
    lib.prt_abi_version.restype = c_uint32

    lib.prt_status_message.argtypes = [c_int]
    lib.prt_status_message.restype = c_char_p

    lib.prt_probe_capabilities.argtypes = [POINTER(_CCapabilities)]
    lib.prt_probe_capabilities.restype = c_int

    lib.prt_default_engine_config.argtypes = []
    lib.prt_default_engine_config.restype = _CEngineConfig

    lib.prt_default_generation_options.argtypes = []
    lib.prt_default_generation_options.restype = _CGenerationOptions

    lib.prt_engine_create.argtypes = [c_char_p, POINTER(_CEngineConfig), POINTER(c_void_p)]
    lib.prt_engine_create.restype = c_int

    lib.prt_engine_destroy.argtypes = [c_void_p]
    lib.prt_engine_destroy.restype = None

    lib.prt_engine_chat_template.argtypes = [c_void_p]
    lib.prt_engine_chat_template.restype = c_int

    lib.prt_engine_embedding_dim.argtypes = [c_void_p]
    lib.prt_engine_embedding_dim.restype = c_uint32

    lib.prt_engine_active_backend.argtypes = [c_void_p]
    lib.prt_engine_active_backend.restype = c_int

    lib.prt_engine_get_memory_stats.argtypes = [c_void_p, POINTER(_CMemoryStats)]
    lib.prt_engine_get_memory_stats.restype = c_int

    lib.prt_session_create.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.prt_session_create.restype = c_int

    lib.prt_session_reset.argtypes = [c_void_p, c_bool]
    lib.prt_session_reset.restype = None

    lib.prt_session_destroy.argtypes = [c_void_p]
    lib.prt_session_destroy.restype = None

    lib.prt_session_cancel.argtypes = [c_void_p]
    lib.prt_session_cancel.restype = None

    lib.prt_session_clear_cancel.argtypes = [c_void_p]
    lib.prt_session_clear_cancel.restype = None

    lib.prt_session_max_context_tokens.argtypes = [c_void_p]
    lib.prt_session_max_context_tokens.restype = c_uint32

    lib.prt_session_current_context_tokens.argtypes = [c_void_p]
    lib.prt_session_current_context_tokens.restype = c_uint32

    lib.prt_session_kv_quant.argtypes = [c_void_p]
    lib.prt_session_kv_quant.restype = c_int

    lib.prt_session_trim_unused_kv.argtypes = [c_void_p]
    lib.prt_session_trim_unused_kv.restype = None

    lib.prt_session_pin_system_prefix.argtypes = [c_void_p, c_char_p]
    lib.prt_session_pin_system_prefix.restype = c_int

    lib.prt_session_pin_span.argtypes = [c_void_p, c_uint32, c_uint32]
    lib.prt_session_pin_span.restype = c_int

    lib.prt_session_clear_pinned_spans.argtypes = [c_void_p]
    lib.prt_session_clear_pinned_spans.restype = None

    lib.prt_session_pinned_span_count.argtypes = [c_void_p]
    lib.prt_session_pinned_span_count.restype = c_uint32

    lib.prt_session_set_quest_page_budget.argtypes = [c_void_p, c_uint32]
    lib.prt_session_set_quest_page_budget.restype = c_int

    lib.prt_session_quest_page_budget.argtypes = [c_void_p]
    lib.prt_session_quest_page_budget.restype = c_uint32

    lib.prt_session_compact_context.argtypes = [
        c_void_p,
        c_char_p,
        c_uint32,
        c_void_p,
        c_size_t,
        POINTER(c_size_t),
        POINTER(_CPerfMetrics),
    ]
    lib.prt_session_compact_context.restype = c_int

    lib.prt_session_save_kv_snapshot.argtypes = [c_void_p, c_char_p]
    lib.prt_session_save_kv_snapshot.restype = c_int

    lib.prt_session_load_kv_snapshot.argtypes = [c_void_p, c_char_p]
    lib.prt_session_load_kv_snapshot.restype = c_int

    lib.prt_format_chat_prompt.argtypes = [
        c_void_p,
        c_int,
        POINTER(_CChatMessage),
        c_size_t,
        c_bool,
        c_bool,
        ctypes.c_char_p,
        c_size_t,
        POINTER(c_size_t),
    ]
    lib.prt_format_chat_prompt.restype = c_int

    lib.prt_session_chat.argtypes = [
        c_void_p,
        POINTER(_CChatMessage),
        c_size_t,
        POINTER(_CImageView),
        POINTER(_CGenerationOptions),
        c_bool,
        c_void_p,
        c_void_p,
        c_void_p,
        c_size_t,
        POINTER(c_size_t),
        POINTER(_CPerfMetrics),
    ]
    lib.prt_session_chat.restype = c_int

    lib.prt_session_generate_images.argtypes = [
        c_void_p,
        c_char_p,
        POINTER(_CImageView),
        c_size_t,
        POINTER(_CGenerationOptions),
        c_void_p,
        c_void_p,
        c_void_p,
        c_size_t,
        POINTER(c_size_t),
        POINTER(_CPerfMetrics),
    ]
    lib.prt_session_generate_images.restype = c_int

    lib.prt_session_chat_images.argtypes = [
        c_void_p,
        POINTER(_CChatMessage),
        c_size_t,
        POINTER(_CImageView),
        c_size_t,
        POINTER(_CGenerationOptions),
        c_bool,
        c_void_p,
        c_void_p,
        c_void_p,
        c_size_t,
        POINTER(c_size_t),
        POINTER(_CPerfMetrics),
    ]
    lib.prt_session_chat_images.restype = c_int

    lib.prt_session_generate.argtypes = [
        c_void_p,
        c_char_p,
        POINTER(_CImageView),
        POINTER(_CGenerationOptions),
        c_void_p,
        c_void_p,
        c_void_p,
        c_size_t,
        POINTER(c_size_t),
        POINTER(_CPerfMetrics),
    ]
    lib.prt_session_generate.restype = c_int

    lib.prt_extract_json.argtypes = [
        c_void_p,
        POINTER(_CImageView),
        c_char_p,
        c_char_p,
        c_void_p,
        c_size_t,
        POINTER(c_size_t),
        POINTER(_CPerfMetrics),
    ]
    lib.prt_extract_json.restype = c_int

    lib.prt_route_tool_call.argtypes = [
        c_void_p,
        c_char_p,
        POINTER(_CImageView),
        c_char_p,
        c_void_p,
        c_size_t,
        POINTER(c_size_t),
        POINTER(_CPerfMetrics),
    ]
    lib.prt_route_tool_call.restype = c_int

    lib.prt_session_embed_text.argtypes = [
        c_void_p,
        c_char_p,
        c_int,
        c_bool,
        POINTER(c_float),
        c_size_t,
        POINTER(c_uint32),
    ]
    lib.prt_session_embed_text.restype = c_int

    lib.prt_cosine_similarity.argtypes = [POINTER(c_float), POINTER(c_float), c_size_t]
    lib.prt_cosine_similarity.restype = c_float

    return lib


def version(lib_path: Optional[Union[str, Path]] = None) -> str:
    """Query the loaded native PocketRT shared library version without opening a GGUF model."""
    lib = _bind_cdll(lib_path)
    raw = lib.prt_version_string()
    return raw.decode("utf-8") if raw else ""


def abi_version(lib_path: Optional[Union[str, Path]] = None) -> int:
    """Query the packed 24-bit `(major << 16) | (minor << 8) | patch` C ABI version."""
    lib = _bind_cdll(lib_path)
    return int(lib.prt_abi_version())


def probe_capabilities(lib_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Probe silicon capabilities (RAM, NEON/DotProd/I8MM, Metal/ANE, Vulkan, QNN) without a GGUF model."""
    lib = _bind_cdll(lib_path)
    caps = _CCapabilities()
    st = lib.prt_probe_capabilities(byref(caps))
    if st != 0:
        raw = lib.prt_status_message(st)
        raise PocketRTError(st, raw.decode("utf-8", "replace") if raw else "probe failed")
    return {
        "device_name": caps.device_name.decode("utf-8", "replace"),
        "total_physical_ram_bytes": int(caps.total_physical_ram_bytes),
        "recommended_tier": PocketMemoryTier(caps.recommended_tier).name,
        "cpu_logical_cores": int(caps.cpu_logical_cores),
        "has_arm_neon": bool(caps.has_arm_neon),
        "has_arm_dotprod": bool(caps.has_arm_dotprod),
        "has_arm_i8mm": bool(caps.has_arm_i8mm),
        "has_apple_metal": bool(caps.has_apple_metal),
        "has_apple_coreml_ane": bool(caps.has_apple_coreml_ane),
        "has_vulkan_compute": bool(caps.has_vulkan_compute),
        "has_qualcomm_qnn_plugin": bool(caps.has_qualcomm_qnn_plugin),
    }


@dataclass
class PocketImage:
    """Raw RGBA8888 / RGB888 image buffer for single- or multi-image VLM inference."""
    width: int
    height: int
    data: bytes
    pixel_format: PocketPixelFormat = PocketPixelFormat.RGBA8888
    stride_bytes: int = 0


class PocketEngine:
    """High-level Python interface to PocketRT."""

    def __init__(
        self,
        model_path: Union[str, Path],
        *,
        mmproj_path: Optional[Union[str, Path]] = None,
        coreml_vit_bundle_path: Optional[Union[str, Path]] = None,
        qnn_plugin_path: Optional[Union[str, Path]] = None,
        backend: PocketBackend = PocketBackend.AUTO,
        memory_tier: PocketMemoryTier = PocketMemoryTier.AUTO,
        max_context_tokens: int = 0,
        max_image_slices: int = 0,
        kv_quant: PocketKVQuant = PocketKVQuant.AUTO,
        sliding_window_sink_tokens: int = 0,
        num_threads: int = 0,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self._lib = _bind_cdll(lib_path)
        self._engine = c_void_p(0)
        self._session = c_void_p(0)

        cfg = self._lib.prt_default_engine_config()
        cfg.struct_size = ctypes.sizeof(_CEngineConfig)
        cfg.backend = int(backend)
        cfg.memory_tier = int(memory_tier)
        cfg.max_context_tokens = int(max_context_tokens)
        if int(max_image_slices) > 0:
            cfg.max_image_slices = int(max_image_slices)
        cfg.kv_quant = int(kv_quant)
        cfg.sliding_window_sink_tokens = int(sliding_window_sink_tokens)
        cfg.num_threads = int(num_threads)

        mmproj_bytes = str(Path(mmproj_path).expanduser()).encode("utf-8") if mmproj_path else None
        coreml_bytes = str(Path(coreml_vit_bundle_path).expanduser()).encode("utf-8") if coreml_vit_bundle_path else None
        qnn_bytes = str(Path(qnn_plugin_path).expanduser()).encode("utf-8") if qnn_plugin_path else None
        cfg.mmproj_gguf_path = mmproj_bytes
        cfg.coreml_vit_bundle_path = coreml_bytes
        cfg.qnn_plugin_lib_path = qnn_bytes

        model_bytes = str(Path(model_path).expanduser()).encode("utf-8")
        st = self._lib.prt_engine_create(model_bytes, byref(cfg), byref(self._engine))
        self._check(st)

        st = self._lib.prt_session_create(self._engine, byref(self._session))
        if st != 0:
            self._lib.prt_engine_destroy(self._engine)
            self._engine = c_void_p(0)
            self._check(st)

    def _check(self, status: int) -> None:
        if status != 0:
            raw = self._lib.prt_status_message(status)
            msg = raw.decode("utf-8", "replace") if raw else "Unknown error"
            raise PocketRTError(status, msg)

    @property
    def version(self) -> str:
        raw = self._lib.prt_version_string()
        return raw.decode("utf-8") if raw else ""

    @property
    def active_backend(self) -> PocketBackend:
        return PocketBackend(self._lib.prt_engine_active_backend(self._engine))

    @property
    def chat_template(self) -> PocketChatTemplate:
        return PocketChatTemplate(self._lib.prt_engine_chat_template(self._engine))

    @property
    def embedding_dim(self) -> int:
        return int(self._lib.prt_engine_embedding_dim(self._engine))

    @property
    def max_context_tokens(self) -> int:
        return int(self._lib.prt_session_max_context_tokens(self._session))

    @property
    def current_context_tokens(self) -> int:
        return int(self._lib.prt_session_current_context_tokens(self._session))

    @property
    def active_kv_quant(self) -> PocketKVQuant:
        return PocketKVQuant(self._lib.prt_session_kv_quant(self._session))

    def probe_capabilities(self) -> Dict[str, Any]:
        caps = _CCapabilities()
        self._check(self._lib.prt_probe_capabilities(byref(caps)))
        return {
            "device_name": caps.device_name.decode("utf-8", "replace"),
            "total_physical_ram_bytes": int(caps.total_physical_ram_bytes),
            "recommended_tier": PocketMemoryTier(caps.recommended_tier).name,
            "cpu_logical_cores": int(caps.cpu_logical_cores),
            "has_arm_neon": bool(caps.has_arm_neon),
            "has_arm_dotprod": bool(caps.has_arm_dotprod),
            "has_arm_i8mm": bool(caps.has_arm_i8mm),
            "has_apple_metal": bool(caps.has_apple_metal),
            "has_apple_coreml_ane": bool(caps.has_apple_coreml_ane),
            "has_vulkan_compute": bool(caps.has_vulkan_compute),
            "has_qualcomm_qnn_plugin": bool(caps.has_qualcomm_qnn_plugin),
        }

    def cancel(self) -> None:
        """Thread-safe atomic cancellation for an in-flight generation call."""
        if getattr(self, "_session", None) and self._session.value:
            self._lib.prt_session_cancel(self._session)

    def memory_stats(self) -> PocketMemoryStats:
        st = _CMemoryStats()
        self._check(self._lib.prt_engine_get_memory_stats(self._engine, byref(st)))
        return PocketMemoryStats(
            mmap_clean_weight_bytes=int(st.mmap_clean_weight_bytes),
            arena_capacity_bytes=int(st.arena_capacity_bytes),
            arena_peak_used_bytes=int(st.arena_peak_used_bytes),
            kv_cache_allocated_bytes=int(st.kv_cache_allocated_bytes),
            os_phys_footprint_bytes=int(st.os_phys_footprint_bytes),
            budget_limit_bytes=int(st.budget_limit_bytes),
            decode_heap_alloc_count=int(st.decode_heap_alloc_count),
        )

    def reset(self, keep_pinned_prefix: bool = False) -> None:
        if self._session:
            self._lib.prt_session_reset(self._session, bool(keep_pinned_prefix))
            self._lib.prt_session_trim_unused_kv(self._session)

    def pin_system_prefix(self, system_prompt: str) -> None:
        self._check(self._lib.prt_session_pin_system_prefix(self._session, system_prompt.encode("utf-8")))

    def pin_span(self, start_token: int, end_token: int) -> None:
        """Pin a non-contiguous token span `[start_token, end_token)` in lossless FP16 precision."""
        self._check(self._lib.prt_session_pin_span(self._session, int(start_token), int(end_token)))

    def clear_pinned_spans(self) -> None:
        self._lib.prt_session_clear_pinned_spans(self._session)

    @property
    def pinned_span_count(self) -> int:
        return int(self._lib.prt_session_pinned_span_count(self._session))

    def set_quest_page_budget(self, max_far_pages: int) -> None:
        """Configure MIT Quest 16-token page bounding-box Far-Zone budget (`0` = exact scan, `>0` = top-B pages)."""
        self._check(self._lib.prt_session_set_quest_page_budget(self._session, int(max_far_pages)))

    @property
    def quest_page_budget(self) -> int:
        return int(self._lib.prt_session_quest_page_budget(self._session))

    def compact_context(
        self,
        instruction: Optional[str] = None,
        *,
        max_summary_tokens: int = 128,
    ) -> Tuple[str, PocketPerfMetrics]:
        """Summarize active KV history, reset to pinned prefix + compacted memory, and madvise-reclaim unused KV pages."""
        self._lib.prt_session_clear_cancel(self._session)
        inst_bytes = instruction.encode("utf-8") if instruction else None
        cap = max(16384, int(max_summary_tokens) * 16)
        out_buf = ctypes.create_string_buffer(cap)
        out_len = c_size_t(0)
        metrics = _CPerfMetrics()
        st = self._lib.prt_session_compact_context(
            self._session,
            inst_bytes,
            int(max_summary_tokens),
            out_buf,
            len(out_buf),
            byref(out_len),
            byref(metrics),
        )
        self._check(st)
        return out_buf.value.decode("utf-8", "replace"), PocketPerfMetrics._from_c(metrics)

    def save_kv_snapshot(self, path: Union[str, Path]) -> None:
        self._check(self._lib.prt_session_save_kv_snapshot(self._session, str(path).encode("utf-8")))

    def load_kv_snapshot(self, path: Union[str, Path]) -> None:
        self._check(self._lib.prt_session_load_kv_snapshot(self._session, str(path).encode("utf-8")))

    @staticmethod
    def _build_c_messages(
        messages: Sequence[Mapping[str, str]],
    ) -> Tuple[Any, List[bytes]]:
        keepalive: List[bytes] = []
        arr = (_CChatMessage * len(messages))()
        for idx, m in enumerate(messages):
            r = str(m.get("role", "user")).encode("utf-8")
            c = str(m.get("content", "")).encode("utf-8")
            keepalive.extend((r, c))
            arr[idx].role = r
            arr[idx].content = c
        return arr, keepalive

    def format_chat_prompt(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        template: PocketChatTemplate = PocketChatTemplate.AUTO,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        c_msgs, _keep = self._build_c_messages(messages)
        needed = c_size_t(0)
        ptr = c_msgs if len(messages) > 0 else None
        self._check(
            self._lib.prt_format_chat_prompt(
                self._engine,
                int(template),
                ptr,
                len(messages),
                bool(add_generation_prompt),
                bool(enable_thinking),
                None,
                0,
                byref(needed),
            )
        )
        buf = ctypes.create_string_buffer(needed.value + 1)
        self._check(
            self._lib.prt_format_chat_prompt(
                self._engine,
                int(template),
                ptr,
                len(messages),
                bool(add_generation_prompt),
                bool(enable_thinking),
                ctypes.cast(buf, c_char_p),
                len(buf),
                byref(needed),
            )
        )
        return buf.value.decode("utf-8", "replace")

    @staticmethod
    def _build_c_images(
        images: Optional[Sequence[PocketImage]],
    ) -> Tuple[Any, int, List[Any]]:
        if not images:
            return None, 0, []
        keep: List[Any] = []
        arr = (_CImageView * len(images))()
        for idx, img in enumerate(images):
            buf = ctypes.create_string_buffer(img.data, len(img.data))
            keep.append(buf)
            arr[idx].format = int(img.pixel_format)
            arr[idx].width = int(img.width)
            arr[idx].height = int(img.height)
            bpp = 3 if img.pixel_format == PocketPixelFormat.RGB888 else 4
            arr[idx].stride_bytes = int(img.stride_bytes) if img.stride_bytes > 0 else int(img.width) * bpp
            arr[idx].plane0_data = ctypes.cast(buf, POINTER(c_uint8))
            arr[idx].plane1_data = None
            arr[idx].plane1_stride_bytes = 0
            arr[idx].platform_native_handle = None
        return arr, len(images), keep

    def generate(
        self,
        prompt: str,
        *,
        images: Optional[Sequence[PocketImage]] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        min_p: float = 0.05,
        repeat_penalty: float = 1.0,
        penalty_last_n: int = 64,
        json_schema: Optional[Union[str, Mapping[str, Any]]] = None,
        enable_speculative_decode: bool = True,
        continue_conversation: bool = False,
        on_token: Optional[Callable[[str], Optional[bool]]] = None,
    ) -> Tuple[str, PocketPerfMetrics]:
        self._lib.prt_session_clear_cancel(self._session)
        opts = self._lib.prt_default_generation_options()
        opts.max_new_tokens = int(max_new_tokens)
        opts.temperature = float(temperature)
        opts.top_k = int(top_k)
        opts.top_p = float(top_p)
        opts.min_p = float(min_p)
        opts.repeat_penalty = float(repeat_penalty)
        opts.penalty_last_n = int(penalty_last_n)
        opts.enable_speculative_decode = bool(enable_speculative_decode)
        opts.continue_conversation = bool(continue_conversation)

        schema_bytes: Optional[bytes] = None
        if json_schema is not None:
            raw_schema = json_schema if isinstance(json_schema, str) else json.dumps(json_schema)
            schema_bytes = raw_schema.encode("utf-8")
            opts.json_schema = schema_bytes
            opts.enable_jump_ahead_fsm = True

        cb_ptr: c_void_p = c_void_p(0)
        cb_keepalive = None
        if on_token is not None:
            def _trampoline(tok_utf8: Optional[bytes], _tid: int, _fast: bool, _ud: int) -> bool:
                piece = tok_utf8.decode("utf-8", "replace") if tok_utf8 else ""
                res = on_token(piece)
                return True if res is None else bool(res)

            cb_keepalive = _TOKEN_CALLBACK_T(_trampoline)
            cb_ptr = ctypes.cast(cb_keepalive, c_void_p)

        c_imgs, n_imgs, _img_keep = self._build_c_images(images)
        out_buf = ctypes.create_string_buffer(max(65536, int(max_new_tokens) * 16))
        out_len = c_size_t(0)
        metrics = _CPerfMetrics()

        st = self._lib.prt_session_generate_images(
            self._session,
            prompt.encode("utf-8"),
            c_imgs,
            n_imgs,
            byref(opts),
            cb_ptr,
            None,
            out_buf,
            len(out_buf),
            byref(out_len),
            byref(metrics),
        )
        if st != 0 and not (on_token is not None and st == -9):
            self._check(st)
        return out_buf.value.decode("utf-8", "replace"), PocketPerfMetrics._from_c(metrics)

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        images: Optional[Sequence[PocketImage]] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        min_p: float = 0.05,
        repeat_penalty: float = 1.0,
        penalty_last_n: int = 64,
        enable_thinking: bool = False,
        enable_speculative_decode: bool = True,
        on_token: Optional[Callable[[str], Optional[bool]]] = None,
    ) -> Tuple[str, PocketPerfMetrics]:
        self._lib.prt_session_clear_cancel(self._session)
        opts = self._lib.prt_default_generation_options()
        opts.max_new_tokens = int(max_new_tokens)
        opts.temperature = float(temperature)
        opts.top_k = int(top_k)
        opts.top_p = float(top_p)
        opts.min_p = float(min_p)
        opts.repeat_penalty = float(repeat_penalty)
        opts.penalty_last_n = int(penalty_last_n)
        opts.enable_speculative_decode = bool(enable_speculative_decode)
        opts.continue_conversation = False  # Auto-LCP reuses shared prefix across turns

        c_msgs, _keep = self._build_c_messages(messages)
        ptr = c_msgs if len(messages) > 0 else None
        c_imgs, n_imgs, _img_keep = self._build_c_images(images)

        cb_ptr: c_void_p = c_void_p(0)
        cb_keepalive = None
        if on_token is not None:
            def _trampoline(tok_utf8: Optional[bytes], _tid: int, _fast: bool, _ud: int) -> bool:
                piece = tok_utf8.decode("utf-8", "replace") if tok_utf8 else ""
                res = on_token(piece)
                return True if res is None else bool(res)

            cb_keepalive = _TOKEN_CALLBACK_T(_trampoline)
            cb_ptr = ctypes.cast(cb_keepalive, c_void_p)

        out_buf = ctypes.create_string_buffer(max(65536, int(max_new_tokens) * 16))
        out_len = c_size_t(0)
        metrics = _CPerfMetrics()

        st = self._lib.prt_session_chat_images(
            self._session,
            ptr,
            len(messages),
            c_imgs,
            n_imgs,
            byref(opts),
            bool(enable_thinking),
            cb_ptr,
            None,
            out_buf,
            len(out_buf),
            byref(out_len),
            byref(metrics),
        )
        if st != 0 and not (on_token is not None and st == -9):
            self._check(st)
        return out_buf.value.decode("utf-8", "replace"), PocketPerfMetrics._from_c(metrics)

    def extract_json(
        self,
        instruction: str,
        json_schema: Union[str, Mapping[str, Any]],
        *,
        image: Optional[PocketImage] = None,
    ) -> Tuple[Dict[str, Any], PocketPerfMetrics]:
        self._lib.prt_session_clear_cancel(self._session)
        raw_schema = json_schema if isinstance(json_schema, str) else json.dumps(json_schema)
        c_imgs, _n_imgs, _img_keep = self._build_c_images([image] if image is not None else None)
        out_buf = ctypes.create_string_buffer(65536)
        out_len = c_size_t(0)
        metrics = _CPerfMetrics()
        st = self._lib.prt_extract_json(
            self._session,
            c_imgs,
            instruction.encode("utf-8"),
            raw_schema.encode("utf-8"),
            out_buf,
            len(out_buf),
            byref(out_len),
            byref(metrics),
        )
        self._check(st)
        return json.loads(out_buf.value.decode("utf-8")), PocketPerfMetrics._from_c(metrics)

    def route_tool_call(
        self,
        query: str,
        tools: Union[str, Sequence[Mapping[str, Any]]],
        *,
        image: Optional[PocketImage] = None,
    ) -> Tuple[Dict[str, Any], PocketPerfMetrics]:
        self._lib.prt_session_clear_cancel(self._session)
        raw_tools = tools if isinstance(tools, str) else json.dumps(list(tools))
        c_imgs, _n_imgs, _img_keep = self._build_c_images([image] if image is not None else None)
        out_buf = ctypes.create_string_buffer(65536)
        out_len = c_size_t(0)
        metrics = _CPerfMetrics()
        st = self._lib.prt_route_tool_call(
            self._session,
            query.encode("utf-8"),
            c_imgs,
            raw_tools.encode("utf-8"),
            out_buf,
            len(out_buf),
            byref(out_len),
            byref(metrics),
        )
        self._check(st)
        return json.loads(out_buf.value.decode("utf-8")), PocketPerfMetrics._from_c(metrics)

    def embed(
        self,
        text_or_texts: Union[str, Sequence[str]],
        *,
        pooling: PocketPoolingType = PocketPoolingType.AUTO,
        normalize: bool = True,
    ) -> Union[List[float], List[List[float]]]:
        dim = self.embedding_dim
        if dim <= 0:
            raise PocketRTError(-1, "Model reported embedding_dim == 0")

        def _embed_one(s: str) -> List[float]:
            self._lib.prt_session_clear_cancel(self._session)
            arr = (c_float * dim)()
            ptoks = c_uint32(0)
            st = self._lib.prt_session_embed_text(
                self._session,
                s.encode("utf-8"),
                int(pooling),
                bool(normalize),
                arr,
                dim,
                byref(ptoks),
            )
            self._check(st)
            return [float(arr[i]) for i in range(dim)]

        if isinstance(text_or_texts, str):
            return _embed_one(text_or_texts)
        return [_embed_one(s) for s in text_or_texts]

    @staticmethod
    def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        n = min(len(vec_a), len(vec_b))
        if n == 0:
            return 0.0
        dot = sum(float(vec_a[i]) * float(vec_b[i]) for i in range(n))
        na = sum(float(vec_a[i]) * float(vec_a[i]) for i in range(n))
        nb = sum(float(vec_b[i]) * float(vec_b[i]) for i in range(n))
        if na <= 0.0 or nb <= 0.0:
            return 0.0
        return float(dot / ((na * nb) ** 0.5))

    def close(self) -> None:
        if getattr(self, "_session", None) and self._session.value:
            self._lib.prt_session_destroy(self._session)
            self._session = c_void_p(0)
        if getattr(self, "_engine", None) and self._engine.value:
            self._lib.prt_engine_destroy(self._engine)
            self._engine = c_void_p(0)

    def __enter__(self) -> "PocketEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
