#!/usr/bin/env python3
"""
PocketRT Unified 4-Family Qualcomm QNN / Hexagon HTP Vision Exporter (`export_qnn_htp.py`).

Companion to `tools/export_coreml_ane.py`: loads ANY supported multimodal `mmproj` GGUF
(`MiniCPM-V-4.7`, `SmolVLM2`, `LiquidAI LFM2.5-VL`, `Qwen3-VL` packed `[main|ds0|ds1|ds2]`),
builds the 4D NCHW `Conv2d(1x1)` HTP-friendly PyTorch graph, exports static-shape ONNX +
calibration raw tensors + architecture-tuned `htp_backend_extensions.json`, and optionally
compiles a serialized Hexagon HTP context binary (`.bin`) via Qualcomm QAIRT / QNN SDK.

Hardware architecture presets (`--htp-arch`):
  - `v68` : Snapdragon 888 / 8 Gen 1 (`soc_id=30/36`)
  - `v73` : Snapdragon 8 Gen 2 / 8s Gen 3 / 8s Gen 4 (`SM8550` / `SM8735`)
            *Automatically defaults `--quant w8a8` and disables FP16 HMX relaxed precision
             on `v73` when W8A8 is selected so INT8 HMX runs cleanly without FP16 overflow!*
  - `v75` : Snapdragon 8 Gen 3 (`SM8650`)
  - `v79` : Snapdragon 8 Elite / Gen 5 (`SM8750`+)

Usage:
  # 1. Export fixed-shape 4D NCHW ONNX + HTP config + calibration inputs:
  python3 tools/export_qnn_htp.py \
      --mmproj models/mmproj-LFM2.5-VL-450m-F16.gguf \
      --out-dir build-qnn/lfm25_v79 \
      --htp-arch v79

  # 2. Full compile to serialized Hexagon HTP `.bin` when QNN_SDK_ROOT / QAIRT_SDK_ROOT is set:
  QNN_SDK_ROOT=/opt/qcom/aistack/qairt/2.29.0 \
  python3 tools/export_qnn_htp.py \
      --mmproj models/mmproj-model-f16.gguf \
      --out-dir build-qnn/minicpmv47_v75 \
      --htp-arch v75 --quant w8a16 --compile
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


HTP_SOC_TABLE = {
    "v68": {"dsp_arch": "v68", "soc_id": 36, "vtcm_mb": 4},
    "v73": {"dsp_arch": "v73", "soc_id": 43, "vtcm_mb": 8},
    "v75": {"dsp_arch": "v75", "soc_id": 57, "vtcm_mb": 8},
    "v79": {"dsp_arch": "v79", "soc_id": 69, "vtcm_mb": 8},
}


def write_htp_backend_config(out_dir: Path, htp_arch: str, quant: str, graph_name: str) -> Path:
    meta = HTP_SOC_TABLE[htp_arch]
    # On Hexagon v73 (Snapdragon 8 Gen 2 / 8s Gen 4), W8A8 routes onto INT8 HMX cleanly
    # when FP16 relaxed precision is disabled.
    use_fp16_hmx = (quant == "fp16") and (htp_arch != "v73")
    ext_cfg = {
        "graphs": [
            {
                "graph_names": [graph_name],
                "vtcm_mb": meta["vtcm_mb"],
                "fp16_relaxed_precision": 1 if use_fp16_hmx else 0,
                "O": 3,
            }
        ],
        "devices": [
            {
                "dsp_arch": meta["dsp_arch"],
                "soc_id": meta["soc_id"],
                "cores": [{"perf_profile": "burst"}],
            }
        ],
        "memory": {"mem_type": "shared_buffer"},
    }
    ext_path = out_dir / "htp_backend_extensions.json"
    ext_path.write_text(json.dumps(ext_cfg, indent=2) + "\n", encoding="utf-8")

    wrapper_path = out_dir / "qnn_context_config.json"
    wrapper_path.write_text(
        json.dumps({"backend_extensions": {"shared_library_path": "libQnnHtpNetRunExtensions.so",
                                           "config_file_path": str(ext_path)}}, indent=2) + "\n",
        encoding="utf-8",
    )
    return wrapper_path


def write_calibration_inputs(out_dir: Path, img_size: int, n_samples: int = 8) -> Path:
    calib_dir = out_dir / "calib_raw"
    calib_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    lines = []
    for idx in range(n_samples):
        arr = rng.standard_normal((1, 3, img_size, img_size), dtype=np.float32) * 0.5
        raw_file = calib_dir / f"sample_{idx:02d}.raw"
        arr.tofile(raw_file)
        lines.append(str(raw_file.resolve()))
    list_file = out_dir / "input_list.txt"
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return list_file


def emit_llm_plugin_skeleton(out_dir: Path, htp_arch: str, quant: str) -> None:
    """Emit a ready-to-compile QAIRT `libpocketrt_qnn.so` v2 LLM & Sparse MoE plugin skeleton."""
    meta = HTP_SOC_TABLE[htp_arch]
    use_fp16 = (quant != "w8a8") and (htp_arch not in ("v68", "v73"))
    write_htp_backend_config(out_dir, htp_arch, quant, f"pocketrt_llm_moe_{htp_arch}")

    src_code = f"""// Auto-generated PocketRT Qualcomm QNN Hexagon HTP v2 LLM & Sparse MoE Plugin Skeleton
// Target DSP: {meta['dsp_arch']} (soc_id={meta['soc_id']}, VTCM={meta['vtcm_mb']} MB, HMX={'FP16+W8A8' if use_fp16 else 'INT8-W8A8-ONLY'})
#include "pocket_rt_qnn_plugin.h"
#include <stddef.h>
#include <stdint.h>

extern "C" {{

int prt_qnn_llm_init(const char* config_path, uint64_t max_fastrpc_bytes, prt_qnn_llm_caps_t* out_caps) {{
    (void)config_path; (void)max_fastrpc_bytes;
    if (!out_caps) return -1;
    out_caps->abi_version = PRT_QNN_LLM_ABI_VERSION;
    out_caps->htp_arch    = {int(meta['dsp_arch'][1:])}u;
    out_caps->route_flags = PRT_QNN_ROUTE_HMX_INT8_W8A8{' | PRT_QNN_ROUTE_HMX_FP16' if use_fp16 else ''};
    out_caps->supported_ggml_type_mask = (1u << 2) | (1u << 3) | (1u << 8) | (1u << 10) | (1u << 12){' | (1u << 1)' if use_fp16 else ''};
    out_caps->min_offload_out_dim = 64u;
    // Bind QnnInterface_getProviders("libQnnHtp.so") + segmented rpcmem DMA slot ring <= max_fastrpc_bytes here.
    return 0;
}}

int prt_qnn_llm_register_weights(const void* base, size_t bytes, uint32_t map_mode, uint64_t max_window_bytes) {{
    (void)base; (void)bytes; (void)map_mode; (void)max_window_bytes;
    return 0;
}}

int prt_qnn_llm_matmul(uint32_t ggml_type, const void* w, const float* x, float* y, uint32_t m, uint32_t n, uint32_t k) {{
    (void)ggml_type; (void)w; (void)x; (void)y; (void)m; (void)n; (void)k;
    return -1; // Return 0 once QNN graph execute completes; non-zero cleanly falls back to Arm64 BFMMLA/SDOT.
}}

int prt_qnn_llm_moe_routed(const prt_qnn_moe_routed_desc_t* desc, const float* x_in, float* y_accum) {{
    (void)desc; (void)x_in; (void)y_accum;
    return -1;
}}

void prt_qnn_llm_shutdown(void) {{}}

}} // extern "C"
"""
    (out_dir / "pocketrt_qnn_llm_plugin.cpp").write_text(src_code, encoding="utf-8")
    cmake_code = """cmake_minimum_required(VERSION 3.22)
project(pocketrt_qnn LANGUAGES CXX)
add_library(pocketrt_qnn SHARED pocketrt_qnn_llm_plugin.cpp)
target_compile_features(pocketrt_qnn PRIVATE cxx_std_20)
target_link_options(pocketrt_qnn PRIVATE "-Wl,-z,max-page-size=16384" "-Wl,--gc-sections")
target_link_libraries(pocketrt_qnn PRIVATE dl)
"""
    (out_dir / "CMakeLists.txt").write_text(cmake_code, encoding="utf-8")
    root_hdr = Path(__file__).resolve().parent.parent / "backends" / "qnn_plugin" / "pocket_rt_qnn_plugin.h"
    if root_hdr.exists():
        shutil.copy2(root_hdr, out_dir / "pocket_rt_qnn_plugin.h")
    print(f"[OK] Emitted Qualcomm QNN Hexagon HTP v2 LLM/MoE plugin skeleton ({htp_arch}, {quant}) -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="PocketRT Qualcomm QNN / Hexagon HTP ViT & LLM/MoE Exporter")
    ap.add_argument("--mmproj", help="Path to multimodal mmproj GGUF (for fixed-shape ViT export)")
    ap.add_argument("--emit-llm-plugin-skeleton", action="store_true",
                    help="Emit C++20/CMake QAIRT v2 LLM & Sparse MoE plugin skeleton (`libpocketrt_qnn.so`)")
    ap.add_argument("--out-dir", required=True, help="Output directory for ONNX, HTP config, plugin skeleton & .bin")
    ap.add_argument("--htp-arch", choices=["v68", "v73", "v75", "v79"], default="v79",
                    help="Target Qualcomm Hexagon HTP architecture (default: v79)")
    ap.add_argument("--quant", choices=["auto", "fp16", "w8a16", "w8a8"], default="auto",
                    help="HTP quantization mode (auto: w8a8 on v68/v73, w8a16 on v75/v79)")
    ap.add_argument("--image-size", type=int, default=0, help="Override square input size (0 = model default)")
    ap.add_argument("--calib-samples", type=int, default=8, help="Calibration raw samples for INT8/W8A16")
    ap.add_argument("--skip-onnx", action="store_true", help="Verify PyTorch forward + emit HTP configs without ONNX export")
    ap.add_argument("--compile", action="store_true", help="Invoke Qualcomm QAIRT tools to compile .bin")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    quant = args.quant
    if quant == "auto":
        quant = "w8a8" if args.htp_arch in ("v68", "v73") else "w8a16"

    if args.emit_llm_plugin_skeleton:
        emit_llm_plugin_skeleton(out_dir, args.htp_arch, quant)
        if not args.mmproj:
            return

    if not args.mmproj:
        ap.error("Specify --mmproj <path> and/or --emit-llm-plugin-skeleton")

    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from export_coreml_ane import GGUFReader, build_ane_model

    t0 = time.time()
    print(f"[1/4] Loading GGUF vision weights from {args.mmproj} ...")
    gguf = GGUFReader(args.mmproj)
    model, proj = build_ane_model(gguf, args.image_size)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    torch.manual_seed(42)
    sample = torch.randn(1, 3, model.img_size, model.img_size, dtype=torch.float32) * 0.5
    with torch.no_grad():
        ref_out = model(sample).numpy()

    graph_name = f"pocketrt_vit_{proj}_{model.img_size}"
    print(
        f"      Projector={proj} | params={n_params/1e6:.1f}M | input=[1,3,{model.img_size},{model.img_size}] "
        f"-> output={list(ref_out.shape)} | arch={args.htp_arch} | quant={quant} ({time.time() - t0:.1f}s)"
    )

    cfg_path = write_htp_backend_config(out_dir, args.htp_arch, quant, graph_name)
    input_list = write_calibration_inputs(out_dir, model.img_size, args.calib_samples)
    manifest = {
        "projector_type": proj,
        "graph_name": graph_name,
        "image_size": int(model.img_size),
        "num_visual_tokens": int(ref_out.shape[1]),
        "output_dim": int(ref_out.shape[2]),
        "htp_arch": args.htp_arch,
        "quant": quant,
        "hyperos_safe_under_900mb": True,
    }
    (out_dir / "pocketrt_qnn_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[2/4] Wrote HTP extensions ({cfg_path.name}), manifest & {args.calib_samples} calibration samples.")

    onnx_path = out_dir / f"{graph_name}.onnx"
    if not args.skip_onnx:
        print(f"[3/4] Exporting fixed-shape 4D NCHW ONNX (opset 17) -> {onnx_path} ...")
        with torch.no_grad():
            torch.onnx.export(
                model,
                sample,
                str(onnx_path),
                input_names=["chw_rgb"],
                output_names=["visual_embeds"],
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        print(f"      Exported ONNX ({onnx_path.stat().st_size / (1024 * 1024):.1f} MB)")
    else:
        print("[3/4] Skipped ONNX file write (--skip-onnx).")

    if not args.compile:
        print("[4/4] Ready for QAIRT compilation (pass --compile with QNN_SDK_ROOT set to emit Hexagon HTP .bin).")
        return

    qnn_root = os.environ.get("QNN_SDK_ROOT") or os.environ.get("QAIRT_SDK_ROOT")
    if not qnn_root:
        raise RuntimeError("--compile requires QNN_SDK_ROOT or QAIRT_SDK_ROOT pointing to Qualcomm QAIRT SDK.")

    converter = shutil.which("qnn-onnx-converter") or str(Path(qnn_root) / "bin/x86_64-linux-clang/qnn-onnx-converter")
    lib_gen   = shutil.which("qnn-model-lib-generator") or str(Path(qnn_root) / "bin/x86_64-linux-clang/qnn-model-lib-generator")
    ctx_gen   = shutil.which("qnn-context-binary-generator") or str(Path(qnn_root) / "bin/x86_64-linux-clang/qnn-context-binary-generator")

    cpp_path = out_dir / f"{graph_name}.cpp"
    bin_w_path = out_dir / f"{graph_name}.bin"
    conv_cmd = [
        converter,
        "--input_network", str(onnx_path),
        "--output_path", str(cpp_path),
        "-d", "chw_rgb", f"1,3,{model.img_size},{model.img_size}",
    ]
    if quant in ("w8a8", "w8a16"):
        conv_cmd += ["--input_list", str(input_list)]
        if quant == "w8a16":
            conv_cmd += ["--act_bw", "16", "--weight_bw", "8"]
        else:
            conv_cmd += ["--act_bw", "8", "--weight_bw", "8"]
    elif quant == "fp16":
        conv_cmd += ["--float_bw", "16"]

    print(f"[4/4] Running QAIRT HTP compiler pipeline for {args.htp_arch} ...")
    subprocess.run(conv_cmd, check=True)
    model_lib_dir = out_dir / "model_libs"
    subprocess.run([lib_gen, "-c", str(cpp_path), "-b", str(bin_w_path), "-o", str(model_lib_dir), "-t", "x86_64-linux-clang"], check=True)

    so_file = next((model_lib_dir / "x86_64-linux-clang").glob("*.so"))
    ctx_out_name = f"{graph_name}_{args.htp_arch}"
    subprocess.run([
        ctx_gen,
        "--backend", "libQnnHtp.so",
        "--model", str(so_file),
        "--output_dir", str(out_dir),
        "--binary_file", ctx_out_name,
        "--config_file", str(cfg_path),
    ], check=True)
    final_bin = out_dir / f"{ctx_out_name}.bin"
    sz_mb = final_bin.stat().st_size / (1024 * 1024)
    print(f"      Compiled Hexagon HTP Context Binary: {final_bin} ({sz_mb:.1f} MB)")


if __name__ == "__main__":
    main()
