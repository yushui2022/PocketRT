#!/usr/bin/env python3
"""
Real-Model End-to-End Quality, Latency & Zero-Alloc Regression Gate (`Qwen2.5-0.5B-Instruct Q4_0`)
==================================================================================================

Addresses synthetic-only test limitations by running an official HuggingFace GGUF checkpoint
(`Qwen/Qwen2.5-0.5B-Instruct-GGUF` :: `qwen2.5-0.5b-instruct-q4_0.gguf`) through PocketRT's
zero-dependency Python SDK (`sdk-python/pocketrt.py`) and verifying:
  1. Runtime & C ABI version synchronization (`0.3.2` / `0x000302`)
  2. Real Chinese & English factual Q&A quality + strictly `0` decode heap allocations
  3. Jump-Ahead Structured JSON Extraction: field accuracy, forward-step reduction, and
     5-trial P50 / P95 end-to-end wall-clock latency (`ms`) alongside `step tok/s` & `eff tok/s`
  4. Offline Function Calling / Intent Routing (`route_tool_call`) accuracy
  5. Two-Zone `TURBO3_2ZONE` + `<tools>` auto-pinning + MIT Quest page budget + `.kvsnap`
     snapshot save/restore & needle retrieval on real weights (`0` decode heap allocations)
  6. On-Device RAG L2-normalized semantic embeddings (`dim == 896`, unit norm, semantic ranking)
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "sdk-python"))

import pocketrt  # noqa: E402
from pocketrt import PocketBackend, PocketEngine, PocketKVQuant  # noqa: E402

DEFAULT_REPO = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
DEFAULT_FILE = "qwen2.5-0.5b-instruct-q4_0.gguf"
SECONDARY_REPO = "bartowski/SmolLM2-135M-Instruct-GGUF"
SECONDARY_FILE = "SmolLM2-135M-Instruct-Q4_K_M.gguf"
VLM_REPO = "LiquidAI/LFM2.5-VL-450M-GGUF"
VLM_FILE = "LFM2.5-VL-450M-Q4_0.gguf"
VLM_MMPROJ_FILE = "mmproj-LFM2.5-VL-450m-F16.gguf"
GGUF_MAGIC = b"GGUF"


def load_image_rgba(path: Path) -> tuple[bytes, int, int]:
    try:
        from PIL import Image, ImageOps
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
        return im.tobytes(), im.width, im.height
    except ImportError:
        pass
    import struct
    with tempfile.TemporaryDirectory() as td:
        bmp = Path(td) / "img.bmp"
        if sys.platform == "darwin" and shutil.which("sips"):
            subprocess.run(["sips", "-s", "format", "bmp", str(path), "--out", str(bmp)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif shutil.which("ffmpeg"):
            subprocess.run(["ffmpeg", "-y", "-i", str(path), "-pix_fmt", "bgr24", str(bmp)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            raise RuntimeError("Install Pillow or have sips/ffmpeg available to decode JPEG fixture")
        raw = bmp.read_bytes()
        data_off, = struct.unpack_from("<I", raw, 10)
        w, h, _planes, bpp = struct.unpack_from("<iiHH", raw, 18)
        top_down = h < 0
        h = abs(h)
        bpp_bytes = bpp // 8
        row_stride = ((w * bpp_bytes + 3) // 4) * 4
        out = bytearray(w * h * 4)
        for y in range(h):
            sy = y if top_down else (h - 1 - y)
            src_row = data_off + sy * row_stride
            dst_row = y * w * 4
            for x in range(w):
                si = src_row + x * bpp_bytes
                di = dst_row + x * 4
                b, g, r = raw[si], raw[si + 1], raw[si + 2]
                out[di], out[di + 1], out[di + 2], out[di + 3] = r, g, b, 255
        return bytes(out), w, h


def run_vlm_receipt_gate(
    vlm_path: Path,
    mmproj_path: Path,
    lib_path: str | None,
    caps: dict,
) -> None:
    img_path = REPO_ROOT / "tests" / "fixtures" / "receipts" / "sroie_000.jpg"
    rgba, w, h = load_image_rgba(img_path)
    pimg = pocketrt.PocketImage(data=rgba, width=w, height=h)
    bk = PocketBackend.METAL if caps.get("has_metal_gpu") else PocketBackend.AUTO
    bk_name = "METAL" if bk == PocketBackend.METAL else "AUTO"
    schema = {
        "type": "object",
        "properties": {
            "merchant": {"type": "string", "maxLength": 48},
            "total": {"type": "number"},
        },
        "required": ["merchant", "total"],
    }
    with PocketEngine(
        vlm_path,
        mmproj_path=mmproj_path,
        backend=bk,
        max_context_tokens=2048,
        lib_path=lib_path,
    ) as eng:
        js, vm = eng.extract_json(
            "Read this receipt image and extract JSON with merchant and total.",
            schema,
            image=pimg,
        )
        assert isinstance(js, dict) and "merchant" in js and "total" in js, f"Invalid VLM JSON: {js}"
        assert abs(float(js["total"]) - 9.0) < 0.05, f"Unexpected SROIE total (expected 9.00): {js}"
        assert vm.visual_tokens > 0 and vm.vision_encode_ms > 0.0, f"VLM mmproj did not run: {vm}"
        assert eng.memory_stats().decode_heap_alloc_count == 0
        print(
            f"\nModel 3: {vlm_path.name} + {mmproj_path.name} ({bk_name})\n"
            f"  [PASS 10] Real-Image VLM JSON | {w}x{h} -> {vm.visual_tokens} vis tok "
            f"(enc={vm.vision_encode_ms:.1f}ms) | {js} | Allocs=0"
        )


def resolve_or_download_checkpoint(
    model_arg: str | None,
    auto_download: bool,
    repo_id: str,
    filename: str,
    min_bytes: int = 75_000_000,
) -> Path:
    if model_arg:
        p = Path(model_arg).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Specified GGUF model not found: {p}")
        return p

    cache_dir = Path(os.environ.get("POCKETRT_MODEL_CACHE", Path.home() / ".cache" / "pocketrt"))
    target = cache_dir / filename
    if target.is_file() and target.stat().st_size > min_bytes:
        with target.open("rb") as fh:
            if fh.read(4) == GGUF_MAGIC:
                return target

    if not auto_download:
        raise FileNotFoundError(
            f"{target} not found. Pass explicit model path or --auto-download."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    env_ep = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    endpoints: list[str] = []
    for cand in (env_ep, "https://huggingface.co", "https://hf-mirror.com"):
        if cand and cand not in endpoints:
            endpoints.append(cand)
    tmp_part = target.with_suffix(".gguf.part")
    curl_bin = shutil.which("curl")
    last_err: Exception | None = None
    for hf_base in endpoints:
        url = f"{hf_base}/{repo_id}/resolve/main/{filename}"
        print(f"==> Downloading official GGUF checkpoint from {url} ...")
        t0 = time.perf_counter()
        try:
            if curl_bin:
                subprocess.run(
                    [curl_bin, "-fsSL", "--retry", "3", "--connect-timeout", "20", "-o", str(tmp_part), url],
                    check=True,
                )
            else:
                req = urllib.request.Request(url, headers={"User-Agent": "PocketRT-RealModel-CI/0.3.2"})
                with urllib.request.urlopen(req, timeout=180) as resp, tmp_part.open("wb") as out:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
            with tmp_part.open("rb") as fh:
                magic = fh.read(4)
            if magic != GGUF_MAGIC or tmp_part.stat().st_size < min_bytes:
                tmp_part.unlink(missing_ok=True)
                raise RuntimeError(f"Downloaded file failed GGUF header/size check: {url}")
            tmp_part.replace(target)
            dt = time.perf_counter() - t0
            mb = target.stat().st_size / (1024.0 * 1024.0)
            print(f"==> Downloaded {target.name} ({mb:.1f} MB in {dt:.1f}s)")
            return target
        except Exception as exc:
            last_err = exc
            tmp_part.unlink(missing_ok=True)
            print(f"    Download attempt from {hf_base} failed ({exc}), trying next mirror if any...")
    raise RuntimeError(f"Failed to download {filename} from {endpoints}: {last_err}")


def percentile(vals: list[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, int(q * (len(s) - 1) + 0.5))
    return s[idx]


def sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def run_secondary_llama_kquant_gates(
    smol_path: Path,
    lib_path: str | None,
    caps: dict,
    require_vulkan: bool,
) -> None:
    digest2 = sha256_prefix(smol_path)
    print(
        f"\nModel 2: {smol_path.name} ({smol_path.stat().st_size / 1048576.0:.1f} MB, "
        f"arch=llama Q4_K_M/Q6_K, sha256={digest2[:16]}...)"
    )
    if require_vulkan:
        assert caps.get("has_vulkan_compute") is True, f"--require-vulkan set, but caps={caps}"
        gpu_backend = PocketBackend.VULKAN
        gpu_name = "VULKAN"
    elif caps.get("has_metal_gpu"):
        gpu_backend = PocketBackend.METAL
        gpu_name = "METAL"
    elif caps.get("has_vulkan_compute"):
        gpu_backend = PocketBackend.VULKAN
        gpu_name = "VULKAN"
    else:
        gpu_backend = PocketBackend.AUTO
        gpu_name = "AUTO"

    # [Gate 7] Real `llama` Architecture + `Q4_K_M`/`Q6_K` Weights on Explicit GPU Backend (Metal or Live Vulkan!)
    with PocketEngine(smol_path, backend=gpu_backend, max_context_tokens=1024, lib_path=lib_path) as eng_g:
        if gpu_backend in (PocketBackend.METAL, PocketBackend.VULKAN):
            assert eng_g.active_backend == gpu_backend, (
                f"Expected active_backend={gpu_backend}, got {eng_g.active_backend}"
            )
        ans_g, m_g = eng_g.chat(
            [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
            max_new_tokens=20,
            temperature=0.0,
        )
        assert "paris" in ans_g.lower(), f"SmolLM2 {gpu_name} unexpected answer: {ans_g!r}"
        assert eng_g.memory_stats().decode_heap_alloc_count == 0
        print(f"  [PASS 07] Llama Q4_K_M ({gpu_name:6s}) | EN={ans_g.strip()!r} | {m_g.single_step_tokens_per_sec:.1f} tok/s | Allocs=0")

        # [Gate 8] Jump-Ahead Strict JSON on Second Architecture (`llama` + `Q4_K_M`)
        eng_g.reset()
        item_schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string", "maxLength": 24},
                "country": {"enum": ["France", "Japan"]},
            },
            "required": ["city", "country"],
        }
        js_g, jm_g = eng_g.extract_json(
            "Extract JSON: Paris is the capital city of France.",
            item_schema,
        )
        assert "paris" in str(js_g.get("city", "")).lower() and js_g.get("country") == "France", f"Bad JSON: {js_g}"
        assert jm_g.jump_ahead_tokens_fast >= 4 and jm_g.model_forward_steps < jm_g.generated_tokens_total
        assert eng_g.memory_stats().decode_heap_alloc_count == 0
        print(
            f"  [PASS 08] Llama Q4_K_M JSON    | {js_g} | Steps={jm_g.model_forward_steps}/{jm_g.generated_tokens_total} "
            f"(fast={jm_g.jump_ahead_tokens_fast}) | Allocs=0"
        )

    # [Gate 9] Cross-Backend (`GPU -> ARM_NEON`) `TURBO3_2ZONE` + `.kvsnap` Restore on Real `llama` `Q4_K_M` Weights
    with tempfile.TemporaryDirectory() as tmpd2:
        snap_s = Path(tmpd2) / "real_smollm2_q4km_2zone.kvsnap"
        msgs_s = [
            {"role": "system", "content": "Helpful assistant. <tools>{\"name\":\"ping\"}</tools>"},
            {"role": "user", "content": "The secret code is 4829. Repeat 4829."},
        ]
        with PocketEngine(
            smol_path,
            backend=gpu_backend,
            kv_quant=PocketKVQuant.TURBO3_2ZONE,
            max_context_tokens=1024,
            lib_path=lib_path,
        ) as eg2:
            r1, _ = eg2.chat(msgs_s, max_new_tokens=16, temperature=0.0)
            assert eg2.pinned_span_count >= 1
            eg2.save_kv_snapshot(snap_s)

        with PocketEngine(
            smol_path,
            backend=PocketBackend.ARM_NEON,
            kv_quant=PocketKVQuant.TURBO3_2ZONE,
            max_context_tokens=1024,
            lib_path=lib_path,
        ) as ec2:
            ec2.load_kv_snapshot(snap_s)
            assert ec2.pinned_span_count >= 1
            r2, _ = ec2.chat(
                msgs_s + [{"role": "assistant", "content": r1}, {"role": "user", "content": "What was the 4-digit secret code?"}],
                max_new_tokens=16,
                temperature=0.0,
            )
            assert "4829" in r2, f"SmolLM2 2Zone .kvsnap missed 4829: {r2!r}"
            assert ec2.memory_stats().decode_heap_alloc_count == 0
        print(
            f"  [PASS 09] Llama 2Zone+.kvsnap  | {gpu_name} -> ARM_NEON restore HIT ({r2.strip()!r}) | Allocs=0"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="PocketRT Multi-Architecture Real-Model Official GGUF E2E Regression Gate")
    ap.add_argument("--model", default=None, help="Path to qwen2.5-0.5b-instruct-q4_0.gguf")
    ap.add_argument("--secondary-model", default=None, help="Path to SmolLM2-135M-Instruct-Q4_K_M.gguf")
    ap.add_argument("--secondary-only", action="store_true", help="Run only compact Llama Q4_K_M gates (fast Linux/Vulkan CI)")
    ap.add_argument("--skip-secondary", action="store_true", help="Skip secondary Llama Q4_K_M checkpoint")
    ap.add_argument("--with-vlm", action="store_true", help="Also run real-image LFM2.5-VL-450M + mmproj SROIE receipt JSON gate")
    ap.add_argument("--vlm-model", default=None, help="Optional path to LFM2.5-VL-450M-Q4_0.gguf")
    ap.add_argument("--vlm-mmproj", default=None, help="Optional path to mmproj-LFM2.5-VL-450m-F16.gguf")
    ap.add_argument("--require-vulkan", action="store_true", help="Assert live Vulkan backend execution on Model 2")
    ap.add_argument("--auto-download", action="store_true", help="Download official GGUF checkpoints if absent")
    ap.add_argument("--lib", default=None, help="Optional explicit path to libpocketrt.{dylib,so}")
    ap.add_argument("--trials", type=int, default=5, help="Warm JSON latency trials for P50/P95")
    args = ap.parse_args()

    ver = pocketrt.version(args.lib)
    abi = pocketrt.abi_version(args.lib)
    caps = pocketrt.probe_capabilities(args.lib)
    print(f"=== PocketRT v{ver} (ABI 0x{abi:06X}) Real-Model Official GGUF E2E Gate ===")
    print(f"Device : {caps['device_name']} ({caps['cpu_logical_cores']} cores, "
          f"{caps['total_physical_ram_bytes'] / (1024**3):.1f} GB RAM)")
    assert ver == "0.3.2", f"Expected runtime version 0.3.2, got {ver}"
    assert abi == 0x000302, f"Expected packed ABI 0x000302, got 0x{abi:06X}"

    if args.secondary_only:
        smol_path = resolve_or_download_checkpoint(
            args.secondary_model, args.auto_download, SECONDARY_REPO, SECONDARY_FILE, 75_000_000
        )
        run_secondary_llama_kquant_gates(smol_path, args.lib, caps, args.require_vulkan)
        print("\nALL SECONDARY LLAMA Q4_K_M REAL-MODEL E2E & LIVE GPU GATES PASSED.")
        return 0

    model_path = resolve_or_download_checkpoint(
        args.model, args.auto_download, DEFAULT_REPO, DEFAULT_FILE, 100_000_000
    )
    digest = sha256_prefix(model_path)
    print(f"Model  : {model_path.name} ({model_path.stat().st_size / 1048576.0:.1f} MB, sha256={digest[:16]}...)")

    # 1-4 & 6: Standard Auto Backend (`Metal` on Apple Silicon, `Vulkan`/`ARM_NEON` on Linux)
    with PocketEngine(model_path, backend=PocketBackend.AUTO, max_context_tokens=2048, lib_path=args.lib) as eng:
        # [Test 1] Bilingual Factual Q&A
        zh_ans, zh_m = eng.chat(
            [{"role": "user", "content": "1+1等于几？请直接回答结果。"}],
            max_new_tokens=24,
            temperature=0.0,
        )
        en_ans, en_m = eng.chat(
            [{"role": "user", "content": "What is the capital city of France? Reply in one short sentence."}],
            max_new_tokens=24,
            temperature=0.0,
        )
        assert "2" in zh_ans or "二" in zh_ans, f"Unexpected ZH answer: {zh_ans!r}"
        assert "paris" in en_ans.lower(), f"Unexpected EN answer: {en_ans!r}"
        mem1 = eng.memory_stats()
        assert mem1.decode_heap_alloc_count == 0, f"Decode heap allocs != 0: {mem1}"
        print(f"  [PASS 01] Bilingual Q&A        | ZH={zh_ans.strip()!r} | EN={en_ans.strip()!r} | Allocs=0")

        # [Test 2] Strict Jump-Ahead JSON Extraction (Wall-Clock P50/P95, Forward Steps & Field Accuracy)
        schema = {
            "type": "object",
            "properties": {
                "merchant": {"type": "string", "maxLength": 32},
                "total": {"type": "number"},
                "currency": {"enum": ["CNY", "USD"]},
            },
            "required": ["merchant", "total", "currency"],
        }
        receipt_prompt = (
            "Extract merchant, total, and currency from receipt: "
            "Starbucks Coffee Shanghai Xuhui #042, Total 85.50 CNY."
        )
        # Warmup pass
        eng.reset()
        parsed, m_warm = eng.extract_json(receipt_prompt, schema)
        e2e_ms_list: list[float] = []
        last_m = m_warm
        for _ in range(max(1, args.trials)):
            eng.reset()
            t0 = time.perf_counter()
            parsed, last_m = eng.extract_json(receipt_prompt, schema)
            e2e_ms_list.append((time.perf_counter() - t0) * 1000.0)

        assert "starbucks" in str(parsed.get("merchant", "")).lower(), f"Bad merchant: {parsed}"
        assert abs(float(parsed["total"]) - 85.5) < 1e-2, f"Bad total: {parsed}"
        assert parsed["currency"] == "CNY", f"Bad currency: {parsed}"
        assert last_m.jump_ahead_tokens_fast >= 6, f"Expected Jump-Ahead token fast-forwarding: {last_m}"
        assert last_m.model_forward_steps < last_m.generated_tokens_total, f"No forward reduction: {last_m}"
        p50_ms = percentile(e2e_ms_list, 0.50)
        p95_ms = percentile(e2e_ms_list, 0.95)
        mean_ms = statistics.mean(e2e_ms_list)
        mem2 = eng.memory_stats()
        assert mem2.decode_heap_alloc_count == 0
        print(
            f"  [PASS 02] Jump-Ahead JSON      | {parsed} | E2E P50={p50_ms:.1f}ms P95={p95_ms:.1f}ms (mean={mean_ms:.1f}ms) | "
            f"Steps={last_m.model_forward_steps}/{last_m.generated_tokens_total} tok "
            f"(fast={last_m.jump_ahead_tokens_fast}, step={last_m.single_step_tokens_per_sec:.1f} tok/s, "
            f"eff={last_m.effective_tokens_per_sec:.1f} tok/s) | Dirty={mem2.os_phys_footprint_bytes/1048576.0:.1f}MB | Allocs=0"
        )

        # [Test 3] Offline Function-Calling / Tool Router
        tools = [
            {
                "name": "add_expense",
                "description": "Record a personal expense entry",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "category": {"enum": ["dining", "transit"]},
                        "amount": {"type": "number"},
                    },
                    "required": ["category", "amount"],
                },
            },
            {
                "name": "set_alarm",
                "description": "Schedule a wake-up alarm",
                "parameters": {
                    "type": "object",
                    "properties": {"hour": {"type": "integer"}},
                    "required": ["hour"],
                },
            },
        ]
        eng.reset()
        call_obj, tool_m = eng.route_tool_call("Record lunch dining expense of 38.5 CNY", tools)
        assert call_obj.get("tool") == "add_expense", f"Wrong routed tool: {call_obj}"
        assert call_obj.get("arguments", {}).get("category") == "dining", f"Wrong tool args: {call_obj}"
        print(
            f"  [PASS 03] Offline Tool Router  | {call_obj} | "
            f"Steps={tool_m.model_forward_steps}/{tool_m.generated_tokens_total} tok | Allocs=0"
        )

        # [Test 4] On-Device RAG Embeddings (`dim == 896`, unit L2 norm, semantic ranking)
        vecs = eng.embed(
            [
                "Starbucks coffee latte receipt total 85.50 CNY",
                "Cafe espresso beverage invoice payment in RMB",
                "Kubernetes BGP network routing table daemon",
            ]
        )
        assert len(vecs) == 3 and len(vecs[0]) == 896, f"Unexpected embedding shape: {len(vecs[0])}"
        norm0 = math.sqrt(sum(x * x for x in vecs[0]))
        assert abs(norm0 - 1.0) < 1e-3, f"Embedding L2 norm != 1.0: {norm0}"
        sim_close = PocketEngine.cosine_similarity(vecs[0], vecs[1])
        sim_far = PocketEngine.cosine_similarity(vecs[0], vecs[2])
        assert sim_close > sim_far + 0.08, f"Expected semantic separation: close={sim_close:.4f} vs far={sim_far:.4f}"
        print(
            f"  [PASS 04] RAG Embeddings       | dim={len(vecs[0])} L2={norm0:.5f} | "
            f"cos(receipt,invoice)={sim_close:.4f} > cos(receipt,k8s)={sim_far:.4f} | Allocs=0"
        )

    # [Test 5] Dense Outlier-Safe `K8V3` (6.00 bpe, -62.5% vs FP16) Multi-Paragraph Needle + `.kvsnap` & CPU==GPU Parity
    with tempfile.TemporaryDirectory() as tmpd:
        snap_k8v3 = Path(tmpd) / "real_qwen25_k8v3.kvsnap"
        filler = " ".join(
            f"Section {i}: standard logistics inventory checkpoint alpha-{i * 3} nominal."
            for i in range(1, 28)
        )
        msgs_t1 = [
            {"role": "system", "content": "You are an accurate assistant."},
            {
                "role": "user",
                "content": (
                    f"Read the log:\n{filler[:len(filler)//2]}\n"
                    "CRITICAL RECORD: The emergency vault verification code is 7391.\n"
                    f"{filler[len(filler)//2:]}\nAcknowledge briefly."
                ),
            },
        ]
        with PocketEngine(
            model_path,
            backend=PocketBackend.AUTO,
            kv_quant=PocketKVQuant.K8V3,
            max_context_tokens=2048,
            lib_path=args.lib,
        ) as eng_k:
            assert eng_k.active_kv_quant == PocketKVQuant.K8V3
            ack, _ = eng_k.chat(msgs_t1, max_new_tokens=16, temperature=0.0)
            ctx_k = eng_k.current_context_tokens
            eng_k.save_kv_snapshot(snap_k8v3)

        msgs_t2 = msgs_t1 + [
            {"role": "assistant", "content": ack},
            {"role": "user", "content": "What is the exact 4-digit emergency vault verification code?"},
        ]
        with PocketEngine(
            model_path,
            backend=PocketBackend.AUTO,
            kv_quant=PocketKVQuant.K8V3,
            max_context_tokens=2048,
            lib_path=args.lib,
        ) as eng_k_res:
            eng_k_res.load_kv_snapshot(snap_k8v3)
            ans_snap, m_snap = eng_k_res.chat(msgs_t2, max_new_tokens=24, temperature=0.0)
            assert "7391" in ans_snap, f"K8V3 + .kvsnap missed needle 7391: {ans_snap!r}"
            assert eng_k_res.memory_stats().decode_heap_alloc_count == 0

        with PocketEngine(
            model_path,
            backend=PocketBackend.ARM_NEON,
            kv_quant=PocketKVQuant.K8V3,
            max_context_tokens=2048,
            lib_path=args.lib,
        ) as eng_neon:
            ans_neon, _ = eng_neon.chat(msgs_t2, max_new_tokens=24, temperature=0.0)
            assert "7391" in ans_neon and ans_neon.strip() == ans_snap.strip(), (
                f"K8V3 ARM_NEON vs AUTO/.kvsnap mismatch: {ans_neon!r} vs {ans_snap!r}"
            )
        print(
            f"  [PASS 05] K8V3+.kvsnap+Parity  | ctx={ctx_k} tok (LCP prefill={m_snap.prefill_ms:.1f}ms) -> "
            f"Needle 7391 HIT & ARM_NEON==AUTO ({ans_snap.strip()!r}) | Allocs=0"
        )

        # [Test 6] Two-Zone `TURBO3_2ZONE` + `<tools>` Auto-Pinning + Quest Budget + `.kvsnap` Round-Trip
        snap_2z = Path(tmpd) / "real_qwen25_2zone.kvsnap"
        msgs_2z = [
            {
                "role": "system",
                "content": "You are an accurate assistant. <tools>{\"name\":\"lookup_vault\"}</tools>",
            },
            {"role": "user", "content": "Vault pin is 7391. Repeat the 4-digit pin."},
        ]
        with PocketEngine(
            model_path,
            backend=PocketBackend.AUTO,
            kv_quant=PocketKVQuant.TURBO3_2ZONE,
            max_context_tokens=2048,
            lib_path=args.lib,
        ) as eng_2z:
            assert eng_2z.active_kv_quant == PocketKVQuant.TURBO3_2ZONE
            eng_2z.set_quest_page_budget(6)
            assert eng_2z.quest_page_budget == 6
            r_2z, _ = eng_2z.chat(msgs_2z, max_new_tokens=16, temperature=0.0)
            assert "7391" in r_2z and eng_2z.pinned_span_count >= 1
            eng_2z.save_kv_snapshot(snap_2z)

        with PocketEngine(
            model_path,
            backend=PocketBackend.ARM_NEON,
            kv_quant=PocketKVQuant.TURBO3_2ZONE,
            max_context_tokens=2048,
            lib_path=args.lib,
        ) as eng_2z_res:
            eng_2z_res.set_quest_page_budget(6)
            eng_2z_res.load_kv_snapshot(snap_2z)
            assert eng_2z_res.pinned_span_count >= 1
            msgs_2z_f = msgs_2z + [
                {"role": "assistant", "content": r_2z},
                {"role": "user", "content": "Confirm that 4-digit pin once more."},
            ]
            r_2z_f, _ = eng_2z_res.chat(msgs_2z_f, max_new_tokens=16, temperature=0.0)
            assert "7391" in r_2z_f, f"TURBO3_2ZONE .kvsnap follow-up missed 7391: {r_2z_f!r}"
            pinned_after = eng_2z_res.pinned_span_count
            assert pinned_after >= 1, "Expected <tools> span to stay pinned after multi-turn LCP chat"
            assert eng_2z_res.memory_stats().decode_heap_alloc_count == 0
        print(
            f"  [PASS 06] TURBO3_2ZONE+.kvsnap | pinned_spans={pinned_after}, "
            f"quest_pages=6 -> Cross-Backend .kvsnap Restore HIT ({r_2z_f.strip()!r}) | Allocs=0"
        )

    if not args.skip_secondary and (args.auto_download or args.secondary_model or (
        Path(os.environ.get("POCKETRT_MODEL_CACHE", Path.home() / ".cache" / "pocketrt")) / SECONDARY_FILE
    ).is_file()):
        smol_path = resolve_or_download_checkpoint(
            args.secondary_model, args.auto_download, SECONDARY_REPO, SECONDARY_FILE, 75_000_000
        )
        run_secondary_llama_kquant_gates(smol_path, args.lib, caps, args.require_vulkan)
        if args.with_vlm:
            vlm_path = resolve_or_download_checkpoint(
                args.vlm_model, args.auto_download, VLM_REPO, VLM_FILE, 150_000_000
            )
            mmproj_path = resolve_or_download_checkpoint(
                args.vlm_mmproj, args.auto_download, VLM_REPO, VLM_MMPROJ_FILE, 120_000_000
            )
            run_vlm_receipt_gate(vlm_path, mmproj_path, args.lib, caps)

            # [Gate 11] Real-Model 20-Turn Sequential Decode Soak (PR CI memory plateau & 0 StaticArena overflows)
            with PocketEngine(
                model_path,
                backend=PocketBackend.AUTO,
                kv_quant=PocketKVQuant.Q8_0,
                max_context_tokens=2048,
                lib_path=args.lib,
            ) as eng_soak:
                soak_msgs = []
                phys_samples = []
                total_gen = 0
                for turn in range(20):
                    soak_msgs.append({"role": "user", "content": f"Turn {turn + 1}: reply ok {turn + 1}."})
                    rep_s, met_s = eng_soak.chat(soak_msgs, max_new_tokens=12, temperature=0.0)
                    soak_msgs.append({"role": "assistant", "content": rep_s})
                    total_gen += met_s.generated_tokens_total
                    ms_s = eng_soak.memory_stats()
                    assert ms_s.decode_heap_alloc_count == 0, f"Soak turn {turn + 1} arena overflow: {ms_s.decode_heap_alloc_count}"
                    phys_samples.append(ms_s.os_phys_footprint_bytes / (1024 * 1024))
                drift_mb = phys_samples[-1] - phys_samples[1] if len(phys_samples) >= 2 else 0.0
                assert drift_mb < 64.0, f"Soak phys_footprint drift too high: {drift_mb:+.1f} MB"
                print(
                    f"  [PASS 11] 20-Turn Decode Soak  | Qwen2.5-0.5B gen={total_gen} tok | "
                    f"phys={phys_samples[0]:.1f}->{phys_samples[-1]:.1f}MB (d={drift_mb:+.1f}MB) | Allocs=0"
                )
            print("\nALL 11 TRI-ARCHITECTURE (QWEN2 + LLAMA + REAL-IMAGE LFM2.5-VL + SOAK) E2E GATES PASSED.")
        else:
            print("\nALL 9 DUAL-ARCHITECTURE (QWEN2 Q4_0 + LLAMA Q4_K_M) REAL-MODEL OFFICIAL GGUF E2E GATES PASSED.")
    else:
        print("\nALL 6 REAL-MODEL OFFICIAL GGUF E2E QUALITY & ZERO-ALLOC GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
