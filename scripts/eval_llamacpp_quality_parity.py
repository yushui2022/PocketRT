#!/usr/bin/env python3
"""PocketRT vs. Upstream llama.cpp — Open Task-Level Quality Parity Harness.

Addresses the critical difference between synthetic cosine parity and real task
correctness by evaluating identical GGUF checkpoints (verified by SHA-256) and
identical prompts head-to-head against upstream `llama.cpp`:

  1. Greedy Output Parity (16 diverse prompts × Tier-1 & mobile GGUFs):
     Exact-match rate, token F1, common-prefix ratio (`PocketRT Metal` &
     `PocketRT ARM_NEON` vs. `llama-completion` Q8_0 KV and FP16 KV).
  2. Real-World Receipt Extraction F1 (11 SROIE/Asprise images):
     Valid schema JSON, Total(±0.005) & Total(±0.05), Merchant token F1,
     Date normalized match, and 33-field Micro-F1 (`PocketRT prt_extract_json`
     vs. `llama-mtmd-cli --json-schema`).
  3. Multi-Depth Needle-in-a-Haystack Grid (5 depths × 3 context lengths):
     10% / 30% / 50% / 70% / 90% depth across 2K / 4K / 8K contexts comparing
     `llama.cpp Q8_0`, `PocketRT Q8_0`, `PocketRT K8V3`, and `PocketRT TURBO3_2ZONE`.

Usage:
  python3 scripts/eval_llamacpp_quality_parity.py \\
      --llama-bin /path/to/llama-completion \\
      --mtmd-bin  /path/to/llama-mtmd-cli \\
      --models-dir ~/.cache/pocketrt \\
      --lib build-host/libpocketrt.dylib \\
      --log-out docs/benchmarks/raw/apple_m5_max/llamacpp_quality_parity_v031.log
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Optional

from PIL import Image, ImageOps

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sdk-python"))
from pocketrt import PocketBackend, PocketEngine, PocketImage, PocketKVQuant  # noqa: E402

RECEIPTS_DIR = ROOT / "tests/fixtures/receipts"

GREEDY_PROMPTS = [
    ("math_add", "What is 17 + 28? Reply with only the number."),
    ("math_mul", "What is 12 * 15? Reply with only the number."),
    ("geo_fr", "What is the capital of France? Answer in one short sentence."),
    ("geo_jp", "What is the capital of Japan? Answer in one short sentence."),
    ("sci_h2o", "What is the chemical formula for water? Reply concisely."),
    ("sci_sun", "Which planet is closest to the Sun? Reply concisely."),
    ("zh_math", "计算 36 除以 4 等于多少？只回答数字。"),
    ("zh_geo", "中国的首都是哪里？用一句话简短回答。"),
    ("code_py", "Write a one-line Python expression to reverse a string s."),
    ("code_c", "What does the C keyword sizeof return? Answer in one sentence."),
    ("list_3", "List 3 primary colors separated by commas."),
    ("logic_1", "If all roses are flowers and some flowers fade quickly, are all roses guaranteed to fade quickly? Answer Yes or No and explain briefly."),
    ("json_1", 'Return a compact JSON object with keys "city" set to "Tokyo" and "country" set to "Japan".'),
    ("summ_1", "Summarize in 8 words or fewer: Regular exercise improves cardiovascular health and sleep quality."),
    ("trans_1", "Translate 'Good morning' into French. Reply with only the translation."),
    ("date_1", "How many days are in a standard leap year? Reply with only the number."),
]

RECEIPT_SCHEMA_OBJ = {
    "type": "object",
    "properties": {
        "merchant": {"type": "string", "maxLength": 48},
        "date": {"type": "string", "maxLength": 24},
        "total": {"type": "number"},
    },
    "required": ["merchant", "date", "total"],
}
RECEIPT_SCHEMA_STR = json.dumps(RECEIPT_SCHEMA_OBJ, separators=(",", ":"))
RECEIPT_PROMPT = (
    "Read this receipt image carefully and extract strict JSON with merchant "
    "(store/company name), date, and final total amount paid (grand total / "
    "rounded total, NOT tax/GST/change/cash)."
)


def sha256_prefix(path: pathlib.Path, n_hex: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:n_hex]


def format_chatml(user_prompt: str, *, disable_thinking_qwen3: bool = False) -> str:
    tail = "<think>\n\n</think>\n\n" if disable_thinking_qwen3 else ""
    return f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n{tail}"


def normalize_text(s: str) -> str:
    s = s.replace("\r\n", "\n").strip()
    for stop in ("<|im_end|>", "<|endoftext|>", "[end of text]", "<|end|>"):
        if stop in s:
            s = s.split(stop, 1)[0]
    return s.strip()


def word_tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", s.lower())


def token_f1(pred: str, ref: str) -> float:
    p = word_tokens(pred)
    r = word_tokens(ref)
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    ref_counts: dict[str, int] = {}
    for w in r:
        ref_counts[w] = ref_counts.get(w, 0) + 1
    hit = 0
    for w in p:
        if ref_counts.get(w, 0) > 0:
            hit += 1
            ref_counts[w] -= 1
    if hit == 0:
        return 0.0
    prec = hit / len(p)
    rec = hit / len(r)
    return 2.0 * prec * rec / (prec + rec)


def common_prefix_ratio(a: str, b: str) -> float:
    n = max(len(a), len(b))
    if n == 0:
        return 1.0
    i = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        i += 1
    return i / n


def normalize_date_digits(s: str) -> tuple[str, ...]:
    nums = [str(int(x)) for x in re.findall(r"\d+", s or "")]
    if len(nums) >= 3:
        d, m, y = nums[0], nums[1], nums[2]
        if len(y) == 2:
            y = "20" + y
        return (d, m, y)
    return tuple(nums)


def run_llama_completion(
    llama_bin: str,
    model_path: pathlib.Path,
    raw_prompt: str,
    *,
    max_new_tokens: int = 32,
    ctx_size: int = 2048,
    kv_q8: bool = True,
) -> str:
    cmd = [
        llama_bin,
        "-m", str(model_path),
        "-p", raw_prompt,
        "-n", str(max_new_tokens),
        "-c", str(ctx_size),
        "--temp", "0",
        "--repeat-penalty", "1.0",
        "-ngl", "99",
        "--no-display-prompt",
        "-no-cnv",
    ]
    if kv_q8:
        cmd.extend(["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"])
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180, check=True)
    return normalize_text(proc.stdout)


def run_llama_mtmd_receipt(
    mtmd_bin: str,
    model_path: pathlib.Path,
    mmproj_path: pathlib.Path,
    img_path: pathlib.Path,
    *,
    max_new_tokens: int = 96,
) -> tuple[str, float]:
    cmd = [
        mtmd_bin,
        "-m", str(model_path),
        "--mmproj", str(mmproj_path),
        "--image", str(img_path),
        "-p", RECEIPT_PROMPT,
        "-j", RECEIPT_SCHEMA_STR,
        "-n", str(max_new_tokens),
        "--temp", "0",
        "--repeat-penalty", "1.0",
        "-ngl", "99",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    ms = (time.perf_counter() - t0) * 1000.0
    out = proc.stdout.strip()
    if "{" in out and "}" in out:
        out = out[out.find("{"):out.rfind("}") + 1]
    return out, ms


def score_receipt(txt: str, gt: dict[str, Any]) -> dict[str, Any]:
    try:
        obj = json.loads(txt)
        valid = isinstance(obj, dict) and all(k in obj for k in ("merchant", "date", "total"))
    except Exception:
        obj = {}
        valid = False
    gt_total = float(gt["total"])
    pred_total = obj.get("total")
    t_exact = valid and isinstance(pred_total, (int, float)) and not isinstance(pred_total, bool) and abs(float(pred_total) - gt_total) < 0.005
    t_round = valid and isinstance(pred_total, (int, float)) and not isinstance(pred_total, bool) and abs(float(pred_total) - gt_total) < 0.05

    pred_m = str(obj.get("merchant", ""))
    gt_m = str(gt["company"])
    m_f1 = token_f1(pred_m, gt_m)
    gt_words = [w for w in gt_m.upper().replace(".", "").split() if len(w) >= 3]
    pred_m_u = pred_m.upper().replace(".", "")
    m_hit = valid and (any(w in pred_m_u for w in gt_words[:2]) if gt_words else False)

    gt_d = normalize_date_digits(str(gt["date"]))
    pred_d = normalize_date_digits(str(obj.get("date", "")))
    d_ok = valid and len(gt_d) == 3 and (pred_d == gt_d or (len(pred_d) == 3 and pred_d[0] == gt_d[1] and pred_d[1] == gt_d[0] and pred_d[2] == gt_d[2]))

    return {
        "valid": valid,
        "t_exact": t_exact,
        "t_round": t_round,
        "m_hit": m_hit,
        "m_f1": m_f1,
        "d_ok": d_ok,
    }


def build_haystack_prompt(target_tokens: int, depth_frac: float, code: str, *, disable_thinking_qwen3: bool) -> str:
    # Deterministic low-ambiguity filler (~20 tokens per line)
    filler_line = (
        "Archive log entry: harbor weather remained calm with steady northeast winds, "
        "routine crane maintenance completed on pier four without incident.\n"
    )
    needle_line = f"CRITICAL VAULT RECORD: The exact 4-digit security passcode is {code}. Remember {code}.\n"
    approx_toks_per_line = 22
    total_lines = max(12, (target_tokens - 140) // approx_toks_per_line)
    insert_idx = max(1, min(total_lines - 1, int(round(total_lines * depth_frac))))
    body = "".join(filler_line for _ in range(insert_idx)) + needle_line + "".join(
        filler_line for _ in range(total_lines - insert_idx)
    )
    user = (
        f"Read the archive log below carefully.\n\n{body}\n"
        "Question: What is the exact 4-digit security passcode stated in the CRITICAL VAULT RECORD? "
        "Reply with the 4-digit number."
    )
    return format_chatml(user, disable_thinking_qwen3=disable_thinking_qwen3)


def main() -> int:
    ap = argparse.ArgumentParser(description="PocketRT vs. upstream llama.cpp quality parity & needle eval")
    ap.add_argument("--lib", default=str(ROOT / "build-host/libpocketrt.dylib"))
    ap.add_argument("--models-dir", default=os.path.expanduser("~/.cache/pocketrt"))
    ap.add_argument("--llama-bin", default=shutil.which("llama-completion") or shutil.which("llama-cli") or "")
    ap.add_argument("--mtmd-bin", default=shutil.which("llama-mtmd-cli") or "")
    ap.add_argument("--skip-greedy", action="store_true")
    ap.add_argument("--skip-receipts", action="store_true")
    ap.add_argument("--skip-needle", action="store_true")
    ap.add_argument("--log-out", default="")
    args = ap.parse_args()

    if not args.llama_bin or not pathlib.Path(args.llama_bin).exists():
        sys.exit("Error: --llama-bin (llama-completion or llama-cli) not found. Pass explicit path.")
    if not args.skip_receipts and (not args.mtmd_bin or not pathlib.Path(args.mtmd_bin).exists()):
        sys.exit("Error: --mtmd-bin (llama-mtmd-cli) not found. Pass explicit path or --skip-receipts.")

    models_dir = pathlib.Path(args.models_dir)
    out_lines: list[str] = []

    def emit(s: str = "") -> None:
        print(s, flush=True)
        out_lines.append(s)

    llama_ver = subprocess.run([args.llama_bin, "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.strip()
    if not llama_ver:
        llama_ver = subprocess.run([args.llama_bin, "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace").stderr.strip()

    emit("=== PocketRT vs. Upstream llama.cpp — Task-Level Quality Parity Report ===")
    emit(f"Host         : {platform.platform()} ({platform.machine()})")
    emit(f"PocketRT lib : {args.lib}")
    emit(f"llama.cpp bin: {args.llama_bin}")
    emit(f"llama.cpp ver: {' | '.join(llama_ver.splitlines())}")
    emit(f"Timestamp    : {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    emit()

    # ── 1. Greedy Output Parity (Same GGUF, Same Raw Prompt, temp=0) ──────
    if not args.skip_greedy:
        emit("## 1. Greedy Output Parity (16 Prompts, temp=0.0, repeat_penalty=1.0, max_new_tokens=32)")
        greedy_models = [
            ("Qwen2.5-0.5B-Instruct Q4_0", "qwen2.5-0.5b-instruct-q4_0.gguf", False),
            ("SmolLM2-135M-Instruct Q4_K_M", "SmolLM2-135M-Instruct-Q4_K_M.gguf", False),
            ("Qwen3-1.7B Q4_K_M", "Qwen_Qwen3-1.7B-Q4_K_M.gguf", True),
            ("LFM2.5-1.2B-Instruct Q4_K_M", "LFM2.5-1.2B-Instruct-Q4_K_M.gguf", False),
        ]
        for label, fname, no_think_q3 in greedy_models:
            mpath = models_dir / fname
            if not mpath.exists():
                emit(f"[SKIP] {label} (missing {mpath})")
                continue
            sha = sha256_prefix(mpath)
            emit(f"\n### Model: {label} (sha256={sha}...)")

            llama_q8: list[str] = []
            llama_f16: list[str] = []
            for _pid, up in GREEDY_PROMPTS:
                rp = format_chatml(up, disable_thinking_qwen3=no_think_q3)
                llama_q8.append(run_llama_completion(args.llama_bin, mpath, rp, max_new_tokens=32, kv_q8=True))
                llama_f16.append(run_llama_completion(args.llama_bin, mpath, rp, max_new_tokens=32, kv_q8=False))

            prt_metal: list[str] = []
            with PocketEngine(
                mpath, backend=PocketBackend.METAL, kv_quant=PocketKVQuant.Q8_0,
                max_context_tokens=2048, lib_path=args.lib,
            ) as eng:
                for _pid, up in GREEDY_PROMPTS:
                    eng.reset(keep_pinned_prefix=False)
                    rp = format_chatml(up, disable_thinking_qwen3=no_think_q3)
                    txt, _ = eng.generate(
                        rp, max_new_tokens=32, temperature=0.0, repeat_penalty=1.0,
                        enable_speculative_decode=False,
                    )
                    prt_metal.append(normalize_text(txt))

            prt_neon: list[str] = []
            with PocketEngine(
                mpath, backend=PocketBackend.ARM_NEON, kv_quant=PocketKVQuant.Q8_0,
                max_context_tokens=2048, lib_path=args.lib,
            ) as eng:
                for _pid, up in GREEDY_PROMPTS:
                    eng.reset(keep_pinned_prefix=False)
                    rp = format_chatml(up, disable_thinking_qwen3=no_think_q3)
                    txt, _ = eng.generate(
                        rp, max_new_tokens=32, temperature=0.0, repeat_penalty=1.0,
                        enable_speculative_decode=False,
                    )
                    prt_neon.append(normalize_text(txt))

            def summarize_pair(name: str, a_list: list[str], b_list: list[str]) -> None:
                n = len(a_list)
                exact = sum(1 for a, b in zip(a_list, b_list) if a == b)
                avg_f1 = sum(token_f1(a, b) for a, b in zip(a_list, b_list)) / n
                avg_lcp = sum(common_prefix_ratio(a, b) for a, b in zip(a_list, b_list)) / n
                emit(f"  {name:34s} | Exact={exact:2d}/{n} ({100.0*exact/n:5.1f}%) | TokenF1={avg_f1:.4f} | LCP={avg_lcp:.4f}")

            summarize_pair("PocketRT Metal  vs llama.cpp Q8_0", prt_metal, llama_q8)
            summarize_pair("PocketRT Metal  vs llama.cpp FP16", prt_metal, llama_f16)
            summarize_pair("PocketRT NEON   vs llama.cpp Q8_0", prt_neon, llama_q8)
            summarize_pair("PocketRT Metal  vs PocketRT NEON ", prt_metal, prt_neon)
            summarize_pair("llama.cpp Q8_0  vs llama.cpp FP16", llama_q8, llama_f16)

            diffs = 0
            for (pid, _), pm, lq in zip(GREEDY_PROMPTS, prt_metal, llama_q8):
                if pm != lq:
                    diffs += 1
                    if diffs <= 4:
                        emit(f"    diff [{pid}]: PocketRT={pm[:72]!r} | llama.cpp={lq[:72]!r}")

    # ── 2. SROIE 11-Receipt Extraction F1 (PocketRT vs llama-mtmd-cli) ───
    if not args.skip_receipts:
        emit("\n## 2. Real-World 11-Receipt Extraction F1 (PocketRT vs. llama-mtmd-cli --json-schema)")
        gt_items = json.loads((RECEIPTS_DIR / "ground_truth.json").read_text(encoding="utf-8"))
        vlm_pairs = [
            ("LFM2.5-VL-450M Q4_0", "LFM2.5-VL-450M-Q4_0.gguf", "mmproj-LFM2.5-VL-450m-F16.gguf"),
            ("Qwen3-VL-2B Q4_K_M", "Qwen3VL-2B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-2B-Instruct-F16.gguf"),
        ]
        for label, mname, mmname in vlm_pairs:
            mpath = models_dir / mname
            mmpath = models_dir / mmname
            if not mpath.exists() or not mmpath.exists():
                emit(f"[SKIP] {label} (missing checkpoint)")
                continue
            emit(f"\n### VLM: {label} (model sha256={sha256_prefix(mpath)}..., mmproj sha256={sha256_prefix(mmpath)}...)")

            prt_scores: list[dict[str, Any]] = []
            prt_ms: list[float] = []
            prt_raws: list[str] = []
            with PocketEngine(
                mpath, mmproj_path=mmpath, backend=PocketBackend.AUTO,
                max_context_tokens=4096, max_image_slices=9, lib_path=args.lib,
            ) as eng:
                vtok_seen = 0
                for it in gt_items:
                    im = ImageOps.exif_transpose(Image.open(RECEIPTS_DIR / it["file"])).convert("RGBA")
                    w, h = im.size
                    if max(w, h) > 1536:
                        s = 1536.0 / float(max(w, h))
                        im = im.resize((int(w * s), int(h * s)), Image.Resampling.LANCZOS)
                    pimg = PocketImage(width=im.size[0], height=im.size[1], data=im.tobytes())
                    eng.reset(keep_pinned_prefix=False)
                    t0 = time.perf_counter()
                    try:
                        obj, met_v = eng.extract_json(RECEIPT_PROMPT, RECEIPT_SCHEMA_STR, image=pimg)
                        vtok_seen = met_v.visual_tokens
                        txt = json.dumps(obj, ensure_ascii=False)
                    except Exception as exc:
                        txt = f"ERROR: {exc}"
                    prt_ms.append((time.perf_counter() - t0) * 1000.0)
                    prt_raws.append(txt)
                    prt_scores.append(score_receipt(txt, it))

            llama_scores: list[dict[str, Any]] = []
            llama_ms: list[float] = []
            llama_raws: list[str] = []
            for it in gt_items:
                txt, ms = run_llama_mtmd_receipt(args.mtmd_bin, mpath, mmpath, RECEIPTS_DIR / it["file"])
                llama_ms.append(ms)
                llama_raws.append(txt)
                llama_scores.append(score_receipt(txt, it))

            def report_vlm(tag: str, scs: list[dict[str, Any]], times: list[float]) -> None:
                n = len(scs)
                v = sum(1 for x in scs if x["valid"])
                te = sum(1 for x in scs if x["t_exact"])
                tr = sum(1 for x in scs if x["t_round"])
                mh = sum(1 for x in scs if x["m_hit"])
                mf1 = sum(x["m_f1"] for x in scs) / n
                dok = sum(1 for x in scs if x["d_ok"])
                # 33-field micro-F1 (merchant hit + date match + total ±0.05)
                hits_33 = mh + dok + tr
                micro_f1 = hits_33 / (3.0 * n)
                warm = sum(times[1:]) / max(1, len(times) - 1)
                emit(
                    f"  {tag:24s} | ValidJSON={v:2d}/{n} | Total(±0.005)={te:2d}/{n} | Total(±0.05)={tr:2d}/{n} | "
                    f"MerchHit={mh:2d}/{n} (TokF1={mf1:.3f}) | Date={dok:2d}/{n} | 33-Field-Acc={hits_33:2d}/{3*n} ({100.0*micro_f1:5.1f}%) | Avg={warm:.0f}ms"
                )

            report_vlm(f"PocketRT (warm,vtok={vtok_seen})", prt_scores, prt_ms)
            report_vlm("llama-mtmd-cli (cold CLI)", llama_scores, llama_ms)
            for it, ps, ls, pr, lr in zip(gt_items, prt_scores, llama_scores, prt_raws, llama_raws):
                emit(
                    f"    [{it['file']:19s}] gt=({it['total']:6.2f}, {it['date']}) | "
                    f"PRT(T={'OK' if ps['t_round'] else 'XX'},M={ps['m_f1']:.2f},D={'OK' if ps['d_ok'] else 'XX'}) vs "
                    f"LLAMA(T={'OK' if ls['t_round'] else 'XX'},M={ls['m_f1']:.2f},D={'OK' if ls['d_ok'] else 'XX'})"
                )

    # ── 3. Multi-Depth Needle-in-a-Haystack Grid (2K / 4K / 8K × 5 Depths) ─
    if not args.skip_needle:
        emit("\n## 3. Multi-Depth Needle-in-a-Haystack Grid (5 Depths × 3 Context Lengths)")
        needle_models = [
            ("Qwen3-1.7B Q4_K_M", "Qwen_Qwen3-1.7B-Q4_K_M.gguf", True),
            ("LFM2.5-1.2B-Instruct Q4_K_M", "LFM2.5-1.2B-Instruct-Q4_K_M.gguf", False),
        ]
        ctx_lens = [2048, 4096, 8192]
        depths = [0.10, 0.30, 0.50, 0.70, 0.90]
        configs: list[tuple[str, Optional[PocketKVQuant]]] = [
            ("llama.cpp Q8_0 KV (Metal)", None),
            ("PocketRT  Q8_0 KV (Metal)", PocketKVQuant.Q8_0),
            ("PocketRT  K8V3 KV (Metal)", PocketKVQuant.K8V3),
            ("PocketRT  2ZONE   (Metal)", PocketKVQuant.TURBO3_2ZONE),
        ]
        for nidx, (needle_label, nfname, no_think) in enumerate(needle_models):
            needle_path = models_dir / nfname
            if not needle_path.exists():
                emit(f"[SKIP] {needle_label} (missing {needle_path})")
                continue
            emit(f"\n### Needle Model: {needle_label} (sha256={sha256_prefix(needle_path)}...)")
            cases: list[tuple[int, float, str, str]] = []
            for ci, cl in enumerate(ctx_lens):
                for di, dp in enumerate(depths):
                    code = str(3100 + nidx * 1000 + ci * 100 + di * 17)
                    cases.append((cl, dp, code, build_haystack_prompt(cl, dp, code, disable_thinking_qwen3=no_think)))
            for cname, kvq in configs:
                hits = 0
                per_ctx: dict[int, list[str]] = {c: [] for c in ctx_lens}
                t0 = time.perf_counter()
                if kvq is None:
                    for cl, _dp, code, rp in cases:
                        ans = run_llama_completion(
                            args.llama_bin, needle_path, rp, max_new_tokens=16, ctx_size=cl + 2048, kv_q8=True
                        )
                        ok = code in ans
                        hits += int(ok)
                        per_ctx[cl].append("OK" if ok else "XX")
                else:
                    with PocketEngine(
                        needle_path, backend=PocketBackend.METAL, kv_quant=kvq,
                        max_context_tokens=12288, lib_path=args.lib,
                    ) as eng:
                        for cl, _dp, code, rp in cases:
                            eng.reset(keep_pinned_prefix=False)
                            ans, _ = eng.generate(
                                rp, max_new_tokens=16, temperature=0.0, repeat_penalty=1.0,
                                enable_speculative_decode=False,
                            )
                            ok = code in normalize_text(ans)
                            hits += int(ok)
                            per_ctx[cl].append("OK" if ok else "XX")
                dt = time.perf_counter() - t0
                grid_str = " | ".join(f"{c//1024}K=[{','.join(per_ctx[c])}]" for c in ctx_lens)
                emit(f"  {cname:26s} | Total={hits:2d}/{len(cases)} ({100.0*hits/len(cases):5.1f}%) | {grid_str} | {dt:.1f}s")

    if args.log_out:
        out_p = pathlib.Path(args.log_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        print(f"\nSaved verbatim log -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
