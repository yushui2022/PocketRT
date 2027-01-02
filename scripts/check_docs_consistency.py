#!/usr/bin/env python3
"""PocketRT Docs, Badge, Suite-Count & Raw-Evidence Consistency Gate.

Enforces AGENTS.md Section 2.6 in CI so documentation cannot silently drift
from compiled shader counts, oracle suites, binary size gates, or raw logs.
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ERRORS: list[str] = []


def fail(msg: str) -> None:
    ERRORS.append(msg)


def main() -> int:
    # 1. Ground-truth counts from source files
    comp_files = sorted((ROOT / "core/shaders/vulkan").glob("*.comp"))
    spv_text = (ROOT / "core/shaders/vulkan/generated_spirv.hpp").read_text(encoding="utf-8")
    spv_count = len(re.findall(r"constexpr uint32_t k_\w+\[", spv_text))
    if len(comp_files) != spv_count:
        fail(f"Shader mismatch: {len(comp_files)} .comp files vs {spv_count} arrays in generated_spirv.hpp")

    oracle_main = (ROOT / "tests/oracle/test_oracle_and_runtime.cpp").read_text(encoding="utf-8")
    suite_calls = re.findall(r"^\s+test_\w+\(\);", oracle_main, flags=re.MULTILINE)
    suite_count = len(suite_calls)

    # 2. Prevent hardcoded drifting [Suite N/M] denominators in tests/oracle/*.hpp
    for hp in sorted((ROOT / "tests/oracle").glob("*.hpp")):
        txt = hp.read_text(encoding="utf-8")
        bad = re.findall(r'std::printf\("(?:\\n)?\[(?:Suite )?\d+/\d+\]', txt)
        if bad:
            fail(f"{hp.relative_to(ROOT)} has hardcoded /N suite denominator(s): {bad[:3]} (use [Suite NN])")
        if "None[Suite " in txt:
            fail(f"{hp.relative_to(ROOT)} contains literal 'None[Suite ' typo")

    # 3. Check README.md & docs/README.zh-CN.md for stale counts, static CI badges, hyperbole & broken raw links
    for rel in ("README.md", "docs/README.zh-CN.md"):
        fp = ROOT / rel
        txt = fp.read_text(encoding="utf-8")

        # Must use live GitHub Actions workflow badge, never static hardcoded green suites badge
        if "actions/workflows/ci.yml/badge.svg" not in txt:
            fail(f"{rel} missing live GitHub Actions workflow badge")
        if re.search(r"img\.shields\.io/badge/(?:Verification|验证门禁)-", txt):
            fail(f"{rel} still contains a hardcoded static verification badge")

        # Must not re-introduce stale current iOS delta or misleading headline slogans
        for forbidden, reason in [
            ("593.6", "stale iOS arm64 delta (current is +609.9 KB; keep 593.6 only in BENCHMARK_REPORT historical rows)"),
            ("609.6", "stale iOS arm64 delta (current is +609.9 KB)"),
            ("609.8", "stale iOS arm64 delta (current is +609.9 KB; keep 609.8 only in BENCHMARK_REPORT historical rows)"),
            ("1.47 MB", "stale Android AAR size (current is 1.48 MB / 1,511.1 KB)"),
            ("1.47_MB", "stale Android AAR badge size (current is 1.48_MB / 1,511.1 KB)"),
            ("20.2×", "stale ratio against 593.6 KB (current ratio vs 12,005.8 / 609.9 is 19.7×)"),
            ("first mobile runtime", "unverified superlative claim"),
            ("首个在移动端", "unverified superlative claim"),
            ("4 + 1 + 3", "confusing Layer 4/1/3 numbering missing Layer 2"),
            ("4GB Jetsam survival", "keep phrasing grounded in phys_footprint measurements"),
        ]:
            if forbidden in txt:
                fail(f"{rel} contains '{forbidden}': {reason}")

        # Must match live suite & shader counts
        if f"{suite_count}/{suite_count}" not in txt:
            fail(f"{rel} missing current suite count '{suite_count}/{suite_count}'")
        if f"{spv_count}" not in txt:
            fail(f"{rel} missing current SPIR-V shader count '{spv_count}'")

        # Check all local markdown links referencing docs/benchmarks/raw or SUPPORT_MATRIX or DECISION_LOG
        for m in re.finditer(r"\]\(([^)#]+)\)", txt):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            resolved = (fp.parent / target).resolve()
            if not resolved.exists():
                fail(f"{rel} has broken relative link: {target}")

    # 4. Check docs/ARCHITECTURE.md, AGENTS.md, AI_QUICKSTART.md, llms.txt, skills/pocketrt/SKILL.md,
    #    docs/EXTERNAL_REPRO.md, docs/EXPERIMENT_REPORT*.md for stale counts/metrics/broken links
    for rel in (
        "docs/ARCHITECTURE.md",
        "AGENTS.md",
        "AI_QUICKSTART.md",
        "llms.txt",
        "skills/pocketrt/SKILL.md",
        "docs/EXTERNAL_REPRO.md",
        "docs/EXPERIMENT_REPORT.md",
        "docs/EXPERIMENT_REPORT.zh-CN.md",
    ):
        fp = ROOT / rel
        if not fp.exists():
            fail(f"Missing required doc: {rel}")
            continue
        txt = fp.read_text(encoding="utf-8")
        # Historical/decision narratives may mention old values in postmortems; guard active docs strictly
        if rel not in ("docs/EXPERIMENT_REPORT.md", "docs/EXPERIMENT_REPORT.zh-CN.md"):
            for forbidden, reason in [
                ("593.6", "stale iOS arm64 delta (current is +609.9 KB)"),
                ("609.6", "stale iOS arm64 delta (current is +609.9 KB)"),
                ("609.8", "stale iOS arm64 delta (current is +609.9 KB)"),
                ("1.47 MB", "stale Android AAR size (current is 1.48 MB / 1,511.1 KB)"),
                ("20.2×", "stale ratio against 593.6 KB (current ratio vs 12,005.8 / 609.9 is 19.7×)"),
                ("< 600 KB", "stale iOS gate ceiling (current CI gate is < 800 KB)"),
                ("37/37", "stale suite count"),
                ("38/38", "stale suite count"),
                ("39/39", "stale suite count"),
                ("52 spirv-val", "stale Vulkan shader count"),
                ("52 GLSL", "stale Vulkan shader count"),
            ]:
                if forbidden in txt:
                    fail(f"{rel} contains '{forbidden}': {reason}")
        for m in re.finditer(r"\]\(([^)#]+)\)", txt):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            resolved = (fp.parent / target).resolve()
            if not resolved.exists():
                fail(f"{rel} has broken relative link: {target}")

    # 5. Check docs/BENCHMARK_REPORT.md for broken links & stale active-section claims
    bench_fp = ROOT / "docs/BENCHMARK_REPORT.md"
    if bench_fp.exists():
        btxt = bench_fp.read_text(encoding="utf-8")
        for forbidden, reason in [
            ("small scratch vectors outside the guard", "stale pre-4476184 JSON FSM alloc note (now fwd=0, fsm_select=0)"),
            ("52` `spirv-val", "stale Vulkan shader count in Section 1 (current is 58)"),
            ("1,633.9 KB", "stale Android JNI .so size in Section 1 (current is 1,816.7 KB)"),
            ("1,812.7 KB", "stale v0.3.2 Android JNI .so size (current is 1,816.7 KB)"),
            ("2,036.4 KB", "stale Android JNI .so size in Section 6B (current is 1,816.7 KB)"),
        ]:
            if forbidden in btxt:
                fail(f"docs/BENCHMARK_REPORT.md contains '{forbidden}': {reason}")
        for m in re.finditer(r"\]\(([^)#]+)\)", btxt):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            resolved = (bench_fp.parent / target).resolve()
            if not resolved.exists():
                fail(f"docs/BENCHMARK_REPORT.md has broken relative link: {target}")

    # 6. Check scripts/run_real_model_e2e_ci.py does not mix drifting [PASS N/M] denominators
    e2e_py = (ROOT / "scripts/run_real_model_e2e_ci.py").read_text(encoding="utf-8")
    bad_pass = re.findall(r"\[PASS \d+/\d+\]", e2e_py)
    if bad_pass:
        fail(f"scripts/run_real_model_e2e_ci.py has hardcoded /M denominators: {bad_pass[:3]} (use [PASS NN])")

    # 6. Check scripts/audit_binary_size.sh enforces < 800 KB (819200 B)
    audit_sh = (ROOT / "scripts/audit_binary_size.sh").read_text(encoding="utf-8")
    if "assert ${DELTA_BYTES} < 819200" not in audit_sh:
        fail("scripts/audit_binary_size.sh is not enforcing the 800 KB (819200 B) hard ceiling")

    # 7. Check required governance & agent-native files exist
    for req in (
        "docs/SUPPORT_MATRIX.md",
        "docs/DECISION_LOG.md",
        "docs/EXTERNAL_REPRO.md",
        "docs/EXPERIMENT_REPORT.md",
        "docs/EXPERIMENT_REPORT.zh-CN.md",
        "AI_QUICKSTART.md",
        "llms.txt",
        "skills/pocketrt/SKILL.md",
    ):
        if not (ROOT / req).exists():
            fail(f"Missing required governance/distribution doc: {req}")

    if ERRORS:
        print(f"DOCS CONSISTENCY GATE FAILED ({len(ERRORS)} error(s)):", file=sys.stderr)
        for e in ERRORS:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(
        f"DOCS CONSISTENCY GATE PASSED: {suite_count} suites, {spv_count} SPIR-V shaders, "
        f"live CI badge, 800KB iOS gate, links & governance docs verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
