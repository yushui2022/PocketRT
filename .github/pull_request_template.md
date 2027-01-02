## Summary

- **Track**: `Track A (Core / iOS Metal & ANE)` | `Track B (Android Vulkan / Arm64 NEON / QNN)` | `Track C (Oracle & Benchmarks)` | `Track D (SDK & Showcase)`
- **What changed**:

## Hard Invariant Checklist

- [ ] **Numerical Oracle Gate**: `./scripts/run_tests_and_bench.sh` passes (`cosine_similarity > 0.999` vs FP32 reference).
- [ ] **Zero Decode-Loop Heap Allocs**: `decode_heap_alloc_count == 0` under `4GB Strict` memory policy.
- [ ] **Mobile Binary Size Gate**: `./scripts/audit_binary_size.sh` confirms linked iOS `arm64` delta `< 6.0 MB` (zero heavy external runtimes).
- [ ] **iOS Foreground GPU Safety**: No background `MTLCommandBuffer` submission paths introduced.

## Pair Programming / Co-Authors

<!-- Keep standard GitHub Co-authored-by trailers in the final squash/merge commit message -->
<!-- Example: Co-authored-by: Partner Name <ID+username@users.noreply.github.com> -->
