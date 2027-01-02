# Real Receipt Test Set (`ICDAR-2019 SROIE` + `Asprise`)

11 real photographed/scanned receipts used to evaluate PocketRT's zero-network `prt_extract_json` accuracy, JSON schema validity, and latency:

- **`sroie_000.jpg` – `sroie_009.jpg`** + **`sroie_000.json` – `sroie_009.json`**: 10 real scanned thermal receipts with official ground-truth JSON labels from the public [ICDAR-2019 SROIE](https://github.com/zzzDavid/ICDAR-2019-SROIE) dataset. *(Note: several SROIE scans include the dataset annotator's header text `tan woon yann` / `tan chay yee` printed at the top margin.)*
- **`asprise_mcdonalds.jpg`**: Real iPhone photo of a McDonald's Singapore thermal receipt from [Asprise/receipt-ocr](https://github.com/Asprise/receipt-ocr).
- **`ground_truth.json`**: Unified index consumed by `scripts/bench_receipt_extraction.py`.

Run:

```bash
python3 scripts/bench_receipt_extraction.py \
  --model ~/.cache/pocketrt/Qwen3VL-2B-Instruct-Q4_K_M.gguf \
  --mmproj ~/.cache/pocketrt/mmproj-Qwen3VL-2B-Instruct-F16.gguf
```
