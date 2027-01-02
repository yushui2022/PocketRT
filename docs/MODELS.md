# PocketRT Verified Model Catalog (`MODELS.md`)

**PocketRT is strictly a Zero-Network Runtime**: it ships zero HTTP clients, requires zero network permissions (`INTERNET` / ATS), and reads standard **HuggingFace GGUF** weights directly from local storage via read-only `mmap`.

Developers and commercial apps download or self-host the verified weights below (via your own CDN/OSS/Cloudflare R2, Apple Background Assets / On-Demand Resources, or Google Play Asset Delivery) and pass local file paths straight into `PocketEngine`.

---

## 1. Verified Multimodal Vision-Language Models (4 Independent VLM Families)

All four VLM families below are verified end-to-end on a physical **4GB iPhone 13** (`0` decode heap allocations, `100% VALID` structured JSON) and **Apple M5 Max**:

| Model Family & Architecture | Official HuggingFace Repo | GGUF + `mmproj` Filenames | Disk Size | 4GB Auto Ctx / Peak RAM | 8GB+ Auto Ctx | Best Use Case |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`LiquidAI/LFM2.5-VL-450M`**<br>(`lfm2` ShortConv + 12L SigLIP2) | [`LiquidAI/LFM2.5-VL-450M-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-VL-450M-GGUF) | `LFM2.5-VL-450M-Q4_0.gguf`<br>`mmproj-LFM2.5-VL-450m-F16.gguf` | `209 MB` + `180 MB` | **`16K`** (`Q8_0`) / **`47.6 MB`** | **`64K`** | Fastest real-time camera HUD (`107.5 / 141.6 tok/s`, `84 ms` ANE) |
| **`HuggingFaceTB/SmolVLM2-500M`**<br>(`llama` + 12L Idefics3 4×4 PixelShuffle) | [`ggml-org/SmolVLM2-500M-Video-Instruct-GGUF`](https://huggingface.co/ggml-org/SmolVLM2-500M-Video-Instruct-GGUF) | `SmolVLM2-500M-Video-Instruct-Q8_0.gguf`<br>`mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf` | `417 MB` + `190 MB` | **`4K`** (`Q8_0`) / **`33.4 MB`** | **`8K`** *(full)* | Lowest RAM footprint (`33.4 MB`), fast 64-tok visual captioning |
| **`openbmb/MiniCPM-V-4.7-1B`**<br>(`qwen35` 18L DeltaNet + 6L Attn + 27L SigLIP) | [`openbmb/MiniCPM-V-4.7-1B-gguf`](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf) | `MiniCPM-V-4_7-1B-Q4_0.gguf`<br>`mmproj-model-f16.gguf` | `614 MB` + `1.0 GB` | **`16K`** (`Q8_0`) / **`32K`** (`Q4_0`) / **`89.6 MB`** | **`64K`** | Bilingual ZH/EN dense OCR, HD multi-slice docs & 32K long context |
| **`Qwen/Qwen3-VL-2B-Instruct`**<br>(`qwen3vl` 28L GQA + 24L 2D-RoPE ViT + 3 DeepStack) | [`Qwen/Qwen3-VL-2B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF) | `Qwen3VL-2B-Instruct-Q4_K_M.gguf`<br>`mmproj-Qwen3VL-2B-Instruct-F16.gguf` | `1.0 GB` + `781 MB` | **`4K`** (`Q4_0` auto) / **`74.2 MB`** | **`16K`** | Highest visual reasoning & complex document extraction quality |

---

## 2. Verified Text / Function-Calling / Tool-Router Models

| Model | Official HuggingFace Repo | Filename | Disk Size | 4GB Auto Ctx / Peak RAM | 4GB iPhone 13 Speed | Best Use Case |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`Qwen/Qwen2.5-0.5B-Instruct`** | [`Qwen/Qwen2.5-0.5B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | `qwen2.5-0.5b-instruct-q4_0.gguf` | `409 MB` | **`16K`** (`Q8_0`) / **`39.4 MB`** | **`82.3 tok/s`** · **`191.5 eff tok/s`** Tool Call | Ultra-fast `<300 ms` offline intent & tool router |
| **`Qwen/Qwen3-0.6B`** | [`Qwen/Qwen3-0.6B-GGUF`](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) | `Qwen3-0.6B-Q8_0.gguf` | `610 MB` | **`4K`** (`Q4_0` auto) / **`38.7 MB`** | **`47.6 tok/s`** · **`101.8 eff tok/s`** JSON | QK-Norm reasoning + schema-bounded JSON |
| **`openbmb/MiniCPM5-1B`** | [`openbmb/MiniCPM5-1B-gguf`](https://huggingface.co/openbmb/MiniCPM5-1B-gguf) | `MiniCPM5-1B-Q8_0.gguf` | `1.1 GB` | **`8K`** (`Q8_0`) / **`41.1 MB`** | **`31.6 tok/s`** · **`72.2 eff tok/s`** Tool Call | Strong Chinese/English on-device assistant |

---

## 2B. Verified Large Sparse MoE Models (`35B-A3B` · Apple Silicon / High-RAM Devices)

| Model Architecture | Official / Community GGUF Repo | Filename | Disk Size (`mmap`) | Verified Hardware & Speed | Dirty RAM (`phys_footprint`) | Notes |
| :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| **`Qwen4-35B-A3B`**<br>(`qwen4exp`: 40L Hybrid DeltaNet-Sigmoid + QSA 32K GQA, HC=4, PLE Engram, 256E/top-8, native `blk.40` MTP) | [`bartowski/Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) | `Qwen4-35B-A3B-Q4_0.gguf` | `32.17 GB` (`29.95 GiB`) | **Apple M5 Max Metal**: `642–838 tok/s` prefill · **`105.1 tok/s`** (`M=1`) / **`149.9 tok/s`** (`blk.40` MTP `K=1`, `122.0` ZH) · **`212.4 eff tok/s`** JSON<br>**Arm64 NEON CPU**: `29.9–41.1 tok/s` | **`417–476 MB`** *(Metal, up to 12.8K QSA)*<br>**`187.5 MB`** *(CPU)* | Zero-copy `MAP_SHARED` Metal (`416 ms` load), `32K` demand-paged QSA sparse attention, lossless native `blk.40` MTP (`+42.6%` over `M=1`), `0` decode allocs |
| **`Qwen3.5-35B-A3B`**<br>(`qwen35moe`: 40L Hybrid DeltaNet-SiLU + GQA, 256E/top-8 + Shared Expert) | [`bartowski/Qwen_Qwen3.5-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen_Qwen3.5-35B-A3B-GGUF)<br>[`unsloth/Qwen3.5-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF) | `Qwen_Qwen3.5-35B-A3B-Q2_K.gguf` *(`bartowski`, `13.51 GB`)*<br>`Qwen3.5-35B-A3B-UD-Q2_K_XL.gguf` *(`unsloth`, `12.16 GB`)*<br>`Qwen3.5-35B-A3B-Q4_K_M.gguf` *(`unsloth`, `22.02 GB`)* | `13.51 GB` (`Q2_K`)<br>`12.16 GB` (`UD-Q2_K_XL`)<br>`22.02 GB` (`Q4_K_M`) | **Redmi K70 (16GB Android HyperOS)**: **`7.49–9.40 tok/s`** (`13.51 GB` `Q2_K`, 2-barrier CPU MoE)<br>**Apple M5 Max Metal**: **`136.4 tok/s`** (`194.1 eff tok/s` JSON) | **`137.8 MB`** *(Redmi K70 16GB)* | Verified on `bartowski` `Qwen_Qwen3.5-35B-A3B-Q2_K.gguf` (`13.51 GB`, sometimes locally aliased as `Qwen3.5-35B-A3B-Q2_K.gguf`); native `Q2_K`–`Q6_K`/`Q8_0` + Flash-Streaming MoE, `0` decode allocs |

---

## 2C. Supported Mainstream Open-Source GGUF Families & On-Device RAG Embeddings

Out of the box, PocketRT auto-detects GGUF architecture tensors, RoPE layouts, and multi-turn chat templates (`prt_session_chat`) across standard HuggingFace GGUF exports — plus dense L2-normalized FP32 embeddings (`prt_session_embed_text` / `POST /v1/embeddings`):

| Family (`general.architecture`) | Representative HuggingFace GGUFs | Native Architecture & Template Support |
| :--- | :--- | :--- |
| **Meta Llama 3.1 / 3.2** (`llama`) | `bartowski/Llama-3.2-1B-Instruct-GGUF`, `Llama-3.2-3B-Instruct-GGUF` | GQA + RoPE (`theta=500K`, 128K Linear/YaRN scaling across CPU, Metal & Vulkan), `<\|start_header_id\|>` `Llama-3` template & `<\|eot_id\|>` stop |
| **Google Gemma 2, 3 & 4** (`gemma2`, `gemma3`, `gemma4`) | `ggml-org/gemma-4-E2B-it-GGUF`, `ggml-org/gemma-3-1b-it-GGUF`, `gemma-2-2b-it-GGUF` | `sqrt(d)` embed scale, GeGLU (`gelu_tanh`), 4-RMSNorm fusion, QK-Norm, dual local/global RoPE, logit softcapping, `<start_of_turn>`/`<|turn>` templates; **Gemma 4** adds dual `head_dim` (`512`/`256`), `p-RoPE`, `shared_kv_layers`, `v_norm`, `layer_output_scale`, `PLE`, and `514,906`-merge `GEMMA4_SP_BPE` (`Unified Metal GPU + CPU NEON` verified) |
| **Microsoft Phi-3.5 / Phi-4-mini** (`phi3`) | `bartowski/microsoft_Phi-4-mini-instruct-GGUF`, `Phi-3.5-mini-instruct-GGUF` | Zero-copy row-slicing of fused `attn_qkv.weight` & `ffn_up.weight`, partial rotary dims across CPU, Metal & Vulkan, `<\|user\|>...<\|end\|>` template |
| **Mistral / Ministral 3** (`llama` / `mistral` / `mistral3`) | `mistralai/Ministral-3-3B-Instruct-2512-GGUF`, `bartowski/Mistral-7B-Instruct-v0.3-GGUF` | Sliding-Window Attention (`sliding_window`), YaRN scaling, `[INST]` / `[SYSTEM_PROMPT]` control tokenization & templates |
| **IBM Granite 4.2** (`granite`) | `ibm-granite/granite-4.2-3b-GGUF` | Explicit `attention.scale` (`1/64`), 131K context, interleaved RoPE, ChatML + `<think></think>` |
| **DeepSeek-R1-Distill** (`qwen2` / `llama`) | `bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF` | `<｜User｜>...<｜Assistant｜><think>` template with `enable_thinking` toggle |
| **On-Device RAG Embeddings** (Any GGUF) | `Qwen/Qwen3-Embedding-0.6B-GGUF`, `Qwen3-0.6B-Q8_0.gguf`, `Llama-3.2-1B` | `prt_session_embed_text` (`AUTO` -> `LAST`-token EOS pooling on causal decoders, `MEAN`/`CLS` pooling, unit L2 norm) + `POST /v1/embeddings` |

### Verified 2026–2027 `≤ 3B` (Plus `Qwen3.5-4B` Ref) Eval Results (Apple M5 Max, 90-Item + 16-Turn + ~25K–32K Needle)

Reproducible via `scripts/bench_small_models_eval.py` and `tests/fixtures/eval/small_model_eval_set.json` (raw logs under `docs/benchmarks/raw/apple_m5_max/`). Every row verified `0` decode heap allocations and `0/15` greeting echoes:

| Model (`Q4_K_M` / `Q4_0`) | Disk | Arch / Backend | 90-Item (`GSM8K` / `MMLU` / `CEval`) | Decode | 16T Mem / Loops | ~25K–32K Needle (`KV`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`Qwen3.5-4B`** *(ref)* | `2.6 GB` | `qwen35` / Metal | **`87/90` (`96.7%`)** (`30`/`29`/`28`) | `114.0 t/s` | `5/5` / `0/16` | `31.8K` **HIT** (`TURBO3`, `281.0 MB`) |
| **`Qwen3.5-2B`** | `1.2 GB` | `qwen35` / Metal | **`85/90` (`94.4%`)** (`27`/`29`/`29`) | `236.8 t/s` | `4/5` / `0/16` | `31.8K` **HIT** (`TURBO3`, `105.9 MB`) |
| **`Ministral-3-3B-2512`** | `2.0 GB` | `mistral3` / Metal | **`81/90` (`90.0%`)** (`28`/`29`/`24`) | `163.0 t/s` | `5/5` / `0/16` | `27.0K` **HIT** (`K8V3`, `1,030.7 MB`) |
| **`Granite-4.2-3B`** | `2.1 GB` | `granite` / Metal | **`77/90` (`85.6%`)** (`29`/`28`/`20`) | `151.2 t/s` | `3/5` / `0`*(7 table sep)* | `25.2K` **HIT** (`K8V3`, `740.6 MB`) |
| **`Gemma-4-E2B-it`** (`Q4_0`) | `2.6 GB` | `gemma4` / Metal | **`73/90` (`81.1%`)** (`23`/`29`/`21`) | `100.4 t/s` | **`5/5`** / `0/16` | `19.0K` **HIT** (`K8V3`, `209.3 MB`, Metal) |
| **`Qwen3.5-0.8B`** | `508 MB` | `qwen35` / Metal | **`68/90` (`75.6%`)** (`18`/`29`/`21`) | **`388.7 t/s`** | `3/5` / `0/16` | `25.2K` **HIT** (`TURBO3`, `84.1 MB`) |
| **`LFM2.5-1.2B-Instruct`** | `697 MB` | `lfm2` / Metal | **`67/90` (`74.4%`)** (`25`/`25`/`17`) | **`448.2 t/s`** | **`5/5`** / `0/16` | `27.0K` **HIT** (`TURBO3`, `69.5 MB`) |
| **`LFM2.5-2.6B`** *(base)* | `1.6 GB` | `lfm2` / Metal | `55/90` (`61.1%`)* (`30`/`14`/`11`) | `206.5 t/s` | **`5/5`** / `0/16` | — |

*\*`LFM2.5-2.6B` is a non-Instruct checkpoint that answers MCQs in full prose past `max_tok=8` despite `30/30` GSM8K and `5/5` 16T memory. `Granite-4.2-3B` formatted chat responses as Markdown tables, causing `|---|---|` borders to trip the 14-char substring loop detector.*

---

## 3. One-Line Download Commands (Global HuggingFace & China Mirror)

Set `HF_ENDPOINT=https://hf-mirror.com` before running `huggingface-cli` if downloading from mainland China:

```bash
# Optional for China users:
export HF_ENDPOINT=https://hf-mirror.com

# 1. LiquidAI LFM2.5-VL-450M (Recommended starter — 389 MB total, 107+ tok/s on iPhone 13)
huggingface-cli download LiquidAI/LFM2.5-VL-450M-GGUF \
  LFM2.5-VL-450M-Q4_0.gguf mmproj-LFM2.5-VL-450m-F16.gguf --local-dir ./models

# 2. HuggingFace SmolVLM2-500M
huggingface-cli download ggml-org/SmolVLM2-500M-Video-Instruct-GGUF \
  SmolVLM2-500M-Video-Instruct-Q8_0.gguf mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf --local-dir ./models

# 3. OpenBMB MiniCPM-V-4.7-1B (ZH/EN OCR + 32K Long Context)
huggingface-cli download openbmb/MiniCPM-V-4.7-1B-gguf \
  MiniCPM-V-4_7-1B-Q4_0.gguf mmproj-model-f16.gguf --local-dir ./models

# 4. Qwen3-VL-2B-Instruct (2B VLM running inside 74 MB Dirty RAM on 4GB iPhone 13)
huggingface-cli download Qwen/Qwen3-VL-2B-Instruct-GGUF \
  Qwen3VL-2B-Instruct-Q4_K_M.gguf mmproj-Qwen3VL-2B-Instruct-F16.gguf --local-dir ./models

# 5. Text / Tool-Calling Models
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct-GGUF qwen2.5-0.5b-instruct-q4_0.gguf --local-dir ./models
huggingface-cli download Qwen/Qwen3-0.6B-GGUF Qwen3-0.6B-Q8_0.gguf --local-dir ./models
huggingface-cli download openbmb/MiniCPM5-1B-gguf MiniCPM5-1B-Q8_0.gguf --local-dir ./models

# 6. 35B-A3B Sparse MoE Models (16GB+ phones / Apple Silicon Macs)
huggingface-cli download bartowski/Qwen_Qwen3.5-35B-A3B-GGUF Qwen_Qwen3.5-35B-A3B-Q2_K.gguf --local-dir ./models
huggingface-cli download unsloth/Qwen3.5-35B-A3B-GGUF Qwen3.5-35B-A3B-UD-Q2_K_XL.gguf --local-dir ./models
huggingface-cli download bartowski/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-Q4_0.gguf --local-dir ./models
```

---

## 4. Optional iOS 16-Core Apple Neural Engine (CoreML ANE) Export

On iOS, compiling the vision `mmproj` to a 4D `NCHW` `lut8` CoreML `.mlmodelc` bundle accelerates image encoding by **`4.4× – 17.4×`** (`83 – 149 ms` on iPhone 13) while reducing Dirty RAM by `18 – 30 MB`:

```bash
# Unified 4-family exporter (auto-detects architecture from mmproj GGUF metadata)
python3 tools/export_coreml_ane.py --mmproj models/mmproj-LFM2.5-VL-450m-F16.gguf --out models/LFM25_ViT_512_ANE.mlpackage --quant lut8 --compile
python3 tools/export_coreml_ane.py --mmproj models/mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf --out models/SmolVLM2_ViT_512_ANE.mlpackage --quant lut8 --compile
python3 tools/export_coreml_ane.py --mmproj models/mmproj-model-f16.gguf --out models/MiniCPMV47_ViT_448_ANE.mlpackage --quant lut8 --compile
python3 tools/export_coreml_ane.py --mmproj models/mmproj-Qwen3VL-2B-Instruct-F16.gguf --out models/Qwen3VL_2B_ViT_448_ANE.mlpackage --quant lut8 --compile
```

### Optional Android Qualcomm Snapdragon Hexagon HTP (QNN) Vision Export

For Snapdragon devices (`8 Gen 2` `v73`, `8 Gen 3` `v75`, `8 Elite` `v79`), export `mmproj` to a QNN HTP context binary (automatically selecting `W8A8` on `v68`/`v73` to prevent FP16 HMX probe failures and enforcing a `<= 900 MB` FastRPC guard on Xiaomi HyperOS):

```bash
python3 tools/export_qnn_htp.py --mmproj models/mmproj-LFM2.5-VL-450m-F16.gguf --out build-qnn --htp-arch v79
./scripts/build_qnn_plugin.sh
```

> **Supported GGUF Quantizations**: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K` (`Q4_K_S` / `Q4_K_M`), `Q5_K`, `Q6_K`, **`IQ4_NL`** (`4.50 bpw`), and **`IQ4_XS`** (`4.25 bpw`) — including community `bartowski` / `unsloth` imatrix exports.

---

## 5. Production App Distribution Best Practices (Zero-Network SDK)

Do **not** bundle `.gguf` files directly inside your `.ipa` / `.apk`. Recommended production hosting options:
- **Apple iOS**: **Background Assets** / **On-Demand Resources (ODR)** (free App Store CDN hosting, background download right after install).
- **Android**: **Google Play Asset Delivery (PAD)** (free Play CDN delivery for up to 2GB+ on-demand asset packs).
- **Self-Hosted / Enterprise**: **Cloudflare R2** (zero egress fees), AWS S3, Aliyun OSS, or Tencent COS with SHA-256 verification before handing the local file path to `PocketEngine`. Both iOS and Android Showcase Apps also support **Zero-Copy External GGUF Linking** (`0` bytes duplicated when importing an already-downloaded `.gguf` on device storage).
