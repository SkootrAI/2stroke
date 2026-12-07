# 2stroke Benchmarks

Cross-vendor measurements taken through `2stroke serve` (`/v1/chat/completions`, `temperature = 0`). Hardware rows are ordered alphabetically (**AMD**, **Apple**, **NVIDIA**).

## Tested hardware

- **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB VRAM, 640 GB/s)
- **AMD Strix Halo iGPU** (`gfx1151`, 128 GB unified memory, 256 GB/s)
- **Apple M1 Ultra** (Metal, 64 GB unified memory, 800 GB/s)
- **NVIDIA DGX Spark** (`GB10`, `sm_121`, 128 GB unified memory, 273 GB/s)
- **NVIDIA RTX PRO 5000 Blackwell** (`sm_120`, 48 GB VRAM, 1,344 GB/s)
- **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB VRAM, 1,792 GB/s)

---

## [Qwen4-35B-A3B-premix](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-premix) (Skootr Premix, `turbo4` KV)

Measured at `temperature = 0`, `turbo4` 4-bit KV cache, default reasoning enabled, `--prefix-cache=false`, using the `1207` MTP premix weights (`e45bb952`). RTX PRO 6000 Blackwell numbers measured on a 300W Max-Q card.

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) | Decode `4s` / `8s` (agg) |
|---|---:|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `2,947 tok/s` | `3,619 tok/s` | `119.7 tok/s` | `189.5 tok/s` (pk `206.8`) | `274.5 / 295.5` |
| **AMD Strix Halo iGPU** (`gfx1151`, unified) | `1,308 tok/s` | `1,821 tok/s` | `60.3 tok/s` | `100.3 tok/s` (pk `106.3`) | `170.7 / 199.2` |
| **Apple M1 Ultra** (Metal, 64 GB unified) | `918 tok/s` | `1,103 tok/s` | `72.0 tok/s` | `115.2 tok/s` (pk `117.2`) | `170.6 / 150.9` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`, 128 GB unified) | `3,372 tok/s` | `4,747 tok/s` | `72.7 tok/s` | `123.7 tok/s` (pk `125.1`) | `209.6 / 300.5` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `14,359 tok/s` | `25,122 tok/s` | `277.3 tok/s` | `384.7 tok/s` (pk `391.6`) | `675.6 / 887.2` |

### Long-context QSA sparse prefill (`Qwen4-35B-A3B-premix`)

Native Block-4 Sparse Attention (`TS_QWEN4_QSA=1`, default on CUDA and ROCm) vs dense prefill (`TS_QWEN4_QSA=0`), verified with 100% needle-in-a-haystack passkey recall at 16K, 32K, and 64K:

| Hardware | `pp4096` | `pp16384` (QSA OFF -> ON) | `pp32768` (QSA OFF -> ON) |
|---|---:|---:|---:|
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,748 tok/s` | `1,541 -> 1,730 tok/s` (+12.2%) | `1,322 -> 1,703 tok/s` (+28.8%) |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`) | `4,803 tok/s` | `4,298 -> 4,755 tok/s` (+10.6%) | `3,657 -> 4,675 tok/s` (+27.8%) |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `28,314 tok/s` | `21,732 -> 25,764 tok/s` (+18.5%) | `17,189 -> 23,978 tok/s` (+39.5%) |

*At `pp65536` (64K context) with QSA enabled, prefill stays nearly flat at `22,896 tok/s` on RTX PRO 6000 Blackwell and `1,641 tok/s` on AMD Strix Halo (100% needle recall).*

**Quality vs unquantized BF16 (`49,104` tokens across Code, Math, WikiText-2, UltraChat, `turbo4` KV):**
`KL = 0.0417`, `Top-1 = 93.51%`, `Top-5 = 99.76%`, `dPPL = +0.40%`.

---

## [Inkling-2-Mini-premix](https://huggingface.co/SkootrAI/Inkling-2-Mini-premix) (Skootr Premix, `turbo4` KV)

Prefill at 512 / 2048 / 4096 tokens, single-stream decode (code / prose), and 4- and 8-stream aggregate decode (`tok/s`).

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` (code / prose) | Decode `4s` (agg) | Decode `8s` (agg) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `3,493 / 3,974 / 4,151` | `97.1 / 107.7` | `253.5` | `301.2` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,311 / 1,503 / 1,567` | `39.2 / 44.4` | `101.4` | `116.1` |
| **Apple M1 Ultra** (Metal, no MTP) | `601 / 628 / 612` | `43.1 / 43.0` | `78.8` | `88.3` |
| **Apple M1 Ultra** (Metal, + MTP `k=2`) | `599 / 623 / 608` | `42.7 / 46.2` | `71.0` | `81.8` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`) | `2,215 / 3,300 / 3,308` | `62.0 / 54.0` (`51.3` plain) | `103.0` | `142.0` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `8,529 / 13,424 / 12,515` | `209.2 / 178.7` (`176.9` plain) | `389.0` | `509.4` |

---

## Qwen3.8-27B NVFP4 (`turbo4` KV)

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` (code / prose) | Decode `4s` (agg) | Decode `8s` (agg) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `1,436 / 1,424 / 1,193` | `33.9` | `95.0` | `169.6` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `544 / 525 / 480` | `13.4` | `39.5` | `68.9` |
| **Apple M1 Ultra** (Metal) | `153 / 159 / 138` | `17.9 / 17.9` | `28.5` | `33.2` |
| **NVIDIA RTX PRO 5000 Blackwell** (`sm_120`, + MTP) | `7,759 / 10,044 / 9,833` | `121-124 / 105-114` | `379-390` | `635.5` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, no MTP) | `6,299 / 11,635 / 11,737` | `65.2 / 65.2` | `255.3` | `472.5` |

---

## [SenseNova-Loop-9B-premix](https://huggingface.co/SkootrAI/SenseNova-Loop-9B-premix) (Skootr Premix, `turbo4` KV)

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) | Decode `4s` / `8s` (agg) |
|---|---:|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `1,894 tok/s` | `1,845 tok/s` | `43.1-46.8 tok/s` | `46.4-52.3 tok/s` | `-` |
| **AMD Strix Halo iGPU** (`gfx1151`, unified) | `889 tok/s` | `861 tok/s` | `19.4-21.1 tok/s` | `20.8-24.5 tok/s` | `-` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`, 128 GB unified) | `2,973 tok/s` | `3,997 tok/s` | `24.0-24.2 tok/s` | `31.2-33.0 tok/s` | `114.9 / 207.4` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `15,386 tok/s` | `19,577 tok/s` | `105.4-105.5 tok/s` | `150.3-155.4 tok/s` | `569.9 / 1,032.5` |

---

## Qwen3-8B NVFP4

| Hardware | KV Cache | Prefill (`512 / 2048 / 4096`) | Decode `1s` | Decode `4s` (agg) | Decode `8s` (agg) |
|---|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `fp16` | `5,763 / 6,168 / 5,519` | `95.0` | `297.7` | `556.0` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `fp16` | `2,307 / 2,325 / 2,121` | `39.9` | `115.1` | `187.5` |
| **Apple M1 Ultra** (Metal) | `turbo4` | `542 / 504 / 354` | `56.9` | `86.4` | `104.0` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `fp16` | `29,534 / 38,031 / 31,797` | `190.7` | `801.5` | `1,509.5` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `turbo4` | `28,203 / 35,230 / 27,130` | `188.3` | `791.4` | `1,531.7` |

## Qwen3-8B BF16 (`fp16` KV)

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` | Decode `4s` (agg) | Decode `8s` (agg) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `5,993 / 6,086 / 5,589` | `36.0` | `140.5` | `256.9` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,706 / 1,611 / 1,562` | `13.1` | `52.0` | `64.2` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `13,148 / 13,685 / 13,902` | `89.8` | `306.4` | `547.0` |

## Qwen3-0.6B BF16 (`fp16` KV)

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` | Decode `4s` (agg) | Decode `8s` (agg) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `33,966 / 35,507 / 27,959` | `296.7` | `1,043.1` | `1,861.1` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `15,869 / 13,437 / 10,720` | `158.0` | `582.3` | `493.9` |
| **Apple M1 Ultra** (Metal) | `5,244 / 3,930 / 1,771` | `136.0` | `387.5` | `551.2` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `23,456 / 78,069 / 69,707` | `672.7` | `2,051.0` | `2,810.2` |

## Two-hour soak stability (AMD R9700)

| Model | Requests | Private Host Memory (last hour) | GPU Memory (last hour) | Result |
|---|---:|---:|---:|---|
| Inkling 2 Mini | `5,755` (0 failed) | `0.0 MB/h` | `0.0 MB/h` | LEVEL |
| Qwen3-8B BF16 | `4,574` (0 failed) | `0.0 MB/h` | `0.0 MB/h` | LEVEL |
| Qwen3-8B NVFP4 | `7,453` (0 failed) | `1.1 MB/h` | `0.0 MB/h` | LEVEL |
| Qwen3-0.6B BF16 | `25,539` (0 failed) | `0.5 MB/h` | `0.0 MB/h` | LEVEL |
