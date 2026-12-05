# 2stroke Benchmarks

Cross-vendor measurements taken through `2stroke serve` (`/v1/chat/completions`, `temperature = 0`). Hardware rows are ordered alphabetically (**AMD**, **Apple**, **NVIDIA**).

## Tested hardware

- **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB VRAM, 640 GB/s)
- **AMD Strix Halo iGPU** (`gfx1151`, 128 GB unified memory, 256 GB/s)
- **Apple M1 Ultra** (Metal, 64 GB unified memory, 800 GB/s)
- **NVIDIA RTX PRO 5000 Blackwell** (`sm_120`, 48 GB VRAM)
- **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB VRAM, 1,792 GB/s)

---

## [Qwen4-35B-A3B-premix](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-premix) (Skootr Premix, `turbo4` KV)

Measured at `temperature = 0`, `turbo4` 4-bit KV cache, default reasoning enabled, `--prefix-cache=false`. `pp512` and `pp2048` averaged across 3 unique-prefix runs at exact 512 and 2,048 prompt tokens.

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `2,644 tok/s` | `3,351 tok/s` | `79.1 tok/s` | `117.0 tok/s` |
| **AMD Strix Halo iGPU** (`gfx1151`, unified) | `1,307 tok/s` | `1,785 tok/s` | `46.5 tok/s` | `56.6 tok/s` |
| **Apple M1 Ultra** (Metal, 64 GB unified) | `740 tok/s` | `1,020 tok/s` | `59.1 tok/s` | `83.5 tok/s` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB) | `12,489 tok/s` | `20,230 tok/s` | `234.7 tok/s` | `307.5 tok/s` |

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
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `7,162 / 9,414 / 10,415` | `160.1 / 172.0` | `373.4` | `410.0` |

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

| Hardware | `pp512` Prefill | `pp2048` Prefill | Plain Decode (MTP off) | Speculative Decode (`--spec`) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB) | `1,894 tok/s` | `1,845 tok/s` | `43.1-46.8 tok/s` | `46.4-52.3 tok/s` |
| **AMD Strix Halo iGPU** (`gfx1151`, unified) | `889 tok/s` | `861 tok/s` | `19.4-21.1 tok/s` | `20.8-24.5 tok/s` |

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
