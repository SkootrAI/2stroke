# 2stroke Benchmarks

Cross-vendor measurements taken through `2stroke serve` (`/v1/chat/completions`, `temperature = 0`, `--prefix-cache=false`, default reasoning enabled). All throughput numbers are in `tok/s`. Hardware rows are ordered alphabetically (**AMD**, **Apple**, **NVIDIA**).

## Tested hardware

- **AMD Radeon AI PRO R9700** (`gfx1201`, 32 GB VRAM, 640 GB/s)
- **AMD Strix Halo iGPU** (`gfx1151`, 128 GB unified memory, 256 GB/s)
- **Apple M1 Ultra** (Metal, 64 GB unified memory, 800 GB/s)
- **NVIDIA DGX Spark** (`GB10`, `sm_121`, 128 GB unified memory, 273 GB/s)
- **NVIDIA RTX PRO 5000 Blackwell** (`sm_120`, 48 GB VRAM, 1,344 GB/s)
- **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB VRAM, 1,792 GB/s, 300W Max-Q)

---

## [Qwen4-35B-A3B-premix](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-premix) (Skootr Premix, `turbo4` KV)

Measured using the `1207` MTP premix weights (`e45bb952`).

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` (plain) | Decode `1s` (`--spec`) | Decode `4s / 8s` (agg) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `2,947 / 3,619 / 3,378` | `119.7` | `189.5-206.8` | `274.5 / 295.5` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,308 / 1,821 / 1,748` | `60.3` | `100.3-106.3` | `170.7 / 199.2` |
| **Apple M1 Ultra** (Metal) | `918 / 1,103 / 910` | `72.0` | `115.2-117.2` | `170.6 / 166.4` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`) | `3,372 / 4,747 / 4,803` | `72.7` | `123.7-125.1` | `209.6 / 300.5` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `14,397 / 26,012 / 28,314` | `277.3` | `384.7-391.6` | `675.6 / 887.2` |

### Long-context QSA sparse prefill (`Qwen4-35B-A3B-premix`)

Native Block-4 Sparse Attention (`TS_QWEN4_QSA=1`, default on CUDA and ROCm) vs dense prefill (`TS_QWEN4_QSA=0`), verified with 100% needle-in-a-haystack passkey recall at 16K, 32K, and 64K:

| Hardware | `pp4096` | `pp16384` (QSA OFF -> ON) | `pp32768` (QSA OFF -> ON) |
|---|---:|---:|---:|
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,748` | `1,541 -> 1,730` (+12.2%) | `1,322 -> 1,703` (+28.8%) |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`) | `4,803` | `4,298 -> 4,755` (+10.6%) | `3,657 -> 4,675` (+27.8%) |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `28,314` | `21,732 -> 25,764` (+18.5%) | `17,189 -> 23,978` (+39.5%) |

*At `pp65536` (64K context) with QSA enabled, prefill stays nearly flat at `22,896 tok/s` on RTX PRO 6000 Blackwell and `1,641 tok/s` on AMD Strix Halo (100% needle recall).*

---

## [Inkling-2-Mini-premix](https://huggingface.co/SkootrAI/Inkling-2-Mini-premix) (Skootr Premix, `turbo4` KV)

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` (plain) | Decode `1s` (`--spec`) | Decode `4s / 8s` (agg) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `3,553 / 4,083 / 4,233` | `106.6` | `97.6-107.7` | `253.5 / 350.3` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,347 / 1,698 / 1,630` | `43.0` | `39.2-44.4` | `101.4 / 125.3` |
| **Apple M1 Ultra** (Metal) | `602 / 682 / 641` | `45.6` | `39.1-49.9` | `85.2 / 108.3` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`) | `2,215 / 3,300 / 3,308` | `51.3` | `54.0-62.0` | `103.0 / 142.0` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `8,678 / 13,541 / 12,724` | `177.3` | `165.6-208.7` | `389.0 / 509.4` |

---

## [SenseNova-Loop-9B-premix](https://huggingface.co/SkootrAI/SenseNova-Loop-9B-premix) (Skootr Premix, `turbo4` KV)

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` (plain) | Decode `1s` (`--spec`) | Decode `4s / 8s` (agg) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `2,550 / 2,779 / 2,696` | `48.9` | `67.8-75.1` | `152.6 / 252.3` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,065 / 1,184 / 1,032` | `21.7` | `29.5-32.0` | `63.4 / 97.2` |
| **Apple M1 Ultra** (Metal) | `327 / 333 / 309` | `36.0` | `45.5-46.5` | `72.4 / 108.0` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`) | `2,973 / 3,997 / -` | `24.2` | `31.2-33.0` | `114.9 / 207.4` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `15,107 / 20,508 / 18,775` | `109.9` | `161.7-188.1` | `569.9 / 1,032.5` |

---

## [MiniCPM5-15B-A2.5B-premix](https://huggingface.co/SkootrAI/MiniCPM5-15B-A2.5B-premix) (Skootr Premix, `turbo4` KV)

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` (plain) | Decode `1s` (`--spec`) | Decode `4s / 8s` (agg) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `2,726 / 2,774 / 2,649` | `137.0` | `134.6-136.0` | `318.4 / 408.8` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,691 / 1,735 / 1,534` | `44.5` | `47.8-66.1` | `119.1 / 170.1` |
| **Apple M1 Ultra** (Metal) | `1,326 / 1,413 / 1,059` | `90.4` | `95.9-102.8` | `195.8 / 262.9` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `6,645 / 7,124 / 6,790` | `341.5` | `327.1-354.7` | `839.2 / 1,206.4` |

---

## [Nanbeige4.3-3B-premix](https://huggingface.co/SkootrAI/Nanbeige4.3-3B-premix) (Skootr Premix, `turbo4` KV)

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` (plain) | Decode `1s` (`--spec`) | Decode `4s / 8s` (agg) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `3,863 / 3,481 / 2,930` | `74.1` | `77.5-101.9` | `205.7 / 261.5` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,610 / 1,413 / 1,176` | `32.0` | `45.5-61.9` | `103.1 / 124.9` |
| **Apple M1 Ultra** (Metal) | `551 / 537 / 435` | `58.8` | `55.4-66.3` | `100.2 / 172.3` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `8,152 / 9,212 / 7,794` | `200.9` | `187.9-227.5` | `540.6 / 687.3` |

---

## Qwen3.8-27B (NVFP4, `turbo4` KV)

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` (plain) | Decode `1s` (`--spec`) | Decode `4s / 8s` (agg) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `1,563 / 1,548 / 1,325` | `29.2` | `48.4-48.6` | `89.3 / 148.3` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `547 / 553 / 390` | `11.9` | `19.9-20.2` | `36.5 / 64.2` |
| **Apple M1 Ultra** (Metal) | `169 / 175 / 164` | `24.5` | `29.8-33.2` | `44.7 / 62.5` |
| **NVIDIA RTX PRO 5000 Blackwell** (`sm_120`) | `7,759 / 10,044 / 9,833` | `-` | `105-124` | `379-390 / 635.5` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `8,289 / 10,215 / 10,053` | `74.1` | `160.3-162.4` | `281.8 / 521.7` |

---

## Qwen3-8B (NVFP4, `fp16` / `turbo4` KV)

| Hardware | KV Cache | Prefill (`512 / 2048 / 4096`) | Decode `1s` | Decode `4s / 8s` (agg) |
|---|---|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `fp16` | `5,763 / 6,168 / 5,519` | `95.0` | `297.7 / 556.0` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `fp16` | `2,307 / 2,325 / 2,121` | `39.9` | `115.1 / 187.5` |
| **Apple M1 Ultra** (Metal) | `turbo4` | `542 / 504 / 354` | `56.9` | `86.4 / 104.0` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `fp16` | `29,534 / 38,031 / 31,797` | `190.7` | `801.5 / 1,509.5` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `turbo4` | `28,203 / 35,230 / 27,130` | `188.3` | `791.4 / 1,531.7` |

---

## Qwen3-8B (BF16, `fp16` KV)

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` | Decode `4s / 8s` (agg) |
|---|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `5,993 / 6,086 / 5,589` | `36.0` | `140.5 / 256.9` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,706 / 1,611 / 1,562` | `13.1` | `52.0 / 64.2` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `13,148 / 13,685 / 13,902` | `89.8` | `306.4 / 547.0` |

---

## Qwen3-0.6B (BF16, `fp16` KV)

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` | Decode `4s / 8s` (agg) |
|---|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `33,966 / 35,507 / 27,959` | `296.7` | `1,043.1 / 1,861.1` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `15,869 / 13,437 / 10,720` | `158.0` | `582.3 / 493.9` |
| **Apple M1 Ultra** (Metal) | `5,244 / 3,930 / 1,771` | `136.0` | `387.5 / 551.2` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `23,456 / 78,069 / 69,707` | `672.7` | `2,051.0 / 2,810.2` |

---

## Two-hour soak stability (AMD R9700)

| Model | Requests | Private Host Memory (last hour) | GPU Memory (last hour) | Result |
|---|---:|---:|---:|---|
| Inkling 2 Mini | `5,755` (0 failed) | `0.0 MB/h` | `0.0 MB/h` | LEVEL |
| Qwen3-8B BF16 | `4,574` (0 failed) | `0.0 MB/h` | `0.0 MB/h` | LEVEL |
| Qwen3-8B NVFP4 | `7,453` (0 failed) | `1.1 MB/h` | `0.0 MB/h` | LEVEL |
| Qwen3-0.6B BF16 | `25,539` (0 failed) | `0.5 MB/h` | `0.0 MB/h` | LEVEL |
