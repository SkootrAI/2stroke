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

## [NemoChonk-Nano-95B-A7B-Preview-premix](https://huggingface.co/SkootrAI/NemoChonk-Nano-95B-A7B-Preview-premix) (Skootr Premix, `turbo4` KV)

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` (plain) | Decode `1s` (`--spec`) | Decode `4s / 8s` (agg) |
|---|---:|---:|---:|---:|
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,512 / 1,831 / 1,786` | `45.5` | `54.3-57.9` | `131.1 / 193.9` |
| **Apple M1 Ultra** (Metal) | `537 / 521 / 512` | `64.3` | `56.5-66.2` | `152.4 / 218.0` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`) | `1,736 / 3,548 / 3,945` | `46.3` | `54.6-57.1` | `131.8 / 188.8` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `9,211 / 15,063 / 16,412` | `195.4` | `250.2-273.9` | `571.2 / 893.8` |

---

## [Qwen4-35B-A3B-Octane-4.0](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-Octane-4.0) (Skootr Octane Premix, `turbo4` KV)

Skootr Refinery Octane 4.0 build (`96.17%` QuantMark vs BF16).

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` (plain) | Decode `1s` (`--spec`) | Decode `4s / 8s` (agg) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `4,649 / 7,794 / 8,245` | `125.3` | `162.4-172.0` | `286.4 / 319.7` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,172 / 1,501 / 1,558` | `51.4` | `62.6-77.5` | `131.3 / 154.1` |
| **Apple M1 Ultra** (Metal) | `731 / 912 / 801` | `73.5` | `95.2-98.8` | `145.4 / 173.3` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`) | `3,596 / 4,805 / 5,210` | `65.9` | `80.8-96.0` | `160.6 / 223.4` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `10,724 / 18,748 / 19,428` | `229.8` | `253.8-327.0` | `467.6 / 533.7` |

### Long-context QSA sparse prefill (`Qwen4-35B-A3B-Octane-4.0`)

| Hardware | `pp4096` | `pp16384` (QSA) | `pp32768` (QSA) |
|---|---:|---:|---:|
| **NVIDIA DGX Spark** (`GB10`, `sm_121`) | `5,210` | `5,214` | `5,228` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `19,428` | `19,523` | `19,416` |

---

## [Qwen4-35B-A3B-premix](https://huggingface.co/SkootrAI/Qwen4-35B-A3B-premix) (Skootr Premix, `turbo4` KV)

Measured using the `1207` MTP premix weights (`e45bb952`).

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` (plain) | Decode `1s` (`--spec`) | Decode `4s / 8s` (agg) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `2,795 / 4,054 / 4,070` | `136.5` | `160.1-231.1` | `274.5 / 295.5` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,311 / 1,983 / 3,181` | `67.8` | `80.5-112.1` | `170.7 / 199.2` |
| **Apple M1 Ultra** (Metal) | `799 / 895 / 968` | `90.9` | `136.8-150.2` | `170.6 / 166.4` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`) | `3,587 / 5,061 / 5,100` | `75.7` | `100.9-128.9` | `209.6 / 300.5` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `14,093 / 24,689 / 28,777` | `330.3` | `418.6-526.8` | `675.6 / 887.2` |

### Long-context QSA sparse prefill (`Qwen4-35B-A3B-premix`)

Native Block-4 Sparse Attention (`TS_QWEN4_QSA=1`, default on CUDA and ROCm), verified with 100% needle-in-a-haystack passkey recall at 16K, 32K, and 64K:

| Hardware | `pp4096` | `pp16384` (QSA) | `pp32768` (QSA) |
|---|---:|---:|---:|
| **AMD Strix Halo iGPU** (`gfx1151`) | `3,181` | `3,264` | `3,284` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`) | `5,100` | `5,225` | `5,245` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `28,777` | `28,484` | `28,206` |

*At `pp65536` (64K context) with QSA enabled, prefill stays nearly flat at `22,896 tok/s` on RTX PRO 6000 Blackwell and `1,641 tok/s` on AMD Strix Halo (100% needle recall).*

---

## [Inkling-2-Mini-premix](https://huggingface.co/SkootrAI/Inkling-2-Mini-premix) (Skootr Premix, `turbo4` KV)

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` (plain) | Decode `1s` (`--spec`) | Decode `4s / 8s` (agg) |
|---|---:|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `3,580 / 4,528 / 4,627` | `113.4` | `111.3-111.7` | `275.1 / 409.4` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,341 / 1,718 / 1,707` | `45.5` | `44.7-44.7` | `98.1 / 169.1` |
| **Apple M1 Ultra** (Metal) | `613 / 657 / 626` | `47.9` | `50.8-51.1` | `100.9 / 134.7` |
| **NVIDIA DGX Spark** (`GB10`, `sm_121`) | `2,397 / 3,257 / 3,369` | `51.7` | `49.8-50.7` | `122.8 / 188.7` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `9,130 / 13,830 / 13,595` | `184.2` | `180.6-181.1` | `411.4 / 574.7` |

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
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `2,726 / 2,793 / 2,649` | `139.3` | `134.6-136.0` | `318.4 / 408.8` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `1,691 / 1,784 / 1,534` | `46.7` | `47.8-66.1` | `119.1 / 170.1` |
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

## Qwen3-0.6B (BF16, `fp16` KV)

| Hardware | Prefill (`512 / 2048 / 4096`) | Decode `1s` | Decode `4s / 8s` (agg) |
|---|---:|---:|---:|
| **AMD Radeon AI PRO R9700** (`gfx1201`) | `33,966 / 35,507 / 27,959` | `296.7` | `1,043.1 / 1,861.1` |
| **AMD Strix Halo iGPU** (`gfx1151`) | `15,869 / 13,437 / 10,720` | `158.0` | `582.3 / 493.9` |
| **Apple M1 Ultra** (Metal) | `5,244 / 3,930 / 1,771` | `136.0` | `387.5 / 551.2` |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | `23,456 / 78,069 / 69,707` | `672.7` | `2,051.0 / 2,810.2` |

---

## Cached continuation benchmark

Run the same two-turn request with `TS_QWEN4_QSA_CONTINUOUS=0` and `1`, restarting the server between settings. Keep the model, speculation flags, KV format and context limit fixed. Start the server in one terminal and run the benchmark in another.

```sh
TS_QWEN4_QSA_CONTINUOUS=1 2stroke serve Qwen4-35B-A3B-premix --served-model-name=bench --kv-dtype=turbo4 --max-context=40960 --prefix-cache-headroom=8192 --port=8080
python3 tools/bench_continuation.py --model bench
```

The first turn feeds 32,768 tokens and generates 2,048. The next turn appends 4,096 tokens and requests one output token. Normally it reuses 34,815 cached tokens and processes 4,097 because the last sampled token still needs to enter KV. If a speculative round already fed that last delivered token, it reuses 34,816 and processes 4,096. A cache miss or a change in token count during text replay fails the run.

Compare total time for both turns (`ttft_s + decode_s + continuation_s`). Continuous indexing adds decode work that may outweigh the prefill savings. The synthetic repeated text can favor speculative decoding, so also check representative prompts before changing defaults.

---

## Two-hour soak stability (AMD R9700)

| Model | Requests | Private Host Memory (last hour) | GPU Memory (last hour) | Result |
|---|---:|---:|---:|---|
| Inkling 2 Mini | `5,755` (0 failed) | `0.0 MB/h` | `0.0 MB/h` | LEVEL |
| Qwen3-8B BF16 | `4,574` (0 failed) | `0.0 MB/h` | `0.0 MB/h` | LEVEL |
| Qwen3-8B NVFP4 | `7,453` (0 failed) | `1.1 MB/h` | `0.0 MB/h` | LEVEL |
| Qwen3-0.6B BF16 | `25,539` (0 failed) | `0.5 MB/h` | `0.0 MB/h` | LEVEL |
