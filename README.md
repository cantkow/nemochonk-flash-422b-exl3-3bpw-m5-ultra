# Mistral 5 Flash (`NemoChonk-Flash-422B-A24B` EXL3 3.0 bpw Dead-Neuron-Pruned, 1M Context + Vision) on Apple M5 Ultra

**[Live Telemetry Dossier (`20261222-023114-quick`)](https://recipes.c21r.com/target/nemochonk-flash-422b-exl3-3bpw-pruned-m5/20261222-023114-quick/)** | **[5-Demo WebGL2 Gallery (`20261222-024254-demo`)](https://recipes.c21r.com/target/nemochonk-flash-422b-exl3-3bpw-pruned-m5/20261222-024254-demo/)** | **[Recipe Hub Page](https://recipes.c21r.com/recipe/nemochonk-flash-422b-exl3-3bpw-m5-ultra/)** | **[10-Question Logic Gate](https://recipes.c21r.com/logic/nemochonk-flash-422b-exl3-3bpw-pruned-m5/)** | **[HuggingFace Weights (`138.20 GiB`)](https://huggingface.co/BobClawblaw/NemoChonk-Flash-422B-A24B-EXL3-3bpw-Pruned)** | **[TensorFold PR #3](https://github.com/cantkow/TensorFold/pull/3)**

Run the full **422B-parameter (24B active) Mistral 5 Flash** model natively on **Apple Silicon (192–512 GB unified memory)** via **TensorFold Metal 4 NAX** ([`cantkow/TensorFold`](https://github.com/cantkow/TensorFold) `feat/nemochonk-flash-422b-turbo`, commit `b3d747e9ee`) in **`138.20 GiB`** on disk — **`42.31 GiB` smaller** than [4.0 bpw (`180.51 GiB`)](https://github.com/cantkow/nemochonk-flash-422b-exl3-m5-ultra) and **`~103 GiB` smaller** than upstream MXFP4 (`~241 GiB`).

Verified on an **Apple M5 Ultra (512 GB)** with **100% PASS across every `recipe-harness --plan quick` check**: **`43.4s` cold load**, **`52.3 tok/s` plain / `96.5 tok/s` Tree-MTP drafted** (`112.1` structured, `109.1` code, **`4/4` EXACT** greedy parity), **cold prefill up to `1,919.0 tok/s` (`35K` in `18.24s`)**, **`34 ms` warm TTFT**, **`10/10` logic Thinking Off & `10/10` Thinking On**, **`49/50 (98.0%)` GSM8K** (`92.2 tok/s`), **`48/57 (84.2%)` MMLU**, **`6/6` Pixtral vision**, **`16.2s` Hermes agentic (`1,562 tok/s` Turn 1)**, and **`6/10` first-shot clean (`9/10` rendered)** across the 5-scene live WebGL2 GPU Demo Suite.

> **3.0 bpw vs 4.0 bpw on Mac Studio:** On **512 GB M5 Ultra**, [4.0 bpw](https://github.com/cantkow/nemochonk-flash-422b-exl3-m5-ultra) remains faster for speculative decode (`120.5 tok/s` vs `96.5 tok/s`) because nibble-aligned `K2=8` unpacks faster than cross-word `K2=6` during wide Tree-MTP verification. **3.0 bpw** matches or beats 4.0 bpw on plain decode (`52.3` vs `51.1 tok/s`), prefill (`1,919` vs `1,912 tok/s`), Hermes agentic (`16.2s` vs `17.0s`), and quality (`10/10` logic off+on, `49/50` GSM8K, `48/57` MMLU), while saving **`42.3 GiB`** of unified memory (opening the door to **192–256 GB Macs**).

## At a Glance (`20261222-023114-quick` + `20261222-024254-demo` on 1x Apple M5 Ultra 512 GB)

| Metric | Verified Result | Details |
|---|---:|---|
| **Checkpoint & Pinned SHA** | **`138.20 GiB`** | [`BobClawblaw/NemoChonk-Flash-422B-A24B-EXL3-3bpw-Pruned`](https://huggingface.co/BobClawblaw/NemoChonk-Flash-422B-A24B-EXL3-3bpw-Pruned) @ `44e98af3` (`22.14M` dead neurons pruned) |
| **Engine & Binary SHA-256** | **`b3d747e9ee`** | [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold) (`feat/nemochonk-flash-422b-turbo`), binary `3c235f5e517f...a855de9` |
| **Cold Load / Memory** | **`43.4s`** | Full `1,048,576` context + `32 GiB` prompt cache; `0 MiB` swap (`96%` idle system free) |
| **Speculative Decode (avg / peak)** | **`96.5 tok/s`** (`112.1` structured, `109.1` code) | **`1.85x`** vs `52.3 tok/s` plain; **`4/4` EXACT** greedy parity (`3.56 tok/rnd`, `35%` accept, `36.9 ms/rnd`) |
| **Cold Prefill (`4.4K` / `8.8K` / `17.5K` / `35.0K`)** | **`1,622 / 1,808 / 1,905 / 1,919 tok/s`** | `35.0K` prompt completes in `18.24s` (`6144`-row chunks, Metal 4 NAX `K2=6` deq + fused FP16 GEMM) |
| **Short-Prompt TTFT (`warm` / `hello` / `cold`)** | **`34 ms` / `36 ms` / `1,486 ms`** | `hello-thinking`: `136 ms` (`749 ms` to content) |
| **Hermes Multi-Turn Agentic** | **PASS (`16.2s`)** | `6` replies, `4/4` modules read, `0` repeat reads, `turn1 11.7K @ 1,562.0 tok/s`, `88.3%` warm cache (`1.55s` avg TTFT) |
| **Logic Gate (Thinking Off / On)** | **`10/10` / `10/10`** | Off: `82.9 tok/s` (`0` cut); On: `76.1 tok/s` (`0` leaks, `0` cut) |
| **GSM8K-50 / MMLU-57 (Thinking Off)** | **`49/50 (98.0%)` / `48/57 (84.2%)`** | GSM8K `92.2 tok/s` (`133s`, `0` errors); MMLU `70.2 tok/s` (`70s`, `0` errors) |
| **Built-in Vision (`Pixtral 30L`)** | **`6/6 (100.0%)`** | `13.9 tok/s`, `4.9s` total; HTTPS URLs `200`, loopback/HTTP blocked (`400`) |
| **Structured (`xgrammar`) / Tools / Sampling** | **`18/18` / `5/5` / `9/9`** | `drafted == plain 12/12`; invalid regex rejected with `400`; `9/9` deterministic seeded replies |
| **5-Demo WebGL2 GPU Suite** | **`6/10` clean (`4/5` Thinking On)** | `9/10` rendered cleanly (`0px` z-fighting, `0` coplanar, avg `78 tok/s`, [Gallery](https://recipes.c21r.com/target/nemochonk-flash-422b-exl3-3bpw-pruned-m5/20261222-024254-demo/)) |

## Quick Start

### 1. Download Pinned 3.0 bpw Pruned Weights (`138.20 GiB`)

```bash
hf download BobClawblaw/NemoChonk-Flash-422B-A24B-EXL3-3bpw-Pruned \
  --revision 44e98af3e736a505373c5872e6efb1d3a52e1ec8 \
  --local-dir ~/models/NemoChonk.2026.Flash.422BA24B.EXL3-3bpw-Pruned
```

### 2. Build TensorFold Native Metal 4 (`Zig 0.17.0`, macOS Metal 4)

```bash
git clone --branch feat/nemochonk-flash-422b-turbo --single-branch \
  https://github.com/cantkow/TensorFold.git ~/github/TensorFold
cd ~/github/TensorFold
git checkout b3d747e9ee
zig build native -Doptimize=ReleaseFast
```

### 3. Serve on `0.0.0.0:8888`

```bash
git clone https://github.com/cantkow/nemochonk-flash-422b-exl3-3bpw-m5-ultra.git
cd nemochonk-flash-422b-exl3-3bpw-m5-ultra
TENSORFOLD_API_KEY="apikey" ./serve_target.sh up 8888
./serve_target.sh status 8888
```

> **Note on macOS QoS / `BG_NICE`:** [serve_target.sh](serve_target.sh) sets `setopt NO_BG_NICE` so background launches keep `NI = 0` and full M5 Ultra Metal GPU clocks. For always-on boot serving, see [launchd/com.tensorfold.nemochonk-flash-exl3-3bpw.daemon.example.plist](launchd/com.tensorfold.nemochonk-flash-exl3-3bpw.daemon.example.plist).

### 4. Query the Server (OpenAI-Compatible API)

```bash
curl -sS http://127.0.0.1:8888/v1/chat/completions \
  -H "Authorization: Bearer apikey" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "NemoChonk.2026.Flash.422BA24B.EXL3-3bpw-Pruned",
    "messages": [{"role": "user", "content": "Explain how DSA sparse attention scales to 1M tokens in 3 bullets."}],
    "max_tokens": 512
  }'
```

## 3.0 bpw vs 4.0 bpw Comparison on Apple M5 Ultra

| Metric | 4.0 bpw Pruned ([`d60a87cd65`](https://github.com/cantkow/nemochonk-flash-422b-exl3-m5-ultra)) | **3.0 bpw Pruned (`b3d747e9ee`)** | Delta |
|---|---:|---:|---|
| **Disk Size** | `180.51 GiB` | **`138.20 GiB`** | **`-42.31 GiB` (`-23.4%`)** |
| **Cold Load Time** | `49.0s` | **`43.4s`** | **`-11.4%`** |
| **Plain Decode (avg)** | `51.1 tok/s` | **`52.3 tok/s`** | **`+2.3%`** |
| **Speculative Decode (avg)** | **`120.5 tok/s`** (`2.36x`) | `96.5 tok/s` (`1.85x`) | `-19.9%` (`K2=6` verify ALU) |
| **Cold Prefill (`35K`)** | `1,912.3 tok/s` (`18.30s`) | **`1,919.0 tok/s`** (`18.24s`) | `+0.4%` |
| **Hermes Agentic (`agentic-hermes`)** | PASS (`17.0s`, `1,543 tok/s` T1) | **PASS (`16.2s`, `1,562 tok/s` T1)** | **`-4.7%` wall time** |
| **Logic Gate (Off / On)** | `9/10` / `10/10` | **`10/10` / `10/10`** | **`+1` Thinking Off** |
| **GSM8K / MMLU (Thinking Off)** | `49/50` (`91.5`) / `45/57` (`74.6`) | **`49/50` (`92.2`) / `48/57` (`70.2`)** | **`+3` MMLU** |

## Detailed Benchmark Tables

### Speculative Decoding (`20261222-023114-quick`)

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Greedy Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | **73.2** | 52.2 | **1.40x** | 0.07s | **EXACT** (`fbc433ddf153`) |
| `code` | **109.1** | 52.4 | **2.08x** | 0.07s | **EXACT** (`a53d8a1f9979`) |
| `structured` | **112.1** | 52.3 | **2.14x** | 0.21s | **EXACT** (`c338c85cb602`) |
| `list` | **91.5** | 52.2 | **1.75x** | 0.20s | **EXACT** (`f088aee9c809`) |
| **Average** | **96.5** | **52.3** | **1.85x** | — | **`4/4` EXACT** (`3.56 tok/rnd`, `35%` accept) |

### 5-Demo WebGL2 GPU Demo Suite (`20261222-024254-demo`)

Live headless Chrome WebGL2 render audit across 5 procedural GPU shader scenes (`--mode both`, Thinking Off + Thinking On):

| Scene | Thinking Off (Direct) | Thinking On (`effort=high`) | Notes |
|---|---|---|---|
| `black-hole-lensing` | **PASS** (`9,779 tok @ 79.5 tok/s`) | **PASS** (`41,356 tok @ 73.2 tok/s`) | `2/2` clean, `0px` z-fighting |
| `fractal-golden-cathedral` | FAIL (`min_orbit_delta=0.0`, rendered) | **PASS** (`43,567 tok @ 72.5 tok/s`) | `1/2` clean, `2/2` rendered |
| `gpu-curl-particles` | FAIL (shader compile error) | **PASS** (`47,145 tok @ 59.1 tok/s`) | `1/2` clean |
| `chrome-glass-kinetics` | FAIL (repaired attempt 2/2, `169.1 tok/s`) | FAIL (`min_orbit_delta=0.0`, rendered) | `0/2` first-shot, `2/2` rendered |
| `navier-stokes-cymatics` | **PASS** (`15,218 tok @ 79.4 tok/s`) | **PASS** (`47,512 tok @ 61.0 tok/s`) | `2/2` clean, `0px` z-fighting |
| **Total** | **2/5 clean (4/5 rendered)** | **4/5 clean (5/5 rendered)** | **6/10 clean, 9/10 rendered** |

### 3-Scene 3D Voxel Suite (`terraced-aqueduct-glasshouse`, `sunken-coral-metro`, `second-voxelity-94`)

Live headless Chrome WebGL2 turntable + z-fighting audit (`--mode both`, Thinking Off + Thinking On):

| Scene | Thinking Off (Direct) | Thinking On (`effort=high`) | Live Gallery |
|---|---|---|---|
| `terraced-aqueduct-glasshouse` | FAIL (`84.6 tok/s`, `0px` zfight, `56` coplanar) | FAIL (`72.2 tok/s`, `1` dup voxel, `2300px` zfight) | [`20261222-055216-voxel`](https://recipes.c21r.com/target/nemochonk-flash-422b-exl3-3bpw-pruned-m5/20261222-055216-voxel/) |
| `sunken-coral-metro` | FAIL (repaired att. 2, `75.4 tok/s`, `20px` zfight) | **PASS** (`45,843 tok @ 57.5 tok/s`, `0px` zfight, `0` cop) | [`20261222-060516-voxel`](https://recipes.c21r.com/target/nemochonk-flash-422b-exl3-3bpw-pruned-m5/20261222-060516-voxel/) |
| `second-voxelity-94` | FAIL (repaired att. 2, `132.8 tok/s`, `0px` zfight) | FAIL (repaired att. 3, `85.1 tok/s`, `0px` zfight) | [`20261222-062350-voxel`](https://recipes.c21r.com/target/nemochonk-flash-422b-exl3-3bpw-pruned-m5/20261222-062350-voxel/) |
| **Total** | **0/3 clean (3/3 rendered)** | **1/3 clean (3/3 rendered)** | **6/6 rendered** |

## License

- Recipe scripts and configuration: **MIT** ([LICENSE](LICENSE)).
- Model weights: **Mistral 5 Ecosystem Open-Weight License** (derived from `mistralai/NemoChonk-Flash-422B-A24B-Preview`).
