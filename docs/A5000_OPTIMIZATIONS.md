# RTX A5000 (SM 8.6) & Threadripper PRO Optimizations

All custom kernels and caches are **opt-in via environment variables** (default disabled; zero behavior change when unset).

## 1. Muse Glimmer 1.5 — Native INT4 Tensor Core GEMM & Fused SwiGLU
- Files: `ggml/src/ggml-cuda/glim.cuh`, `ggml/src/ggml-cuda/glim_hook.cuh`, hooked in `mm.cu` & `fusion.cu`.
- Exploits uniform per-block scales in `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` with Ampere `mma.sync.aligned.m16n8k32.row.col.s32.u4.s4.s32`.
- Env vars:
  - `GLIM_TEST=0` (W4A4 native INT4), `GLIM_TEST=1` (W4A8 INT8 MMA), `GLIM_TEST=2` (W4A8 decomposed INT4 MMA)
  - `GLIM_FUSE=1` (fused SwiGLU up+gate)
  - `GLIM_CACHE_MB=<MiB>` (optional persistent GPU prepacked weight cache, single-model process only)
- Measured on RTX A5000 (4K PP): `1,164` → **`2,250 tok/s`** (+93%); 256K code gen with DFlash 7: `15.2` → **`66.9 tok/s`**.

## 2. Inkling 2 Mini (`Q4_1`) — Native INT4 Routed MoE Kernel
- File: `ggml/src/ggml-cuda/route.cuh`, hooked in `mm.cu` (`ggml_cuda_mul_mat_id`).
- Env var: `INK_TEST=1|2|3` (tile shapes for `K=2304`/`1152`, `M=2304`, `E=128` `Q4_1` experts).
- Measured on RTX A5000 (`Bartowski/Inkling-2-Mini-Q4_1`, 4K PP): `2,000` → **`2,499 tok/s`** (`-ub 2048`).

## 3. Inkling 2 Small (594B `IQ2_XXS`) — Dynamic Hot-Expert VRAM Cache
- File: `ggml/src/ggml-cpu/hot_expert.cu`, hooked in `ggml/src/ggml-cpu/ggml-cpu.c` (`ggml_compute_forward_mul_mat_id`).
- Caches hottest `(layer, expert)` `IQ2_XXS` pairs across all 48 layers in spare GPU VRAM using an async background promoter thread (`mmap` → pinned staging → `copy_st`) and a shared-memory LUT + `__dp4a` CUDA kernel (`k_iq2_xxs_mv`, `67.7 µs` median) running in parallel with CPU misses.
- Env vars:
  - `HOT_CACHE_SLOTS=<N>` (max expert pairs; auto-clamped to leave 1.5 GiB free VRAM)
  - `HOT_PROMO_PER_TOK=<N>` (initial fill rate; throttles to `2/tok` once full)
  - `HOT_VERIFY=1` (optional numerical cross-check against CPU `ggml_vec_dot_iq2_xxs_q8_K`)
- Measured on Threadripper PRO 5995WX (8-ch DDR4-3200, NPS1, 2.4 GHz cap) + RTX A5000:
  - Live server TG: `22.3` → **`24.97 tok/s`** (8K, 1,727 slots) / **`24.37 tok/s`** (256K, 804 slots).
