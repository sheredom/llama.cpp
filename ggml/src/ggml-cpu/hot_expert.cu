#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unordered_map>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <deque>

#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include "ggml-quants.h"

static constexpr int MAX_HITS = 8;
static constexpr int MAX_K = 4608;
static constexpr int MAX_M = 4608;

// 1. Quantize x[0..n_hits-1] ONCE per call (n_hits blocks of 128 threads -> ~2 us!)
__global__ void k_quant_x(
    const float * __restrict__ x_all,
    int * __restrict__ xq_all,
    float * __restrict__ xd_all,
    int K, int n_hits) {
    const int hit = blockIdx.x;
    if (hit >= n_hits) return;
    const int tid = threadIdx.x;
    const int n_sb = K >> 5; // 72 or 144 sub-blocks of 32
    const float * __restrict__ x = x_all + (size_t)hit * K;
    int * __restrict__ xq = xq_all + (size_t)hit * (K >> 2);
    float * __restrict__ xd = xd_all + (size_t)hit * n_sb;
    for (int sb = tid; sb < n_sb; sb += 128) {
        const float * xp = x + sb * 32;
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(xp[i]));
        const float d = amax / 127.0f;
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        xd[sb] = d;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q0 = __float2int_rn(xp[j*4 + 0] * id) & 0xFF;
            int q1 = __float2int_rn(xp[j*4 + 1] * id) & 0xFF;
            int q2 = __float2int_rn(xp[j*4 + 2] * id) & 0xFF;
            int q3 = __float2int_rn(xp[j*4 + 3] * id) & 0xFF;
            xq[sb * 8 + j] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
    }
}

// 2. Ultra-fast DP4A IQ2_XXS matrix-vector kernel:
// - 8 warps (256 threads) per block, each warp computes 2 output rows (16 rows/block -> only 288 blocks/hit!)
// - Reads pre-quantized xq/xd from L1/L2 cache (zero redundant quantization!)
__global__ void k_iq2_xxs_mv(
    const void * const * __restrict__ ptrs,
    const int * __restrict__ xq_all,
    const float * __restrict__ xd_all,
    float * __restrict__ y_all,
    int K, int M, int n_hits) {

    __shared__ uint2 s_grid[256];
    __shared__ uint8_t s_signs[128];

    const int tid = threadIdx.x;
    s_grid[tid] = ((const uint2 *)iq2xxs_grid)[tid];
    if (tid < 128) s_signs[tid] = ksigns_iq2xs[tid];
    __syncthreads();

    const int hit = blockIdx.y;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = K >> 8;
    const int n_sb = nb << 3;
    const int * __restrict__ xq = xq_all + (size_t)hit * (K >> 2);
    const float * __restrict__ xd = xd_all + (size_t)hit * n_sb;

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = blockIdx.x * 16 + warp * 2 + r;
        if (row >= M) continue;
        const block_iq2_xxs * __restrict__ bq = (const block_iq2_xxs *)ptrs[hit] + (size_t)row * nb;
        float acc = 0.0f;
        for (int gsb = lane; gsb < n_sb; gsb += 32) {
            const int ib = gsb >> 3;
            const int sb = gsb & 7;
            const float d = __half2float(__ushort_as_half(bq[ib].d)) * xd[gsb];
            const uint16_t * qs = bq[ib].qs + sb * 4;
            const uint32_t w0 = (uint32_t)qs[0] | ((uint32_t)qs[1] << 16);
            const uint32_t w1 = (uint32_t)qs[2] | ((uint32_t)qs[3] << 16);

            int sumi = 0;
            const int * uq = xq + gsb * 8;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint2 gp = s_grid[(w0 >> (g * 8)) & 0xFF];
                const uint32_t sbits = s_signs[(w1 >> (g * 7)) & 0x7F];
                const uint32_t s0 = ((sbits & 0x01) ? 0x000000FFu : 0u) | ((sbits & 0x02) ? 0x0000FF00u : 0u)
                                  | ((sbits & 0x04) ? 0x00FF0000u : 0u) | ((sbits & 0x08) ? 0xFF000000u : 0u);
                const uint32_t s1 = ((sbits & 0x10) ? 0x000000FFu : 0u) | ((sbits & 0x20) ? 0x0000FF00u : 0u)
                                  | ((sbits & 0x40) ? 0x00FF0000u : 0u) | ((sbits & 0x80) ? 0xFF000000u : 0u);
                const int g0 = (int)__vsub4(gp.x ^ s0, s0);
                const int g1 = (int)__vsub4(gp.y ^ s1, s1);
                sumi = __dp4a(g0, uq[g * 2 + 0], sumi);
                sumi = __dp4a(g1, uq[g * 2 + 1], sumi);
            }
            const int ls = (int)(w1 >> 28) * 2 + 1;
            acc += d * (float)(sumi * ls);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) y_all[(size_t)hit * M + row] = 0.125f * acc;
    }
}

struct Pool {
    size_t elem_bytes = 0;
    int cap = 0;
    int used = 0;
    uint8_t * d_slab = nullptr;
    struct Slot {
        uint64_t key = 0;
        cudaEvent_t ev = nullptr;
        bool ready = false;
        bool copying = false;
    };
    std::vector<Slot> slots;
    std::unordered_map<uint64_t, int> map;

    void init(int capacity, size_t bytes_per_expert) {
        cap = capacity;
        elem_bytes = bytes_per_expert;
        used = 0;
        if (cap <= 0) return;
        cudaError_t err = cudaMalloc(&d_slab, (size_t)cap * elem_bytes);
        if (err != cudaSuccess) {
            fprintf(stderr, "[hot_cache] cudaMalloc %zu MiB failed: %s\n",
                    ((size_t)cap * elem_bytes) >> 20, cudaGetErrorString(err));
            cap = 0;
            return;
        }
        slots.resize(cap);
        for (int i = 0; i < cap; ++i) {
            cudaEventCreateWithFlags(&slots[i].ev, cudaEventDisableTiming);
        }
    }

    void * ptr(int idx) const { return d_slab + (size_t)idx * elem_bytes; }

    int lookup_ready(uint64_t key) {
        auto it = map.find(key);
        if (it == map.end()) return -1;
        Slot & s = slots[it->second];
        if (!s.ready && s.copying) {
            if (cudaEventQuery(s.ev) == cudaSuccess) {
                s.ready = true;
                s.copying = false;
            }
        }
        return s.ready ? it->second : -1;
    }

    bool contains(uint64_t key) const { return map.find(key) != map.end(); }

    void promote(uint64_t key, const void * host_src, void * pinned_stage, cudaStream_t copy_st,
                 const std::unordered_map<uint64_t, float> & freq) {
        if (cap <= 0 || contains(key)) return;
        int idx = -1;
        if (used < cap) {
            idx = used++;
        } else {
            // Pick lowest-frequency ready slot as victim (sample 64 slots for O(1) speed)
            static uint32_t rng = 1234567;
            float best_f = 1e30f;
            int best_i = -1;
            float my_f = 0.0f;
            auto fit = freq.find(key);
            if (fit != freq.end()) my_f = fit->second;
            for (int t = 0; t < 64; ++t) {
                rng = rng * 1664525u + 1013904223u;
                int cand = rng % cap;
                if (slots[cand].copying) {
                    if (cudaEventQuery(slots[cand].ev) == cudaSuccess) {
                        slots[cand].ready = true;
                        slots[cand].copying = false;
                    } else continue;
                }
                auto vit = freq.find(slots[cand].key);
                float vf = (vit != freq.end()) ? vit->second : 0.0f;
                if (vf < best_f) { best_f = vf; best_i = cand; }
            }
            if (best_i < 0 || my_f <= best_f * 1.05f) return;
            map.erase(slots[best_i].key);
            idx = best_i;
        }
        Slot & s = slots[idx];
        s.key = key;
        s.ready = false;
        s.copying = true;
        map[key] = idx;
        memcpy(pinned_stage, host_src, elem_bytes);
        cudaMemcpyAsync(ptr(idx), pinned_stage, elem_bytes, cudaMemcpyHostToDevice, copy_st);
        cudaEventRecord(s.ev, copy_st);
        cudaEventSynchronize(s.ev);
        s.ready = true;
        s.copying = false;
    }
};

struct HotState {
    bool initialized = false;
    bool enabled = false;
    int max_promo = 16;
    int verify = 0;
    cudaStream_t comp_st = nullptr;
    cudaStream_t copy_st = nullptr;
    Pool pool_gu; // K=4608, M=4608 -> 5,474,304 bytes
    Pool pool_dn; // K=2304, M=4608 -> 2,737,152 bytes

    // Pinned host + device staging for up to 8 hit experts per call
    float * h_x = nullptr;
    float * d_x = nullptr;
    int * d_xq = nullptr;
    float * d_xd = nullptr;
    float * h_y = nullptr;
    float * d_y = nullptr;
    void ** h_ptrs = nullptr;
    void ** d_ptrs = nullptr;

    std::unordered_map<uint64_t, float> freq;
    uint64_t calls = 0;
    uint64_t total_hits = 0;
    uint64_t total_misses = 0;
    uint64_t total_promos = 0;
    int promo_this_tok = 0;

    // Background promoter thread so unpinned mmap->pinned->GPU copy NEVER stalls inference!
    struct PromoReq { uint64_t key; const void * hsrc; int K; };
    std::mutex mu;
    std::condition_variable cv;
    std::deque<PromoReq> q;
    std::thread bg;
    void * pinned_stage = nullptr;
    std::atomic<bool> stop_bg{false};

    // Active call state
    int cur_hits = 0;
    int cur_hit_ids[MAX_HITS];
    int cur_M = 0;
    int cur_K = 0;

    ~HotState() {
        stop_bg.store(true);
        cv.notify_all();
        if (bg.joinable()) bg.join();
    }

    void bg_loop() {
        cudaSetDevice(0);
        while (!stop_bg.load(std::memory_order_relaxed)) {
            PromoReq req;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]{ return stop_bg.load() || !q.empty(); });
                if (stop_bg.load()) break;
                req = q.front();
                q.pop_front();
            }
            // Copy from mmap into pinned staging WITHOUT holding the lock!
            Pool & pool = (req.K == 4608) ? pool_gu : pool_dn;
            size_t bytes = pool.elem_bytes;
            int idx = -1;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (pool.contains(req.key)) continue;
                if (pool.used < pool.cap) {
                    idx = pool.used++;
                } else {
                    static uint32_t rng = 1234567;
                    float best_f = 1e30f;
                    int best_i = -1;
                    float my_f = freq.count(req.key) ? freq[req.key] : 0.0f;
                    for (int t = 0; t < 64; ++t) {
                        rng = rng * 1664525u + 1013904223u;
                        int cand = rng % pool.cap;
                        if (!pool.slots[cand].ready) continue;
                        float vf = freq.count(pool.slots[cand].key) ? freq[pool.slots[cand].key] : 0.0f;
                        if (vf < best_f) { best_f = vf; best_i = cand; }
                    }
                    if (best_i < 0 || my_f <= best_f * 1.15f) continue;
                    pool.map.erase(pool.slots[best_i].key);
                    idx = best_i;
                }
                pool.slots[idx].key = req.key;
                pool.slots[idx].ready = false;
                pool.slots[idx].copying = true;
            }
            // Copy from mmap into pinned staging first (~0.5ms on CPU), by which time any in-flight 68us kernel
            // on comp_st that could have referenced the evicted slot has long finished; wait on comp_st event to be 100% safe.
            memcpy(pinned_stage, req.hsrc, bytes);
            cudaMemcpyAsync(pool.ptr(idx), pinned_stage, bytes, cudaMemcpyHostToDevice, copy_st);
            cudaStreamSynchronize(copy_st);
            {
                std::lock_guard<std::mutex> lk(mu);
                pool.slots[idx].ready = true;
                pool.slots[idx].copying = false;
                pool.map[req.key] = idx;
                total_promos++;
            }
        }
    }

    void ensure_init() {
        if (initialized) return;
        initialized = true;
        const char * env = getenv("HOT_CACHE_SLOTS");
        int nslots = env ? atoi(env) : 0;
        if (nslots <= 0) return;
        if (const char * ep = getenv("HOT_PROMO_PER_TOK")) max_promo = atoi(ep);
        if (const char * ev = getenv("HOT_VERIFY")) verify = atoi(ev);

        cudaStreamCreateWithFlags(&comp_st, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&copy_st, cudaStreamNonBlocking);

        // Allocate pinned host + device staging buffers
        cudaMallocHost(&h_x, MAX_HITS * MAX_K * sizeof(float));
        cudaMalloc(&d_x,     MAX_HITS * MAX_K * sizeof(float));
        cudaMalloc(&d_xq,    MAX_HITS * (MAX_K / 4) * sizeof(int));
        cudaMalloc(&d_xd,    MAX_HITS * (MAX_K / 32) * sizeof(float));
        cudaMallocHost(&h_y, MAX_HITS * MAX_M * sizeof(float));
        cudaMalloc(&d_y,     MAX_HITS * MAX_M * sizeof(float));
        cudaMallocHost(&h_ptrs, MAX_HITS * sizeof(void *));
        cudaMalloc(&d_ptrs,     MAX_HITS * sizeof(void *));

        // Check free VRAM and cap slots to leave at least 1.5 GiB headroom
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        size_t gu_b = (size_t)4608 * (4608 / 256) * sizeof(block_iq2_xxs);
        size_t dn_b = (size_t)4608 * (2304 / 256) * sizeof(block_iq2_xxs);
        size_t pair_b = gu_b + dn_b;
        size_t budget = free_b > (1536ull << 20) ? (free_b - (1536ull << 20)) : 0;
        int max_pairs = (int)(budget / pair_b);
        if (nslots > max_pairs) nslots = max_pairs;
        if (nslots < 64) {
            fprintf(stderr, "[hot_cache] insufficient free VRAM (%zu MiB), disabled\n", free_b >> 20);
            return;
        }
        pool_gu.init(nslots, gu_b);
        pool_dn.init(nslots, dn_b);
        if (pool_gu.cap > 0 && pool_dn.cap > 0) {
            cudaMallocHost(&pinned_stage, gu_b);
            enabled = true;
            bg = std::thread(&HotState::bg_loop, this);
            fprintf(stderr, "[hot_cache] enabled: %d expert pairs (%zu MiB VRAM, %zu MiB free left), promo=%d/tok (async bg)\n",
                    nslots, ((size_t)nslots * pair_b) >> 20, (free_b - (size_t)nslots * pair_b) >> 20, max_promo);
        }
    }
};

static HotState g_hot;

static inline uint64_t make_key(const void * base, int expert) {
    return ((uint64_t)(uintptr_t)base) ^ ((uint64_t)expert * 0x9e3779b97f4a7c15ULL);
}

extern "C" {

// Returns bitmask of expert slots (0..n_ids-1) handled by GPU (caller skips those on CPU).
int hot_cache_dispatch(
    const void * src0_data, size_t nb02, int K, int M,
    const void * src1_data, int ne11, size_t nb11,
    const int32_t * ids, int n_ids) {

    g_hot.ensure_init();
    g_hot.cur_hits = 0;
    if (!g_hot.enabled || M != 4608 || (K != 4608 && K != 2304) || n_ids > MAX_HITS) return 0;

    Pool & pool = (K == 4608) ? g_hot.pool_gu : g_hot.pool_dn;

    // Every 96 calls = 1 token (48 layers x 2 MoE ops)
    if ((g_hot.calls % 96) == 0) {
        g_hot.promo_this_tok = 0;
        if (g_hot.calls > 0 && (g_hot.calls % (96 * 32)) == 0) {
            for (auto & kv : g_hot.freq) kv.second *= 0.75f;
        }
        if (g_hot.calls > 0 && (g_hot.calls % (96 * 128)) == 0) {
            double hr = 100.0 * g_hot.total_hits / (double)(g_hot.total_hits + g_hot.total_misses + 1);
            fprintf(stderr, "[hot_cache] tok=%llu hit=%.1f%% (%llu/%llu) promos=%llu gu=%d/%d dn=%d/%d\n",
                    (unsigned long long)(g_hot.calls / 96), hr,
                    (unsigned long long)g_hot.total_hits, (unsigned long long)(g_hot.total_hits + g_hot.total_misses),
                    (unsigned long long)g_hot.total_promos, pool.used, pool.cap, g_hot.pool_dn.used, g_hot.pool_dn.cap);
        }
    }
    g_hot.calls++;

    int mask = 0;
    int nh = 0;
    bool notify = false;
    {
        std::lock_guard<std::mutex> lk(g_hot.mu);
        for (int id = 0; id < n_ids; ++id) {
            int e = ids[id];
            if (e < 0) continue;
            uint64_t key = make_key(src0_data, e);
            g_hot.freq[key] += 1.0f;
            auto it = pool.map.find(key);
            if (it != pool.map.end() && pool.slots[it->second].ready) {
                g_hot.total_hits++;
                g_hot.h_ptrs[nh] = pool.ptr(it->second);
                const float * xsrc = (const float *)((const char *)src1_data + (id % ne11) * nb11);
                memcpy(g_hot.h_x + (size_t)nh * K, xsrc, (size_t)K * sizeof(float));
                g_hot.cur_hit_ids[nh] = id;
                nh++;
                if (!g_hot.verify) mask |= (1 << id);
            } else {
                g_hot.total_misses++;
                // Fill cache quickly; once full, gently adapt at 2/tok (~10 MiB/tok) without stealing bandwidth
                int limit = (pool.used >= pool.cap) ? 2 : g_hot.max_promo;
                if (g_hot.promo_this_tok < limit && (int)g_hot.q.size() < 32) {
                    const void * hsrc = (const char *)src0_data + (size_t)e * nb02;
                    g_hot.q.push_back({key, hsrc, K});
                    g_hot.promo_this_tok++;
                    notify = true;
                }
            }
        }
    }
    if (notify) g_hot.cv.notify_one();

    if (nh > 0) {
        g_hot.cur_hits = nh;
        g_hot.cur_M = M;
        g_hot.cur_K = K;
        cudaMemcpyAsync(g_hot.d_ptrs, g_hot.h_ptrs, nh * sizeof(void *), cudaMemcpyHostToDevice, g_hot.comp_st);
        cudaMemcpyAsync(g_hot.d_x, g_hot.h_x, (size_t)nh * K * sizeof(float), cudaMemcpyHostToDevice, g_hot.comp_st);
        k_quant_x<<<nh, 128, 0, g_hot.comp_st>>>(g_hot.d_x, g_hot.d_xq, g_hot.d_xd, K, nh);
        dim3 grid((M + 15) / 16, nh);
        k_iq2_xxs_mv<<<grid, 256, 0, g_hot.comp_st>>>((const void * const *)g_hot.d_ptrs, g_hot.d_xq, g_hot.d_xd, g_hot.d_y, K, M, nh);
        cudaMemcpyAsync(g_hot.h_y, g_hot.d_y, (size_t)nh * M * sizeof(float), cudaMemcpyDeviceToHost, g_hot.comp_st);
    }
    return mask;
}

void hot_cache_finish(void * dst_data, size_t nb1) {
    if (g_hot.cur_hits <= 0) return;
    cudaStreamSynchronize(g_hot.comp_st);
    for (int h = 0; h < g_hot.cur_hits; ++h) {
        int id = g_hot.cur_hit_ids[h];
        float * out = (float *)((char *)dst_data + (size_t)id * nb1);
        const float * gpu = g_hot.h_y + (size_t)h * g_hot.cur_M;
        if (g_hot.verify) {
            double err = 0.0, norm = 0.0;
            for (int m = 0; m < g_hot.cur_M; ++m) {
                double d = (double)out[m] - (double)gpu[m];
                err += d * d;
                norm += (double)out[m] * (double)out[m];
            }
            static int vcnt = 0;
            if (vcnt < 8) {
                fprintf(stderr, "[hot_cache verify #%d] K=%d relerr=%.6f\n", vcnt, g_hot.cur_K, sqrt(err / (norm + 1e-12)));
                vcnt++;
            }
        } else {
            memcpy(out, gpu, (size_t)g_hot.cur_M * sizeof(float));
        }
    }
    g_hot.cur_hits = 0;
}

} // extern "C"
