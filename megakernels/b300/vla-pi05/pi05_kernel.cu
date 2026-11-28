// pi0.5 action_chunk step (10 Euler steps of the Gemma-300M action expert) as one
// persistent cooperative kernel. Phases are separated by grid barriers.
//
// Phase layout (G = grid blocks, 256 threads each, 1 block per SM):
//   init:  counters, x = noise, sinusoidal time embedding (FP64)       | sync
//   time_in GEMV (10 RHS)                                              | sync
//   time_out GEMV (10 RHS)                                             | sync
//   37 adaRMS modulation GEMVs (10 RHS) + action_in for step 0         | sync
//   per step, per layer:
//     QKV  (adaRMS fused into the activation load, RoPE in epilogue)   | sync
//     attention (flash-decode split over keys, last block combines)    | sync
//     o_proj (K split in 2, last block does the gated residual)        | sync
//     gate/up (adaRMS fused, gelu_tanh*up epilogue)                     | sync
//     down (K split in 4, last block does the gated residual)          | sync
//   per step: final adaRMS + action_out + Euler + next action_in       | sync
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cstdint>

namespace cg = cooperative_groups;
typedef __nv_bfloat16 bf16;

constexpr int T = 50;        // horizon (suffix tokens)
constexpr int WD = 1024;     // expert hidden
constexpr int NQ = 2048;     // q heads * head_dim
constexpr int HD = 256;      // head dim
constexpr int INTER = 4096;  // expert intermediate
constexpr int AD = 32;       // action dim
constexpr int NL = 18;       // layers
constexpr int NS = 10;       // denoise steps
constexpr int NP = 968;      // prefix tokens
constexpr int NK = NP + T;   // keys per layer
constexpr int NT = 256;      // threads per block
constexpr int NW = NT / 32;  // warps per block
constexpr int ACT_LD = 1056; // smem activation row stride (bf16), 2112 B = 64 mod 128
constexpr int VLD = 264;     // smem V row stride (bf16), 528 B = 16 mod 128
constexpr int MODW = 3 * WD; // scale | shift | gate
constexpr int NNORM = 2 * NL + 1;
constexpr int ATT_RT = 2;              // attention m-tiles (16 rows) per row group
constexpr int ATT_G = (T * 8 / 16 + ATT_RT - 1) / ATT_RT;  // 13 row groups
constexpr int ATT_CHUNKS = 11;         // key chunks (<= 96 keys) per row group
// CNT_DOWN: per down tile, monotonic within a launch (4 arrivals per layer).
// CNT_TOK: per token, x exchange of final_phase (np arrivals per step); CNT_TSS: per token,
// action_in sum-of-squares parts (np arrivals per round); CNT_SSP: [T][3] float partial sums
// (not counters, not zeroed).
constexpr int CNT_GEMM = 0, CNT_ATT = 64, CNT_DOWN = 128, CNT_TOK = 192, CNT_TSS = 256,
              CNT_TOTAL = 320, CNT_SSP = 320, CNT_WORDS = CNT_SSP + 3 * T;

// Activation slab rows: 50 tokens + row 50 = bf16(shift) of the adaRMS (QKV and gate/up).
constexpr int ACT_ROWS = T + 1;
constexpr int SMEM_GEMM = ACT_ROWS * ACT_LD * 2 + NW * 16 * 56 * 4;
constexpr int SMEM_ATT = (2 * 96 + 32) * VLD * 2 + 32 * 104 * 2 + 2 * NW * 32 * 4;  // K, V, q, P, row stats
constexpr int SMEM_GEMV = NS * WD * 4;
constexpr int SMEM_PHASE = SMEM_GEMM > SMEM_ATT ? (SMEM_GEMM > SMEM_GEMV ? SMEM_GEMM : SMEM_GEMV)
                                                 : (SMEM_ATT > SMEM_GEMV ? SMEM_ATT : SMEM_GEMV);
// Weight ring: RS slots of 8 rows x 1024 k (16 KB) behind every phase's scratch. A slot is
// filled by cp.async.bulk (one copy, or one per row for down) and completes on its own mbarrier. The
// block's weight schedule for gate/up and down over the whole call is static, so the last
// warp refills a slot as soon as it is released and the stream runs ahead across grid barriers,
// attention and the other phases.
constexpr int RS = 5;
constexpr int SLOT_BYTES = 16 * 1024;
constexpr int RING_OFF = (SMEM_PHASE + 127) / 128 * 128;
constexpr int SMEM_BYTES = RING_OFF + RS * SLOT_BYTES;
constexpr int SMEM_ALLOC = SMEM_BYTES + 1024;  // + alignment slack of the dynamic base

#ifdef PI05_PROF
__device__ unsigned long long g_prof[2048];
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define SUBG(i) do { if (blockIdx.x == 0 && threadIdx.x == 0 && step == 1 && layer == 1) g_prof[1600 + MODE * 16 + (i)] = gtimer(); } while (0)
#define SUBA(i) do { if (blockIdx.x == 0 && threadIdx.x == 0 && layer == 1) g_prof[1700 + (i)] = gtimer(); } while (0)
#else
#define SUBG(i) do {} while (0)
#define SUBA(i) do {} while (0)
#endif
struct Params {
  const float *noise, *ain_w, *ain_b, *tin_w, *tin_b, *tout_w, *tout_b, *aout_w, *aout_b;
  const bf16 *wq, *wk, *wv, *wo, *wg, *wu, *wd;
  const float *an_w, *an_b, *fn_w, *fn_b, *final_w, *final_b;
  const bf16 *prefix_k, *prefix_v;
  const uint8_t *mask;
  const float *inv_freq;
  float *out;
  // scratch
  float *emb, *cond1, *cond, *mod, *h;
  bf16 *q, *ks, *vs, *attn_out, *gated;
  float *apart, *aml, *gpart;
  int *cnt;
  float *ss;  // [2][64] per-token sum of squares of h: [0] ffn norm input, [1] attn norm input
  unsigned *bar;  // grid barrier counter, own 128 B line; 0 at launch, reset to 0 on exit
  bf16 *hb;   // [51][1024]: rows t = bf16(h_t * (1 + scale)) of the next adaRMS, row 50 = bf16(shift)
  float2 *rope;  // [50][128] (cos, sin) of (pos0 + t) * inv_freq[i], built in init every call
};

__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ldg16(const void* p) { return __ldg((const uint4*)p); }

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
  const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  const int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  const uint32_t a = smem_u32(bar);
  uint32_t ok = 0;
  do {
    asm volatile(
        "{\n .reg .pred P;\n mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\n"
        " selp.u32 %0, 1, 0, P;\n}\n"
        : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, int bytes, uint64_t* bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
      ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}

__device__ __forceinline__ void tma_load_nh(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
      ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// Bulk copy multicast to the same smem offset (and mbarrier offset) of every CTA in ctaMask.
__device__ __forceinline__ void tma_load_mc(void* dst, const void* src, int bytes, uint64_t* bar, uint16_t mask) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;\n"
      ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "h"(mask) : "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r; asm volatile("mov.u32 %0, %cluster_ctarank;\n" : "=r"(r)); return r; }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async;\n" ::: "memory"); }

__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }

__device__ __forceinline__ float gelu_tanh(float x) {
  const float k0 = 0.7978845608028654f, k1 = 0.044715f;
  return 0.5f * x * (1.f + tanhf(k0 * (x + k1 * x * x * x)));
}

// ---------------------------------------------------------------------------------------
// FP32 GEMV with 10 right-hand sides held in shared memory ([10][1024]).
// Each warp task covers R consecutive rows (4 for the big modulation GEMV; 1 for time_in /
// time_out, so their 1024 rows spread over every warp); all weight loads are issued up front.
template <int R = 4, class RowF, class OutF>
__device__ void gemv10(int nrows, const float* rhs, RowF rowf, OutF outf) {
  const int lane = threadIdx.x & 31;
  const int gw = blockIdx.x * NW + (threadIdx.x >> 5), nwt = gridDim.x * NW;
  const int ntask = nrows / R;
  for (int task = gw; task < ntask; task += nwt) {
    const int r0 = task * R;
    float4 wv[R][8];
#pragma unroll
    for (int r = 0; r < R; r++) {
      const float* pr = rowf(r0 + r);
#pragma unroll
      for (int j = 0; j < 8; j++) wv[r][j] = __ldg((const float4*)(pr + j * 128 + lane * 4));
    }
    float acc[R][NS];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
      for (int s = 0; s < NS; s++) acc[r][s] = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
      for (int s = 0; s < NS; s++) {
        const float4 e = *(const float4*)(rhs + s * WD + j * 128 + lane * 4);
#pragma unroll
        for (int r = 0; r < R; r++) {
          float a = acc[r][s];
          a = fmaf(wv[r][j].x, e.x, a);
          a = fmaf(wv[r][j].y, e.y, a);
          a = fmaf(wv[r][j].z, e.z, a);
          a = fmaf(wv[r][j].w, e.w, a);
          acc[r][s] = a;
        }
      }
    }
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
      for (int s = 0; s < NS; s++) acc[r][s] = warp_sum(acc[r][s]);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; r++)
#pragma unroll
        for (int s = 0; s < NS; s++) outf(r0 + r, s, acc[r][s]);
    }
  }
}

__device__ void load_rhs(const float* src, float* dst) {
  for (int i = threadIdx.x; i < NS * WD / 4; i += NT)
    ((float4*)dst)[i] = ((const float4*)src)[i];
}

// ---------------------------------------------------------------------------------------
// BF16 GEMM phases: out[token][feature] = act[token][:] . W[feature][:]
// Weights are the MMA A operand (16 feature rows per tile), the 50 tokens are N (7 n8
// tiles), K slices of 1024 are staged in shared memory. The 8 warps of a block split
// each 1024 slice into 128-wide pieces and reduce through shared memory.
// Inside every 32-wide k chunk thread (g, c) owns k = c*8..c*8+7 for both operands, a
// permutation of the k axis that lets each fragment load be one 16-byte vector.
// MODE 0: QKV (+RoPE), 1: gate/up (+gelu*up), 2: o_proj, 3: down (gated residual).
template <int MODE>
__device__ __forceinline__ const bf16* wrow(const Params& p, int layer, int tile, int rr) {
  if (MODE == 0) {
    if (tile < 128) {
      const int hd = tile >> 4, grp = tile & 15;
      const int feat = hd * HD + (rr < 8 ? grp * 8 + rr : 128 + grp * 8 + rr - 8);
      return p.wq + ((size_t)layer * NQ + feat) * WD;
    } else if (tile < 144) {
      const int grp = tile - 128;
      const int feat = rr < 8 ? grp * 8 + rr : 128 + grp * 8 + rr - 8;
      return p.wk + ((size_t)layer * HD + feat) * WD;
    } else {
      const int feat = (tile - 144) * 16 + rr;
      return p.wv + ((size_t)layer * HD + feat) * WD;
    }
  } else if (MODE == 1) {
    return rr < 8 ? p.wg + ((size_t)layer * INTER + tile * 8 + rr) * WD
                  : p.wu + ((size_t)layer * INTER + tile * 8 + rr - 8) * WD;
  } else if (MODE == 2) {
    return p.wo + ((size_t)layer * WD + tile * 16 + rr) * NQ;
  } else {
    return p.wd + ((size_t)layer * WD + tile * 16 + rr) * INTER;
  }
}

// ---------------------------------------------------------------------------------------
// Weight ring producer. The stream of half-units (16 rows x 512 k) a block consumes in the
// ring phases is, per step and layer: gate/up units [ub, ue) of 512, then down units
// [ub, ue) of 256, each as half 0 (MMA rows 0-7: gate rows / down rows +0..7) and half 1
// (rows 8-15: up rows / down rows +8..15).
// s_ring = {step, layer, phase (0 gate/up, 1 down), unit, half, issued}.
__shared__ uint64_t s_full[RS];
__shared__ int s_ring[10];  // + {ub, ue} of gate/up and of down
__shared__ uint64_t s_actbar;  // activation slab bulk-copy barrier
__shared__ float s_rs[64];      // per-token rsqrt(mean(h^2) + eps) of the current norm

__device__ __forceinline__ int ring_units(int ph) { return ph == 0 ? 512 : 256; }
__device__ __forceinline__ int ring_ub(int ph) { return (int)((long long)blockIdx.x * ring_units(ph) / gridDim.x); }
__device__ __forceinline__ int ring_ue(int ph) { return (int)((long long)(blockIdx.x + 1) * ring_units(ph) / gridDim.x); }

__device__ void ring_init() {
  if (threadIdx.x == 0) {
    for (int i = 0; i < RS; i++) mbar_init(&s_full[i], 1);
    mbar_init(&s_actbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    s_ring[0] = 0; s_ring[1] = 0; s_ring[2] = 0; s_ring[3] = ring_ub(0); s_ring[4] = 0; s_ring[5] = 0;
    s_ring[6] = ring_ub(0); s_ring[7] = ring_ue(0); s_ring[8] = ring_ub(1); s_ring[9] = ring_ue(1);
  }
}

// Called by all of the last warp. A bulk-copy issue blocks its thread for about the
// transfer time, so the issuing warp sits out the epilogue it is called from. Issues every half-unit whose slot is free: slot of issue i is
// free once i - RS half-units were released (consumed behind a __syncthreads).
__device__ void ring_fill(const Params& p, int released, unsigned char* smem) {
  const int lane = threadIdx.x & 31;
  int step = s_ring[0], layer = s_ring[1], ph = s_ring[2], u = s_ring[3], h = s_ring[4], issued = s_ring[5];
  if (step >= NS || issued >= released + RS) return;
  // No proxy fence: every generic read of a released slot completed (into registers)
  // before the __syncthreads that precedes this call.
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  const int ub0 = s_ring[6], ue0 = s_ring[7], ub1 = s_ring[8], ue1 = s_ring[9];
  while (step < NS && issued < released + RS) {
    const int slot = issued % RS;
    uint64_t* bar = &s_full[slot];
    if (lane == 0) mbar_expect_tx(bar, SLOT_BYTES);
    __syncwarp();
    if (ph == 0) {  // 8 consecutive gate (h 0) or up (h 1) rows: one contiguous 16 KB copy
      if (lane == 0)
        tma_load(smem + RING_OFF + slot * SLOT_BYTES,
                 (h == 0 ? p.wg : p.wu) + ((size_t)layer * INTER + u * 8) * WD, SLOT_BYTES, bar, pol);
    } else if (lane < 8) {  // down rows tile*16 + h*8 + lane, k slice (u >> 6) * 1024: 2 KB each
      const bf16* src = p.wd + ((size_t)layer * WD + (u & 63) * 16 + h * 8 + lane) * INTER + (u >> 6) * 1024;
      tma_load(smem + RING_OFF + slot * SLOT_BYTES + lane * 2048, src, 2048, bar, pol);
    }
    issued++;
    if (++h == 2) {
      h = 0;
      if (++u >= (ph == 0 ? ue0 : ue1)) {  // every block owns >= 1 unit of each phase
        if (++ph == 2) {
          ph = 0;
          if (++layer == NL) { layer = 0; step++; }
        }
        u = ph == 0 ? ub0 : ub1;
      }
    }
  }
  __syncwarp();
  if (lane == 0) {
    s_ring[0] = step; s_ring[1] = layer; s_ring[2] = ph; s_ring[3] = u; s_ring[4] = h; s_ring[5] = issued;
  }
  __syncwarp();
}

// The activation slab of a GEMM phase: 50 BF16 token rows of one 1024 k slice (plus, for
// QKV and gate/up, row 50 = bf16(shift)), one 2 KB bulk copy per row issued by warp 0 on
// s_actbar. QKV / gate/up rows are pre-scaled by the producer of h (hb = bf16(h * (1 + scale)));
// the per-token rsqrt factor is applied in the epilogue (s_rs), the shift through row 50.
// apar: block-uniform count of slab loads (barrier parity).
template <int MODE>
__device__ void load_act(const Params& p, int sl, bf16* act, int& apar) {
  const int tid = threadIdx.x;
  constexpr int NR = ACT_ROWS;
  if (MODE == 2 || MODE == 3) {
    const bf16* src = MODE == 2 ? p.attn_out : p.gated;
    const int ld = MODE == 2 ? NQ : INTER;
    for (int i = tid; i < T * 128; i += NT) {
      const int t = i >> 7, qd = i & 127;
      cp_async16(act + t * ACT_LD + qd * 8, src + t * ld + sl * 1024 + qd * 8, true);
    }
    cp_async_wait_all();
    return;
  }
  if (tid < 32) {
    const bf16* src = MODE == 2 ? p.attn_out : MODE == 3 ? p.gated : p.hb;
    const int ld = MODE == 2 ? NQ : MODE == 3 ? INTER : WD;
    // Generic writes (other blocks' producers before the grid barrier, this block's
    // generic reads of the old slab) are ordered before the async-proxy copies.
    fence_proxy_async();
    if (tid == 0) mbar_expect_tx(&s_actbar, NR * 2048);
    __syncwarp();
    // The two CTAs of a cluster load the same slab (QKV / gate/up load it once, right after
    // a grid barrier, so both have finished with their old slab): each issues every other
    // row, multicast into both. Each CTA's barrier expects the whole slab.
    const int rank = (int)cluster_rank();
    for (int r = rank + 2 * tid; r < NR; r += 64)
      tma_load_mc(act + r * ACT_LD, src + (size_t)r * ld + sl * 1024, 2048, &s_actbar, (uint16_t)3);
  }
  if (MODE == 0 || MODE == 1) {
    if (tid >= 64 && tid < 64 + T) {
      const float sq = __ldcg(p.ss + (MODE == 0 ? 64 : 0) + tid - 64);
      s_rs[tid - 64] = rsqrtf(sq * (1.f / WD) + 1e-6f);
    }
  }
  mbar_wait(&s_actbar, (uint32_t)(apar & 1));
  apar++;
}

// L2 hint: prefetch the adaRMS mod rows (nidx 2L, 2L+1, 2L+2; 12 KB each, FP32) that the
// o_proj/down epilogues of `layer` read, one 128 B line per thread, spread over the grid.
__device__ __forceinline__ void l2_prefetch_mod_rows(const Params& p, int layer, int step) {
  constexpr int RL = MODW * 4 / 128;  // lines per row
  constexpr int NLINE = 3 * RL;
  const int per = (NLINE + gridDim.x - 1) / gridDim.x;
  if ((int)threadIdx.x < per) {
    const int l = blockIdx.x * per + threadIdx.x;
    if (l < NLINE) {
      const char* a = (const char*)(p.mod + ((size_t)(2 * layer + l / RL) * NS + step) * MODW) + (l % RL) * 128;
      asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(a));
    }
  }
}

// L2 hint: prefetch the first unit (16 rows x 1024 k, 32 KB) this block will own in
// GEMM phase MODE of `layer`, one 128 B line per thread. Same unit map as gemm_phase.
template <int MODE>
__device__ __forceinline__ void l2_prefetch_first_unit(const Params& p, int layer) {
  constexpr int NTILE = MODE == 0 ? 160 : MODE == 1 ? 512 : 64;
  constexpr int NSL = MODE == 2 ? 2 : MODE == 3 ? 4 : 1;
  constexpr int U = NTILE * NSL;
  const int ub = (int)((long long)blockIdx.x * U / gridDim.x);
  const int ue = (int)((long long)(blockIdx.x + 1) * U / gridDim.x);
  if (ub < ue) {
    const int tid = threadIdx.x;
    const bf16* a = wrow<MODE>(p, layer, ub % NTILE, tid >> 4) + (ub / NTILE) * 1024 + (tid & 15) * 64;
    asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(a));
  }
}

template <int MODE>
__device__ void gemm_phase(const Params& p, int layer, int step, int pos0, unsigned char* smem,
                           int& cons, int& apar) {
  constexpr bool RING = MODE == 1 || MODE == 3;
  constexpr int NTILE = MODE == 0 ? 160 : MODE == 1 ? 512 : 64;
  constexpr int NSL = MODE == 2 ? 2 : MODE == 3 ? 4 : 1;
  constexpr int U = NTILE * NSL;
  __shared__ int s_last;
  bf16* act = (bf16*)smem;
  float* red = (float*)(smem + ACT_ROWS * ACT_LD * 2);  // [NW][16][56]
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
  const int ub = (int)((long long)blockIdx.x * U / gridDim.x);
  const int ue = (int)((long long)(blockIdx.x + 1) * U / gridDim.x);
  int loaded = -1;
  const int kb = w * 128 + c * 8;
  uint4 wa[4], wb[4];
  if (MODE == 0 && blockIdx.x == 0 && tid < T) p.ss[tid] = 0.f;       // ffn-norm sums
  if (MODE == 1 && blockIdx.x == 0 && tid < T) p.ss[64 + tid] = 0.f;  // next attn-norm sums
  if (MODE == 0 && ue - ub > 1) {  // QKV two-tile blocks: L2-prefetch the second tile (32 KB)
    const int u2 = ub + 1;
    const bf16* a = wrow<MODE>(p, layer, u2 % NTILE, tid >> 4) + (u2 / NTILE) * 1024 + (tid & 15) * 64;
    asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(a));
  }
  if (!RING && ub < ue) {
    const int sl = ub / NTILE, tile = ub % NTILE;
    const bf16* ra = wrow<MODE>(p, layer, tile, g) + sl * 1024;
    const bf16* rb = wrow<MODE>(p, layer, tile, g + 8) + sl * 1024;
#pragma unroll
    for (int kc = 0; kc < 4; kc++) {
      wa[kc] = ldg16(ra + kb + kc * 32);
      wb[kc] = ldg16(rb + kb + kc * 32);
    }
  }
  SUBG(0);
  for (int u = ub; u < ue; ++u) {
    const int sl = u / NTILE, tile = u % NTILE;
    SUBG(1);
    if (sl != loaded) {
      __syncthreads();
      load_act<MODE>(p, sl, act, apar);
      __syncthreads();
      loaded = sl;
    }
    if (RING) {  // slot cons: rows 0-7 of this unit (A rows g), slot cons+1: rows 8-15
      const int s0 = cons % RS, s1 = (cons + 1) % RS;
      mbar_wait(&s_full[s0], (uint32_t)((cons / RS) & 1));
      mbar_wait(&s_full[s1], (uint32_t)(((cons + 1) / RS) & 1));
      const bf16* sa = (const bf16*)(smem + RING_OFF + s0 * SLOT_BYTES) + g * 1024 + kb;
      const bf16* sb = (const bf16*)(smem + RING_OFF + s1 * SLOT_BYTES) + g * 1024 + kb;
#pragma unroll
      for (int kc = 0; kc < 4; kc++) {
        wa[kc] = *(const uint4*)(sa + kc * 32);
        wb[kc] = *(const uint4*)(sb + kc * 32);
      }
    }
    SUBG(2);
    float acc[7][4];
#pragma unroll
    for (int nt = 0; nt < 7; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
    for (int kc = 0; kc < 4; kc++) {
#pragma unroll
      for (int nt = 0; nt < 7; nt++) {
        const int tok = nt * 8 + g;
        uint4 bv = make_uint4(0, 0, 0, 0);
        if (tok < ((MODE == 0 || MODE == 1) ? ACT_ROWS : T)) bv = *(const uint4*)(act + tok * ACT_LD + kb + kc * 32);
        mma16816(acc[nt], wa[kc].x, wb[kc].x, wa[kc].y, wb[kc].y, bv.x, bv.y);
        mma16816(acc[nt], wa[kc].z, wb[kc].z, wa[kc].w, wb[kc].w, bv.z, bv.w);
      }
    }
    if (!RING && u + 1 < ue) {  // prefetch the next unit's weights during the epilogue
      const int sl2 = (u + 1) / NTILE, tile2 = (u + 1) % NTILE;
      const bf16* ra = wrow<MODE>(p, layer, tile2, g) + sl2 * 1024;
      const bf16* rb = wrow<MODE>(p, layer, tile2, g + 8) + sl2 * 1024;
#pragma unroll
      for (int kc = 0; kc < 4; kc++) {
        wa[kc] = ldg16(ra + kb + kc * 32);
        wb[kc] = ldg16(rb + kb + kc * 32);
      }
    }
    float* rw = red + w * 16 * 56;
    if (MODE == 3) {
      // down: transposed, swizzled [col][16 rows] per warp (same 896 floats). The 16 B chunk
      // (col, q = r >> 2) sits at chunk (col ^ (q & 1)) * 4 + (q ^ ((col >> 1) & 3)): the
      // fragment stores and the per-token float4 reads of the epilogue are conflict-free.
      // Here (col >> 1) & 3 == c and q & 1 == g >> 2, so the lane's 4 slots differ from the
      // next fragment's by 8 columns (128 floats).
      const int h = g >> 2;
      float* r0 = rw + (2 * c + h) * 16 + ((h ^ c) << 2) + (g & 3);            // (g, col)
      float* r1 = rw + (2 * c + 1 - h) * 16 + ((h ^ c) << 2) + (g & 3);        // (g, col + 1)
#pragma unroll
      for (int nt = 0; nt < 7; nt++) {
        r0[nt * 128] = acc[nt][0];
        r1[nt * 128] = acc[nt][1];
        r0[nt * 128 + (((2 + h) ^ c) - (h ^ c)) * 4] = acc[nt][2];          // (g + 8, col)
        r1[nt * 128 + (((2 + h) ^ c) - (h ^ c)) * 4] = acc[nt][3];          // (g + 8, col + 1)
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 7; nt++) {
        const int col = nt * 8 + 2 * c;
        rw[g * 56 + col] = acc[nt][0];
        rw[g * 56 + col + 1] = acc[nt][1];
        rw[(g + 8) * 56 + col] = acc[nt][2];
        rw[(g + 8) * 56 + col + 1] = acc[nt][3];
      }
    }
    // QKV: the epilogue's RoPE (cos, sin) pairs load across the barrier (rows rq, rq + 4 of
    // tokens 2 tp, 2 tp + 1; thread map as in the epilogue below).
    float2 rp[2][2];
    if (MODE == 0 && tile < 144 && tid < 4 * (T / 2)) {
#pragma unroll
      for (int k = 0; k < 2; k++)
#pragma unroll
        for (int h = 0; h < 2; h++)
          rp[k][h] = p.rope[((tid >> 2) * 2 + k) * 128 + (tile & 15) * 8 + (tid & 3) + 4 * h];
    }
    SUBG(3);
    __syncthreads();
    if (RING) {  // both halves of this unit are consumed: refill their slots now
      cons += 2;
      if (w == NW - 1) ring_fill(p, cons, smem);
    }
    // In the ring modes the last warp is the producer and sits out the partial loops
    // (400 / 800 elements take as many rounds over 224 threads as over 256).
    constexpr int ES = RING ? NT - 32 : NT;
    const int e0 = (RING && w == NW - 1) ? 1 << 20 : tid;
    if (MODE == 0 || MODE == 1) {
      // One round: thread j < 100 owns rows rq, rq + 4 (and their pairs rq + 8, rq + 12) of
      // tokens 2 tp, 2 tp + 1; adjacent tokens come in one 8 B load, and the shift column is
      // summed once per row (same warp order as before, so the sums are bitwise unchanged).
      // Lanes: rq = j & 3, tp = j >> 2: banks 24 rq + 2 tp(+1) are distinct per half warp.
      const int j = (RING && w == NW - 1) ? 1 << 20 : tid;
      if (j < 4 * (T / 2)) {
        const int rq = j & 3, t0 = (j >> 2) * 2;
        float v[4][2], b[4];
#pragma unroll
        for (int q = 0; q < 4; q++) v[q][0] = v[q][1] = b[q] = 0.f;
#pragma unroll
        for (int ww = 0; ww < NW; ww++) {
#pragma unroll
          for (int q = 0; q < 4; q++) {  // rows rq, rq + 4, rq + 8, rq + 12
            const float* rr = red + ww * 896 + (rq + 4 * q) * 56;
            const float2 x = *(const float2*)(rr + t0);
            v[q][0] += x.x;
            v[q][1] += x.y;
            b[q] += rr[T];
          }
        }
#pragma unroll
        for (int k = 0; k < 2; k++) {
          const int t = t0 + k;
          // W.act_t = rs_t * W.bf16(h_t (1 + scale)) + W.bf16(shift)
          const float rs = s_rs[t];
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int r = rq + 4 * h;
            const float v0 = fmaf(v[h][k], rs, b[h]);
            const float v1 = fmaf(v[h + 2][k], rs, b[h + 2]);
            if (MODE == 0) {
              if (tile < 144) {
                const int i = (tile & 15) * 8 + r;
                const float cs = rp[k][h].x, sn = rp[k][h].y;
                const float o0 = v0 * cs - v1 * sn, o1 = v1 * cs + v0 * sn;
                bf16* dst = tile < 128 ? p.q + (t * 8 + (tile >> 4)) * HD : p.ks + t * HD;
                dst[i] = __float2bfloat16(o0);
                dst[i + 128] = __float2bfloat16(o1);
              } else {
                const int f = (tile - 144) * 16 + r;
                p.vs[t * HD + f] = __float2bfloat16(v0);
                p.vs[t * HD + f + 8] = __float2bfloat16(v1);
              }
            } else {
              p.gated[t * INTER + tile * 8 + r] = __float2bfloat16(gelu_tanh(v0) * v1);
            }
          }
        }
      }
    } else if (MODE == 3) {
      // down: one round, thread = (token t, row quad q): 8 conflict-free float4 reads summed
      // in warp order, one float4 partial store. Stores -> CTA barrier -> one gpu fence and
      // the release arrival by thread 0 (the residual after the unit loop acquires it).
      if (e0 < 4 * T) {
        const int t = e0 >> 2, q = e0 & 3;
        const float4* r4 = (const float4*)red + (t ^ (q & 1)) * 4 + (q ^ ((t >> 1) & 3));
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int ww = 0; ww < NW; ww++) {
          const float4 x = r4[ww * 224];
          v.x += x.x;
          v.y += x.y;
          v.z += x.z;
          v.w += x.w;
        }
        *(float4*)(p.gpart + (sl * T + t) * WD + tile * 16 + 4 * q) = v;
      }
    SUBG(4);
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.cnt + CNT_DOWN + tile) : "memory");
      }
    } else {
      float* part = p.gpart;
      for (int e = e0; e < 16 * T; e += ES) {
        const int t = e >> 4, r = e & 15;
        float v = 0.f;
#pragma unroll
        for (int ww = 0; ww < NW; ww++) v += red[ww * 896 + r * 56 + t];
        part[(sl * T + t) * WD + tile * 16 + r] = v;
      }
      __threadfence();
    SUBG(4);
      __syncthreads();
      {
      if (tid == 0) s_last = (atomicAdd(&p.cnt[CNT_GEMM + tile], 1) == NSL - 1);
    SUBG(5);
      __syncthreads();
      if (s_last) {
        __threadfence();
        const int nidx = layer * 2 + (MODE == 3);
        const float* gate = p.mod + ((size_t)nidx * NS + step) * MODW + 2 * WD;
        float* ssv = p.ss + (MODE == 2 ? 0 : 64);
        // The next adaRMS: ffn norm of this layer after o_proj, attn norm of the next layer
        // after down (none after the last layer: final_phase normalizes h itself).
        const bool pre = MODE == 2 || layer + 1 < NL;
        const float* nmd = p.mod + ((size_t)(MODE == 2 ? 2 * layer + 1 : 2 * layer + 2) * NS + step) * MODW;
        if (pre && tid < 16) p.hb[T * WD + tile * 16 + tid] = __float2bfloat16(nmd[WD + tile * 16 + tid]);
        constexpr int NE = (16 * T + NT - 1) / NT;  // 800 = 25 full warps
        float pv[NE][NSL], hv[NE], gv[NE], sv[NE];
#pragma unroll
        for (int i = 0; i < NE; i++) {
          const int e = tid + i * NT;
          if (e < 16 * T) {
            const int t = e >> 4, f = tile * 16 + (e & 15);
#pragma unroll
            for (int s = 0; s < NSL; s++) pv[i][s] = __ldcg(part + (s * T + t) * WD + f);
            hv[i] = p.h[t * WD + f];
            gv[i] = gate[f];
            sv[i] = pre ? nmd[f] : 0.f;
          }
        }
#pragma unroll
        for (int i = 0; i < NE; i++) {
          const int e = tid + i * NT;
          if (e < 16 * T) {
            const int t = e >> 4, f = tile * 16 + (e & 15);
            float o = 0.f;
#pragma unroll
            for (int s = 0; s < NSL; s++) o += pv[i][s];
            const float hn = hv[i] + o * gv[i];
            p.h[t * WD + f] = hn;
            if (pre) p.hb[t * WD + f] = __float2bfloat16(hn * (1.f + sv[i]));
            float sq = hn * hn;
            sq += __shfl_xor_sync(0xffffffffu, sq, 8);
            sq += __shfl_xor_sync(0xffffffffu, sq, 4);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            if ((e & 15) == 0) atomicAdd(ssv + t, sq);
          }
        }
        if (tid == 0) p.cnt[CNT_GEMM + tile] = 0;
      }
      }
    }
    SUBG(6);
    __syncthreads();
  }
  if (MODE == 3) {
    // Deferred, quarter-split residual: unit (tile, sl) owns token rows [13 sl, 13 sl + 13)
    // of its tile (the last quarter 11). Waits until all NSL partials of each own tile are
    // stored (monotonic per-tile counter, NSL arrivals per layer), then one batched pass over
    // the block's 1 or 2 quarters: h += gate * (sum of the 4 partials in slice order),
    // hb = bf16(h * (1 + scale of the next attn norm)), ss[64 + t] += sum_f h^2.
    constexpr int QT = (T + NSL - 1) / NSL;  // 13
    const int target = NSL * (step * NL + layer + 1);
    if (tid == 0) {
      for (int u = ub; u < ue; ++u) {
        const int* c = p.cnt + CNT_DOWN + (u % NTILE);
        int v;
        do {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
        } while (v < target);
      }
    }
    __syncthreads();
    __threadfence();
    const float* part = p.gpart;
    const float* gate = p.mod + ((size_t)(layer * 2 + 1) * NS + step) * MODW + 2 * WD;
    float* ssv = p.ss + 64;
    // The next adaRMS: attn norm of the next layer (none after the last layer).
    const bool pre = layer + 1 < NL;
    const float* nmd = p.mod + ((size_t)(2 * layer + 2) * NS + step) * MODW;
    const int tl0 = ub % NTILE, sl0 = ub / NTILE;
    const int tl1 = (ub + 1) % NTILE, sl1 = (ub + 1) / NTILE;
    const int ne0 = min(QT, T - QT * sl0) * 16;
    const int ne = ne0 + (ue - ub > 1 ? min(QT, T - QT * sl1) * 16 : 0);
    if (pre && tid < 16) {
      for (int u = ub; u < ue; ++u)
        if (u / NTILE == 0) p.hb[T * WD + (u % NTILE) * 16 + tid] = __float2bfloat16(nmd[WD + (u % NTILE) * 16 + tid]);
    }
    // One round: thread e owns 4 consecutive features of one token (<= 104 threads, 4 per
    // token, aligned to 4 lanes). The sum of squares keeps the 16-lane xor-tree order of the
    // scalar map: xor 8 and 4 of the feature index are lanes 2 and 1, xor 2 and 1 in-thread.
    if (tid < (2 * QT * 4 + 31) / 32 * 32) {  // whole warps (shuffles), 104 -> 128
      const int e = tid;
      const bool act = e < (ne >> 2);
      const bool second = e >= (ne0 >> 2);
      const int el = second ? e - (ne0 >> 2) : e;
      const int t = (second ? sl1 : sl0) * QT + (el >> 2);
      const int f = (second ? tl1 : tl0) * 16 + (el & 3) * 4;
      const int idx = t * WD + f;
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
      if (act) {
        float4 pv[NSL];
#pragma unroll
        for (int s = 0; s < NSL; s++) pv[s] = __ldcg((const float4*)(part + s * T * WD + idx));
        const float4 hv = *(const float4*)(p.h + idx);
        const float4 gv = *(const float4*)(gate + f);
        const float4 sv = pre ? *(const float4*)(nmd + f) : make_float4(0.f, 0.f, 0.f, 0.f);
        float o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < NSL; s++) {
          o[0] += pv[s].x;
          o[1] += pv[s].y;
          o[2] += pv[s].z;
          o[3] += pv[s].w;
        }
        const float4 hn = make_float4(hv.x + o[0] * gv.x, hv.y + o[1] * gv.y, hv.z + o[2] * gv.z,
                                      hv.w + o[3] * gv.w);
        *(float4*)(p.h + idx) = hn;
        if (pre) {
          __nv_bfloat162 b01, b23;
          b01.x = __float2bfloat16(hn.x * (1.f + sv.x));
          b01.y = __float2bfloat16(hn.y * (1.f + sv.y));
          b23.x = __float2bfloat16(hn.z * (1.f + sv.z));
          b23.y = __float2bfloat16(hn.w * (1.f + sv.w));
          uint2 pk;
          pk.x = *(const uint32_t*)&b01;
          pk.y = *(const uint32_t*)&b23;
          *(uint2*)(p.hb + idx) = pk;
        }
        a = make_float4(hn.x * hn.x, hn.y * hn.y, hn.z * hn.z, hn.w * hn.w);
      }
      a.x += __shfl_xor_sync(0xffffffffu, a.x, 2);
      a.y += __shfl_xor_sync(0xffffffffu, a.y, 2);
      a.z += __shfl_xor_sync(0xffffffffu, a.z, 2);
      a.w += __shfl_xor_sync(0xffffffffu, a.w, 2);
      a.x += __shfl_xor_sync(0xffffffffu, a.x, 1);
      a.y += __shfl_xor_sync(0xffffffffu, a.y, 1);
      a.z += __shfl_xor_sync(0xffffffffu, a.z, 1);
      a.w += __shfl_xor_sync(0xffffffffu, a.w, 1);
      if (act && (e & 3) == 0) atomicAdd(ssv + t, (a.x + a.z) + (a.y + a.w));
    }
  }
}

// ---------------------------------------------------------------------------------------
// Attention: 400 query rows (token, head) = 25 m-tiles of 16, 1018 keys (968 prefix with
// pad mask + 50 suffix). Rows are grouped in pairs of m-tiles (13 groups of 32 rows; the
// last group has one m-tile), keys in 11 chunks of <= 96 keys: 143 items, one per block.
// QK: each warp takes up to two n-tiles of 8 keys (K in registers) for both m-tiles. The
// block shares one row max, so the probabilities go to shared memory as BF16 and each warp
// then computes P @ V for its own 32 head dims over all keys of the chunk (V staged in
// shared memory). The FP32 block partials of a group are combined by all of its blocks,
// each taking 1/ATT_CHUNKS of the outputs, after they meet on an atomic counter.
constexpr int ATT_SLOTS = 96;               // key slots per chunk (6 k-steps of 16)
constexpr int ATT_PLD = ATT_SLOTS + 8;      // sP row stride (bf16), 208 B = 13 x 16 B
constexpr int ATT_NT8 = (NK + 7) / 8;       // 128 key n-tiles of 8
constexpr int ATT_ROWS = 16 * ATT_RT;       // query rows per group
static_assert(2 * ATT_SLOTS * VLD * 2 + ATT_ROWS * VLD * 2 + ATT_ROWS * ATT_PLD * 2 + 2 * NW * ATT_ROWS * 4 <= SMEM_ATT,
              "attention smem");
static_assert(ATT_ROWS + 2 * ATT_SLOTS <= NT, "one copied row per thread");
static_assert((ATT_NT8 + ATT_CHUNKS - 1) / ATT_CHUNKS * 8 <= ATT_SLOTS, "chunk too large");
static_assert(ATT_SLOTS / 8 <= 2 * NW, "two n-tiles per warp");
static_assert(ATT_G * ATT_CHUNKS <= 148, "one item per block");
static_assert(SMEM_ATT <= RING_OFF, "attention scratch must end below the weight ring (in-flight copies)");
static_assert((ATT_ROWS * HD) % 32 == 0, "partials of one block are whole 128-byte lines");
__device__ __align__(128) float g_apart[ATT_G * ATT_CHUNKS * ATT_ROWS * HD];
__device__ float g_aml[ATT_G * ATT_CHUNKS * ATT_ROWS * 2];

__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p, bool trans) {
  const uint32_t addr = (uint32_t)__cvta_generic_to_shared(p);
  if (trans)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
  else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void mbar_wait0(uint64_t* bar) {  // phase 0 of a fresh barrier
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(bar);
  uint32_t done;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(a) : "memory");
  } while (!done);
}
__device__ __forceinline__ void mbar_inval(uint64_t* bar) {
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" ::"r"((uint32_t)__cvta_generic_to_shared(bar)) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src), "r"(bytes),
                 "r"((uint32_t)__cvta_generic_to_shared(bar)) : "memory");
}

__device__ void attn_phase(const Params& p, int layer, unsigned char* smem) {
  // per-row combine scales, in the V buffer (free once every warp has passed the meeting)
  float (*sSc)[ATT_ROWS] = (float (*)[ATT_ROWS])smem;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
  const bf16* pk = p.prefix_k + (size_t)layer * NP * HD;
  const bf16* pv = p.prefix_v + (size_t)layer * NP * HD;
  bf16* sV = (bf16*)smem;                 // [ATT_SLOTS][VLD]
  bf16* sQ = sV + ATT_SLOTS * VLD;        // [ATT_ROWS][VLD]
  bf16* sP = sQ + ATT_ROWS * VLD;         // [ATT_ROWS][ATT_PLD]
  bf16* sK = sP + ATT_ROWS * ATT_PLD;     // [ATT_SLOTS][VLD]
  float (*sMx)[ATT_ROWS] = (float (*)[ATT_ROWS])(sK + ATT_SLOTS * VLD);  // [NW][ATT_ROWS] row max
  float (*sSm)[ATT_ROWS] = sMx + NW;                                    // [NW][ATT_ROWS] row sum
  __shared__ __align__(8) uint64_t s_bar[2];
  // The blocks of a group wait for each other, so every item needs its own resident block.
  if (gridDim.x < ATT_G * ATT_CHUNKS) __trap();
  for (int it = blockIdx.x; it < ATT_G * ATT_CHUNKS; it += gridDim.x) {
    const int grp = it / ATT_CHUNKS, bc = it % ATT_CHUNKS;
    const int row0 = grp * ATT_ROWS;                      // first (token, head) row
    const int nrows = min(ATT_ROWS, T * 8 - row0);        // 32, or 16 for the last group
    const int k0 = bc * ATT_NT8 / ATT_CHUNKS * 8;
    const int k1 = min((bc + 1) * ATT_NT8 / ATT_CHUNKS * 8, NK);  // chunk keys [k0, k1)
    SUBA(0);
    // q rows, the K chunk and the V chunk into shared memory by bulk async copies (one 512 B
    // row per thread, completion on two mbarriers: q + K, then V); missing q rows and key
    // slots past NK are zero-filled
    int nkv = min(ATT_SLOTS, NK - k0);  // key rows that exist
    if (tid == 0) {
      mbar_init(&s_bar[0], 1);
      mbar_init(&s_bar[1], 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      mbar_expect_tx(&s_bar[0], (nrows + nkv) * HD * 2);
      mbar_expect_tx(&s_bar[1], nkv * HD * 2);
    }
    asm volatile("fence.proxy.async;\n" ::: "memory");  // earlier generic writes before the copies
    __syncthreads();
    {
      bf16* dst = nullptr;
      const bf16* src = nullptr;
      uint64_t* bar = &s_bar[0];
      if (tid < ATT_ROWS) {
        dst = sQ + tid * VLD;
        if (tid < nrows) src = p.q + (row0 + tid) * HD;
      } else if (tid < ATT_ROWS + 2 * ATT_SLOTS) {
        const bool isv = tid >= ATT_ROWS + ATT_SLOTS;
        const int slot = tid - ATT_ROWS - (isv ? ATT_SLOTS : 0), j = k0 + slot;
        dst = (isv ? sV : sK) + slot * VLD;
        if (isv) bar = &s_bar[1];
        if (j < NK) src = j < NP ? (isv ? pv : pk) + (size_t)j * HD : (isv ? p.vs : p.ks) + (j - NP) * HD;
      }
      if (src) bulk_g2s(dst, src, HD * 2, bar);
      else if (dst) for (int k = 0; k < HD; k += 8) *(uint4*)(dst + k) = make_uint4(0, 0, 0, 0);
    }
    // mask of this thread's score columns (keys k0 + (w + n*NW)*8 + 2c + {0,1})
    bool ok[2][2];
#pragma unroll
    for (int n = 0; n < 2; n++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int key = k0 + (w + n * NW) * 8 + 2 * c + e;
        ok[n][e] = key < k1 && (key >= NP || __ldg(p.mask + key) != 0);
      }
    mbar_wait0(&s_bar[0]);  // q and K have landed
    __syncthreads();        // and the zero-filled rows are visible
    float s[ATT_RT][2][4];
#pragma unroll
    for (int m = 0; m < ATT_RT; m++)
#pragma unroll
      for (int n = 0; n < 2; n++) s[m][n][0] = s[m][n][1] = s[m][n][2] = s[m][n][3] = 0.f;
    const int lr = (lane & 7) + ((lane >> 3) & 1) * 8, lc = (lane >> 4) * 8;
    // K rows for ldmatrix: lanes 0-15 n-tile w, lanes 16-31 n-tile w + NW (clamped in the buffer)
    const int krow = min((w + (lane >> 4) * NW) * 8 + (lane & 7), ATT_SLOTS - 1);
    const int kcol = ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int ks = 0; ks < HD / 16; ks++) {
      uint32_t bk[4];
      ldsm_x4(bk, sK + krow * VLD + ks * 16 + kcol, false);
#pragma unroll
      for (int m = 0; m < ATT_RT; m++) {
        uint32_t a[4];
        ldsm_x4(a, sQ + (m * 16 + lr) * VLD + ks * 16 + lc, false);
#pragma unroll
        for (int n = 0; n < 2; n++)
          if (k0 + (w + n * NW) * 8 < k1)  // warp-uniform
            mma16816(s[m][n], a[0], a[1], a[2], a[3], bk[2 * n], bk[2 * n + 1]);
      }
    }
    SUBA(1);
    // block-wide row max over the chunk
#pragma unroll
    for (int m = 0; m < ATT_RT; m++) {
      float mg = -INFINITY, mg8 = -INFINITY;
#pragma unroll
      for (int n = 0; n < 2; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const float v = ok[n][e & 1] ? s[m][n][e] * 0.0625f : -INFINITY;
          s[m][n][e] = v;
          if (e < 2) mg = fmaxf(mg, v); else mg8 = fmaxf(mg8, v);
        }
      mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, 1));
      mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, 2));
      mg8 = fmaxf(mg8, __shfl_xor_sync(0xffffffffu, mg8, 1));
      mg8 = fmaxf(mg8, __shfl_xor_sync(0xffffffffu, mg8, 2));
      if (c == 0) { sMx[w][m * 16 + g] = mg; sMx[w][m * 16 + g + 8] = mg8; }
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < ATT_RT; m++) {
      const int ra = m * 16 + g, rb = ra + 8;
      float M = -INFINITY, M8 = -INFINITY;
#pragma unroll
      for (int ww = 0; ww < NW; ww++) { M = fmaxf(M, sMx[ww][ra]); M8 = fmaxf(M8, sMx[ww][rb]); }
      const float bg = M == -INFINITY ? 0.f : M, bg8 = M8 == -INFINITY ? 0.f : M8;
      float lg = 0.f, lg8 = 0.f;
#pragma unroll
      for (int n = 0; n < 2; n++) {
        const float e0 = expf(s[m][n][0] - bg), e1 = expf(s[m][n][1] - bg);
        const float e2 = expf(s[m][n][2] - bg8), e3 = expf(s[m][n][3] - bg8);
        lg += e0 + e1; lg8 += e2 + e3;
        const int col = (w + n * NW) * 8 + 2 * c;
        if (col < ATT_SLOTS) {
          *(uint32_t*)(sP + ra * ATT_PLD + col) = pack_bf16(e0, e1);
          *(uint32_t*)(sP + rb * ATT_PLD + col) = pack_bf16(e2, e3);
        }
      }
      lg += __shfl_xor_sync(0xffffffffu, lg, 1);
      lg += __shfl_xor_sync(0xffffffffu, lg, 2);
      lg8 += __shfl_xor_sync(0xffffffffu, lg8, 1);
      lg8 += __shfl_xor_sync(0xffffffffu, lg8, 2);
      if (c == 0) { sSm[w][ra] = lg; sSm[w][rb] = lg8; }
    }
    SUBA(2);
    mbar_wait0(&s_bar[1]);
    __syncthreads();  // P, row sums and V are in shared memory
    // P @ V for head dims [w*32, w*32+32)
    float o[ATT_RT][4][4];
#pragma unroll
    for (int m = 0; m < ATT_RT; m++)
#pragma unroll
      for (int nt = 0; nt < 4; nt++) o[m][nt][0] = o[m][nt][1] = o[m][nt][2] = o[m][nt][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < ATT_SLOTS / 16; ks++) {
      uint32_t b[2][4];
#pragma unroll
      for (int np = 0; np < 2; np++) ldsm_x4(b[np], sV + (ks * 16 + lr) * VLD + w * 32 + np * 16 + lc, true);
#pragma unroll
      for (int m = 0; m < ATT_RT; m++) {
        uint32_t a[4];
        ldsm_x4(a, sP + (m * 16 + lr) * ATT_PLD + ks * 16 + lc, false);
#pragma unroll
        for (int np = 0; np < 2; np++) {
          mma16816(o[m][2 * np], a[0], a[1], a[2], a[3], b[np][0], b[np][1]);
          mma16816(o[m][2 * np + 1], a[0], a[1], a[2], a[3], b[np][2], b[np][3]);
        }
      }
    }
    SUBA(3);
    float* ap = g_apart + (size_t)it * ATT_ROWS * HD;
#pragma unroll
    for (int m = 0; m < ATT_RT; m++)
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        const int d = w * 32 + nt * 8 + 2 * c;
        __stcg((float2*)(ap + (m * 16 + g) * HD + d), make_float2(o[m][nt][0], o[m][nt][1]));
        __stcg((float2*)(ap + (m * 16 + g + 8) * HD + d), make_float2(o[m][nt][2], o[m][nt][3]));
      }
    if (tid < ATT_ROWS) {
      const int r = tid;
      float Mr = -INFINITY, Lr = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ww++) { Mr = fmaxf(Mr, sMx[ww][r]); Lr += sSm[ww][r]; }
      __stcg((float2*)(g_aml + ((size_t)it * ATT_ROWS + r) * 2), make_float2(Mr, Lr));
    }
    SUBA(4);
    // All ATT_CHUNKS blocks of the group meet on a counter (never reset within a call: the
    // counters are zeroed at kernel start and each attention instance adds ATT_CHUNKS), then
    // each combines 1/ATT_CHUNKS of the group's outputs.
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      int* ctr = &p.cnt[CNT_ATT + grp];
      const int target = (atomicAdd(ctr, 1) / ATT_CHUNKS + 1) * ATT_CHUNKS;
      SUBA(5);
      int v;
      do {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(ctr) : "memory");
      } while (v < target);
    }
    SUBA(6);
    __syncthreads();
    {
      const float* bp = g_apart + (size_t)grp * ATT_CHUNKS * ATT_ROWS * HD;
      const float* bml = g_aml + (size_t)grp * ATT_CHUNKS * ATT_ROWS * 2;
      // outputs per block, whole 128-byte lines so that each line of the partials is read
      // by one block only
      constexpr int PER = ((ATT_ROWS * HD + ATT_CHUNKS - 1) / ATT_CHUNKS + 31) / 32 * 32;
      constexpr int NPT = (PER + NT - 1) / NT;                             // per thread
      const int o0 = bc * PER, o1 = min(o0 + PER, nrows * HD);
      float ov[NPT][ATT_CHUNKS];
#pragma unroll
      for (int i = 0; i < NPT; i++) {
        const int oi = o0 + i * NT + tid;
#pragma unroll
        for (int b = 0; b < ATT_CHUNKS; b++) ov[i][b] = oi < o1 ? __ldcg(bp + b * ATT_ROWS * HD + oi) : 0.f;
      }
      if (tid < nrows) {
        const int r = tid;
        float mb[ATT_CHUNKS], lb[ATT_CHUNKS], Mr = -INFINITY;
#pragma unroll
        for (int b = 0; b < ATT_CHUNKS; b++) {
          const float2 ml = __ldcg((const float2*)(bml + (b * ATT_ROWS + r) * 2));
          mb[b] = ml.x; lb[b] = ml.y;
          Mr = fmaxf(Mr, mb[b]);
        }
        float Lr = 0.f, sc[ATT_CHUNKS];
#pragma unroll
        for (int b = 0; b < ATT_CHUNKS; b++) {
          sc[b] = mb[b] == -INFINITY ? 0.f : expf(mb[b] - Mr);
          Lr += sc[b] * lb[b];
        }
        const float inv = 1.f / Lr;
#pragma unroll
        for (int b = 0; b < ATT_CHUNKS; b++) sSc[b][r] = sc[b] * inv;
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < NPT; i++) {
        const int oi = o0 + i * NT + tid;
        if (oi < o1) {
          const int r = oi >> 8, d = oi & (HD - 1);
          float O = 0.f;
#pragma unroll
          for (int b = 0; b < ATT_CHUNKS; b++) O = fmaf(sSc[b][r], ov[i][b], O);
          const int row = row0 + r;  // (token, head) = (row >> 3, row & 7)
          p.attn_out[(row >> 3) * NQ + (row & 7) * HD + d] = __float2bfloat16(O);
        }
      }
      // The partial lines this block read are dead: drop them from L2 without a write-back
      // to HBM (they are rewritten by the next attention instance before any read).
      __syncthreads();
      constexpr int LPB = PER / 32;
      const int l1 = min(o0 + PER, ATT_ROWS * HD);
      for (int i = tid; i < ATT_CHUNKS * LPB; i += NT) {
        const int b = i / LPB, oi = o0 + (i % LPB) * 32;
        if (oi < l1) asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(bp + b * ATT_ROWS * HD + oi) : "memory");
      }
    }
    SUBA(7);
    __syncthreads();
    if (tid == 0) { mbar_inval(&s_bar[0]); mbar_inval(&s_bar[1]); }
  }
}

// Token split of the per-token tail (final adaRMS + action_out + Euler, action_in): with G >= 2T
// blocks, token t is handled by np = 3 (t < G - 2T) or 2 blocks ("parts"); with fewer blocks each
// block loops over whole tokens (np = 1). Returns false if this block owns no item.
struct TokItem { int t, q, np; };
__device__ __forceinline__ bool tok_item(int b, TokItem& it) {
  const int G = gridDim.x;
  if (G < 2 * T) { it.t = b; it.q = 0; it.np = 1; return b < T; }
  const int n3 = min(T, G - 2 * T);
  if (b < 3 * n3) { it.t = b / 3; it.q = b % 3; it.np = 3; return true; }
  const int bb = b - 3 * n3;
  it.t = n3 + bb / 2; it.q = bb % 2; it.np = 2;
  return it.t < T;
}

// Part q of np of h[t] = action_in(x[t]) (FP32): output groups of 4 [256 q / np, 256 (q+1) / np),
// the pre-scaled bf16 attn-norm input of layer 0, and the token's sum of squares. With np > 1
// each part stores its partial sum in ss_part[t][q]; the last part to arrive on the token's
// counter (round-th arrival epoch, monotonic within the launch) sums them in part order.
__device__ void action_in_part(const Params& p, const TokItem& it, int step, int round,
                               const float* xs, float* red8) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int t = it.t;
  const int g0 = (WD / 4) * it.q / it.np, g1 = (WD / 4) * (it.q + 1) / it.np;
  const int gi = g0 + tid;
  float sq = 0.f;
  if (gi < g1) {
    float acc[4];
#pragma unroll
    for (int i = 0; i < 4; i++) acc[i] = __ldg(p.ain_b + gi * 4 + i);
#pragma unroll
    for (int a4 = 0; a4 < AD; a4 += 4) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float4 wv = __ldg((const float4*)(p.ain_w + (gi * 4 + i) * AD + a4));
        acc[i] = fmaf(xs[a4 + 0], wv.x, acc[i]);
        acc[i] = fmaf(xs[a4 + 1], wv.y, acc[i]);
        acc[i] = fmaf(xs[a4 + 2], wv.z, acc[i]);
        acc[i] = fmaf(xs[a4 + 3], wv.w, acc[i]);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) sq += acc[i] * acc[i];
    *(float4*)(p.h + t * WD + gi * 4) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    // pre-scaled BF16 input of the attn norm of layer 0 (and its shift row)
    const float* md = p.mod + ((size_t)0 * NS + step) * MODW;
    const float4 sc = *(const float4*)(md + gi * 4);
    uint2 o;
    o.x = pack_bf16(acc[0] * (1.f + sc.x), acc[1] * (1.f + sc.y));
    o.y = pack_bf16(acc[2] * (1.f + sc.z), acc[3] * (1.f + sc.w));
    *(uint2*)(p.hb + t * WD + gi * 4) = o;
    if (t == 0) {
      const float4 sh = *(const float4*)(md + WD + gi * 4);
      o.x = pack_bf16(sh.x, sh.y);
      o.y = pack_bf16(sh.z, sh.w);
      *(uint2*)(p.hb + T * WD + gi * 4) = o;
    }
  }
  sq = warp_sum(sq);
  __syncthreads();
  if (lane == 0) red8[w] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
    for (int i = 0; i < NW; i++) tot += red8[i];
    if (it.np == 1) {
      p.ss[64 + t] = tot;
    } else {
      float* sp = (float*)(p.cnt + CNT_SSP) + t * 3;
      sp[it.q] = tot;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                   : "=r"(old) : "l"(p.cnt + CNT_TSS + t) : "memory");
      if (old == it.np * (round + 1) - 1) {
        float s = 0.f;
        for (int q = 0; q < it.np; q++) s += __ldcg(sp + q);
        p.ss[64 + t] = s;
      }
    }
  }
}

// ---------------------------------------------------------------------------------------
// Final adaRMS + action_out (FP32) + Euler update; then action_in of the next step.
// Part q of token t computes outputs [32 q / np, 32 (q+1) / np) of action_out (identical
// arithmetic to one block doing all 32), stores x_new to out, then (if a next step follows)
// exchanges x with the token's other parts through out and a per-token counter (release add,
// acquire poll, np arrivals per step) and computes its share of the next action_in.
// The h[t] reads of every part precede its arrival, so no part overwrites h[t] early.
__device__ void final_phase(const Params& p, int step, unsigned char* smem) {
  float* nrm = (float*)smem;
  __shared__ float xs[AD], red8[NW];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const float* md = p.mod + ((size_t)(2 * NL) * NS + step) * MODW;
  const float dt = -1.0f / NS;
  const int nbi = gridDim.x >= 2 * T ? (int)gridDim.x : T;
  for (int b = blockIdx.x; b < nbi; b += gridDim.x) {
    TokItem it;
    if (!tok_item(b, it)) continue;
    const int t = it.t;
    const float4 hv = *(const float4*)(p.h + t * WD + tid * 4);
    float ss = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    ss = warp_sum(ss);
    if (lane == 0) red8[w] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < NW; i++) tot += red8[i];
    const float rs = rsqrtf(tot * (1.f / WD) + 1e-6f);
    {
      const int k = tid * 4;
      nrm[k + 0] = hv.x * rs * (1.f + md[k + 0]) + md[WD + k + 0];
      nrm[k + 1] = hv.y * rs * (1.f + md[k + 1]) + md[WD + k + 1];
      nrm[k + 2] = hv.z * rs * (1.f + md[k + 2]) + md[WD + k + 2];
      nrm[k + 3] = hv.w * rs * (1.f + md[k + 3]) + md[WD + k + 3];
    }
    __syncthreads();
    const int a0 = AD * it.q / it.np, a1 = AD * (it.q + 1) / it.np;
    for (int a = a0 + w; a < a1; a += NW) {
      float acc = 0.f;
#pragma unroll
      for (int k = lane * 4; k < WD; k += 128) {
        const float4 wv = __ldg((const float4*)(p.aout_w + a * WD + k));
        const float4 nv = *(const float4*)(nrm + k);
        acc += wv.x * nv.x + wv.y * nv.y + wv.z * nv.z + wv.w * nv.w;
      }
      acc = warp_sum(acc);
      if (lane == 0) {
        const float v = acc + __ldg(p.aout_b + a);
        const float xn = p.out[t * AD + a] + dt * v;
        p.out[t * AD + a] = xn;
        xs[a] = xn;
      }
    }
    __syncthreads();
    if (step < NS - 1) {
      if (it.np > 1) {
        if (tid == 0) {
          int* c = p.cnt + CNT_TOK + t;
          asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(c) : "memory");
          const int need = it.np * (step + 1);
          int v;
          do {
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
          } while (v < need);
        }
        __syncthreads();
        if (tid < AD) xs[tid] = __ldcg(p.out + t * AD + tid);
        __syncthreads();
      }
      action_in_part(p, it, step + 1, step + 1, xs, red8);
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------------------
#ifdef PI05_PROF
#define MARK(i) do { if (blockIdx.x == 0 && threadIdx.x == 0) g_prof[(i)] = gtimer(); } while (0)
#else
#define MARK(i) do {} while (0)
#endif
// ---------------------------------------------------------------------------------------
// Grid barrier. The blocks are split into GBAR_K groups (block b in group b % GBAR_K); each
// group has its own u32 arrival counter in its own 128 B line, so same-address atomics are spread
// over GBAR_K L2 lines. Counters only grow during a launch: after the n-th barrier, counter j
// holds n * (blocks in group j).
//   arrive(): CTA barrier, then thread 0 does a fire-and-forget gpu-scope release add on its
//     group's counter (cumulative over the whole CTA's prior writes through bar.sync).
//   wait():   lanes j < GBAR_K of warp 0 poll counter j with gpu-scope acquire loads until it
//     reaches its target (computed in registers, no returned atomic), then a CTA barrier, so
//     every thread sees every block's pre-arrive writes.
//   exit():   after its last wait each block adds 1 to a separate exit counter; the block that
//     arrives last there (all others are past their last wait) stores 0 to every counter, so the
//     next launch or graph replay starts from 0 with no host reset.
// Requires co-residency of all blocks (cooperative launch). Layout: word[32 * j] = counter j,
// word[32 * GBAR_K] = exit counter; GBAR_WORDS u32 in total, zeroed once at allocation.
#ifndef PI05_GBAR_K
#define PI05_GBAR_K 1
#endif
constexpr int GBAR_K = PI05_GBAR_K;
constexpr int GBAR_WORDS = 32 * (GBAR_K + 1);
static_assert(GBAR_K >= 1 && GBAR_K <= 32, "GBAR_K must fit one warp of pollers");
struct GridBarrier {
  unsigned* word;
  unsigned n;  // barriers arrived at so far by this block
  __device__ __forceinline__ void arrive() {
    __syncthreads();
    n++;
    if (threadIdx.x == 0)
      asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(word + 32 * (blockIdx.x % GBAR_K))
                   : "memory");
  }
  __device__ __forceinline__ void wait() {
    if (threadIdx.x < GBAR_K) {
      const unsigned j = threadIdx.x;
      const unsigned need = n * ((gridDim.x - j + GBAR_K - 1) / GBAR_K);
      const unsigned* w = word + 32 * j;
      unsigned v;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(w) : "memory");
      } while ((int)(v - need) < 0);
    }
    __syncthreads();
  }
  __device__ __forceinline__ void sync() { arrive(); wait(); }
  // Call once per block after the block's last wait(); no barrier may follow in this launch.
  __device__ __forceinline__ void exit() {
    if (threadIdx.x == 0) {
      const unsigned old = atomicAdd(word + 32 * GBAR_K, 1u);
      if (old == gridDim.x - 1) {
        for (int j = 0; j < GBAR_K; j++) atomicExch(word + 32 * j, 0u);
        atomicExch(word + 32 * GBAR_K, 0u);
      }
    }
  }
};

__global__ void __launch_bounds__(NT, 1) pi05_kernel(Params p) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  // Dynamic smem base aligned to 1 KB, so the slab / ring layout does not depend on the
  // size of the static shared variables.
  unsigned char* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  GridBarrier gbar{p.bar, 0u};
  const int tid = threadIdx.x;
  const int gtid = blockIdx.x * NT + tid, gstride = gridDim.x * NT;

  // Suffix positions start after the valid prefix tokens (read from the mask).
  __shared__ int s_pos;
  if (tid == 0) s_pos = 0;
  __syncthreads();
  {
    int cnt = 0;
    for (int i = tid; i < NP; i += NT) cnt += p.mask[i] != 0;
    atomicAdd(&s_pos, cnt);
  }
  __syncthreads();
  const int pos0 = s_pos;
  static_assert(512 >= 148 && 256 >= 148, "ring assumes every block owns gate/up and down units");
  ring_init();
  __syncthreads();
  int apar = 0;  // activation slab loads (block-uniform)
  int cons = 0;  // half-units consumed from the weight ring (uniform over the block)
  if (tid >= NT - 32) ring_fill(p, 0, smem);  // first gate/up weights stream in during setup
#ifdef PI05_PROF
  MARK(1500);
  for (int i = 0; i < 100; i++) gbar.sync();
  MARK(1501);
  if (blockIdx.x == 0 && threadIdx.x == 0) g_prof[1800] = clock64();
#endif
  MARK(0);

  // init: counters, x = noise, time embeddings (FP64 as openpi/LeRobot)
  if (blockIdx.x == 0)
    for (int i = tid; i < CNT_TOTAL; i += NT) p.cnt[i] = 0;
  for (int i = gtid; i < T * AD; i += gstride) p.out[i] = p.noise[i];
  for (int i = gtid; i < T * 128; i += gstride) {  // RoPE table of this call's positions
    const float ang = (float)(pos0 + (i >> 7)) * p.inv_freq[i & 127];
    float sn, cs;
    sincosf(ang, &sn, &cs);
    p.rope[i] = make_float2(cs, sn);
  }
  for (int i = gtid; i < NS * WD; i += gstride) {
    const int s = i / WD, k = i % WD, f = k % (WD / 2);
    const double stepd = 1.0 / (WD / 2 - 1);
    const double frac = f < (WD / 2) / 2 ? f * stepd : 1.0 - (WD / 2 - 1 - f) * stepd;
    const double period = 4e-3 * pow(4.0 / 4e-3, frac);
    const float tf = (float)(1.0 + (double)s * (-1.0 / NS));
    const double phase = (double)tf * ((1.0 / period) * 2.0 * 3.141592653589793);
    p.emb[i] = (float)(k < WD / 2 ? sin(phase) : cos(phase));
  }
  gbar.sync();

  float* rhs = (float*)smem;
  MARK(1);
  load_rhs(p.emb, rhs);
  __syncthreads();
  gemv10<1>(WD, rhs, [&](int r) { return p.tin_w + (size_t)r * WD; },
         [&](int r, int s, float v) { p.cond1[s * WD + r] = silu(v + __ldg(p.tin_b + r)); });
  gbar.sync();

  MARK(2);
  load_rhs(p.cond1, rhs);
  __syncthreads();
  gemv10<1>(WD, rhs, [&](int r) { return p.tout_w + (size_t)r * WD; },
         [&](int r, int s, float v) { p.cond[s * WD + r] = silu(v + __ldg(p.tout_b + r)); });
  gbar.sync();

  MARK(3);
  load_rhs(p.cond, rhs);
  __syncthreads();
  gemv10(NNORM * MODW, rhs,
         [&](int r) {
           const int nidx = r / MODW, j = r % MODW;
           if (nidx < 2 * NL) {
             const float* base = (nidx & 1) ? p.fn_w : p.an_w;
             return base + ((size_t)(nidx >> 1) * MODW + j) * WD;
           }
           return p.final_w + (size_t)j * WD;
         },
         [&](int r, int s, float v) {
           const int nidx = r / MODW, j = r % MODW;
           float b;
           if (nidx < 2 * NL) b = __ldg(((nidx & 1) ? p.fn_b : p.an_b) + (nidx >> 1) * MODW + j);
           else b = __ldg(p.final_b + j);
           p.mod[((size_t)nidx * NS + s) * MODW + j] = v + b;
         });
  gbar.sync();  // modulation complete: action_in writes the pre-scaled norm input
  // action_in for step 0 from the noise
  {
    __shared__ float xs0[AD], red0[NW];
    const int nbi = gridDim.x >= 2 * T ? (int)gridDim.x : T;
    for (int b = blockIdx.x; b < nbi; b += gridDim.x) {
      TokItem it;
      if (!tok_item(b, it)) continue;
      __syncthreads();
      if (tid < AD) xs0[tid] = __ldg(p.noise + it.t * AD + tid);
      __syncthreads();
      action_in_part(p, it, 0, 0, xs0, red0);
    }
  }
  gbar.sync();

  for (int step = 0; step < NS; step++) {
    for (int layer = 0; layer < NL; layer++) {
      const int mb = 8 + (step * NL + layer) * 5;
      if (layer == 0) MARK(4 + (step == 0 ? 0 : 1));
      gemm_phase<0>(p, layer, step, pos0, smem, cons, apar);
      gbar.sync();
      MARK(mb + 0);
      l2_prefetch_first_unit<2>(p, layer);  // o_proj first tile, lands during attention
      l2_prefetch_mod_rows(p, layer, step);  // o_proj/down epilogue mod rows
      attn_phase(p, layer, smem);
      gbar.sync();
      MARK(mb + 1);
      gemm_phase<2>(p, layer, step, pos0, smem, cons, apar);
      gbar.sync();
      MARK(mb + 2);
      gemm_phase<1>(p, layer, step, pos0, smem, cons, apar);
      gbar.sync();
      MARK(mb + 3);
      if (layer == NL - 1) {
        // L2 prefetch of the final phase's FP32 weights (action_out, action_in: 2 x 128 KB),
        // spread over the grid, while the last down runs.
        constexpr int NLINE = 2 * AD * WD * 4 / 128;
        const int per = (NLINE + gridDim.x - 1) / gridDim.x;
        if (tid < per) {
          const int l = blockIdx.x * per + tid;
          if (l < NLINE) {
            const char* a = l < NLINE / 2 ? (const char*)p.aout_w + l * 128
                                          : (const char*)p.ain_w + (l - NLINE / 2) * 128;
            asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(a));
          }
        }
      }
      if (layer + 1 < NL) l2_prefetch_first_unit<0>(p, layer + 1);  // next QKV first tile
      else if (step + 1 < NS) l2_prefetch_first_unit<0>(p, 0);
      gemm_phase<3>(p, layer, step, pos0, smem, cons, apar);
      gbar.sync();
      MARK(mb + 4);
    }
    final_phase(p, step, smem);
    if (step + 1 < NS) gbar.sync();
    MARK(1000 + step);
  }
  gbar.exit();
#ifdef PI05_PROF
  if (blockIdx.x == 0 && threadIdx.x == 0) g_prof[1801] = clock64();
#endif
}

// ---------------------------------------------------------------------------------------
static int g_grid = 0;

int64_t setup() {
  cudaError_t e = cudaFuncSetAttribute(pi05_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_ALLOC);
  TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(e));
  int dev = 0, sms = 0, nb = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, pi05_kernel, NT, SMEM_ALLOC);
  TORCH_CHECK(e == cudaSuccess && nb >= 1, "occupancy: ", cudaGetErrorString(e), " nb=", nb);
  // 2-CTA clusters (activation slab multicast): as many co-resident pairs as fit.
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.gridDim = dim3(sms * nb / 2 * 2); cfg.blockDim = dim3(NT); cfg.dynamicSmemBytes = SMEM_ALLOC;
  cfg.attrs = at; cfg.numAttrs = 1;
  int ncl = 0;
  e = cudaOccupancyMaxActiveClusters(&ncl, (void*)pi05_kernel, &cfg);
  TORCH_CHECK(e == cudaSuccess && ncl >= 1, "cluster occupancy: ", cudaGetErrorString(e), " n=", ncl);
  g_grid = 2 * ncl < sms * nb ? 2 * ncl : sms * nb / 2 * 2;
  // Multicast needs both CTAs of a pair to load each QKV / gate/up slab: every block must own
  // at least one of the 160 QKV units.
  TORCH_CHECK(g_grid <= 160, "grid ", g_grid, " > 160 QKV units");
  return g_grid;
}

template <class X>
static X* ptr(const torch::Tensor& t) { return reinterpret_cast<X*>(t.data_ptr()); }

void run(std::vector<torch::Tensor> t) {
  TORCH_CHECK(g_grid > 0, "setup() not called");
  TORCH_CHECK(t.size() == 45, "expected 45 tensors");
  Params p;
  int i = 0;
  p.noise = ptr<const float>(t[i++]);
  p.ain_w = ptr<const float>(t[i++]);
  p.ain_b = ptr<const float>(t[i++]);
  p.tin_w = ptr<const float>(t[i++]);
  p.tin_b = ptr<const float>(t[i++]);
  p.tout_w = ptr<const float>(t[i++]);
  p.tout_b = ptr<const float>(t[i++]);
  p.aout_w = ptr<const float>(t[i++]);
  p.aout_b = ptr<const float>(t[i++]);
  p.wq = ptr<const bf16>(t[i++]);
  p.wk = ptr<const bf16>(t[i++]);
  p.wv = ptr<const bf16>(t[i++]);
  p.wo = ptr<const bf16>(t[i++]);
  p.wg = ptr<const bf16>(t[i++]);
  p.wu = ptr<const bf16>(t[i++]);
  p.wd = ptr<const bf16>(t[i++]);
  p.an_w = ptr<const float>(t[i++]);
  p.an_b = ptr<const float>(t[i++]);
  p.fn_w = ptr<const float>(t[i++]);
  p.fn_b = ptr<const float>(t[i++]);
  p.final_w = ptr<const float>(t[i++]);
  p.final_b = ptr<const float>(t[i++]);
  p.prefix_k = ptr<const bf16>(t[i++]);
  p.prefix_v = ptr<const bf16>(t[i++]);
  p.mask = ptr<const uint8_t>(t[i++]);
  p.inv_freq = ptr<const float>(t[i++]);
  p.out = ptr<float>(t[i++]);
  p.emb = ptr<float>(t[i++]);
  p.cond1 = ptr<float>(t[i++]);
  p.cond = ptr<float>(t[i++]);
  p.mod = ptr<float>(t[i++]);
  p.h = ptr<float>(t[i++]);
  p.q = ptr<bf16>(t[i++]);
  p.ks = ptr<bf16>(t[i++]);
  p.vs = ptr<bf16>(t[i++]);
  p.attn_out = ptr<bf16>(t[i++]);
  p.gated = ptr<bf16>(t[i++]);
  p.apart = ptr<float>(t[i++]);
  p.aml = ptr<float>(t[i++]);
  p.gpart = ptr<float>(t[i++]);
  TORCH_CHECK(t[i].numel() >= CNT_WORDS, "counter buffer too small");
  p.cnt = ptr<int>(t[i++]);
  p.ss = ptr<float>(t[i++]);
  p.bar = ptr<unsigned>(t[i++]);
  p.hb = ptr<bf16>(t[i++]);
  p.rope = ptr<float2>(t[i++]);
  void* args[] = {&p};
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeCooperative;
  at[0].val.cooperative = 1;
  at[1].id = cudaLaunchAttributeClusterDimension;
  at[1].val.clusterDim.x = 2; at[1].val.clusterDim.y = 1; at[1].val.clusterDim.z = 1;
  cfg.gridDim = dim3(g_grid); cfg.blockDim = dim3(NT); cfg.dynamicSmemBytes = SMEM_ALLOC;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.attrs = at; cfg.numAttrs = 2;
  (void)args;
  cudaError_t e = cudaLaunchKernelEx(&cfg, pi05_kernel, p);
  TORCH_CHECK(e == cudaSuccess, "cudaLaunchKernelEx: ", cudaGetErrorString(e));
}

std::vector<int64_t> prof() {
  std::vector<int64_t> v(2048, 0);
#ifdef PI05_PROF
  cudaMemcpyFromSymbol(v.data(), g_prof, sizeof(unsigned long long) * 2048);
#endif
  return v;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prof", &prof);
  m.def("setup", &setup);
  m.def("run", &run);
}
