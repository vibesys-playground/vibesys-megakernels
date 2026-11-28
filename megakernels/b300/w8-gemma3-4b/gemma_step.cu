// Single-launch (persistent, one block per SM) megakernel for one Gemma-3-4B W8A16
// decode step, batch 1, context 128.
//
// Layout of this file (one section per phase, so later work can own one each):
//   0. Geometry, parameters, common helpers (loads, reductions, timeline hook)
//   1. Phase RN    : residual add + gemma RMSNorm into shared memory (redundant per block),
//                    split in rn_pre (inside the previous barrier) and rn_fin
//   2. Phase QKV   : int8 GEMV  q|k|v = Wqkv * xn
//   3. Phase ATTN  : q/k RMSNorm, RoPE, k/v write, attention over 129 keys (GQA pair x d-slice)
//   4. Phase WO    : int8 GEMV  o = Wo * attn
//   5. Phase GATEUP: int8 GEMV  h = gelu_tanh(Wg * xn) * (Wu * xn)
//   6. Phase DOWN  : int8 GEMV  d = Wd * h
//   7. Phase LMHEAD: bf16 GEMV  logits = embed * rms(x), per-block argmax
//   8. Phase ARGMAX: final argmax over block winners
//   9. The megakernel (phase schedule and grid barriers) and the host launcher
//
// Per layer schedule (5 grid barriers):
//   [RN(ln4 of prev layer, ln1) + QKV] | [ATTN] | [WO] | [RN(ln2, ln3) + GATEUP] | [DOWN] |
// Final: [RN(ln4, fnorm) + LMHEAD] | [ARGMAX]
//
// The residual stream x is BF16 (as in the reference) and ping-pongs between two global
// buffers: every block recomputes x_new = x + rms(delta) redundantly from L2, block 0
// writes it to the other buffer.
//
// Rounding points follow reference/megabench/tasks/gemma.py: BF16 outputs of every
// GEMV, FP32 accumulation, per-row FP32 scale applied to the FP32 dot product.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>


// ===========================================================================
// 0. Geometry, parameters, helpers
// ===========================================================================
namespace geom {
constexpr int L = 34;
constexpr int H = 2560;
constexpr int QH = 8;
constexpr int KVH = 4;
constexpr int D = 256;
constexpr int QD = QH * D;     // 2048
constexpr int KD = KVH * D;    // 1024
constexpr int QKV = QD + 2 * KD;  // 4096
constexpr int I = 10240;
constexpr int V = 262144;
constexpr int CTX = 128;
constexpr int NKEYS = CTX + 1;
constexpr float EPS = 1e-6f;
}  // namespace geom

constexpr int THREADS = 512;
constexpr int WARPS = THREADS / 32;

typedef __nv_bfloat16 bf16;

struct Params {
  // inputs
  const int64_t* token;
  const bf16* embed;              // [V, H]
  const bf16 *ln1, *ln2, *ln3, *ln4;  // [L, H]
  const bf16 *qn, *kn;            // [L, D]
  const bf16* fnorm;              // [H]
  const int8_t *wq, *wk, *wv, *wo, *wg, *wu, *wd;
  const float *sq, *sk, *sv, *so, *sg, *su, *sd;
  const bf16 *kcache, *vcache;    // [L, CTX, KVH, D]
  // outputs
  float* logits;                  // [V]
  int64_t* next_token;            // []
  bf16* k_write;                  // [L, KVH, D]
  bf16* v_write;                  // [L, KVH, D]
  // scratch (global, rewritten every call)
  bf16* xbuf;                     // [2, H] residual ping-pong
  bf16* qkv;                      // [QKV]
  bf16* attn;                     // [QD]
  bf16* delta;                    // [H]   wo / down output
  bf16* hbuf;                     // [I]
  float* rope_cs;                 // [2 (local,global), 2 (cos,sin), D/2]  (bf16-exact values)
  float* best_val;                // [gridDim]
  int* best_idx;                  // [gridDim]
  unsigned long long* timeline;   // optional, MK_TIMELINE only
  unsigned long long* bar;        // grid barrier counter (zeroed once in build, monotonic)
  float embed_scale;              // bf16(sqrt(H))
};

// ---- timeline hook (compiled out unless MK_TIMELINE) ----------------------
// Records globaltimer at start/end of each phase per block:
// timeline[(event * 2 + {0 start,1 end}) * gridDim.x + blockIdx.x]
#ifdef MK_TIMELINE
__device__ __forceinline__ unsigned long long mk_now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define TL_BEGIN(p, ev) do { if (threadIdx.x == 0) (p).timeline[((ev) * 2 + 0) * gridDim.x + blockIdx.x] = mk_now(); } while (0)
#define TL_END(p, ev)   do { if (threadIdx.x == 0) (p).timeline[((ev) * 2 + 1) * gridDim.x + blockIdx.x] = mk_now(); } while (0)
#else
#define TL_BEGIN(p, ev) do {} while (0)
#define TL_END(p, ev) do {} while (0)
#endif
// event ids: layer * 5 + {0 qkv, 1 attn, 2 wo, 3 gateup, 4 down}; L*5 lmhead; L*5+1 argmax
constexpr int TL_EVENTS = geom::L * 5 + 2;

__device__ __forceinline__ float bf(float v) {  // round to bf16 and back
  return __bfloat162float(__float2bfloat16_rn(v));
}
__device__ __forceinline__ float ldbf(const bf16* p) { return __bfloat162float(*p); }
// Coherent (L2) load of data produced earlier in this launch by other blocks.
__device__ __forceinline__ float ldcg_bf(const bf16* p) {
  unsigned short u = __ldcg(reinterpret_cast<const unsigned short*>(p));
  return __bfloat162float(__ushort_as_bfloat16(u));
}
__device__ __forceinline__ uint4 ld_stream(const void* p) {  // read-only weight stream
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
// Block-wide sum; `red` is >= WARPS floats of shared memory. All threads get the result.
__device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = (l < WARPS) ? red[l] : 0.f;
  return warp_sum(t);
}

// Grid-wide barrier for a plain launch whose blocks are all co-resident (grid = #SMs,
// one block per SM). The 64-bit counter only grows: each barrier adds gridDim.x, and a
// block waits until the counter reaches the next multiple of gridDim.x.
// Split in arrive / wait so a block can issue loads that do not depend on the barrier
// (rn_pre) while it waits; thread 0 issues them after its arrival, so the fence before
// the arrival does not wait for them.
__device__ __forceinline__ unsigned long long grid_arrive(unsigned long long* bar) {
  __syncthreads();
  unsigned long long target = 0;
  if (threadIdx.x == 0) {
    const unsigned long long n = gridDim.x;
    unsigned long long ticket;
    __threadfence();
    asm volatile("atom.add.acq_rel.gpu.u64 %0, [%1], 1;" : "=l"(ticket) : "l"(bar) : "memory");
    target = (ticket / n + 1) * n;
  }
  return target;
}
__device__ __forceinline__ void grid_wait(unsigned long long* bar, unsigned long long target) {
  if (threadIdx.x == 0) {
    unsigned long long cur;
    do {
      asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(cur) : "l"(bar) : "memory");
    } while (cur < target);
  }
  __syncthreads();
}
__device__ __forceinline__ void grid_barrier(unsigned long long* bar) {
  grid_wait(bar, grid_arrive(bar));
}

// 16 int8 (one uint4) dot 16 bf16 activations (two uint4 from shared memory).
__device__ __forceinline__ float dot16_i8(uint4 w, const uint4* xs) {
  uint4 a = xs[0], b = xs[1];
  const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
  const uint32_t xx[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float wf = (float)(int8_t)((ww[i] >> (8 * j)) & 0xff);
      uint32_t xp = xx[i * 2 + (j >> 1)];
      float xf = __uint_as_float((j & 1) ? (xp & 0xffff0000u) : (xp << 16));
      acc = fmaf(wf, xf, acc);
    }
  }
  return acc;
}
// 8 bf16 weights dot 8 bf16 activations.
__device__ __forceinline__ float dot8_bf16(uint4 w, uint4 x) {
  const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
  const uint32_t xx[4] = {x.x, x.y, x.z, x.w};
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    acc = fmaf(__uint_as_float(ww[i] << 16), __uint_as_float(xx[i] << 16), acc);
    acc = fmaf(__uint_as_float(ww[i] & 0xffff0000u), __uint_as_float(xx[i] & 0xffff0000u), acc);
  }
  return acc;
}

// Warp dot of one int8 row of length K with bf16 activations in shared memory.
// Result is valid in all lanes (unscaled FP32).
template <int K>
__device__ __forceinline__ float warp_dot_i8(const int8_t* row, const bf16* xs) {
  static_assert(K % 512 == 0, "K must be a multiple of 512");
  constexpr int IT = K / 512;
  const int lane = threadIdx.x & 31;
  const uint4* r = reinterpret_cast<const uint4*>(row);
  const uint4* x = reinterpret_cast<const uint4*>(xs);
  float acc = 0.f;
#pragma unroll (IT <= 5 ? IT : 4)
  for (int it = 0; it < IT; ++it) {
    const int c = it * 32 + lane;  // uint4 chunk of 16 int8
    acc += dot16_i8(ld_stream(r + c), x + 2 * c);
  }
  return warp_sum(acc);
}

// Global warp index / count for row-parallel GEMVs over the whole grid.
__device__ __forceinline__ int gwarp() { return blockIdx.x * WARPS + (threadIdx.x >> 5); }
__device__ __forceinline__ int nwarps() { return gridDim.x * WARPS; }

// ===========================================================================
// 1. Phase RN: residual + RMSNorm (gemma: (1 + w), weight applied before the bf16 cast)
// ===========================================================================
// Split in two so that only `delta` is read after the grid barrier that publishes it:
//   rn_pre (issued by the producing phase's block just before that barrier) loads the
//     residual x (written by block 0 at least one barrier earlier) and the two ln weight
//     vectors (inputs) into registers. Layer-0 entry: x = bf16(embed[token] * embed_scale).
//   rn_fin (after the barrier): x_new = bf16(x + bf16(rms(delta, w_post))) if delta, else x;
//     xs[i] = bf16(rms(x_new, w_pre)); block 0 stores x_new to x_out (if non-null).
// Each thread owns elements threadIdx.x + i * THREADS, i < 5 (H / THREADS).
constexpr int RN_PER = geom::H / THREADS;
static_assert(geom::H % THREADS == 0, "");
struct RnPre {
  float x[RN_PER];
  uint32_t w[RN_PER];  // bf16 bits: low half w_post, high half w_pre
};

__device__ __forceinline__ unsigned short ldg_u16(const bf16* p) {
  return __ldg(reinterpret_cast<const unsigned short*>(p));
}

__device__ __forceinline__ void rn_pre(RnPre& r, const Params& p, const bf16* x_in,
                                       const bf16* w_post, const bf16* w_pre) {
  using namespace geom;
  const bf16* e = x_in;
  if (x_in == nullptr) e = p.embed + (size_t)__ldg(p.token) * H;
#pragma unroll
  for (int i = 0; i < RN_PER; ++i) {
    const int k = threadIdx.x + i * THREADS;
    r.x[i] = x_in == nullptr ? bf(ldbf(e + k) * p.embed_scale) : ldcg_bf(x_in + k);
    const uint32_t lo = w_post != nullptr ? ldg_u16(w_post + k) : 0u;
    r.w[i] = lo | ((uint32_t)ldg_u16(w_pre + k) << 16);
  }
}

// Block-wide sum on 16 private smem slots: no leading __syncthreads. The caller makes sure
// no thread still reads `red[0..WARPS)` from an earlier use (rn_fin's two sums use disjoint
// slots, and every earlier use is behind a __syncthreads). Same summation order as block_sum.
__device__ __forceinline__ float block_sum_slots(float v, float* red) {
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = (l < WARPS) ? red[l] : 0.f;
  return warp_sum(t);
}

__device__ void rn_fin(const RnPre& pre, const bf16* delta, bf16* x_out, bf16* xs,
                       float* red) {
  using namespace geom;
  float xv[RN_PER];
#pragma unroll
  for (int i = 0; i < RN_PER; ++i) xv[i] = pre.x[i];
  if (delta != nullptr) {
    float dv[RN_PER];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < RN_PER; ++i) {
      dv[i] = ldcg_bf(delta + threadIdx.x + i * THREADS);
      ss += dv[i] * dv[i];
    }
    ss = block_sum_slots(ss, red);
    const float r = rsqrtf(ss / (float)H + EPS);
#pragma unroll
    for (int i = 0; i < RN_PER; ++i) {
      const float sc = 1.f + __uint_as_float(pre.w[i] << 16);
      xv[i] = bf(xv[i] + bf((dv[i] * r) * sc));
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < RN_PER; ++i) ss += xv[i] * xv[i];
  ss = block_sum_slots(ss, red + WARPS);
  const float r = rsqrtf(ss / (float)H + EPS);
#pragma unroll
  for (int i = 0; i < RN_PER; ++i) {
    const int k = threadIdx.x + i * THREADS;
    const float sc = 1.f + __uint_as_float(pre.w[i] & 0xffff0000u);
    xs[k] = __float2bfloat16_rn((xv[i] * r) * sc);
    if (x_out != nullptr && blockIdx.x == 0) x_out[k] = __float2bfloat16_rn(xv[i]);
  }
  __syncthreads();
}

// Copy a bf16 vector produced by other blocks into shared memory.
__device__ __forceinline__ void load_vec_smem(const bf16* src, bf16* xs, int n) {
  const uint4* s = reinterpret_cast<const uint4*>(src);
  uint4* d = reinterpret_cast<uint4*>(xs);
  for (int i = threadIdx.x; i < n / 8; i += THREADS) d[i] = __ldcg(s + i);
  __syncthreads();
}

// ===========================================================================
// 2. Phase QKV: q|k|v = W * xn   (rows 0..2047 q, 2048..3071 k, 3072..4095 v)
// ===========================================================================
__device__ void phase_qkv(const Params& p, int layer, const bf16* xs) {
  using namespace geom;
  const size_t lq = (size_t)layer * QD * H, lk = (size_t)layer * KD * H;
  for (int r = gwarp(); r < QKV; r += nwarps()) {
    const int8_t* W;
    float s;
    if (r < QD) {
      W = p.wq + lq + (size_t)r * H; s = __ldg(p.sq + layer * QD + r);
    } else if (r < QD + KD) {
      const int rr = r - QD;
      W = p.wk + lk + (size_t)rr * H; s = __ldg(p.sk + layer * KD + rr);
    } else {
      const int rr = r - QD - KD;
      W = p.wv + lk + (size_t)rr * H; s = __ldg(p.sv + layer * KD + rr);
    }
    float acc = warp_dot_i8<H>(W, xs);
    if ((threadIdx.x & 31) == 0) p.qkv[r] = __float2bfloat16_rn(acc * s);
  }
}

// ===========================================================================
// 3. Phase ATTN: GQA-paired, d-sliced (blocks 0..KVH*ATTN_S-1)
// ===========================================================================
// RoPE tables: cos/sin of position CTX for theta 1e4 (factor 1) and 1e6 (factor 8),
// computed in FP64 like the reference, then rounded FP64 -> FP32 -> BF16.
__device__ void phase_rope_tables(const Params& p) {
  using namespace geom;
  if (blockIdx.x != 0) return;
  const int t = threadIdx.x;
  if (t < D) {  // t in [0,256): half 0 = local, half 1 = global
    const int which = t / (D / 2), i = t % (D / 2);
    const double theta = which ? 1000000.0 : 10000.0;
    const double factor = which ? 8.0 : 1.0;
    const double inv = pow(theta, -(double)(2 * i) / (double)D);
    const double ph = ((double)CTX / factor) * inv;
    p.rope_cs[which * D + i] = bf((float)cos(ph));
    p.rope_cs[which * D + D / 2 + i] = bf((float)sin(ph));
  }
}

// Block b handles kv head b / ATTN_S (both of its q heads) and the d-slice b % ATTN_S of
// the output. Every block computes all 129 scores and the full softmax of its two q heads
// (redundantly across the slices of one kv head, bitwise identically), then P*V for its
// slice only. All K rows and the block's V slice are loaded into registers at phase entry,
// right after the few small qkv-side loads, so the KV round trip overlaps norms and RoPE.
constexpr int ATTN_S = 8;                              // d-slices per kv head
constexpr int ATTN_BLOCKS = geom::KVH * ATTN_S;        // 32
constexpr int ATTN_DS = geom::D / ATTN_S;              // 32 dims per slice
constexpr int ATTN_KPW = geom::CTX / WARPS;            // 8 cached keys per warp
static_assert(ATTN_DS == 32 && ATTN_KPW == 8, "layout below assumes S=8, 16 warps");
static_assert(geom::CTX * (ATTN_DS / 8) == THREADS, "one V uint4 per thread");

struct AttnSmem {
  // Phase-local scratch; regions are reused across the phase (see phase_attn).
  union {
    struct {
      bf16 qr[2 * geom::D];            // roped q, 2 heads        [0, 1024)
      bf16 kr[geom::D];                // roped k                 [1024, 1536)
      float sc[2][geom::NKEYS + 3];    // scores                  [1536, 2592)
    } a;
    float part[WARPS][2 * ATTN_DS];    // per-warp P*V partials (overlays all, after S4)
  } u;
  float red[32];  // also used by phase_residual_norm
};

// One step of a butterfly reduce-scatter over lane bit OFF: v[0..N) -> v[0..N/2), where
// v[i] now holds the sum over the lane pair of original index i + (lane & OFF ? N/2 : 0).
template <int N, int OFF>
__device__ __forceinline__ void attn_rs_step(float* v, int lane) {
  const bool up = (lane & OFF) != 0;
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    const float send = up ? v[i] : v[i + N / 2];
    const float keep = up ? v[i + N / 2] : v[i];
    v[i] = keep + __shfl_xor_sync(0xffffffffu, send, OFF);
  }
}

// Ordered (volatile) small loads, so they issue ahead of the KV loads.
__device__ __forceinline__ float attn_ldcg_bf(const bf16* p) {
  unsigned short u;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(u) : "l"(p));
  return __bfloat162float(__ushort_as_bfloat16(u));
}
__device__ __forceinline__ float attn_ldg_bf(const bf16* p) {
  unsigned short u;
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(u) : "l"(p));
  return __bfloat162float(__ushort_as_bfloat16(u));
}
__device__ __forceinline__ float attn_ldcg_f(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// Thread roles in the norm/RoPE stage: [0,256) q rotation pair (head t>>7, dims i, i+128),
// [256,384) k rotation pair, [384,448) the new v of this slice (and the final output).
constexpr int ATTN_T_K = 256, ATTN_T_V = 384;

__device__ void phase_attn(const Params& p, int layer, AttnSmem& sm) {
  using namespace geom;
  if (blockIdx.x >= ATTN_BLOCKS) return;
  const int kvh = blockIdx.x / ATTN_S, slice = blockIdx.x % ATTN_S;
  const int t = threadIdx.x, lane = t & 31, w = t >> 5;
  const bool local = ((layer + 1) % 6) != 0;
  const float* cs = p.rope_cs + (local ? 0 : D);
  const size_t lkv = (size_t)layer * CTX * KVH * D + kvh * D;
  constexpr int HD = D / 2;

  // ---- small qkv-side loads first (L2), so they do not queue behind the KV stream ----
  const int i = t & (HD - 1);
  float x0 = 0.f, x1 = 0.f, w0 = 0.f, w1 = 0.f, c = 0.f, s = 0.f, vnew = 0.f;
  if (t < ATTN_T_V) {
    const bf16* src = t < ATTN_T_K ? p.qkv + (2 * kvh + (t >> 7)) * D
                                   : p.qkv + QD + kvh * D;
    const bf16* wn = (t < ATTN_T_K ? p.qn : p.kn) + layer * D;
    x0 = attn_ldcg_bf(src + i);
    x1 = attn_ldcg_bf(src + i + HD);
    w0 = 1.f + attn_ldg_bf(wn + i);
    w1 = 1.f + attn_ldg_bf(wn + i + HD);
    c = attn_ldcg_f(cs + i);
    s = attn_ldcg_f(cs + HD + i);
  } else if (t < ATTN_T_V + 2 * ATTN_DS) {
    vnew = attn_ldcg_bf(p.qkv + QD + KD + kvh * D + slice * ATTN_DS + lane);
  }
  // ---- then all KV-cache loads (independent of qkv) ----
  // K: warp w owns cached keys w + WARPS*k, lane covers dims [lane*8, lane*8+8).
  uint4 kk[ATTN_KPW];
#pragma unroll
  for (int k = 0; k < ATTN_KPW; ++k)
    kk[k] = ld_stream(p.kcache + lkv + (size_t)(w + WARPS * k) * KVH * D + lane * 8);
  // V: thread t owns key t>>2, dims slice*32 + (t&3)*8 .. +8.
  const int vj = t >> 2, vc = t & 3;
  const uint4 vv = ld_stream(p.vcache + lkv + (size_t)vj * KVH * D + slice * ATTN_DS + vc * 8);

  // ---- qk RMSNorm (sums: warps 0-3 q head 0, 4-7 q head 1, 8-11 k) ----
  {
    const float ss = warp_sum(x0 * x0 + x1 * x1);
    if (lane == 0) sm.red[w] = ss;
  }
  __syncthreads();  // S1
  if (t < ATTN_T_V) {
    const int g = t >> 7;  // 0, 1: q heads; 2: k
    const float ssum = (sm.red[4 * g] + sm.red[4 * g + 1]) + (sm.red[4 * g + 2] + sm.red[4 * g + 3]);
    const float r = rsqrtf(ssum / (float)D + EPS);
    const float n0 = bf((x0 * r) * w0), n1 = bf((x1 * r) * w1);
    // RoPE (rotate half): out[i] = n0*c - n1*s, out[i+128] = n1*c + n0*s, bf16 at each step
    const bf16 o0 = __float2bfloat16_rn(bf(n0 * c) + bf(-n1 * s));
    const bf16 o1 = __float2bfloat16_rn(bf(n1 * c) + bf(n0 * s));
    if (t < ATTN_T_K) {
      sm.u.a.qr[g * D + i] = o0;
      sm.u.a.qr[g * D + i + HD] = o1;
    } else {
      sm.u.a.kr[i] = o0;
      sm.u.a.kr[i + HD] = o1;
      bf16* kw = p.k_write + (layer * KVH + kvh) * D;
      if ((i / ATTN_DS) == slice) kw[i] = o0;
      if (((i + HD) / ATTN_DS) == slice) kw[i + HD] = o1;
    }
  } else if (t < ATTN_T_V + ATTN_DS) {
    p.v_write[(layer * KVH + kvh) * D + slice * ATTN_DS + lane] = __float2bfloat16_rn(vnew);
  }
  __syncthreads();  // S2

  // ---- scores: 8 cached keys x 2 heads per warp, reduce-scattered over the warp ----
  const float scale = rsqrtf((float)D);  // 0.0625 exactly
  float qa[2][8];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 q4 = *reinterpret_cast<const uint4*>(&sm.u.a.qr[h * D + lane * 8]);
    const uint32_t qq[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) { qa[h][2 * e] = bf_lo(qq[e]); qa[h][2 * e + 1] = bf_hi(qq[e]); }
  }
  {  // the new key: every warp computes it (keeps the shuffles warp-uniform), warp 15 stores
    const uint4 k4 = *reinterpret_cast<const uint4*>(&sm.u.a.kr[lane * 8]);
    const uint32_t ww[4] = {k4.x, k4.y, k4.z, k4.w};
    float a[2] = {0.f, 0.f};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        a[h] = fmaf(bf_lo(ww[e]), qa[h][2 * e], a[h]);
        a[h] = fmaf(bf_hi(ww[e]), qa[h][2 * e + 1], a[h]);
      }
    }
    attn_rs_step<2, 16>(a, lane);  // lane bit 4 selects the head
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) a[0] += __shfl_xor_sync(0xffffffffu, a[0], o);
    if (w == WARPS - 1 && (lane & 15) == 0) sm.u.a.sc[lane >> 4][CTX] = bf(bf(a[0]) * scale);
  }
  float acc[2 * ATTN_KPW];  // index k*2 + h
#pragma unroll
  for (int k = 0; k < ATTN_KPW; ++k) {
    const uint32_t ww[4] = {kk[k].x, kk[k].y, kk[k].z, kk[k].w};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float a = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        a = fmaf(bf_lo(ww[e]), qa[h][2 * e], a);
        a = fmaf(bf_hi(ww[e]), qa[h][2 * e + 1], a);
      }
      acc[k * 2 + h] = a;
    }
  }
  attn_rs_step<16, 16>(acc, lane);
  attn_rs_step<8, 8>(acc, lane);
  attn_rs_step<4, 4>(acc, lane);
  attn_rs_step<2, 2>(acc, lane);
  acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 1);
  // lane holds original index lane>>1: key k = lane>>2, head (lane>>1)&1
  if ((lane & 1) == 0)
    sm.u.a.sc[(lane >> 1) & 1][w + WARPS * (lane >> 2)] = bf(bf(acc[0]) * scale);
  __syncthreads();  // S3

  // ---- softmax stats of both heads, redundantly per warp (FP32, same order everywhere) ----
  constexpr int SK = (NKEYS + 31) / 32;  // 5
  float m[2], sum[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float x[SK];
#pragma unroll
    for (int k = 0; k < SK; ++k) {
      const int j = lane + 32 * k;
      x[k] = j < NKEYS ? sm.u.a.sc[h][j] : -INFINITY;
    }
    float mm = x[0];
#pragma unroll
    for (int k = 1; k < SK; ++k) mm = fmaxf(mm, x[k]);
    m[h] = warp_max(mm);
    float ssum = 0.f;
#pragma unroll
    for (int k = 0; k < SK; ++k)
      if (lane + 32 * k < NKEYS) ssum += expf(x[k] - m[h]);
    sum[h] = warp_sum(ssum);
  }
  // probabilities (bf16-rounded) of this thread's V key, and of the new key
  float pr[2], pn[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    pr[h] = bf(expf(sm.u.a.sc[h][vj] - m[h]) / sum[h]);
    pn[h] = bf(expf(sm.u.a.sc[h][CTX] - m[h]) / sum[h]);
  }
  // ---- P*V over this thread's key and 8 dims, both heads; index e*2 + h ----
  float pv[16];
  {
    const uint32_t ww[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        pv[(2 * e) * 2 + h] = pr[h] * bf_lo(ww[e]);
        pv[(2 * e + 1) * 2 + h] = pr[h] * bf_hi(ww[e]);
      }
    }
  }
  // reduce over the 8 keys of the warp that share (lane & 3): lane bits 4,3,2
  attn_rs_step<16, 16>(pv, lane);
  attn_rs_step<8, 8>(pv, lane);
  attn_rs_step<4, 4>(pv, lane);
  __syncthreads();  // S4: all sc reads done before part overlays it
  {
    const int e = (lane >> 2) & 7, cc = lane & 3;
#pragma unroll
    for (int h = 0; h < 2; ++h) sm.u.part[w][h * ATTN_DS + cc * 8 + e] = pv[h];
  }
  __syncthreads();  // S5
  if (t >= ATTN_T_V && t < ATTN_T_V + 2 * ATTN_DS) {
    const int h = (t - ATTN_T_V) >> 5;
    float o = 0.f;
#pragma unroll
    for (int k = 0; k < WARPS; ++k) o += sm.u.part[k][t - ATTN_T_V];
    o = fmaf(h ? pn[1] : pn[0], vnew, o);
    p.attn[(2 * kvh + h) * D + slice * ATTN_DS + lane] = __float2bfloat16_rn(o);
  }
}

// ===========================================================================
// 4. Phase WO: o = Wo * attn
// ===========================================================================
// Balanced K-unit GEMV, one shot (down's scheme, with its helpers, defined with phase DOWN).
// Block b owns the contiguous slab of 17 or 18 rows given by down_slab (Wo has H rows,
// like Wd). Each row is cut into WO_SEG = 4 units of 512 int8 (one uint4 per lane); the
// slab's units u = row_local * 4 + seg go round-robin to the 16 warps (warp w takes
// u = w + 16 j), i.e. <= 5 loads of 16 B per lane. All of them are issued before attn is
// staged in shared memory, so each layer costs one HBM round trip. The per-unit sums are
// reduced per row in fixed segment order (deterministic).
__device__ __forceinline__ float down_dot16(uint4 w, const uint4* xs);
__device__ __forceinline__ void down_slab(int G, int b, int& r0, int& n);
constexpr int WO_SEG = geom::QD / 512;  // 4
constexpr int WO_PRE = 5;               // max units per warp (18 rows * 4 / 16 warps)
static_assert(geom::QD % 512 == 0, "");

__device__ void phase_wo(const Params& p, int layer, bf16* xs) {
  using namespace geom;
  int tid;  // opaque copy of the thread index (as phase_down)
  asm volatile("mov.u32 %0, %1;" : "=r"(tid) : "r"((int)threadIdx.x));
  const int lane = tid & 31, w = tid >> 5;
  int r0, n;
  down_slab(gridDim.x, blockIdx.x, r0, n);
  const int nunits = n * WO_SEG;
  // Specialized to the B200/B300 grid of 148 blocks (<= 18 rows -> <= 5 units per warp).
  if (nunits > WARPS * WO_PRE) __trap();
  const int nu = nunits > w ? (nunits - w + WARPS - 1) / WARPS : 0;
  const uint4* Wl = reinterpret_cast<const uint4*>(p.wo + (size_t)layer * H * QD +
                                                   (size_t)r0 * QD) + w * 32 + lane;
  // Row scale of the row this thread finishes, fetched up front (it would otherwise be a
  // dependent global round trip at the end of the phase).
  const float sc0 = (tid < n) ? __ldg(p.so + layer * H + r0 + tid) : 0.f;
  uint4 U[WO_PRE];
#pragma unroll
  for (int j = 0; j < WO_PRE; ++j)
    U[j] = (j < nu) ? ld_stream(Wl + j * (WARPS * 32)) : make_uint4(0u, 0u, 0u, 0u);
  // attn -> shared memory (QD / 8 = 256 uint4 < THREADS)
  {
    static_assert(QD / 8 <= THREADS, "");
    const uint4* src = reinterpret_cast<const uint4*>(p.attn);
    uint4* dst = reinterpret_cast<uint4*>(xs);
    if (tid < QD / 8) dst[tid] = __ldcg(src + tid);
    // Park the so row scale in shared memory ahead of this BAR.SYNC: ptxas otherwise sinks
    // its load past the barrier, a round trip issued late in the phase. xs[QD .. QD + 2*18)
    // is untouched by the attn copy (xs[0, QD)) and by part (floats [0, 72) = bf16 [0, 144)).
    if (tid < n) reinterpret_cast<float*>(xs + QD)[tid] = sc0;
    __syncthreads();
  }
  const uint4* x = reinterpret_cast<const uint4*>(xs);
  // Unrolled consume: unit j reads U[j] and its lane partial lands in P[j] (the register
  // shifts fold away). Units past nu hold zero weights (partial 0). All units of a warp share
  // the segment (w + 16 j) % 4 = w % 4.
  const uint4* xw = x + 2 * ((w % WO_SEG) * 32 + lane);
  float P[WO_PRE];
#pragma unroll
  for (int k = 0; k < WO_PRE; ++k) P[k] = 0.f;
#pragma unroll
  for (int j = 0; j < WO_PRE; ++j) {
    const float d = down_dot16(U[0], xw);
#pragma unroll
    for (int k = 0; k + 1 < WO_PRE; ++k) { U[k] = U[k + 1]; P[k] = P[k + 1]; }
    P[WO_PRE - 1] = d;
  }
  // The WO_PRE warp butterflies, interleaved (same per-unit sum as warp_sum).
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
    for (int k = 0; k < WO_PRE; ++k) P[k] += __shfl_xor_sync(0xffffffffu, P[k], o);
  }
  float mine = 0.f;  // lane j keeps the sum of unit j of this warp
#pragma unroll
  for (int k = 0; k < WO_PRE; ++k)
    if (lane == k) mine = P[k];
  __syncthreads();  // every warp is done reading attn from xs
  float* part = reinterpret_cast<float*>(xs);  // [n * WO_SEG] unit sums
  if (lane < nu) part[w + WARPS * lane] = mine;
  __syncthreads();
  if (tid < n) {
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < WO_SEG; ++s) acc += part[tid * WO_SEG + s];
    const float sc = reinterpret_cast<const float*>(xs + QD)[tid];
    p.delta[r0 + tid] = __float2bfloat16_rn(acc * sc);
  }
}

// ===========================================================================
// 5. Phase GATEUP: h = bf16(gelu_tanh(bf16(g)) * bf16(u))   (xs = rms ln3 of x)
// ===========================================================================
__device__ __forceinline__ float gelu_tanh(float x) {
  const float k0 = 0.7978845608028654f, k1 = 0.044715f;
  return 0.5f * x * (1.f + tanhf(k0 * (x + k1 * x * x * x)));
}

// Gateup-own helpers (not shared with the other GEMV phases).
//
// Tensor-core gate/up GEMV (mma.sync m16n8k16, f16 x f16 -> f32 accumulate).
// Partition: block b owns the contiguous row slab [b*I/G, (b+1)*I/G) (69 or 70 rows on 148
// SMs), cut into groups of 8 rows (the last group's missing rows are clamped to the slab's
// last row; their results are dropped). A unit is (group, 128-column chunk) = 8 gate rows
// + the same 8 up rows x 128 int8 = 2 KB; the slab has U = 20 * ceil(n/8) units, and warp w
// takes the contiguous range [w*U/16, (w+1)*U/16) (11-12 units), keeping GU_DEPTH units in
// flight (one 32-B load of the gate row and one of the up row per lane per unit).
// Fragment mapping: lane (g = lane/4, t = lane%4) loads 32 B of gate row g and of up row g
// at column chunk*128 + t*32. A rows 0-7 = gate rows, rows 8-15 = the same up rows. Word j
// (columns c..c+3, c = chunk*128 + t*32 + 4j) feeds mma j: k positions 2t,2t+1 take bytes
// 0,2 and k positions 2t+8,2t+9 take bytes 1,3; B (identical in all 8 n columns) holds the
// matching activations, pre-permuted in shared memory. C: c0 = gate row g, c2 = up row g.
// Every warp writes its per-row partials to its own shared slot; one thread per row sums
// the slots of the warps that covered the row's group in warp order (deterministic).
constexpr int GU_DEPTH = 3;                       // units in flight per warp
constexpr int GU_CHUNKS = geom::H / 128;          // 20 chunks of 128 columns per row
constexpr int GU_MAXG = 9;                        // max 8-row groups per block (n <= 72)
static_assert(geom::H % 128 == 0, "");

struct GuW { uint4 a, b; };  // 32 B of one row (int8)
// L2::evict_first: an explicit-policy 256-bit load defaults to evict_normal (SASS ENL2),
// which left gate/up lines in L2 and slowed qkv/attn of the next layer (j97 A/B).
__device__ __forceinline__ GuW gu_ld32(const int8_t* p) {  // read-only weight stream
  GuW r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r.a.x), "=r"(r.a.y), "=r"(r.a.z), "=r"(r.a.w),
                 "=r"(r.b.x), "=r"(r.b.y), "=r"(r.b.z), "=r"(r.b.w) : "l"(p));
  return r;
}
// Exact int8 -> fp16 pair: byte (v ^ 0x80) = v + 128 in the mantissa of fp16 1024 (0x64uu)
// gives 1024 + v + 128; subtracting 1152 yields v exactly. PRMT places bytes 0,2 (lo) or
// 1,3 (hi) of the xored word next to 0x64 taken from `c64` (= 0x64646464), which callers
// pass through a shuffle so ptxas keeps it in a register (selector = PRMT immediate).
__device__ __forceinline__ uint32_t gu_hsub(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
template <int SEL>
__device__ __forceinline__ uint32_t gu_prmt(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "n"(SEL));
  return r;
}
__device__ __forceinline__ void gu_cvt(uint32_t w, uint32_t c64, uint32_t& lo, uint32_t& hi) {
  const uint32_t wx = w ^ 0x80808080u;
  lo = gu_hsub(gu_prmt<0x4240>(wx, c64), 0x64806480u);
  hi = gu_hsub(gu_prmt<0x4341>(wx, c64), 0x64806480u);
}
__device__ __forceinline__ void gu_mma(float4& d, uint32_t a0, uint32_t a1, uint32_t a2,
                                       uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// One word j of the gate and up loads against its activations (xb = {b01, b23}).
__device__ __forceinline__ void gu_word(float4& acc, uint32_t wg, uint32_t wu, uint32_t xb0,
                                        uint32_t xb1, uint32_t bias) {
  uint32_t glo, ghi, ulo, uhi;
  gu_cvt(wg, bias, glo, ghi);
  gu_cvt(wu, bias, ulo, uhi);
  gu_mma(acc, glo, ulo, ghi, uhi, xb0, xb1);
}
// One unit: 8 mma over the lane's 32 B of gate and up; xh = this lane's 4 x 16 B of B.
__device__ __forceinline__ void gu_unit(const GuW& g, const GuW& u, const uint4* xh,
                                        uint32_t bias, float4& acc0, float4& acc1) {
  const uint4 x0 = xh[0], x1 = xh[4], x2 = xh[8], x3 = xh[12];
  gu_word(acc0, g.a.x, u.a.x, x0.x, x0.y, bias);
  gu_word(acc1, g.a.y, u.a.y, x0.z, x0.w, bias);
  gu_word(acc0, g.a.z, u.a.z, x1.x, x1.y, bias);
  gu_word(acc1, g.a.w, u.a.w, x1.z, x1.w, bias);
  gu_word(acc0, g.b.x, u.b.x, x2.x, x2.y, bias);
  gu_word(acc1, g.b.y, u.b.y, x2.z, x2.w, bias);
  gu_word(acc0, g.b.z, u.b.z, x3.x, x3.y, bias);
  gu_word(acc1, g.b.w, u.b.w, x3.z, x3.w, bias);
}
__device__ __forceinline__ uint32_t gu_h2(float lo, float hi) {  // exact for bf16 inputs
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// xs: rms(ln3) activations in shared memory; xs has XS_ELEMS (= I) bf16 of room, of which
// gateup reads the first H (bf16). The tail holds the permuted fp16 copy of x (H halves)
// and then the per-warp partial sums [WARPS][8 * GU_MAXG] float2.
__device__ void phase_gateup(const Params& p, int layer, const bf16* xs) {
  using namespace geom;
  const int8_t* Wg = p.wg + (size_t)layer * I * H;
  const int8_t* Wu = p.wu + (size_t)layer * I * H;
  const float* sg = p.sg + layer * I;
  const float* su = p.su + layer * I;
  const int G = gridDim.x, b = blockIdx.x;
  const int r0 = (int)(((long long)b * I) / G), r1 = (int)(((long long)(b + 1) * I) / G);
  const int n = r1 - r0;
  const int ngrp = (n + 7) >> 3;
  uint4* xh = reinterpret_cast<uint4*>(const_cast<bf16*>(xs) + H);  // [20][4][4] x 16 B
  float2* part = reinterpret_cast<float2*>(const_cast<bf16*>(xs) + 2 * H);  // [16][72]
  static_assert((2 * geom::H) * 2 + WARPS * 8 * GU_MAXG * 8 <= geom::I * 2, "smem tail");
  const int U = GU_CHUNKS * ngrp;
  if (ngrp > GU_MAXG || n < 1 || U < WARPS) __trap();  // grid too small / too large
  static_assert(GU_MAXG * 8 <= THREADS, "one epilogue row per thread");
  // Row scales are inputs: load them at phase entry so the epilogue does not pay a round
  // trip after the reduce (same values, same multiply -> bitwise identical).
  float sgr = 0.f, sur = 0.f;
  if (threadIdx.x < n) { sgr = __ldg(sg + r0 + threadIdx.x); sur = __ldg(su + r0 + threadIdx.x); }

  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int gq = lane >> 2, tq = lane & 3;
  const int k0 = (w * U) / WARPS, k1 = ((w + 1) * U) / WARPS;
  const int klast = k1 - 1;
  const int8_t* gbase = Wg + (size_t)r0 * H + tq * 32;
  const int8_t* ubase = Wu + (size_t)r0 * H + tq * 32;
  // Prefetch cursor: unit pk -> byte offset poff of this lane's row piece (row
  // min(grp*8+g, n-1), chunk pk % 20); it stops at the warp's last unit, so the loads past
  // the range re-read that unit (an L2 hit) and the ring needs no guarded loads.
  int pk = k0, pch = k0 % GU_CHUNKS, pr = (k0 / GU_CHUNKS) * 8 + gq;
  int poff = min(pr, n - 1) * H + pch * 128;
  auto advance = [&]() {
    if (pk < klast) {
      ++pk;
      poff += 128;
      if (++pch == GU_CHUNKS) { pch = 0; pr += 8; poff = min(pr, n - 1) * H; }
    }
  };

  GuW bg[GU_DEPTH], bu[GU_DEPTH];
#pragma unroll
  for (int s = 0; s < GU_DEPTH; ++s) {
    bg[s] = gu_ld32(gbase + poff);
    bu[s] = gu_ld32(ubase + poff);
    advance();
  }
  // Permuted fp16 copy of x: entry (chunk, i, t) holds for j = 2i, 2i+1 (c = chunk*128 +
  // t*32 + 4j) the words {x[c],x[c+2]}, {x[c+1],x[c+3]}. bf16 -> fp16 is exact for the
  // normal fp16 range (RMS-normed activations are far below 65504).
  for (int e = threadIdx.x; e < GU_CHUNKS * 16; e += THREADS) {
    const int ch = e >> 4, i = (e >> 2) & 3, t = e & 3;
    const int c = ch * 128 + t * 32 + 8 * i;
    const uint4 v = *reinterpret_cast<const uint4*>(xs + c);  // 8 bf16: x[c..c+7]
    auto f = [](uint32_t wd, int hi) {
      return __uint_as_float(hi ? (wd & 0xffff0000u) : (wd << 16));
    };
    uint4 o;
    o.x = gu_h2(f(v.x, 0), f(v.y, 0));
    o.y = gu_h2(f(v.x, 1), f(v.y, 1));
    o.z = gu_h2(f(v.z, 0), f(v.w, 0));
    o.w = gu_h2(f(v.z, 1), f(v.w, 1));
    xh[e] = o;
  }
  __syncthreads();

  const uint32_t bias = __shfl_sync(0xffffffffu, 0x64646464u, 0);  // opaque c64 (gu_cvt)
  float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f), acc1 = acc0;
  int grp = k0 / GU_CHUNKS, ch = k0 - grp * GU_CHUNKS;
  const uint4* xl = xh + tq;
  float2* pw = part + w * (8 * GU_MAXG);
  for (int k = k0; k < k1; k += GU_DEPTH) {
#pragma unroll
    for (int s = 0; s < GU_DEPTH; ++s) {
      const GuW cg_ = bg[s], cu_ = bu[s];
      bg[s] = gu_ld32(gbase + poff);
      bu[s] = gu_ld32(ubase + poff);
      advance();
      if (k + s < k1) {  // warp-uniform
        gu_unit(cg_, cu_, xl + ch * 16, bias, acc0, acc1);
        if (ch == GU_CHUNKS - 1 || k + s == klast) {  // end of this warp's piece of the group
          if (tq == 0) pw[grp * 8 + gq] = make_float2(acc0.x + acc1.x, acc0.z + acc1.z);
          acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
          acc1 = acc0;
        }
        if (++ch == GU_CHUNKS) { ch = 0; ++grp; }
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < n) {
    const int t = threadIdx.x, r = r0 + t;
    const int u0 = (t >> 3) * GU_CHUNKS, u1 = u0 + GU_CHUNKS;  // the row's group's units
    float g = 0.f, u = 0.f;
    for (int ww = 0; ww < WARPS; ++ww) {  // warps whose range meets [u0, u1), in order
      const int a0 = (ww * U) / WARPS, a1 = ((ww + 1) * U) / WARPS;
      if (a0 < u1 && a1 > u0) {
        const float2 q = part[ww * (8 * GU_MAXG) + t];
        g += q.x;
        u += q.y;
      }
    }
    const float gb = bf(g * sgr), ub = bf(u * sur);
    p.hbuf[r] = __float2bfloat16_rn(bf(gelu_tanh(gb)) * ub);
  }
}

// ===========================================================================
// 6. Phase DOWN: d = Wd * h
// ===========================================================================
// Down-own GEMV (the helpers down_dot16 / down_slab below are shared with phase_wo and keep
// their behaviour; phase_down itself uses only the dn_* helpers).
//
// Partition: the 1280 row pairs (2r, 2r+1) are split into contiguous slabs, block b owns
// pairs [b*1280/G, (b+1)*1280/G) (8 or 9 pairs = 16 or 18 rows on 148 SMs). A unit is
// (pair, 1024-column chunk): each lane loads 32 B (v8) of both rows at the same columns and
// dots them with the same 32 activations as packed f32x2 math (FADD2/FFMA2: .x row a,
// .y row b), so the bf16 -> fp32 unpack of h is shared by the two rows. Warp w takes the
// contiguous unit range [w*U/16, (w+1)*U/16), U = 10 * pairs (5-6 units per warp), and
// accumulates per lane across its piece of a pair; one butterfly per piece (a warp touches
// at most 2 pairs). After one __syncthreads, one thread per pair sums the pieces in warp
// order (deterministic). Loads are issued unconditionally (index clamped to the warp's
// last unit) DN_DEPTH units ahead, so the ring keeps them in flight.
// h is staged in shared memory with a per-lane 16-B granule rotation: lane l reads its 64 B
// (4 granules) as LDS.128 at granule (q + (l >> 1)) & 3, which makes every quarter-warp
// conflict-free.
constexpr int DN_CH = 1024;             // columns per unit (32 int8 per lane)
constexpr int DN_NCH = geom::I / DN_CH; // 10 units per pair
constexpr int DN_DEPTH = 2;             // units (2 x 32 B per lane) in flight per warp
constexpr int DN_PAIRS = geom::H / 2;   // 1280
static_assert(geom::I % DN_CH == 0 && geom::H % 2 == 0, "");

struct DnW { uint4 a, b; };  // 32 int8
__device__ __forceinline__ DnW dn_ld32(const int8_t* p) {  // read-only weight stream, 32 B
  DnW r;
  asm volatile("ld.global.nc.L1::no_allocate.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r.a.x), "=r"(r.a.y), "=r"(r.a.z), "=r"(r.a.w),
                 "=r"(r.b.x), "=r"(r.b.y), "=r"(r.b.z), "=r"(r.b.w) : "l"(p));
  return r;
}
// Exact int8 -> fp32 by the magic number (as gu_i8b): byte J of (w ^ 0x80808080) = v + 128
// placed by PRMT in the mantissa of 2^23 gives 8388608 + v + 128. The selector is the PRMT
// immediate and `magic` (2^23) the register operand; magic must be opaque to ptxas,
// otherwise it makes 2^23 the immediate and spends a MOV per byte on the selector.
template <int J>
__device__ __forceinline__ float dn_i8b(uint32_t wx, uint32_t magic) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(wx), "r"(magic), "n"(0x7440 + J));
  return __uint_as_float(r);
}
template <int J>
__device__ __forceinline__ float2 dn_fma2(uint32_t wa, uint32_t wb, float xf, uint32_t magic,
                                          float2 acc) {
  const float2 w = __fadd2_rn(make_float2(dn_i8b<J>(wa, magic), dn_i8b<J>(wb, magic)),
                              make_float2(-8388736.0f, -8388736.0f));
  return __ffma2_rn(w, make_float2(xf, xf), acc);
}
// 16 int8 of row a and of row b (raw words) against 16 bf16 (xa, xb), into acc.
__device__ __forceinline__ float2 dn_dot16x2(uint4 wa, uint4 wb, uint4 xa, uint4 xb,
                                             uint32_t magic, float2 acc) {
  const uint32_t aa[4] = {wa.x ^ 0x80808080u, wa.y ^ 0x80808080u, wa.z ^ 0x80808080u,
                          wa.w ^ 0x80808080u};
  const uint32_t bb[4] = {wb.x ^ 0x80808080u, wb.y ^ 0x80808080u, wb.z ^ 0x80808080u,
                          wb.w ^ 0x80808080u};
  const uint32_t xx[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t x0 = xx[i * 2], x1 = xx[i * 2 + 1];
    acc = dn_fma2<0>(aa[i], bb[i], __uint_as_float(x0 << 16), magic, acc);
    acc = dn_fma2<1>(aa[i], bb[i], __uint_as_float(x0 & 0xffff0000u), magic, acc);
    acc = dn_fma2<2>(aa[i], bb[i], __uint_as_float(x1 << 16), magic, acc);
    acc = dn_fma2<3>(aa[i], bb[i], __uint_as_float(x1 & 0xffff0000u), magic, acc);
  }
  return acc;
}
// byte offset of unit k in the block's pair slab: pair k/10 starts at (k/10) * 2 * I,
// chunk k%10 at (k%10) * 1024 => k * 1024 + (k/10) * I.
__device__ __forceinline__ size_t dn_off(int k) {
  return (size_t)k * DN_CH + (size_t)(k / DN_NCH) * geom::I;
}

// 16 int8 dot 16 bf16 (as dot16_i8, same FMA order) without I2F: the 16 int8 -> FP32
// conversions are the phase's critical pipe (I2F runs at a fraction of the FMA rate).
// w ^ 0x80 = w + 128 = u in [0, 255]; PRMT builds the float 2^23 + u, and subtracting
// 2^23 + 128 gives w exactly.
__device__ __forceinline__ float down_dot16(uint4 w, const uint4* xs) {
  uint4 a = xs[0], b = xs[1];
  const uint32_t ww[4] = {w.x ^ 0x80808080u, w.y ^ 0x80808080u, w.z ^ 0x80808080u,
                          w.w ^ 0x80808080u};
  const uint32_t xx[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float wf = __uint_as_float(__byte_perm(ww[i], 0x4B00u, 0x5440u | j)) - 8388736.f;
      uint32_t xp = xx[i * 2 + (j >> 1)];
      float xf = __uint_as_float((j & 1) ? (xp & 0xffff0000u) : (xp << 16));
      acc = fmaf(wf, xf, acc);
    }
  }
  return acc;
}

__device__ __forceinline__ void down_slab(int G, int b, int& r0, int& n) {
  const int lo = geom::H / G, rem = geom::H % G;
  r0 = b * lo + min(b, rem);
  n = lo + (b < rem ? 1 : 0);
}

__device__ void phase_down(const Params& p, int layer, bf16* xs) {
  using namespace geom;
  // Opaque copy of the thread index: keeps nvcc from hoisting per-layer addresses out of
  // the layer loop (they would live across other phases and spill).
  int tid;
  asm volatile("mov.u32 %0, %1;" : "=r"(tid) : "r"((int)threadIdx.x));
  const int lane = tid & 31, w = tid >> 5;
  const int G = gridDim.x, b = blockIdx.x;
  const int q0 = (int)(((long long)b * DN_PAIRS) / G);
  const int np = (int)(((long long)(b + 1) * DN_PAIRS) / G) - q0;
  const int U = np * DN_NCH;
  // Every warp needs >= 1 unit and may touch at most 2 pairs (<= 11 units per warp);
  // 148 SMs give 8-9 pairs per block. Other grids outside that range: fail loudly.
  if (U < WARPS || (U + WARPS - 1) / WARPS > DN_NCH + 1) __trap();
  const int k0 = (w * U) / WARPS, k1 = ((w + 1) * U) / WARPS, klast = k1 - 1;
  const int8_t* base = p.wd + (size_t)layer * H * I + (size_t)(2 * q0) * I + lane * 32;

  DnW ra[DN_DEPTH], rb[DN_DEPTH];
#pragma unroll
  for (int s = 0; s < DN_DEPTH; ++s) {
    const int8_t* q = base + dn_off(min(k0 + s, klast));
    ra[s] = dn_ld32(q);
    rb[s] = dn_ld32(q + I);
  }
  float sda = 0.f, sdb = 0.f;
  if (tid < np) {
    const float* sdp = p.sd + layer * H + 2 * (q0 + tid);
    sda = __ldg(sdp); sdb = __ldg(sdp + 1);
  }
  // h -> shared memory, granule g at (g & ~3) | ((g + (lane(g) >> 1)) & 3), lane(g) =
  // (g >> 2) & 31 (see above), two loads in flight.
  {
    static_assert(I / 8 <= 3 * THREADS, "");
    const uint4* src = reinterpret_cast<const uint4*>(p.hbuf);
    uint4* dst = reinterpret_cast<uint4*>(xs);
    auto sw = [](int g) { return (g & ~3) | ((g + (g >> 3)) & 3); };
    const uint4 h0 = __ldcg(src + tid), h1 = __ldcg(src + tid + THREADS);
    dst[sw(tid)] = h0;
    dst[sw(tid + THREADS)] = h1;
    if (tid + 2 * THREADS < I / 8) dst[sw(tid + 2 * THREADS)] = __ldcg(src + tid + 2 * THREADS);
    __syncthreads();
  }
  // 2^23, opaque to ptxas (it folds a shuffle of a constant here): p.bar is the 8-B
  // aligned grid barrier counter (atomics need it), so its low 3 address bits are 0.
  const uint32_t magic = 0x4B000000u | ((uint32_t)reinterpret_cast<uintptr_t>(p.bar) & 7u);
  const int rot = lane >> 1;
  const uint4* x = reinterpret_cast<const uint4*>(xs) + lane * 4;
  const int g0 = rot & 3, g1 = (rot + 1) & 3, g2 = (rot + 2) & 3, g3 = (rot + 3) & 3;

  // Lane-local piece sums; the butterflies run once, after the loop, in convergent code.
  float2 acc = make_float2(0.f, 0.f), l0 = acc, l1 = acc;
  bool second = false;
  int c = k0 % DN_NCH;
#pragma unroll 1
  for (int k = k0; k < k1; k += DN_DEPTH) {
#pragma unroll
    for (int s = 0; s < DN_DEPTH; ++s) {
      const DnW ca = ra[s], cb = rb[s];
      const int8_t* q = base + dn_off(min(k + s + DN_DEPTH, klast));
      ra[s] = dn_ld32(q);
      rb[s] = dn_ld32(q + I);
      if (k + s < k1) {  // warp-uniform
        const uint4* xc = x + c * (DN_CH / 8);
        acc = dn_dot16x2(ca.a, cb.a, xc[g0], xc[g1], magic, acc);
        acc = dn_dot16x2(ca.b, cb.b, xc[g2], xc[g3], magic, acc);
        if (c == DN_NCH - 1 || k + s == klast) {  // end of this warp's piece of the pair
          if (second) l1 = acc; else l0 = acc;
          acc = make_float2(0.f, 0.f);
          second = true;
        }
        if (++c == DN_NCH) c = 0;
      }
    }
  }
  // Same per-lane values and xor order as in-loop: bitwise identical (s1 = 0 for one piece).
  const float2 s0 = make_float2(warp_sum(l0.x), warp_sum(l0.y));
  const float2 s1 = make_float2(warp_sum(l1.x), warp_sum(l1.y));
  __syncthreads();  // every warp is done reading h from xs
  float2* part = reinterpret_cast<float2*>(xs);  // [WARPS][2] piece sums
  if (lane == 0) { part[2 * w] = s0; part[2 * w + 1] = s1; }
  __syncthreads();
  if (tid < np) {
    const int kf = tid * DN_NCH, kl = kf + DN_NCH - 1;
    float ya = 0.f, yb = 0.f;
#pragma unroll
    for (int v = 0; v < WARPS; ++v) {  // fixed warp order
      const int a0 = (v * U) / WARPS, a1 = ((v + 1) * U) / WARPS;
      if (a0 <= kl && a1 > kf) {
        const float2 t = part[2 * v + (a0 < kf ? 1 : 0)];
        ya += t.x;
        yb += t.y;
      }
    }
    const int r = 2 * (q0 + tid);
    __nv_bfloat162 o;
    o.x = __float2bfloat16_rn(ya * sda);
    o.y = __float2bfloat16_rn(yb * sdb);
    *reinterpret_cast<__nv_bfloat162*>(p.delta + r) = o;
  }
}

// ===========================================================================
// 7. Phase LMHEAD: logits = embed * xn (bf16 GEMV, bf16-rounded), per-block argmax
// ===========================================================================
__device__ void phase_lmhead(const Params& p, const bf16* xs, float* sval, int* sidx) {
  using namespace geom;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const uint4* x = reinterpret_cast<const uint4*>(xs);
  float best = -INFINITY;
  int bidx = 0x7fffffff;
  for (int r = gwarp(); r < V; r += nwarps()) {
    const uint4* row = reinterpret_cast<const uint4*>(p.embed + (size_t)r * H);
    float acc = 0.f;
#pragma unroll
    for (int it = 0; it < H / 256; ++it) {
      const int c = it * 32 + lane;
      acc += dot8_bf16(ld_stream(row + c), x[c]);
    }
    acc = warp_sum(acc);
    const float lv = bf(acc);
    if (lane == 0) p.logits[r] = lv;
    if (lv > best) { best = lv; bidx = r; }  // rows ascend per warp: first max kept
  }
  if (lane == 0) { sval[w] = best; sidx[w] = bidx; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = sval[0];
    int bi = sidx[0];
    for (int i = 1; i < WARPS; ++i)
      if (sval[i] > bv || (sval[i] == bv && sidx[i] < bi)) { bv = sval[i]; bi = sidx[i]; }
    p.best_val[blockIdx.x] = bv;
    p.best_idx[blockIdx.x] = bi;
  }
}

// ===========================================================================
// 8. Phase ARGMAX: block 0 reduces the per-block winners
// ===========================================================================
__device__ void phase_argmax(const Params& p, float* sval, int* sidx) {
  if (blockIdx.x != 0) return;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int i = threadIdx.x; i < (int)gridDim.x; i += THREADS) {
    const float v = __ldcg(p.best_val + i);
    const int k = __ldcg(p.best_idx + i);
    if (v > bv || (v == bv && k < bi)) { bv = v; bi = k; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (lane == 0) { sval[w] = bv; sidx[w] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < WARPS; ++i)
      if (sval[i] > bv || (sval[i] == bv && sidx[i] < bi)) { bv = sval[i]; bi = sidx[i]; }
    *p.next_token = (int64_t)bi;
  }
}

// ===========================================================================
// 9. The megakernel and the host launcher
// ===========================================================================
constexpr int XS_ELEMS = geom::I;  // largest shared activation vector (bf16)

__global__ void __launch_bounds__(THREADS, 1) gemma_step_kernel(Params p) {
  using namespace geom;
  __shared__ __align__(16) bf16 xs[XS_ELEMS];
  __shared__ AttnSmem asm_;
  __shared__ float sval[WARPS];
  __shared__ int sidx[WARPS];

  phase_rope_tables(p);  // consumed after the first barrier
  bf16* xa = p.xbuf;
  bf16* xb = p.xbuf + H;
  // rn_pre for the next norm is issued inside the barrier that publishes its delta
  // (after this block's arrival, before its wait).
  RnPre pre;
  rn_pre(pre, p, nullptr, nullptr, p.ln1);
  for (int layer = 0; layer < L; ++layer) {
    TL_BEGIN(p, layer * 5 + 0);
    rn_fin(pre, layer == 0 ? nullptr : p.delta, xa, xs, asm_.red);
    phase_qkv(p, layer, xs);
    TL_END(p, layer * 5 + 0);
    grid_barrier(p.bar);

    TL_BEGIN(p, layer * 5 + 1);
    phase_attn(p, layer, asm_);
    TL_END(p, layer * 5 + 1);
    grid_barrier(p.bar);

    TL_BEGIN(p, layer * 5 + 2);
    phase_wo(p, layer, xs);
    TL_END(p, layer * 5 + 2);
    {
      const unsigned long long t = grid_arrive(p.bar);
      rn_pre(pre, p, xa, p.ln2 + layer * H, p.ln3 + layer * H);
      grid_wait(p.bar, t);
    }

    TL_BEGIN(p, layer * 5 + 3);
    rn_fin(pre, p.delta, xb, xs, asm_.red);
    phase_gateup(p, layer, xs);
    TL_END(p, layer * 5 + 3);
    grid_barrier(p.bar);

    TL_BEGIN(p, layer * 5 + 4);
    phase_down(p, layer, xs);
    TL_END(p, layer * 5 + 4);
    {
      const unsigned long long t = grid_arrive(p.bar);
      rn_pre(pre, p, xb, p.ln4 + layer * H, layer + 1 < L ? p.ln1 + (layer + 1) * H : p.fnorm);
      grid_wait(p.bar, t);
    }
  }
  TL_BEGIN(p, L * 5);
  rn_fin(pre, p.delta, nullptr, xs, asm_.red);
  phase_lmhead(p, xs, sval, sidx);
  TL_END(p, L * 5);
  grid_barrier(p.bar);
  TL_BEGIN(p, L * 5 + 1);
  phase_argmax(p, sval, sidx);
  TL_END(p, L * 5 + 1);
}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static int g_grid = 0;

int64_t grid_size() {
  if (g_grid == 0) {
    int dev = 0, sms = 0, per = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, gemma_step_kernel, THREADS, 0);
    TORCH_CHECK(per >= 1, "megakernel does not fit on an SM");
    g_grid = sms;  // one persistent block per SM
  }
  return g_grid;
}

int64_t timeline_events() { return TL_EVENTS; }

// tensors: see submission.py for the order
void launch(std::vector<torch::Tensor> t, double embed_scale) {
  TORCH_CHECK(t.size() == 31, "expected 31 tensors");
  for (auto& x : t) TORCH_CHECK(!x.defined() || x.is_contiguous(), "non-contiguous tensor");
  Params p;
  int i = 0;
  auto bp = [&](int k) { return reinterpret_cast<const bf16*>(t[k].data_ptr()); };
  auto ip = [&](int k) { return reinterpret_cast<const int8_t*>(t[k].data_ptr()); };
  auto fp = [&](int k) { return reinterpret_cast<const float*>(t[k].data_ptr()); };
  p.token = reinterpret_cast<const int64_t*>(t[i++].data_ptr());
  p.embed = bp(i++);
  p.ln1 = bp(i++); p.ln2 = bp(i++); p.ln3 = bp(i++); p.ln4 = bp(i++);
  p.qn = bp(i++); p.kn = bp(i++); p.fnorm = bp(i++);
  p.wq = ip(i++); p.wk = ip(i++); p.wv = ip(i++); p.wo = ip(i++);
  p.wg = ip(i++); p.wu = ip(i++); p.wd = ip(i++);
  p.sq = fp(i++); p.sk = fp(i++); p.sv = fp(i++); p.so = fp(i++);
  p.sg = fp(i++); p.su = fp(i++); p.sd = fp(i++);
  p.kcache = bp(i++); p.vcache = bp(i++);
  p.logits = reinterpret_cast<float*>(t[i++].data_ptr());
  p.next_token = reinterpret_cast<int64_t*>(t[i++].data_ptr());
  p.k_write = reinterpret_cast<bf16*>(t[i++].data_ptr());
  p.v_write = reinterpret_cast<bf16*>(t[i++].data_ptr());
  // one scratch arena (uint8) split here
  uint8_t* s = reinterpret_cast<uint8_t*>(t[i++].data_ptr());
  const int G = (int)grid_size();
  auto take = [&](size_t bytes) { uint8_t* r = s; s += (bytes + 255) & ~size_t(255); return r; };
  p.bar = reinterpret_cast<unsigned long long*>(take(8));  // first: zeroed once in build()
  p.xbuf = reinterpret_cast<bf16*>(take(2 * geom::H * 2));
  p.qkv = reinterpret_cast<bf16*>(take(geom::QKV * 2));
  p.attn = reinterpret_cast<bf16*>(take(geom::QD * 2));
  p.delta = reinterpret_cast<bf16*>(take(geom::H * 2));
  p.hbuf = reinterpret_cast<bf16*>(take(geom::I * 2));
  p.rope_cs = reinterpret_cast<float*>(take(2 * geom::D * 4));
  p.best_val = reinterpret_cast<float*>(take(G * 4));
  p.best_idx = reinterpret_cast<int*>(take(G * 4));
  TORCH_CHECK(s <= reinterpret_cast<uint8_t*>(t[i - 1].data_ptr()) + t[i - 1].numel(),
              "scratch arena too small");
  p.timeline = t[i].defined() && t[i].numel() > 0
                   ? reinterpret_cast<unsigned long long*>(t[i].data_ptr()) : nullptr;
  ++i;
  TORCH_CHECK(i == 31, "tensor count");
  p.embed_scale = (float)embed_scale;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  gemma_step_kernel<<<G, THREADS, 0, stream>>>(p);
  cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "launch failed: ", cudaGetErrorString(e));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &launch);
  m.def("grid_size", &grid_size);
  m.def("timeline_events", &timeline_events);
}
