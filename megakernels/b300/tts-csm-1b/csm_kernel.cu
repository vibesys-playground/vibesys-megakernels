// One sesame/csm-1b audio frame step as a single persistent kernel.
//
// Structure: every block of the grid (one per SM) runs the same sequence of
// phases; dependent phases are separated by grid_barrier(). Each phase is its
// own __device__ function. GEMV work is spread over every warp of the grid
// (row r goes to global warp r mod total_warps, interleaved across blocks).
// RMSNorm is fused into the consuming GEMV: every block recomputes the norm of
// the (small) input vector into shared memory.
//
// Rounding mirrors the eager BF16 reference: FP32 accumulation, BF16 results
// at every torch operator boundary, FP32 RMSNorm statistics and softmax.
//
// Geometry comes in as -D defines (see submission.py).
//
// Timeline hook: compile with -DMK_TIMELINE and pass a timeline buffer; block
// thread 0 records %globaltimer and the phase id on arrival at and release
// from every grid barrier (see SYNC).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;

#define NT 512
#define NW (NT / 32)
#define SC_MAX 256  // max attention positions held in shared memory
#define TL_MAX 2048 // max timeline events per block

// Depth-decoder weights kept in L2 (evict_last) across the CSM_BOOKS
// positions; per position and layer: qkv 3 MB, wo 2 MB, wg/wu/wd 16 MB each.
// Default keeps qkv + wo + wg (4 x 21 MB) + depth_proj (4 MB) ~ 88 MB of the
// 126.5 MB L2; keeping every depth weight (212 MB) thrashes and is slower.
// Down-projection split-K replicas: block b adds into acc_d copy b % RED_REP;
// the consumer sums the copies in fixed order before the BF16 rounding.
#ifndef RED_REP
#define RED_REP 2
#endif
constexpr int ACC_SLOTS = 1 + RED_REP;  // acc_o, then RED_REP acc_d copies
#ifndef DKEEP_QKV
#define DKEEP_QKV 1
#endif
#ifndef DKEEP_WO
#define DKEEP_WO 1
#endif
#ifndef DKEEP_WG
#define DKEEP_WG 1
#endif
#ifndef DKEEP_WU
#define DKEEP_WU 0
#endif
#ifndef DKEEP_WD
#define DKEEP_WD 0
#endif
#ifndef DKEEP_PROJ
#define DKEEP_PROJ 1
#endif

struct Params {
  // inputs
  const int64_t* prev_codes;
  const bf16* embed_audio;
  const bf16* fnorm;
  const bf16* lm_head;
  const bf16* depth_proj;
  const bf16* depth_fnorm;
  const bf16* cb_head;
  const bf16 *b_ln1, *b_wq, *b_wk, *b_wv, *b_wo, *b_ln2, *b_wg, *b_wu, *b_wd;
  const bf16 *kcache, *vcache;
  const bf16 *d_ln1, *d_wq, *d_wk, *d_wv, *d_wo, *d_ln2, *d_wg, *d_wu, *d_wd;
  // constant tables (built once from the geometry)
  const bf16 *b_cos, *b_sin;  // [B_D]
  const bf16 *d_cos, *d_sin;  // [CSM_BOOKS][D_D]
  // outputs
  int64_t* codes;
  float* logits;
  bf16* k_write;
  bf16* v_write;
  // scratch
  bf16* x;       // backbone residual [B_H]
  bf16* qkv;     // [max qkv rows]
  bf16* attn;    // [max q*d]
  bf16* hbuf;    // [max inter]
  bf16* hidden;  // final-norm backbone state [B_H]
  bf16* y;       // depth residual [D_H]
  bf16* dk;      // depth cache [D_L][CSM_BOOKS][D_KV][D_D]
  bf16* dv;
  float* dacc;   // split-K accumulators, zeroed per step: depth [CSM_BOOKS][D_L][ACC_SLOTS][D_H],
                 // then backbone [B_L][ACC_SLOTS][B_H] (slot 0 acc_o, slots 1.. acc_d copies)
  unsigned* bar;
  unsigned long long* timeline;
};

// ---------------------------------------------------------------- helpers

__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16(v)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Sum over the block; every thread gets the result.
__device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = l < NW ? red[l] : 0.f;
  return warp_sum(t);
}

__device__ __forceinline__ float block_max(float v, float* red) {
  v = warp_max(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = l < NW ? red[l] : -INFINITY;
  return warp_max(t);
}

// ---------------------------------------------------------------- L2 policy
// Every weight and KV-cache load carries an L2 eviction policy: the per-step
// streams (backbone weights, KV cache, lm_head, codebooks_head) are
// evict_first so they do not displace the depth-decoder weights that are
// re-read at each of the CSM_BOOKS positions; the depth weights selected by
// DKEEP_* (sized to fit in L2) are evict_last, the others evict_first.
typedef unsigned long long l2pol;
__device__ __forceinline__ l2pol pol_first() {
  l2pol p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ l2pol pol_last() {
  l2pol p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ l2pol pol_normal() {
  l2pol p;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}

// Read-only weight load, 16 bytes, with an L2 policy.
__device__ __forceinline__ uint4 ldw(const void* p, l2pol pol) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
  return r;
}

// One bf16 of read-only memory (codebooks_head) with an L2 policy.
__device__ __forceinline__ float ldw1(const bf16* p, l2pol pol) {
  unsigned short r;
  asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(r) : "l"(p), "l"(pol));
  return __bfloat162float(__ushort_as_bfloat16(r));
}

// One bf16 of a KV cache (input or in-kernel scratch: L2-coherent) with an L2 policy.
__device__ __forceinline__ float ldkv(const bf16* p, l2pol pol) {
  unsigned short r;
  asm volatile("ld.global.cg.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(r) : "l"(p), "l"(pol));
  return __bfloat162float(__ushort_as_bfloat16(r));
}

// 16 bytes of a KV cache (L2-coherent) with an L2 policy.
__device__ __forceinline__ uint4 ldkv4(const bf16* p, l2pol pol) {
  uint4 r;
  asm volatile("ld.global.cg.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
  return r;
}

__device__ __forceinline__ float dot8(uint4 a, uint4 b, float acc) {
  const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fa = __bfloat1622float2(pa[i]);
    float2 fb = __bfloat1622float2(pb[i]);
    acc = fmaf(fa.x, fb.x, acc);
    acc = fmaf(fa.y, fb.y, acc);
  }
  return acc;
}

// Dot of one weight row (global, K bf16) with a shared-memory vector; warp-wide.
template <int K>
__device__ __forceinline__ float warp_dot(const bf16* __restrict__ w, const bf16* s, l2pol pol) {
  static_assert(K % 256 == 0, "row length must be a multiple of 256");
  constexpr int IT = K / 256;
  constexpr int CH = IT < 8 ? IT : 8;
  const int lane = threadIdx.x & 31;
  float acc = 0.f;
#pragma unroll
  for (int c = 0; c < IT; c += CH) {
    uint4 wv[CH];
#pragma unroll
    for (int j = 0; j < CH; ++j) wv[j] = ldw(w + (c + j) * 256 + lane * 8, pol);
#pragma unroll
    for (int j = 0; j < CH; ++j)
      acc = dot8(wv[j], *reinterpret_cast<const uint4*>(s + (c + j) * 256 + lane * 8), acc);
  }
  return warp_sum(acc);
}

// ---------------------------------------------------------------- grid barrier
// The only grid-wide synchronization; swap the implementation here.
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ unsigned long long ld_acquire64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

// Generation barrier on one monotonically increasing 64-bit counter that is
// never reset: every block adds 1 with release semantics; the barrier
// completes when the counter reaches the next multiple of gridDim.x above the
// value this block's add returned. The counter only grows, so launches chain
// without any reset.
__device__ __forceinline__ void grid_barrier(unsigned* bar) {
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long* count = reinterpret_cast<unsigned long long*>(bar);
    unsigned long long old;
    asm volatile("atom.add.release.gpu.global.u64 %0, [%1], 1;" : "=l"(old) : "l"(count) : "memory");
    const unsigned long long target = old - old % gridDim.x + gridDim.x;
    if (old + 1 != target) {
      while (ld_acquire64(count) < target) {
      }
    } else {
      asm volatile("fence.acquire.gpu;" ::: "memory");
    }
  }
  __syncthreads();
}

// ---------------------------------------------------------------- timeline hook
struct Timeline {
#ifdef MK_TIMELINE
  unsigned long long* buf;
  int n;
  // Entry = (globaltimer mod 2^56) << 8 | phase id.
  __device__ void mark(int id) {
    if (buf && threadIdx.x == 0 && n < TL_MAX) {
      unsigned long long t;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
      buf[(size_t)blockIdx.x * TL_MAX + n] = ((t & ((1ull << 56) - 1)) << 8) | (unsigned)(id & 255);
    }
    ++n;
  }
#else
  __device__ __forceinline__ void mark(int) {}
#endif
};

// ---------------------------------------------------------------- shared vector loads
// Copy n bf16 of in-kernel scratch (L2-coherent loads) into shared memory.
__device__ __forceinline__ void load_vec(const bf16* src, bf16* s, int n) {
  for (int i = threadIdx.x * 8; i < n; i += NT * 8)
    *reinterpret_cast<uint4*>(s + i) = __ldcg(reinterpret_cast<const uint4*>(src + i));
  __syncthreads();
}

// s = rms(src) * w as the reference: FP32 statistics, BF16 normalized value,
// BF16 product with the weight.
__device__ __forceinline__ void load_vec_norm(const bf16* src, const bf16* __restrict__ w, bf16* s,
                                              int n, float* red, l2pol pol) {
  float ss = 0.f;
  for (int i = threadIdx.x * 8; i < n; i += NT * 8) {
    uint4 u = __ldcg(reinterpret_cast<const uint4*>(src + i));
    *reinterpret_cast<uint4*>(s + i) = u;
    const bf16* e = reinterpret_cast<const bf16*>(&u);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = __bfloat162float(e[j]);
      ss = fmaf(v, v, ss);
    }
  }
  const float tot = block_sum(ss, red);
  const float r = rsqrtf(tot / (float)n + 1e-5f);
  for (int i = threadIdx.x * 8; i < n; i += NT * 8) {
    uint4 u = *reinterpret_cast<uint4*>(s + i);
    uint4 wv = ldw(w + i, pol);
    bf16* e = reinterpret_cast<bf16*>(&u);
    const bf16* we = reinterpret_cast<const bf16*>(&wv);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      e[j] = __float2bfloat16(rbf(__bfloat162float(e[j]) * r) * __bfloat162float(we[j]));
    *reinterpret_cast<uint4*>(s + i) = u;
  }
  __syncthreads();
}

// s = rms(y) * w for a vector y already in shared memory (y != s).
__device__ __forceinline__ void norm_smem(const bf16* y, const bf16* __restrict__ w, bf16* s, int n,
                                          float* red, l2pol pol) {
  float ss = 0.f;
  for (int i = threadIdx.x * 8; i < n; i += NT * 8) {
    const uint4 u = *reinterpret_cast<const uint4*>(y + i);
    const bf16* e = reinterpret_cast<const bf16*>(&u);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = __bfloat162float(e[j]);
      ss = fmaf(v, v, ss);
    }
  }
  const float tot = block_sum(ss, red);
  const float r = rsqrtf(tot / (float)n + 1e-5f);
  for (int i = threadIdx.x * 8; i < n; i += NT * 8) {
    uint4 u = *reinterpret_cast<const uint4*>(y + i);
    const uint4 wv = ldw(w + i, pol);
    bf16* e = reinterpret_cast<bf16*>(&u);
    const bf16* we = reinterpret_cast<const bf16*>(&wv);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      e[j] = __float2bfloat16(rbf(__bfloat162float(e[j]) * r) * __bfloat162float(we[j]));
    *reinterpret_cast<uint4*>(s + i) = u;
  }
  __syncthreads();
}

// Residual add from a split-K FP32 accumulator: y = y + bf16(acc), as the
// reference adds the BF16 matmul output. Every block keeps its own copy of
// the depth residual stream in shared memory and updates it identically.
__device__ __forceinline__ void resid_from_acc(bf16* y, const float* acc, int n) {
  for (int i = threadIdx.x; i < n; i += NT)
    y[i] = __float2bfloat16(__bfloat162float(y[i]) + rbf(__ldcg(acc + i)));
  __syncthreads();
}

// Same, from RED_REP accumulator copies spaced n apart, summed in fixed order.
__device__ __forceinline__ void resid_from_acc_rep(bf16* y, const float* acc, int n) {
  for (int i = threadIdx.x; i < n; i += NT) {
    float a[RED_REP];
#pragma unroll
    for (int r = 0; r < RED_REP; ++r) a[r] = __ldcg(acc + (size_t)r * n + i);
    float v = a[0];
#pragma unroll
    for (int r = 1; r < RED_REP; ++r) v += a[r];
    y[i] = __float2bfloat16(__bfloat162float(y[i]) + rbf(v));
  }
  __syncthreads();
}

__device__ __forceinline__ void red_add_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w)
               : "memory");
}

// First maximum of v[0..CSM_VOCAB) (torch argmax tie rule: lowest index among
// equal maxima); every thread gets it.
constexpr int AM_IT = (CSM_VOCAB + NT - 1) / NT;

// Every logit this thread owns, all loads in flight at once (L2-coherent: the
// logits were written by this launch before a grid barrier).
__device__ __forceinline__ void argmax_load(const float* v, float (&f)[AM_IT]) {
#pragma unroll
  for (int k = 0; k < AM_IT; ++k) {
    const int i = threadIdx.x + k * NT;
    f[k] = i < CSM_VOCAB ? __ldcg(v + i) : -INFINITY;
  }
}

__device__ __forceinline__ void argmax_merge(float& best, int& bi, float ob, int oi) {
  if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
}

// One __syncthreads: warp shuffle, lane 0 of each warp publishes its pair, and
// every warp then reduces the NW pairs itself (no second sync, no broadcast).
// The caller must have a __syncthreads (or grid barrier) between any earlier
// reader of redv/redi and this call, and before the next writer after it.
__device__ __forceinline__ int argmax_reduce(const float (&f)[AM_IT], float* redv, int* redi) {
  static_assert(NW <= 32 && (NW & (NW - 1)) == 0, "argmax_reduce needs a power-of-two warp count");
  float best = -INFINITY;
  int bi = 0x7fffffff;
#pragma unroll
  for (int k = 0; k < AM_IT; ++k)
    if (f[k] > best) { best = f[k]; bi = threadIdx.x + k * NT; }  // ascending index: strict > keeps the first
#pragma unroll
  for (int o = 16; o; o >>= 1)
    argmax_merge(best, bi, __shfl_xor_sync(0xffffffffu, best, o), __shfl_xor_sync(0xffffffffu, bi, o));
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) { redv[w] = best; redi[w] = bi; }
  __syncthreads();
  best = redv[l & (NW - 1)];
  bi = redi[l & (NW - 1)];
#pragma unroll
  for (int o = NW / 2; o; o >>= 1)
    argmax_merge(best, bi, __shfl_xor_sync(0xffffffffu, best, o), __shfl_xor_sync(0xffffffffu, bi, o));
  return bi;
}

__device__ __forceinline__ int block_argmax(const float* v, float* redv, int* redi) {
  float f[AM_IT];
  argmax_load(v, f);
  return argmax_reduce(f, redv, redi);
}

__device__ __forceinline__ int gwarp() { return (threadIdx.x >> 5) * gridDim.x + blockIdx.x; }
__device__ __forceinline__ int nwarps() { return NW * gridDim.x; }

// ---------------------------------------------------------------- phases

// x = sum_k embed_audio[prev_codes[k] + k * V]
__device__ void phase_embed(const Params& p) {
  for (int j = blockIdx.x * NT + threadIdx.x; j < B_H; j += gridDim.x * NT) {
    float acc = 0.f;
    for (int k = 0; k < CSM_BOOKS; ++k) {
      const int64_t row = p.prev_codes[k] + (int64_t)k * CSM_VOCAB;
      acc += __bfloat162float(p.embed_audio[row * B_H + j]);
    }
    p.x[j] = __float2bfloat16(acc);
  }
}

template <int H, int NQ, int NKV, int D>
__device__ void qkv_rows(const bf16* s, const bf16* wq, const bf16* wk, const bf16* wv, bf16* qkv,
                         l2pol pol);

// qkv = rms(x, ln) @ [wq; wk; wv]^T  (pre-RoPE, BF16)
template <int H, int NQ, int NKV, int D>
__device__ void phase_qkv(const bf16* x, const bf16* ln, const bf16* wq, const bf16* wk,
                          const bf16* wv, bf16* qkv, bf16* s, float* red, l2pol pol) {
  load_vec_norm(x, ln, s, H, red, pol);
  qkv_rows<H, NQ, NKV, D>(s, wq, wk, wv, qkv, pol);
}

// The GEMV half of phase_qkv on a normed vector s in shared memory.
template <int H, int NQ, int NKV, int D>
__device__ void qkv_rows(const bf16* s, const bf16* wq, const bf16* wk, const bf16* wv, bf16* qkv,
                         l2pol pol) {
  constexpr int RQ = NQ * D, RK = NKV * D, R = RQ + 2 * RK;
  const int lane = threadIdx.x & 31;
  for (int r = gwarp(); r < R; r += nwarps()) {
    const bf16* w = r < RQ ? wq + (size_t)r * H
                  : r < RQ + RK ? wk + (size_t)(r - RQ) * H : wv + (size_t)(r - RQ - RK) * H;
    const float acc = warp_dot<H>(w, s, pol);
    if (lane == 0) qkv[r] = __float2bfloat16(acc);
  }
}

struct __align__(16) AttnSmem {  // q is read as float4
  float q[128], k[128], v[128];
  float sc[SC_MAX];
  float part[NT];
};

// Rotate-half RoPE of element i of a head vector in scratch.
template <int D>
__device__ __forceinline__ float rope_at(const bf16* h, int i, const bf16* cs, const bf16* sn) {
  const float xi = __bfloat162float(__ldcg(h + i));
  const float xr = i < D / 2 ? -__bfloat162float(__ldcg(h + i + D / 2))
                             : __bfloat162float(__ldcg(h + i - D / 2));
  return rbf(rbf(xi * __bfloat162float(cs[i])) + rbf(xr * __bfloat162float(sn[i])));
}

// One query head h in one block, one load wave: thread (key t, chunk c)
// holds 16 elements of past K row t and V row t in registers (CPT = D/16
// threads per key, NT/CPT key slots). RoPE q and the new k, write the new k/v
// row (when write_kv and h is the first head of its group), scores by
// shuffle-reduced chunk dots, softmax recomputed redundantly by every warp (no
// block reductions), P @ V from registers, reduced over keys by shuffles and
// over warps through wp (NW x D floats of shared memory, idle during
// attention), into out[0..D) (BF16; global or shared memory). Ends with a
// __syncthreads, so out and wp may be used by the caller.
template <int NQ, int NKV, int D>
__device__ void attn_head(int h, const bf16* qkv, const bf16* cs, const bf16* sn, const bf16* pastk,
                          const bf16* pastv, int npast, bf16* newk, bf16* newv, bf16* out,
                          bool write_kv, float scale, AttnSmem& sm, float* wp, l2pol pol) {
  static_assert(D <= 128 && D % 16 == 0 && NT % D == 0, "head dim");
  constexpr int RQ = NQ * D, RK = NKV * D, G = NQ / NKV;
  constexpr int CPT = D / 16;
  static_assert(CPT <= 32 && 32 % CPT == 0, "chunks per key");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kt = tid / CPT, c = tid % CPT;  // key slot, 16-element chunk
  const int T = npast + 1;
  {
    const int g = h / G;
    // Load wave: past K/V chunks of this thread's key (all before any use).
    const bool has = kt < npast;
    uint4 k0 = make_uint4(0, 0, 0, 0), k1 = k0, v0 = k0, v1 = k0;
    if (has) {
      const bf16* kp = pastk + (size_t)kt * RK + g * D + c * 16;
      const bf16* vp = pastv + (size_t)kt * RK + g * D + c * 16;
      k0 = ldkv4(kp, pol);
      k1 = ldkv4(kp + 8, pol);
      v0 = ldkv4(vp, pol);
      v1 = ldkv4(vp + 8, pol);
    }
    if (tid < D) {
      sm.q[tid] = rope_at<D>(qkv + h * D, tid, cs, sn);
      const float kr = rope_at<D>(qkv + RQ + g * D, tid, cs, sn);
      const float vv = __bfloat162float(__ldcg(qkv + RQ + RK + g * D + tid));
      sm.k[tid] = kr;
      sm.v[tid] = vv;
      if (write_kv && h % G == 0) {
        newk[g * D + tid] = __float2bfloat16(kr);
        newv[g * D + tid] = __float2bfloat16(vv);
      }
    }
    __syncthreads();
    // Scores.
    {
      const float4* q4 = reinterpret_cast<const float4*>(sm.q + c * 16);
      const __nv_bfloat162* ka = reinterpret_cast<const __nv_bfloat162*>(&k0);
      const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&k1);
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float4 qa = q4[i], qb = q4[i + 2];
        const float2 a0 = __bfloat1622float2(ka[2 * i]), a1 = __bfloat1622float2(ka[2 * i + 1]);
        const float2 b0 = __bfloat1622float2(kb[2 * i]), b1 = __bfloat1622float2(kb[2 * i + 1]);
        acc = fmaf(qa.x, a0.x, acc); acc = fmaf(qa.y, a0.y, acc);
        acc = fmaf(qa.z, a1.x, acc); acc = fmaf(qa.w, a1.y, acc);
        acc = fmaf(qb.x, b0.x, acc); acc = fmaf(qb.y, b0.y, acc);
        acc = fmaf(qb.z, b1.x, acc); acc = fmaf(qb.w, b1.y, acc);
      }
#pragma unroll
      for (int o = 1; o < CPT; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
      if (has && c == 0) sm.sc[kt] = rbf(rbf(acc) * scale);
      if (warp == NW - 1) {  // the new key
        float an = 0.f;
#pragma unroll
        for (int i = lane; i < D; i += 32) an = fmaf(sm.q[i], sm.k[i], an);
        an = warp_sum(an);
        if (lane == 0) sm.sc[npast] = rbf(rbf(an) * scale);
      }
    }
    __syncthreads();
    // Softmax statistics, the same in every warp.
    float m = -INFINITY;
    for (int t = lane; t < T; t += 32) m = fmaxf(m, sm.sc[t]);
    m = warp_max(m);
    float sum = 0.f;
    for (int t = lane; t < T; t += 32) sum += expf(sm.sc[t] - m);
    sum = warp_sum(sum);
    // P @ V over this thread's key and chunk.
    {
      const float pt = has ? rbf(expf(sm.sc[kt] - m) / sum) : 0.f;
      float a[16];
      const __nv_bfloat162* va = reinterpret_cast<const __nv_bfloat162*>(&v0);
      const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 x = __bfloat1622float2(va[i]), y = __bfloat1622float2(vb[i]);
        a[2 * i] = pt * x.x; a[2 * i + 1] = pt * x.y;
        a[8 + 2 * i] = pt * y.x; a[8 + 2 * i + 1] = pt * y.y;
      }
#pragma unroll
      for (int o = CPT; o < 32; o <<= 1)
#pragma unroll
        for (int j = 0; j < 16; ++j) a[j] += __shfl_xor_sync(0xffffffffu, a[j], o);
      if (lane < CPT) {
        float4* dst = reinterpret_cast<float4*>(wp + warp * D + c * 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[j] = make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3]);
      }
    }
    __syncthreads();
    if (tid < D) {
      const float pn = rbf(expf(sm.sc[npast] - m) / sum);
      float acc = pn * sm.v[tid];
#pragma unroll
      for (int w = 0; w < NW; ++w) acc += wp[w * D + tid];
      out[tid] = __float2bfloat16(acc);
    }
    __syncthreads();
  }
}

// One block per query head (attn_head), heads strided over the grid.
template <int NQ, int NKV, int D>
__device__ void phase_attn(const bf16* qkv, const bf16* cs, const bf16* sn, const bf16* pastk,
                           const bf16* pastv, int npast, bf16* newk, bf16* newv, bf16* out,
                           float scale, AttnSmem& sm, float* wp, l2pol pol) {
  for (int h = blockIdx.x; h < NQ; h += gridDim.x)
    attn_head<NQ, NKV, D>(h, qkv, cs, sn, pastk, pastv, npast, newk, newv, out + h * D, true, scale,
                          sm, wp, pol);
}

// 16 bytes global -> shared through cp.async (L2 only), with an L2 policy.
__device__ __forceinline__ void cp_async16(void* dst, const void* src, l2pol pol) {
  const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// Attention fused with a split-K O-projection, no grid barrier between them:
// block b computes head h = b mod NQ (every block of the grid, so each head
// is computed by ~gridDim/NQ blocks redundantly; only the last slot's block of
// a group's first head writes the new K/V row) into shared memory, then its
// slot's share of the output rows of wo[:, h*D:(h+1)*D] @ head, added into
// the FP32 accumulator acc[H].
// The wo slice does not depend on attention, so its load is issued at phase
// entry and overlaps attn_head: when the slice fits in two row steps (depth),
// the first step goes to registers and the second to shared memory above
// attn_head's partials (cp.async, each thread reads back only its own 16 B).
// The backbone slice (~410-512 rows from HBM) is loaded after attn_head, as
// before: an L2 prefetch of it at phase entry made bb.attn+oproj slower.
// GS (depth): the caller has not synchronized after the QKV rows; this block
// arrives at its KV group's counter gcnt (gn blocks, see own_map; 64-bit,
// never reset) at entry, issues the wo loads, then waits until the counter
// reaches the next multiple of gn above its add (as grid_barrier). A block
// arrives at instance k+1 only after a grid barrier all blocks reached after
// arriving at k, so instances never mix.
template <int NQ, int NKV, int D, int H, bool GS = false>
__device__ void phase_attn_wo(const bf16* qkv, const bf16* cs, const bf16* sn, const bf16* pastk,
                              const bf16* pastv, int npast, bf16* newk, bf16* newv,
                              const bf16* __restrict__ wo, float* acc, float scale, AttnSmem& sm,
                              float* wp, bf16* ao, l2pol pkv, l2pol pw,
                              unsigned long long* gcnt = nullptr, int gn = 0) {
  unsigned long long gtarget = 0;
  if constexpr (GS) {
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned long long old;
      asm volatile("atom.add.release.gpu.global.u64 %0, [%1], 1;" : "=l"(old) : "l"(gcnt) : "memory");
      gtarget = old - old % gn + gn;
    }
  }
  constexpr int LPR = D / 8, RPW = 32 / LPR, K = NQ * D, RS = NW * RPW;  // rows per step
  static_assert(D % 8 == 0 && 32 % LPR == 0 && H % 4 == 0, "head dim");
  // Second step staged at byte NW*D*4 of the 16 KB vector buffer (s).
  constexpr bool CAN_STAGE = RPW == 2 && NW * D * 4 + NT * 16 <= 16384;
  static_assert(RPW == 2 || RPW == 4, "rows per warp step");
  const int h = blockIdx.x % NQ, slot = blockIdx.x / NQ;
  const int nslot = (gridDim.x - h + NQ - 1) / NQ;
  // Slot row ranges in whole quads, so each warp adds 4 consecutive rows
  // with one 16-byte reduction.
  const int r0 = slot * (H / 4) / nslot * 4, r1 = (slot + 1) * (H / 4) / nslot * 4;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, sub = lane / LPR, l = lane % LPR;
  // Early path (RPW 2): warp w owns quad r0 + 4w; rows +sub (registers) and
  // +2+sub (staged).
  const bool early = CAN_STAGE && r1 - r0 <= 2 * RS;
  const int q = r0 + warp * 4, ra = q + sub, rb = ra + 2;
  uint4* stage = reinterpret_cast<uint4*>(reinterpret_cast<char*>(wp) + NW * D * 4) + threadIdx.x;
  uint4 wa = make_uint4(0, 0, 0, 0);
  if (early) {
    if (q < r1) {
      wa = ldw(wo + (size_t)ra * K + h * D + l * 8, pw);
      cp_async16(stage, wo + (size_t)rb * K + h * D + l * 8, pw);
    }
    cp_async_commit();
  }
  if constexpr (GS) {
    if (threadIdx.x == 0) {
      while (ld_acquire64(gcnt) < gtarget) {
      }
    }
    __syncthreads();
  }
  attn_head<NQ, NKV, D>(h, qkv, cs, sn, pastk, pastv, npast, newk, newv, ao, slot == nslot - 1, scale,
                        sm, wp, pkv);
  const uint4 a = *reinterpret_cast<const uint4*>(ao + l * 8);
  if (early) {
    cp_async_wait();
    if (q < r1) {  // warp-uniform
      const uint4 wb = *stage;
      float va = dot8(wa, a, 0.f), vb = dot8(wb, a, 0.f);
#pragma unroll
      for (int o = LPR / 2; o; o >>= 1) {
        va += __shfl_xor_sync(0xffffffffu, va, o);
        vb += __shfl_xor_sync(0xffffffffu, vb, o);
      }
      const float va1 = __shfl_sync(0xffffffffu, va, 16), vb1 = __shfl_sync(0xffffffffu, vb, 16);
      if (lane == 0) red_add_v4(acc + q, va, va1, vb, vb1);
    }
    return;
  }
  if constexpr (RPW == 4) {
    constexpr int UNR = 8;  // row steps whose loads are in flight together
    for (int base = q; base < r1; base += RS * UNR) {
      uint4 w[UNR];
#pragma unroll
      for (int u = 0; u < UNR; ++u) {
        const int r = base + u * RS + sub;
        w[u] = r < r1 ? ldw(wo + (size_t)r * K + h * D + l * 8, pw) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int u = 0; u < UNR; ++u) {
        float v = dot8(w[u], a, 0.f);
#pragma unroll
        for (int o = LPR / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const float v1 = __shfl_sync(0xffffffffu, v, 8);
        const float v2 = __shfl_sync(0xffffffffu, v, 16);
        const float v3 = __shfl_sync(0xffffffffu, v, 24);
        if (lane == 0 && base + u * RS < r1) red_add_v4(acc + base + u * RS, v, v1, v2, v3);
      }
    }
  } else {
    // RPW 2, slice larger than two steps: scalar adds.
    for (int r = r0 + warp * RPW + sub; r - sub < r1; r += RS) {
      const uint4 w = r < r1 ? ldw(wo + (size_t)r * K + h * D + l * 8, pw) : make_uint4(0, 0, 0, 0);
      float v = dot8(w, a, 0.f);
#pragma unroll
      for (int o = LPR / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (l == 0 && r < r1) atomicAdd(acc + r, v);
    }
  }
}

// Gate/up fused with a split-K down-projection, no grid barrier between
// them: block b owns the contiguous slice [k0, k0+nk) of the intermediate
// (multiples of 8 rows), computes h = silu(rms(y) @ wg^T) * (rms(y) @ wu^T)
// for it into shared memory, then adds h_slice @ wd[:, slice]^T for all H
// outputs into the FP32 accumulator acc[H].
//
// Latency hiding (no extra grid barrier, no change of what is computed):
//  - prefetch_gateup(): before the grid barrier that precedes the phase,
//    every thread loads its 8 elements of the RMSNorm weight; with GU_L2 0
//    every warp also issues the loads of its first gate/up task (8 uint4 per
//    lane, 4 KB per warp), otherwise (default) those loads are issued right
//    after the barrier, in flight during the norm;
//  - gate/up tasks run from a 2-deep register double buffer (the next task's
//    loads are issued before the current one is consumed).
// A gate/up task is G = 8 / (H / 256) consecutive (row, vector) dot products
// of the slice, vector order gate, up; results go to shared memory gu[] in a
// fixed order (deterministic), no split-K.
#define HL_MAX 64
#define PF 8          // uint4 per lane of a prefetched task

struct Pf {
  uint4 v[PF];  // this warp's first task of the next phase
  uint4 n;      // this thread's 8 elements of the next phase's RMSNorm weight
};

__device__ __forceinline__ void mlp_slice(int I, int& k0, int& nk) {
  const int U = I / 8;
  const int u0 = blockIdx.x * U / gridDim.x, u1 = (blockIdx.x + 1) * U / gridDim.x;
  k0 = u0 * 8;
  nk = (u1 - u0) * 8;
}

// This thread's 8 elements of an RMSNorm weight (n <= NT * 8).
__device__ __forceinline__ uint4 prefetch_norm(const bf16* __restrict__ w, int n, l2pol pol) {
  const int i = threadIdx.x * 8;
  return i < n ? ldw(w + i, pol) : make_uint4(0, 0, 0, 0);
}

// norm_smem with the weight already in registers (wv = prefetch_norm()).
// Same arithmetic as norm_smem for n <= NT * 8 (one chunk per thread).
__device__ __forceinline__ void norm_smem_pf(const bf16* y, uint4 wv, bf16* s, int n, float* red) {
  const int i = threadIdx.x * 8;
  float ss = 0.f;
  uint4 u = make_uint4(0, 0, 0, 0);
  if (i < n) {
    u = *reinterpret_cast<const uint4*>(y + i);
    const bf16* e = reinterpret_cast<const bf16*>(&u);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = __bfloat162float(e[j]);
      ss = fmaf(v, v, ss);
    }
  }
  const float tot = block_sum(ss, red);
  const float r = rsqrtf(tot / (float)n + 1e-5f);
  if (i < n) {
    bf16* e = reinterpret_cast<bf16*>(&u);
    const bf16* we = reinterpret_cast<const bf16*>(&wv);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      e[j] = __float2bfloat16(rbf(__bfloat162float(e[j]) * r) * __bfloat162float(we[j]));
    *reinterpret_cast<uint4*>(s + i) = u;
  }
  __syncthreads();
}

template <int H>
__device__ __forceinline__ void gu_issue(uint4* buf, int t, int k0, const bf16* wg, const bf16* wu, l2pol pg,
                                         l2pol pu) {
  constexpr int CPV = H / 256, G = PF / CPV;
  static_assert(CPV * G == PF, "gate/up task size");
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const int rv = t * G + g;
    const bool up = rv & 1;
    const bf16* base = (up ? wu : wg) + (size_t)(k0 + (rv >> 1)) * H + lane * 8;
    const l2pol pol = up ? pu : pg;
#pragma unroll
    for (int c = 0; c < CPV; ++c) buf[g * CPV + c] = ldw(base + c * 256, pol);
  }
}

// gu_issue into a shared slot: element i of this lane at slot[i * 32 + lane].
template <int H>
__device__ __forceinline__ void gu_issue_cp(uint4* slot, int t, int k0, const bf16* wg, const bf16* wu, l2pol pg,
                                            l2pol pu) {
  constexpr int CPV = H / 256, G = PF / CPV;
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const int rv = t * G + g;
    const bool up = rv & 1;
    const bf16* base = (up ? wu : wg) + (size_t)(k0 + (rv >> 1)) * H + lane * 8;
    const l2pol pol = up ? pu : pg;
#pragma unroll
    for (int c = 0; c < CPV; ++c) cp_async16(slot + (g * CPV + c) * 32 + lane, base + c * 256, pol);
  }
  cp_async_commit();
}

// GU_L2 selects how the gate/up weights are fetched across the barrier
// before phase_gateup_down:
//  0: register prefetch of every warp's first task before the barrier;
//  1: bulk L2 prefetch of the block's whole wg/wu slice at the attention
//     tail (no registers), first task loaded after the barrier;
//  2: as 1, issued before phase_attn_wo;
//  3: nothing before the barrier, first task loaded after it;
//  5: bulk L2 prefetch of only the first tasks' rows at the attention tail
//     (the bytes 0 holds in registers), first task loaded after the barrier;
//  6: as 3, plus a bulk L2 prefetch of the rest of the slice right after
//     the barrier (after the first task's loads);
//  7: 5 and 6.
// 3 is the default: every pre-barrier variant moved as much time into the
// attention phase as it took out of gate/up, and the bulk L2 prefetches
// (1, 2, 5, 6, 7) slowed the step (plan 9, jobs j48 and j52).
#ifndef GU_L2
#define GU_L2 3
#endif
// WD_EARLY 1: L2 prefetch of the slice's down-projection weights before the
// __syncthreads that precedes the SiLU of the slice. Off by default: p50
// 3.558-3.562 vs 3.372-3.413 ms (j59). Holding early wd loads in registers
// instead spills 472-784 B.
#ifndef WD_EARLY
#define WD_EARLY 0
#endif
// GU_CP 1: each warp's 2nd, 4th, ... gate/up task is staged into dynamic
// shared memory (4 KB slot per warp, cp.async.cg) instead of a register
// buffer; the 2nd task is issued right after the barrier with the 1st
// (GU_CP_LATE 1: after the norm instead).
#ifndef GU_CP
#define GU_CP 1
#endif
#ifndef GU_CP_LATE
#define GU_CP_LATE 0
#endif
// Defaults GU_CP 1, WD_CP 8 (64 + 64 KB dynamic smem), from j71 on 0db584b:
// p50 3.200 vs 3.375 ms (head); GU_CP alone 3.280, WD_CP 8 alone 3.242-3.281;
// WD_CP 16 (128 KB) and GU_CP 1 + WD_CP 16 (192 KB) were slower (3.35-3.59),
// as in plan 6 a large smem carve-out shrinks L1. GU_CP also removes the
// 12 B spill (128 -> ~106 regs).
// WD_CP n (depth MLP only): the first n of the IT down-projection rows of
// each lane are staged into dynamic shared memory with cp.async (8 KB per
// warp per row step), issued after the warp's gate/up loop (WD_CP_EARLY 1:
// after the norm, before the gate/up loop).
#ifndef WD_CP
#define WD_CP 8
#endif
#ifndef WD_CP_EARLY
#define WD_CP_EARLY 0
#endif
#define GU_CP_BYTES (GU_CP ? NW * PF * 32 * 16 : 0)
#define WD_CP_BYTES (WD_CP * NW * 32 * 16)
#define DYN_BYTES (GU_CP_BYTES + WD_CP_BYTES)
#define GU_TAIL_FIRST (GU_L2 == 5 || GU_L2 == 7)
#define GU_AFTER_REST (GU_L2 == 6 || GU_L2 == 7)
#define GU_LATE (GU_L2 != 0)

// Register-free L2 prefetch of [p, p + bytes) (16 B aligned, bytes % 16 == 0)
// by one warp: lane i issues the CH-byte pieces i, i + 32, ...
__device__ __forceinline__ void l2_prefetch_bulk(const void* p, unsigned bytes, l2pol pol) {
  constexpr unsigned CH = 8192;
  const unsigned lane = threadIdx.x & 31;
  for (unsigned o = lane * CH; o < bytes; o += 32 * CH) {
    const unsigned n = bytes - o < CH ? bytes - o : CH;
    asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;"
                 :: "l"(reinterpret_cast<const char*>(p) + o), "r"(n), "l"(pol) : "memory");
  }
}

// Warp `warp` of the block prefetches rows [lo, hi) (clamped) of the block's
// gate/up slices into L2.
template <int H, int I>
__device__ __forceinline__ void l2_prefetch_gateup(int warp, const bf16* wg, const bf16* wu, l2pol pg, l2pol pu,
                                                   int lo = 0, int hi = 1 << 30) {
  if ((threadIdx.x >> 5) != warp) return;
  int k0, nk;
  mlp_slice(I, k0, nk);
  hi = hi < nk ? hi : nk;
  if (lo >= hi) return;
  l2_prefetch_bulk(wg + (size_t)(k0 + lo) * H, (unsigned)(hi - lo) * H * 2, pg);
  l2_prefetch_bulk(wu + (size_t)(k0 + lo) * H, (unsigned)(hi - lo) * H * 2, pu);
}
// Rows of the slice covered by the first task of every warp.
template <int H>
__host__ __device__ constexpr int gu_first_rows() { return NW * (PF / (H / 256)) / 2; }

template <int H, int I>
__device__ __forceinline__ void prefetch_gateup(Pf& pf, const bf16* ln, const bf16* wg, const bf16* wu, l2pol pg,
                                                l2pol pu) {
  pf.n = prefetch_norm(ln, H, pg);
#if GU_L2 == 1
  l2_prefetch_gateup<H, I>(0, wg, wu, pg, pu);
#elif GU_TAIL_FIRST
  l2_prefetch_gateup<H, I>(0, wg, wu, pg, pu, 0, gu_first_rows<H>());
#endif
#if !GU_LATE
  constexpr int G = PF / (H / 256);
  int k0, nk;
  mlp_slice(I, k0, nk);
  const int warp = threadIdx.x >> 5;
  // Every element of pf is written (zeros when idle), so nothing older stays live.
  if (warp < nk * 2 / G) gu_issue<H>(pf.v, warp, k0, wg, wu, pg, pu);
  else
#pragma unroll
    for (int i = 0; i < PF; ++i) pf.v[i] = make_uint4(0, 0, 0, 0);
#endif
}

// QKV GEMV with its first row prefetched before the preceding grid barrier
// (prefetch_qkv: this warp's first row, CPV = H / 256 uint4 per lane, and
// this thread's 8 elements of the RMSNorm weight); further rows run from a
// 2-deep register double buffer. Same arithmetic as qkv_rows.
template <int H, int RQ, int RK>
__device__ __forceinline__ const bf16* qkv_row(int r, const bf16* wq, const bf16* wk, const bf16* wv) {
  return r < RQ ? wq + (size_t)r * H : r < RQ + RK ? wk + (size_t)(r - RQ) * H : wv + (size_t)(r - RQ - RK) * H;
}

// Owned QKV rows (depth): block b runs head h = b mod NQ in phase_attn_wo
// (slot b / NQ of nslot). It produces its slot's share of head h's D q rows
// and, ranked j among the ng blocks of KV group g = h / (NQ/NKV), its share of
// the group's 2D k/v rows. Every row of group g (q of its heads, k, v) is then
// written by group g's blocks only, so attention waits on a per-group counter
// (phase_attn_wo<..., GS>) instead of a grid barrier. own_map().n is this block's row
// count; own_row(i) gives its i-th row.
struct OwnMap {
  int q0, nq, k0, n, h, g, ng;
};
template <int NQ, int NKV, int D>
__device__ __forceinline__ OwnMap own_map() {
  constexpr int G = NQ / NKV;
  OwnMap m;
  const int b = blockIdx.x, slot = b / NQ;
  m.h = b % NQ;
  m.g = m.h / G;
  const int nslot = (gridDim.x - m.h + NQ - 1) / NQ;
  int j = slot, ng = 0;
#pragma unroll
  for (int u = 0; u < G; ++u) {
    const int hh = m.g * G + u, ns = (gridDim.x - hh + NQ - 1) / NQ;
    ng += ns;
    if (hh < m.h) j += ns;
  }
  m.ng = ng;
  m.q0 = slot * D / nslot;
  m.nq = (slot + 1) * D / nslot - m.q0;
  m.k0 = j * 2 * D / ng;
  m.n = m.nq + (j + 1) * 2 * D / ng - m.k0;
  return m;
}
template <int NQ, int NKV, int D>
__device__ __forceinline__ int own_row(const OwnMap& m, int i) {
  constexpr int RQ = NQ * D, RK = NKV * D;
  if (i < m.nq) return m.h * D + m.q0 + i;
  const int t = m.k0 + i - m.nq;
  return t < D ? RQ + m.g * D + t : RQ + RK + m.g * D + t - D;
}

template <int H, int NQ, int NKV, int D, bool OWN = false>
__device__ __forceinline__ void prefetch_qkv(Pf& pf, const bf16* ln, const bf16* wq, const bf16* wk,
                                             const bf16* wv, l2pol pol) {
  constexpr int RQ = NQ * D, RK = NKV * D, R = RQ + 2 * RK, CPV = H / 256;
  static_assert(CPV <= PF, "qkv row too long for the prefetch buffer");
  pf.n = prefetch_norm(ln, H, pol);
#pragma unroll
  for (int i = 0; i < PF; ++i) pf.v[i] = make_uint4(0, 0, 0, 0);
  int r = gwarp();
  bool ok = r < R;
  if constexpr (OWN) {
    const OwnMap m = own_map<NQ, NKV, D>();
    const int i = threadIdx.x >> 5;
    ok = i < m.n;
    r = own_row<NQ, NKV, D>(m, i);
  }
  if (ok) {
    const bf16* w = qkv_row<H, RQ, RK>(r, wq, wk, wv) + (threadIdx.x & 31) * 8;
#pragma unroll
    for (int c = 0; c < CPV; ++c) pf.v[c] = ldw(w + c * 256, pol);
  }
}

template <int H, int NQ, int NKV, int D, bool OWN = false>
__device__ void qkv_rows_pf(Pf& pf, const bf16* ysm, bf16* s, float* red, const bf16* wq, const bf16* wk,
                            const bf16* wv, bf16* qkv, l2pol pol) {
  constexpr int RQ = NQ * D, RK = NKV * D, R = RQ + 2 * RK, CPV = H / 256;
  norm_smem_pf(ysm, pf.n, s, H, red);
  const int lane = threadIdx.x & 31, nw = nwarps();
  const bf16* sv = s + lane * 8;
  auto issue = [&](uint4* buf, int r) {
    const bf16* w = qkv_row<H, RQ, RK>(r, wq, wk, wv) + lane * 8;
#pragma unroll
    for (int c = 0; c < CPV; ++c) buf[c] = ldw(w + c * 256, pol);
  };
  auto consume = [&](const uint4* buf, int r) {
    float a = 0.f;
#pragma unroll
    for (int c = 0; c < CPV; ++c) a = dot8(buf[c], *reinterpret_cast<const uint4*>(sv + c * 256), a);
    a = warp_sum(a);
    if (lane == 0) qkv[r] = __float2bfloat16(a);
  };
  if constexpr (OWN) {
    // Owned rows (own_map): usually at most one per warp, the prefetched one.
    const OwnMap m = own_map<NQ, NKV, D>();
    for (int i = threadIdx.x >> 5; i < m.n; i += NW) {
      const int r = own_row<NQ, NKV, D>(m, i);
      if (i >= NW) issue(pf.v, r);
      consume(pf.v, r);
    }
  } else if constexpr (2 * CPV <= PF) {
    uint4 B[CPV];
    for (int r = gwarp(); r < R; r += 2 * nw) {
      const int rb = r + nw;
      if (rb < R) issue(B, rb);
      consume(pf.v, r);
      if (rb >= R) break;
      const int ra = rb + nw;
      if (ra < R) issue(pf.v, ra);
      consume(B, rb);
    }
  } else {
    // Long rows (backbone, 1-2 rows per warp): only the first row is in
    // flight early; a double buffer here would spill.
    for (int r = gwarp(); r < R; r += nw) {
      if (r != gwarp()) issue(pf.v, r);
      consume(pf.v, r);
    }
  }
}

template <int H, int I>
__device__ void phase_gateup_down(Pf& pf, const bf16* ysm, const bf16* wg, const bf16* wu,
                                  const bf16* __restrict__ wd, float* acc, bf16* s, bf16* hl,
                                  float* gu, float* red, l2pol pg, l2pol pu, l2pol pd, uint4* dyn) {
  constexpr int CPV = H / 256, G = PF / CPV;
  static_assert(H % (NW * 4) == 0, "down rows");
  int k0, nk;
  mlp_slice(I, k0, nk);
  const int T = nk * 2 / G;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#if GU_LATE
  // First task issued after the barrier, in flight during the norm.
  if (warp < T) gu_issue<H>(pf.v, warp, k0, wg, wu, pg, pu);
  else
#pragma unroll
    for (int i = 0; i < PF; ++i) pf.v[i] = make_uint4(0, 0, 0, 0);
#endif
#if GU_AFTER_REST
  l2_prefetch_gateup<H, I>(NW - 1, wg, wu, pg, pu, gu_first_rows<H>());
#endif
#if GU_CP
  uint4* const slot = dyn + warp * (PF * 32);
#if !GU_CP_LATE
  if (warp + NW < T) gu_issue_cp<H>(slot, warp + NW, k0, wg, wu, pg, pu);
#endif
#endif
  // Down-projection geometry: 8 lanes per output row (8 bf16 each = 64
  // columns), 4 rows per warp step, DCH loads per lane in flight per chunk.
  constexpr int RW = H / NW, IT = RW / 4, DCH = IT < 16 ? IT : 16;
  static_assert(IT % DCH == 0, "down chunks");
  const int sub = lane >> 3, l = lane & 7;
  const bool on = l * 8 < nk;
  const bf16* wp = wd + (size_t)(warp * RW + sub) * I + k0 + l * 8;
  constexpr bool WDS = WD_CP > 0 && H == 1024;
  constexpr int NS = WD_CP < IT ? WD_CP : IT;
  uint4* const wslot = dyn + GU_CP_BYTES / 16 + warp * (WD_CP * 32);
  auto wd_issue = [&]() {
    if constexpr (WDS) {
      if (on)
#pragma unroll
        for (int i = 0; i < NS; ++i) cp_async16(wslot + i * 32 + lane, wp + (size_t)i * 4 * I, pd);
      cp_async_commit();
    }
  };
  norm_smem_pf(ysm, pf.n, s, H, red);
#if GU_CP && GU_CP_LATE
  if (warp + NW < T) gu_issue_cp<H>(slot, warp + NW, k0, wg, wu, pg, pu);
#endif
#if WD_CP_EARLY
  wd_issue();
#endif
  const bf16* sv = s + lane * 8;
  auto consume = [&](const uint4* buf, int t) {
    float a[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
      a[g] = 0.f;
#pragma unroll
      for (int c = 0; c < CPV; ++c)
        a[g] = dot8(buf[g * CPV + c], *reinterpret_cast<const uint4*>(sv + c * 256), a[g]);
    }
#pragma unroll
    for (int g = 0; g < G; ++g) a[g] = warp_sum(a[g]);
    if (lane == 0) {
#pragma unroll
      for (int g = 0; g < G; ++g) gu[t * G + g] = a[g];
    }
  };
  auto consume_s = [&](const uint4* sl, int t) {
    float a[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
      a[g] = 0.f;
#pragma unroll
      for (int c = 0; c < CPV; ++c)
        a[g] = dot8(sl[(g * CPV + c) * 32 + lane], *reinterpret_cast<const uint4*>(sv + c * 256), a[g]);
    }
#pragma unroll
    for (int g = 0; g < G; ++g) a[g] = warp_sum(a[g]);
    if (lane == 0) {
#pragma unroll
      for (int g = 0; g < G; ++g) gu[t * G + g] = a[g];
    }
  };
#if GU_CP
  // Each lane reads back only its own cp.async elements: a thread-level
  // wait_group is enough, no warp or block sync.
  for (int t = warp; t < T; t += 2 * NW) {
    const int tb = t + NW;
    consume(pf.v, t);
    if (tb >= T) break;
    const int ta = tb + NW;
    if (ta < T) gu_issue<H>(pf.v, ta, k0, wg, wu, pg, pu);
    cp_async_wait();
    consume_s(slot, tb);
    if (ta + NW < T) gu_issue_cp<H>(slot, ta + NW, k0, wg, wu, pg, pu);
  }
#else
  (void)consume_s;
  {
    uint4 B[PF];
    for (int t = warp; t < T; t += 2 * NW) {
      const int tb = t + NW;
      if (tb < T) gu_issue<H>(B, tb, k0, wg, wu, pg, pu);
      consume(pf.v, t);
      if (tb >= T) break;
      const int ta = tb + NW;
      if (ta < T) gu_issue<H>(pf.v, ta, k0, wg, wu, pg, pu);
      consume(B, tb);
    }
  }
#endif
#if !WD_CP_EARLY
  wd_issue();
#endif
#if WD_EARLY
  // Every down-projection weight of the slice is requested into L2 before
  // the block waits for its gate/up results (no registers held), so the
  // loads below start from L2 whatever the compiler's placement.
  if (on)
#pragma unroll
    for (int i = 0; i < IT; ++i)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(wp + (size_t)i * 4 * I) : "memory");
#endif
  __syncthreads();
  if (threadIdx.x < nk) {
    const float gb = rbf(gu[2 * threadIdx.x]);
    const float a = rbf(gb / (1.f + expf(-gb)));
    hl[threadIdx.x] = __float2bfloat16(a * rbf(gu[2 * threadIdx.x + 1]));
  }
  __syncthreads();
  const uint4 hv = on ? *reinterpret_cast<const uint4*>(hl + l * 8) : make_uint4(0, 0, 0, 0);
  if constexpr (WDS) cp_async_wait();
#pragma unroll 1
  for (int c = 0; c < IT; c += DCH) {
    uint4 w[DCH];
#pragma unroll
    for (int i = 0; i < DCH; ++i)
      w[i] = !on ? make_uint4(0, 0, 0, 0)
                 : (WDS && c + i < NS) ? wslot[(c + i) * 32 + lane] : ldw(wp + (size_t)(c + i) * 4 * I, pd);
#pragma unroll
    for (int i = 0; i < DCH; ++i) {
      float v = dot8(w[i], hv, 0.f);
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      const float v1 = __shfl_sync(0xffffffffu, v, 8);
      const float v2 = __shfl_sync(0xffffffffu, v, 16);
      const float v3 = __shfl_sync(0xffffffffu, v, 24);
      if (lane == 0) red_add_v4(acc + warp * RW + (c + i) * 4, v, v1, v2, v3);
    }
  }
}

// x[r] = x[r] + (in @ W^T)[r] for W [H][K]; used for O-proj and down-proj.
template <int H, int K>
__device__ void phase_resid(const bf16* in, const bf16* W, bf16* x, bf16* s, l2pol pol) {
  load_vec(in, s, K);
  const int lane = threadIdx.x & 31;
  for (int r = gwarp(); r < H; r += nwarps()) {
    const float acc = warp_dot<K>(W + (size_t)r * K, s, pol);
    if (lane == 0) x[r] = __float2bfloat16(__bfloat162float(__ldcg(x + r)) + rbf(acc));
  }
}

// h = silu(rms(x) @ wg^T) * (rms(x) @ wu^T)
template <int H, int I>
__device__ void phase_gateup(const bf16* x, const bf16* ln, const bf16* wg, const bf16* wu,
                             bf16* hb, bf16* s, float* red, l2pol pg, l2pol pu) {
  load_vec_norm(x, ln, s, H, red, pg);
  const int lane = threadIdx.x & 31;
  for (int r = gwarp(); r < I; r += nwarps()) {
    const float g = warp_dot<H>(wg + (size_t)r * H, s, pg);
    const float u = warp_dot<H>(wu + (size_t)r * H, s, pu);
    if (lane == 0) {
      const float gb = rbf(g);
      const float a = rbf(gb / (1.f + expf(-gb)));
      hb[r] = __float2bfloat16(a * rbf(u));
    }
  }
}

// hidden = rms(x, fnorm); logits[0] = hidden @ lm_head^T; y = hidden @ depth_proj^T
__device__ void phase_lmhead(const Params& p, const bf16* xs, bf16* s, float* red, l2pol pstream,
                             l2pol pproj) {
  norm_smem(xs, p.fnorm, s, B_H, red, pstream);
  if (blockIdx.x == 0)
    for (int i = threadIdx.x * 8; i < B_H; i += NT * 8)
      *reinterpret_cast<uint4*>(p.hidden + i) = *reinterpret_cast<const uint4*>(s + i);
  const int lane = threadIdx.x & 31;
  for (int r = gwarp(); r < CSM_VOCAB + D_H; r += nwarps()) {
    if (r < CSM_VOCAB) {
      const float acc = warp_dot<B_H>(p.lm_head + (size_t)r * B_H, s, pstream);
      if (lane == 0) p.logits[r] = rbf(acc);
    } else {
      const float acc = warp_dot<B_H>(p.depth_proj + (size_t)(r - CSM_VOCAB) * B_H, s, pproj);
      if (lane == 0) p.y[r - CSM_VOCAB] = __float2bfloat16(acc);
    }
  }
}

// code[pos-1] = argmax(logits[pos-1]); y = embed_audio[code + (pos-1)*V] @ depth_proj^T
// (Holding each warp's depth_proj row in registers across the argmax would hide
// one L2 trip, but at the 128-register cap it spills 128 B/thread.)
__device__ void phase_depth_proj(const Params& p, int pos, bf16* s, float* redv, int* redi,
                                 l2pol pstream, l2pol pproj) {
  const int code = block_argmax(p.logits + (size_t)(pos - 1) * CSM_VOCAB, redv, redi);
  if (blockIdx.x == 0 && threadIdx.x == 0) p.codes[pos - 1] = code;
  const bf16* row = p.embed_audio + ((size_t)code + (size_t)(pos - 1) * CSM_VOCAB) * B_H;
  for (int i = threadIdx.x * 8; i < B_H; i += NT * 8)
    *reinterpret_cast<uint4*>(s + i) = ldw(row + i, pstream);
  __syncthreads();
  const int lane = threadIdx.x & 31;
  for (int r = gwarp(); r < D_H; r += nwarps()) {
    const float acc = warp_dot<B_H>(p.depth_proj + (size_t)r * B_H, s, pproj);
    if (lane == 0) p.y[r] = __float2bfloat16(acc);
  }
}

// logits[pos] = rms(y, depth_fnorm) @ codebooks_head[pos-1]   ([D_H][CSM_VOCAB])
// A block owns a tile of HEAD_TILE vocab columns over all D_H rows; each lane
// owns whole rows of the tile (HEAD_HR rows per thread) and reads the tile's
// 32 contiguous bytes of a row with 16-byte loads (3 aligned uint4 cover any
// 2-byte alignment of the row segment; rows are 2*V bytes, not 16B aligned),
// realigned with funnel shifts. The block's first tile and the norm weight
// are issued before the preceding grid barrier (prefetch_depth_head).
#define HEAD_TILE 16
constexpr int HEAD_HR = D_H / NT;
static_assert(D_H % NT == 0 && HEAD_HR * 3 <= PF, "depth head tiling");

__device__ __forceinline__ void head_issue(uint4* buf, const bf16* W, int tile, l2pol pol) {
  const int c0 = tile * HEAD_TILE;
  const int nvalid = min(HEAD_TILE, CSM_VOCAB - c0);
#pragma unroll
  for (int h = 0; h < HEAD_HR; ++h) {
    const bf16* a = W + (size_t)(threadIdx.x + h * NT) * CSM_VOCAB + c0;
    const int o = (int)((reinterpret_cast<uintptr_t>(a) & 15) >> 1);
    const bf16* a0 = a - o;
#pragma unroll
    for (int j = 0; j < 3; ++j)
      buf[h * 3 + j] = (j == 0 || 8 * j - o < nvalid) ? ldw(a0 + 8 * j, pol) : make_uint4(0, 0, 0, 0);
  }
}

__device__ __forceinline__ void prefetch_depth_head(Pf& pf, const Params& p, int pos, l2pol pol) {
  pf.n = prefetch_norm(p.depth_fnorm, D_H, pol);
#pragma unroll
  for (int i = 0; i < PF; ++i) pf.v[i] = make_uint4(0, 0, 0, 0);
  if (blockIdx.x < (CSM_VOCAB + HEAD_TILE - 1) / HEAD_TILE)
    head_issue(pf.v, p.cb_head + (size_t)(pos - 1) * D_H * CSM_VOCAB, blockIdx.x, pol);
}

__device__ void phase_depth_head(Pf& pf, const Params& p, int pos, const bf16* ysm, bf16* s, float* red,
                                 float* part, l2pol pstream) {
  norm_smem_pf(ysm, pf.n, s, D_H, red);
  const bf16* W = p.cb_head + (size_t)(pos - 1) * D_H * CSM_VOCAB;
  constexpr int tiles = (CSM_VOCAB + HEAD_TILE - 1) / HEAD_TILE;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    if (tile != blockIdx.x) head_issue(pf.v, W, tile, pstream);
    const int c0 = tile * HEAD_TILE;
    float a[HEAD_TILE];
#pragma unroll
    for (int c = 0; c < HEAD_TILE; ++c) a[c] = 0.f;
#pragma unroll
    for (int h = 0; h < HEAD_HR; ++h) {
      const int k = threadIdx.x + h * NT;
      const bf16* ap = W + (size_t)k * CSM_VOCAB + c0;
      const int o = (int)((reinterpret_cast<uintptr_t>(ap) & 15) >> 1);
      unsigned w[12];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        w[4 * j + 0] = pf.v[h * 3 + j].x;
        w[4 * j + 1] = pf.v[h * 3 + j].y;
        w[4 * j + 2] = pf.v[h * 3 + j].z;
        w[4 * j + 3] = pf.v[h * 3 + j].w;
      }
      const int q = o >> 1;
      if (q & 2) {
#pragma unroll
        for (int i = 0; i < 10; ++i) w[i] = w[i + 2];
      }
      if (q & 1) {
#pragma unroll
        for (int i = 0; i < 9; ++i) w[i] = w[i + 1];
      }
      if (o & 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = __funnelshift_r(w[i], w[i + 1], 16);
      }
      const float sk = __bfloat162float(s[k]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        a[2 * i] = fmaf(sk, f.x, a[2 * i]);
        a[2 * i + 1] = fmaf(sk, f.y, a[2 * i + 1]);
      }
    }
    // Reduce-scatter the 16 columns across the warp (fixed order).
#pragma unroll
    for (int st = 16, n = 8; st >= 2; st >>= 1, n >>= 1) {
      const bool up = lane & st;
#pragma unroll
      for (int j = 0; j < n; ++j) {
        const float send = up ? a[j] : a[j + n];
        const float keep = up ? a[j + n] : a[j];
        a[j] = keep + __shfl_xor_sync(0xffffffffu, send, st);
      }
    }
    a[0] += __shfl_xor_sync(0xffffffffu, a[0], 1);
    const int col = ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
    if ((lane & 1) == 0) part[warp * HEAD_TILE + col] = a[0];
    __syncthreads();
    if (threadIdx.x < HEAD_TILE && c0 + threadIdx.x < CSM_VOCAB) {
      float t = 0.f;
#pragma unroll
      for (int q2 = 0; q2 < NW; ++q2) t += part[q2 * HEAD_TILE + threadIdx.x];
      p.logits[(size_t)pos * CSM_VOCAB + c0 + threadIdx.x] = rbf(t);
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------- kernel

__global__ void __launch_bounds__(NT, 1) csm_step_kernel(Params p) {
  __shared__ __align__(16) bf16 s[8192 > B_I ? 8192 : B_I];
  __shared__ AttnSmem asm_;
  __shared__ float red[NW];
  __shared__ int redi[NW];
  // Residual stream (backbone x, then depth y), one identical copy per block.
  __shared__ __align__(16) bf16 xs[B_H > D_H ? B_H : D_H];
  bf16* const ysm = xs;
  __shared__ __align__(16) bf16 ao[B_D > D_D ? B_D : D_D];  // one attention head output
  __shared__ __align__(16) bf16 hl[HL_MAX]; // owned slice of the depth MLP intermediate
  __shared__ float gu[2 * HL_MAX];           // gate/up dot products of the slice
  extern __shared__ __align__(16) uint4 dyn[];  // GU_CP / WD_CP staging (DYN_BYTES)
  static_assert(D_I <= 8192 && B_I <= 8192, "shared vector");
  static_assert(CSM_CTX + 1 <= SC_MAX && CSM_BOOKS <= SC_MAX, "attention positions");
  // attn_head holds every past key of a head in one pass of key slots, and
  // its warp partials (NW x D floats) in the vector buffer s, idle between
  // qkv_rows (barrier before) and the next norm_smem (barrier after).
  static_assert(CSM_CTX <= NT / (B_D / 16) && CSM_BOOKS <= NT / (D_D / 16), "attention key slots");
  static_assert(NW * B_D * 4 <= sizeof(s) && NW * D_D * 4 <= sizeof(s), "attention partials");

  const l2pol P_FIRST = pol_first(), P_LAST = pol_last(), P_NORMAL = pol_normal();
  const l2pol P_QKV = DKEEP_QKV ? P_LAST : P_FIRST, P_WO = DKEEP_WO ? P_LAST : P_FIRST;
  const l2pol P_WG = DKEEP_WG ? P_LAST : P_FIRST, P_WU = DKEEP_WU ? P_LAST : P_FIRST;
  const l2pol P_WD = DKEEP_WD ? P_LAST : P_FIRST, P_PROJ = DKEEP_PROJ ? P_LAST : P_FIRST;

  Timeline tl;
#ifdef MK_TIMELINE
  tl.buf = p.timeline;
  tl.n = 0;
#endif
  // Each SYNC records the block's arrival at (all its threads done), and its
  // release from, a grid barrier.
#ifdef MK_TIMELINE
#define TL_SYNC() __syncthreads()
#else
#define TL_SYNC() \
  do {            \
  } while (0)
#endif
#define SYNC(id)         \
  do {                   \
    TL_SYNC();           \
    tl.mark(id);         \
    grid_barrier(p.bar); \
    tl.mark(id);         \
  } while (0)
  tl.mark(0);
  {
    constexpr int DACC_N4 = (CSM_BOOKS * D_L * ACC_SLOTS * D_H + B_L * ACC_SLOTS * B_H) / 4;
    float4* d4 = reinterpret_cast<float4*>(p.dacc);
    for (int i = blockIdx.x * NT + threadIdx.x; i < DACC_N4; i += gridDim.x * NT)
      d4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  constexpr int B_RQ = B_NQ * B_D, B_RK = B_NKV * B_D;
  constexpr int D_RQ = D_NQ * D_D, D_RK = D_NKV * D_D;
  // First QKV row of a backbone / depth layer L and its norm weight, issued before a barrier.
#define PREFETCH_BQKV(L) \
  prefetch_qkv<B_H, B_NQ, B_NKV, B_D>(pf, p.b_ln1 + (size_t)(L) * B_H, p.b_wq + (size_t)(L) * B_RQ * B_H, \
                                      p.b_wk + (size_t)(L) * B_RK * B_H, p.b_wv + (size_t)(L) * B_RK * B_H, P_FIRST)
#define PREFETCH_DQKV(L) \
  prefetch_qkv<D_H, D_NQ, D_NKV, D_D, true>(pf, p.d_ln1 + (size_t)(L) * D_H, p.d_wq + (size_t)(L) * D_RQ * D_H, \
                                      p.d_wk + (size_t)(L) * D_RK * D_H, p.d_wv + (size_t)(L) * D_RK * D_H, P_QKV)
  Pf pf;
  phase_embed(p);
  PREFETCH_BQKV(0);
  SYNC(1);

  // Three grid barriers per backbone layer, as in the depth decoder below.
  load_vec(p.x, xs, B_H);
  for (int L = 0; L < B_L; ++L) {
    qkv_rows_pf<B_H, B_NQ, B_NKV, B_D>(pf, xs, s, red, p.b_wq + (size_t)L * B_RQ * B_H, p.b_wk + (size_t)L * B_RK * B_H, p.b_wv + (size_t)L * B_RK * B_H, p.qkv, P_FIRST);
    SYNC(2);
    float* acc_o = p.dacc + (size_t)CSM_BOOKS * D_L * ACC_SLOTS * D_H + (size_t)L * ACC_SLOTS * B_H;
    float* acc_d = acc_o + B_H;
#if GU_L2 == 2
    l2_prefetch_gateup<B_H, B_I>(NW - 1, p.b_wg + (size_t)L * B_I * B_H, p.b_wu + (size_t)L * B_I * B_H, P_FIRST,
                                 P_FIRST);
#endif
    phase_attn_wo<B_NQ, B_NKV, B_D, B_H>(p.qkv, p.b_cos, p.b_sin, p.kcache + (size_t)L * CSM_CTX * B_RK,
                                         p.vcache + (size_t)L * CSM_CTX * B_RK, CSM_CTX,
                                         p.k_write + (size_t)L * B_RK, p.v_write + (size_t)L * B_RK,
                                         p.b_wo + (size_t)L * B_H * B_RQ, acc_o, B_SCALE, asm_, reinterpret_cast<float*>(s), ao,
                                         P_FIRST, P_FIRST);
    prefetch_gateup<B_H, B_I>(pf, p.b_ln2 + (size_t)L * B_H, p.b_wg + (size_t)L * B_I * B_H,
                              p.b_wu + (size_t)L * B_I * B_H, P_FIRST, P_FIRST);
    SYNC(3);
    resid_from_acc(xs, acc_o, B_H);
    phase_gateup_down<B_H, B_I>(pf, xs, p.b_wg + (size_t)L * B_I * B_H, p.b_wu + (size_t)L * B_I * B_H,
                                p.b_wd + (size_t)L * B_H * B_I, acc_d + (blockIdx.x % RED_REP) * B_H, s, hl, gu, red, P_FIRST, P_FIRST,
                                P_FIRST, dyn);
    if (L + 1 < B_L) PREFETCH_BQKV(L + 1);
    else pf = Pf{};
    SYNC(5);
    resid_from_acc_rep(xs, acc_d, B_H);
  }

  phase_lmhead(p, xs, s, red, P_FIRST, P_PROJ);
  PREFETCH_DQKV(0);
  SYNC(7);

  for (int pos = 0; pos < CSM_BOOKS; ++pos) {
    if (pos > 0) {
      phase_depth_proj(p, pos, s, red, redi, P_FIRST, P_PROJ);
      PREFETCH_DQKV(0);
      SYNC(8);
    }
    load_vec(p.y, ysm, D_H);
    // Three grid barriers per depth layer: after QKV, after attention + O
    // (split-K into acc), after gate/up + down (split-K into acc).
    for (int L = 0; L < D_L; ++L) {
      qkv_rows_pf<D_H, D_NQ, D_NKV, D_D, true>(pf, ysm, s, red, p.d_wq + (size_t)L * D_RQ * D_H, p.d_wk + (size_t)L * D_RK * D_H, p.d_wv + (size_t)L * D_RK * D_H, p.qkv, P_QKV);
      // Attention of head h needs only rows of its KV group, all written by
      // the group's blocks (own_map): a group counter replaces the grid barrier.
      // (arrive and wait inside phase_attn_wo, around its wo loads).
      static_assert(D_NKV <= 2, "group counters at bar + 32, + 48 of a 64-word buffer");
      const OwnMap om = own_map<D_NQ, D_NKV, D_D>();
      bf16* ck = p.dk + (size_t)L * CSM_BOOKS * D_RK;
      bf16* cv = p.dv + (size_t)L * CSM_BOOKS * D_RK;
      float* acc_o = p.dacc + (size_t)((pos * D_L + L) * ACC_SLOTS) * D_H;
      float* acc_d = acc_o + D_H;
#if GU_L2 == 2
      l2_prefetch_gateup<D_H, D_I>(NW - 1, p.d_wg + (size_t)L * D_I * D_H, p.d_wu + (size_t)L * D_I * D_H, P_WG,
                                   P_WU);
#endif
      phase_attn_wo<D_NQ, D_NKV, D_D, D_H, true>(p.qkv, p.d_cos + (size_t)pos * D_D, p.d_sin + (size_t)pos * D_D,
                                           ck, cv, pos, ck + (size_t)pos * D_RK, cv + (size_t)pos * D_RK,
                                           p.d_wo + (size_t)L * D_H * D_RQ, acc_o, D_SCALE, asm_, reinterpret_cast<float*>(s), ao,
                                           P_NORMAL, P_WO,
                                           reinterpret_cast<unsigned long long*>(p.bar + 32 + 16 * om.g), om.ng);
      prefetch_gateup<D_H, D_I>(pf, p.d_ln2 + (size_t)L * D_H, p.d_wg + (size_t)L * D_I * D_H,
                                p.d_wu + (size_t)L * D_I * D_H, P_WG, P_WU);
      SYNC(10);
      resid_from_acc(ysm, acc_o, D_H);
      phase_gateup_down<D_H, D_I>(pf, ysm, p.d_wg + (size_t)L * D_I * D_H, p.d_wu + (size_t)L * D_I * D_H,
                                  p.d_wd + (size_t)L * D_H * D_I, acc_d + (blockIdx.x % RED_REP) * D_H, s, hl, gu, red, P_WG, P_WU,
                                  P_WD, dyn);
      if (L + 1 < D_L) PREFETCH_DQKV(L + 1);
      else if (pos > 0) prefetch_depth_head(pf, p, pos, P_FIRST);
      else pf = Pf{};  // nothing prefetched: keep no stale buffer live
      SYNC(12);
      resid_from_acc_rep(ysm, acc_d, D_H);
    }
    if (pos > 0) {
      phase_depth_head(pf, p, pos, ysm, s, red, asm_.part, P_FIRST);
      SYNC(14);
    }
  }
  if (blockIdx.x == 0) {
    const int code = block_argmax(p.logits + (size_t)(CSM_BOOKS - 1) * CSM_VOCAB, red, redi);
    if (threadIdx.x == 0) p.codes[CSM_BOOKS - 1] = code;
  }
}

// ---------------------------------------------------------------- host

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static int g_grid = 0;

int64_t csm_init() {
  int dev = 0;
  cudaGetDevice(&dev);
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  int per_sm = 0;
  if (DYN_BYTES > 0)
    TORCH_CHECK(cudaFuncSetAttribute(csm_step_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN_BYTES) ==
                    cudaSuccess, "dynamic shared memory attribute");
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, csm_step_kernel, NT, DYN_BYTES);
  TORCH_CHECK(per_sm >= 1, "csm_step_kernel does not fit on an SM");
  g_grid = sms;
  TORCH_CHECK((D_I / 8 + g_grid - 1) / g_grid * 8 <= HL_MAX && (B_I / 8 + g_grid - 1) / g_grid * 8 <= HL_MAX,
              "grid too small for the MLP slices");
  TORCH_CHECK(g_grid >= B_NQ && g_grid >= D_NQ, "grid smaller than the head count");
  return g_grid;
}

void csm_launch(std::vector<int64_t> ptrs) {
  TORCH_CHECK(ptrs.size() * sizeof(void*) == sizeof(Params), "pointer count mismatch: ",
              ptrs.size(), " vs ", sizeof(Params) / sizeof(void*));
  Params p;
  memcpy(&p, ptrs.data(), sizeof(Params));
  void* args[] = {&p};
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaError_t e = cudaLaunchCooperativeKernel((void*)csm_step_kernel, dim3(g_grid), dim3(NT), args, DYN_BYTES, st);
  TORCH_CHECK(e == cudaSuccess, "launch failed: ", cudaGetErrorString(e));
}
