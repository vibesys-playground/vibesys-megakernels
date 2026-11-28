// Qwen3-30B-A3B decode step (batch 1, context 128) as ONE persistent CUDA kernel.
//
// =====================================================================================
// STRUCTURE (one cooperative launch per step; grid = co-resident blocks, NT threads each)
// -------------------------------------------------------------------------------------
// Software grid barrier `grid_sync`: a monotonic 64-bit arrival counter (red.release +
// ld.acquire poll), never reset; each block derives the launch base in its prologue.
// All cross-block scratch (x, qkv, attn, router, hbuf, argmax partials) is read with
// ld.global.cg (L2, bypasses the non-coherent L1). Weights / KV cache: ld.global.nc.
//
// for layer l in 0..47:
//   P1  every block: xn = RMSNorm(x, ln1[l]) into smem (redundant per block)
//       QKV GEMV: 5120 rows (wq 4096 | wk 512 | wv 512), warp per row, rows strided
//       over all warps of the grid -> qkv (bf16)                         [BARRIER 1]
//   P2  block b < 32 handles q head b: q/k RMSNorm(qn/kn) + RoPE (pos 128, theta 1e6,
//       rotate-half), scores over 129 positions (128 cached + new k), fp32 softmax,
//       bf16 probs, P@V -> attn (bf16). Head 8*g writes k_write/v_write[l, g]. [ATTN FLAG: head blocks only]
//   P3  wo GEMV (2048 rows x 4096) + residual add -> x                   [BARRIER 3]
//   P4  every block: xn = RMSNorm(x, ln2[l]); fp32 router GEMV (128 rows) -> router
//       router-row blocks signal a producer counter            [ROUTER FLAG]
//   P5  every block: top-8 of router + softmax over top-8 (redundant), xn_s from P4;
//       gate/up GEMV: 8 x 768 row pairs, h = silu(gate)*up -> hbuf       [BARRIER 5]
//   P6  every block: top-8 of P5 reused, hbuf -> smem; down GEMV: 2048 rows, each
//       warp does the 8 experts of its row, fp32 prob-weighted sum, residual -> x
//                                                                         [BARRIER 6]
// final:
//   F1  every block: xn = RMSNorm(x, fnorm); lm_head GEMV 151936 rows -> logits
//       (bf16-rounded, stored fp32); per-block argmax -> partials        [BARRIER 7]
//   F2  block 0: reduce partials -> next_token
// Full barriers per step: 4*48 + 1 = 193; producer-only flags: 2*48.
// =====================================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

typedef __nv_bfloat16 bf16;

constexpr int L = 48, H = 2048, QH = 32, KVH = 4, D = 128, E = 128, TOPK = 8, I = 768;
constexpr int V = 151936, CTX = 128, T = CTX + 1;
constexpr int QD = QH * D, KD = KVH * D, QKV = QD + 2 * KD;
constexpr int NT = 512, NW = NT / 32;
constexpr float EPS = 1e-6f;
constexpr int MAX_GRID = 1024;

struct Params {
  const int64_t* token;
  const bf16 *ln1, *ln2, *fnorm, *wq, *wk, *wv, *wo, *qn, *kn, *wrt, *wg, *wu, *wd,
      *embed, *lm_head, *kcache, *vcache;
  float* logits;
  int64_t* next_token;
  bf16 *k_write, *v_write;
  bf16 *x, *qkv, *attn;
  float* router;
  bf16* hbuf;
  float* amax_v;
  int* amax_i;
  unsigned *bar_count, *bar_gen;
};

__device__ __forceinline__ float f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 b(float v) { return __float2bfloat16(v); }
__device__ __forceinline__ float rb(float v) { return f(b(v)); }  // round through bf16

__device__ __forceinline__ uint4 ld_stream(const void* p) {
  uint4 r;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(p));
  return r;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float dot8(uint4 a, uint4 c, float acc) {
  const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* pc = reinterpret_cast<const __nv_bfloat162*>(&c);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 fa = __bfloat1622float2(pa[k]);
    float2 fc = __bfloat1622float2(pc[k]);
    acc = fmaf(fa.x, fc.x, acc);
    acc = fmaf(fa.y, fc.y, acc);
  }
  return acc;
}

// Warp dot of a K-long bf16 row in global memory with a K-long bf16 vector in smem.
// Result is reduced across the warp (every lane holds it).
template <int K>
__device__ __forceinline__ float warp_dot(const bf16* __restrict__ w, const bf16* xs, int lane) {
  constexpr int C = K / 256;
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  float acc = 0.f;
  constexpr int B = C < 16 ? C : 16;
#pragma unroll
  for (int c0 = 0; c0 < C; c0 += B) {
    uint4 wv[B];
#pragma unroll
    for (int c = 0; c < B; ++c) wv[c] = ld_stream(w + ((c0 + c) * 32 + lane) * 8);
#pragma unroll
    for (int c = 0; c < B; ++c) {
      uint4 xv = *reinterpret_cast<const uint4*>(xs + ((c0 + c) * 32 + lane) * 8);
      acc = dot8(wv[c], xv, acc);
    }
  }
  return warp_sum(acc);
}

// ----------------------------------------------------------------------------------
// Grid barrier: one monotonic 64-bit arrival counter, never reset.
// Every barrier adds exactly gridDim.x arrivals, so after the k-th barrier of a launch the
// counter is base + k*gridDim.x, with base = the counter at launch start (a multiple of
// gridDim.x). Arrival is a fire-and-forget red.release (after __syncthreads, so it is
// cumulative over the whole block's prior writes); release is the poller's ld.acquire
// seeing the last arrival: one L2 round trip after it lands, no reset/generation chain.
// ----------------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long ld_acquire64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_release_add64(unsigned long long* p, unsigned long long v) {
  asm volatile("red.release.gpu.global.add.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long* bar_ctr(const Params& p, int i) {
  return reinterpret_cast<unsigned long long*>(p.bar_count) + 8 * i;  // 64 B apart
}

// Prologue (thread 0): the counter at launch start. All arrivals of the previous launch
// are complete (stream order); arrivals of this launch so far are < gridDim.x because no
// block can pass the first barrier before this block arrives, so flooring to a multiple
// of gridDim.x recovers the launch base exactly.
__device__ __forceinline__ unsigned long long grid_bar_base(const Params& p) {
  unsigned long long c = ld_acquire64(bar_ctr(p, 0));
  return c - c % gridDim.x;
}

// tgt_s: per-block shared target, = base + k*gridDim.x after the k-th barrier (thread 0 only).
__device__ __forceinline__ void grid_sync(const Params& p, unsigned long long* tgt_s) {
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long* c = bar_ctr(p, 0);
    const unsigned long long t = *tgt_s + gridDim.x;
    *tgt_s = t;
    red_release_add64(c, 1ull);
    while (ld_acquire64(c) < t) {
    }
  }
  __syncthreads();
}

// Producer-only barrier (fan-in boundaries where only a few blocks write the data the
// next phase reads). Counter i (i >= 1) gets one red.release per producer block per
// layer; consumers poll until it reaches base + nprod*(l+1). The base is read in the
// prologue: no block can add before passing the layer's first full barrier, which needs
// every block to have arrived, so the prologue read is the launch base exactly.
__device__ __forceinline__ void prod_arrive(const Params& p, int i) {
  __syncthreads();
  if (threadIdx.x == 0) red_release_add64(bar_ctr(p, i), 1ull);
}
__device__ __forceinline__ void prod_wait(const Params& p, int i, unsigned long long target) {
  if (threadIdx.x == 0) {
    const unsigned long long* c = bar_ctr(p, i);
    while (ld_acquire64(c) < target) {
    }
  }
  __syncthreads();
}

// Producer sets of the two fan-in boundaries: blocks that own >= 1 attention head, and
// blocks that own >= 1 router row (P4_RPB rows per block: row r -> block r / P4_RPB).
constexpr int P4_RPB = 2;  // router rows per producer block (4 KB of wrt per SM per row)
static_assert(NW % P4_RPB == 0, "P4 row -> warp map");
__device__ __forceinline__ unsigned n_attn() { return min((unsigned)QH, gridDim.x); }
__device__ __forceinline__ unsigned n_rtr() {
  return min((unsigned)((E + P4_RPB - 1) / P4_RPB), gridDim.x);
}

// Block reduce of one float (NT threads). red_s needs NW floats. Ends synced.
__device__ __forceinline__ float block_sum(float v, float* red_s) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) red_s[warp] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int w = 0; w < NW; ++w) t += red_s[w];
  __syncthreads();
  return t;
}

// 8-byte plain (coherent, L1 no-allocate) load. Norm weights are read-only in the launch,
// so this returns the same bits as ld.nc; asm volatile keeps ptxas from sinking it past
// block_sum's barriers (it sinks .nc / __restrict__ loads there).
__device__ __forceinline__ uint2 rms_ld_w(const void* p) {
  uint2 r;
  asm volatile("ld.global.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p)
               : "memory");
  return r;
}

// 8-byte ld.global.cg (same as __ldcg: x is written in the launch, read at L2).
__device__ __forceinline__ uint2 rms_ld_x(const void* p) {
  uint2 r;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p)
               : "memory");
  return r;
}

// xn_s = RMSNorm(x) * w, reference rounding: normalize in fp32, cast bf16, times bf16 w.
// The w load is issued with the x load (it depends on neither x nor the sum), so its L2
// round trip overlaps the x trip and the block reduce instead of following them.
__device__ __forceinline__ void rms_to_smem(const bf16* x, const bf16* __restrict__ w,
                                            bf16* xn_s, float* red_s) {
  static_assert(H == NT * 4, "rms layout");
  const int i0 = threadIdx.x * 4;
  // Both loads are asm volatile so ptxas keeps them in this order, w then x, back to back
  // (with a plain __ldcg it issues x first and w only after x's data has returned).
  const uint2 wraw = rms_ld_w(w + i0);
  __syncwarp();  // ptxas does not move loads across it: keeps w issued before x
  uint2 raw = rms_ld_x(x + i0);
  const bf16* xv = reinterpret_cast<const bf16*>(&raw);
  const bf16* wv = reinterpret_cast<const bf16*>(&wraw);
  float v[4], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = f(xv[j]);
    ss += v[j] * v[j];
  }
  float tot = block_sum(ss, red_s);
  float r = rsqrtf(tot / (float)H + EPS);
#pragma unroll
  for (int j = 0; j < 4; ++j) xn_s[i0 + j] = b(rb(v[j] * r) * f(wv[j]));
  __syncthreads();
}

// P4-local: the first router row of this warp is loaded into registers BEFORE the
// RMSNorm (the weight addresses do not depend on x), so the HBM round trip overlaps
// rms_to_smem. The dot is warp_dot<H>'s exact lane/chunk layout and FMA order, then
// the same warp_sum, so every logit is bitwise equal. The weights are read-only in the
// launch, so a plain (coherent, L1 no-allocate) load returns the same bits as ld.nc; it
// is used because ptxas sinks .nc loads past the norm's barriers. The __syncwarp keeps
// the loads ahead of the norm's x load (checked in SASS: issued right after P3's barrier).
__device__ __forceinline__ uint4 p4_ld_early(const void* p) {
  uint4 r;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p)
               : "memory");
  return r;
}
// Rows are spread one per block (P4_RPB per block, on warps 0, NW/P4_RPB, ...) so each
// SM pulls only P4_RPB * 4 KB of router weights through its L2->SM path while it norms.
// Rows a grid too small to cover E would leave (r >= n_rtr() * P4_RPB) go to every warp
// of every block (all blocks are producers then) through warp_dot<H>.
__device__ __forceinline__ void p4_router(const bf16* __restrict__ wrt_l, const bf16* x,
                                          const bf16* __restrict__ ln2, bf16* xn_s,
                                          float* red_s, float* router, int warp, int lane) {
  constexpr int C = H / 256;
  constexpr int WS = NW / P4_RPB;
  static_assert(H % 256 == 0 && C <= 16, "p4 router layout");
  const int nb = (int)n_rtr();
  int row = E;
  if (warp % WS == 0 && (int)blockIdx.x < nb) row = min((int)blockIdx.x * P4_RPB + warp / WS, E);
  uint4 wv[C];
#pragma unroll
  for (int c = 0; c < C; ++c) wv[c] = make_uint4(0u, 0u, 0u, 0u);  // not live past P4
  if (row < E) {
    const bf16* w = wrt_l + (size_t)row * H;
#pragma unroll
    for (int c = 0; c < C; ++c) wv[c] = p4_ld_early(w + (c * 32 + lane) * 8);
  }
  __syncwarp();
  rms_to_smem(x, ln2, xn_s, red_s);
  if (row < E) {
    float acc = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      uint4 xv = *reinterpret_cast<const uint4*>(xn_s + (c * 32 + lane) * 8);
      acc = dot8(wv[c], xv, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) router[row] = acc;
  }
  for (int r = nb * P4_RPB + (int)blockIdx.x * NW + warp; r < E; r += (int)gridDim.x * NW) {
    float s = warp_dot<H>(wrt_l + (size_t)r * H, xn_s, lane);
    if (lane == 0) router[r] = s;
  }
}

// Top-8 of the 128 fp32 router logits + softmax over them (block-wide result in smem).
// Selection: each lane presorts its 4 logits once as order-preserving u32 keys (value desc,
// index asc; -0 folded into +0 so it ties with +0 as the float compare does). Each round
// one redux.sync.max over the lanes' head keys gives the top value; a ballot names the
// lane holding it, and only on an exact value tie a redux.sync.min over the indices picks
// the smallest index. Same experts, same order, same probabilities as a float compare
// with ties broken by smallest index.
__device__ __forceinline__ unsigned topk_key(float v) {
  unsigned u = (v == 0.f) ? 0u : __float_as_uint(v);
  return (u >> 31) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float topk_unkey(unsigned k) {
  return __uint_as_float((k >> 31) ? (k & 0x7fffffffu) : ~k);
}
__device__ __forceinline__ void topk_cswap(unsigned& ka, int& ia, unsigned& kb, int& ib) {
  // order: key desc, index asc; (ka,ia) ends as the first.
  const bool sw = kb > ka || (kb == ka && ib < ia);
  const unsigned tk = sw ? kb : ka, uk = sw ? ka : kb;
  const int ti = sw ? ib : ia, ui = sw ? ia : ib;
  ka = tk; kb = uk; ia = ti; ib = ui;
}
__device__ __forceinline__ void topk_softmax(const float* router, int* sel_i, float* sel_p) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (warp == 0) {
    unsigned k0, k1, k2, k3;
    int i0 = lane, i1 = lane + 32, i2 = lane + 64, i3 = lane + 96;
    k0 = topk_key(__ldcg(router + i0));
    k1 = topk_key(__ldcg(router + i1));
    k2 = topk_key(__ldcg(router + i2));
    k3 = topk_key(__ldcg(router + i3));
    topk_cswap(k0, i0, k1, i1);
    topk_cswap(k2, i2, k3, i3);
    topk_cswap(k0, i0, k2, i2);
    topk_cswap(k1, i1, k3, i3);
    topk_cswap(k1, i1, k2, i2);
    float topv[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const unsigned m = __reduce_max_sync(0xffffffffu, k0);
      const unsigned b = __ballot_sync(0xffffffffu, k0 == m);
      bool win;
      if ((b & (b - 1)) == 0) {
        win = (k0 == m);
      } else {
        const unsigned wi = __reduce_min_sync(0xffffffffu, k0 == m ? (unsigned)i0 : 0xffffffffu);
        win = ((unsigned)i0 == wi);
      }
      topv[k] = topk_unkey(m);
      if (win) {
        sel_i[k] = i0;
        k0 = k1; i0 = i1; k1 = k2; i1 = i2; k2 = k3; i2 = i3; k3 = 0u;
      }
    }
    if (lane == 0) {
      float m = topv[0], s = 0.f, e[TOPK];
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        e[k] = expf(topv[k] - m);
        s += e[k];
      }
#pragma unroll
      for (int k = 0; k < TOPK; ++k) sel_p[k] = e[k] / s;
    }
  }
  __syncthreads();
}

// P5-local top-8 select (plan 34): topk_softmax's selection, unchanged, but lane 0 stores
// the 8 raw top values (fp32, exact) into sel_p instead of their softmax, so the block
// sync and P5's first gate/up loads no longer wait on 8 expf + 8 divides. P5 then turns
// sel_p into the softmax in place (p5_softmax_inplace, same ops in the same order) after
// it issued those loads. Ends synced (sel_i complete, sel_p holds raw top values).
__device__ __forceinline__ void p5_topk_select(const float* router, int* sel_i, float* sel_p) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (warp == 0) {
    unsigned k0, k1, k2, k3;
    int i0 = lane, i1 = lane + 32, i2 = lane + 64, i3 = lane + 96;
    k0 = topk_key(__ldcg(router + i0));
    k1 = topk_key(__ldcg(router + i1));
    k2 = topk_key(__ldcg(router + i2));
    k3 = topk_key(__ldcg(router + i3));
    topk_cswap(k0, i0, k1, i1);
    topk_cswap(k2, i2, k3, i3);
    topk_cswap(k0, i0, k2, i2);
    topk_cswap(k1, i1, k3, i3);
    topk_cswap(k1, i1, k2, i2);
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const unsigned m = __reduce_max_sync(0xffffffffu, k0);
      const unsigned b = __ballot_sync(0xffffffffu, k0 == m);
      bool win;
      if ((b & (b - 1)) == 0) {
        win = (k0 == m);
      } else {
        const unsigned wi = __reduce_min_sync(0xffffffffu, k0 == m ? (unsigned)i0 : 0xffffffffu);
        win = ((unsigned)i0 == wi);
      }
      if (lane == 0) sel_p[k] = topk_unkey(m);
      if (win) {
        sel_i[k] = i0;
        k0 = k1; i0 = i1; k1 = k2; i1 = i2; k2 = k3; i2 = i3; k3 = 0u;
      }
    }
  }
  __syncthreads();
}
// One thread: sel_p (raw top values, descending) -> softmax, exactly topk_softmax's ops.
__device__ __forceinline__ void p5_softmax_inplace(float* sel_p) {
  float topv[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) topv[k] = sel_p[k];
  float m = topv[0], s = 0.f, e[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    e[k] = expf(topv[k] - m);
    s += e[k];
  }
#pragma unroll
  for (int k = 0; k < TOPK; ++k) sel_p[k] = e[k] / s;
}

// RoPE cos/sin at position CTX for dim d, rounded to bf16 (HF layout, fp64 tables -> fp32).
__device__ __forceinline__ void rope_cs(int d, float& c, float& s) {
  int i = d & (D / 2 - 1);
  double inv = pow(1000000.0, -(double)(2 * i) / (double)D);
  double ang = (double)CTX * inv;
  c = rb((float)cos(ang));
  s = rb((float)sin(ang));
}

// P2-local RoPE table (pos CTX, geometry only): filled at l == 0 of every launch by the
// same threads that read it later (each thread reads only entries it wrote itself).
__device__ __align__(16) float2 g_rope_cs[D];

// P2-local: 16-byte L2 -> smem async copy (each thread later reads only what it copied).
__device__ __forceinline__ void cp_async_cg16(void* smem, const void* gmem) {
  const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;" ::: "memory");
}

__device__ __forceinline__ void prefetch_l2(const void* ptr) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr));
}

// P2-local: this layer's K/V slice of group g to L2 (evict_last), issued by the head
// blocks at the top of P1 so P2's first K/V reads hit L2. Block h covers positions
// (h % 8) * 16 .. +15 of group h / 8, K and V, both 128-B halves: threads 0..63, one
// line each. A hint only: values are unchanged whatever it does.
__device__ __forceinline__ void p2_prefetch_kv_l2(const Params& p, int l) {
  const int h = blockIdx.x, t = threadIdx.x;
  if (h >= QH || t >= 64) return;
  const int g = h / (QH / KVH), pos = (h % (QH / KVH)) * (CTX / (QH / KVH)) + ((t & 31) >> 1);
  const bf16* base = (t < 32 ? p.kcache : p.vcache) +
                     (((size_t)l * CTX + pos) * KVH + g) * D + (t & 1) * (D / 2);
  asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(base));
}

// P5/P4-local (plan 26): next layer's QKV rows to L2 (evict_last) during the HBM-idle
// window before P5's stream. Exactly P1's row map (r = gw; r < QKV; r += nw); lane i
// covers 128-B line i of the 4 KB row. A hint only: values are unchanged whatever it does.
__device__ __forceinline__ void p1_prefetch_next_qkv(const Params& p, int ln, int gw, int nw, int lane) {
  for (int r = gw; r < QKV; r += nw) {
    const bf16* w = r < QD        ? p.wq + ((size_t)ln * QD + r) * H
                    : r < QD + KD ? p.wk + ((size_t)ln * KD + (r - QD)) * H
                                  : p.wv + ((size_t)ln * KD + (r - QD - KD)) * H;
    asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(w + lane * 64));
  }
}

// P3/P6-local: contiguous slab [r0, r1) of the H output rows owned by this block.
// (ctaid/nctaid read with volatile asm so the slab is computed here, not hoisted out
// of the layer loop where it would stay live in registers through every phase.)
__device__ __forceinline__ void slab_rows_p36(int& r0, int& r1) {
  unsigned bx = blockIdx.x, nb = gridDim.x;
  r0 = (int)((bx * H) / nb);
  r1 = (int)(((bx + 1) * H) / nb);
}
constexpr int P6_TPW = 2;  // P6 ring slots (j89 A/B: 2 slots ~0.8% faster than 3)
constexpr int P6_RC = 4 * D / TOPK;  // rows per P6 chunk (partials fit part_s: 64 x 8 floats)

// P3/P6-local thread index, read with volatile asm so that the index math derived from
// it stays in the phase instead of being hoisted out of the layer loop (live registers
// through P2 would spill there).
__device__ __forceinline__ int tid_p36() {
  unsigned t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return (int)t;
}

// P6-local weight load for the ring's first fill: a plain (coherent, L1 no-allocate)
// load, so ptxas keeps it ahead of the hbuf copy's barrier (it sinks .nc loads past
// barriers; same reasoning as p4_ld_early). wd is read-only in the launch: same bits.
__device__ __forceinline__ uint4 p6_ld_early(const void* p) {
  uint4 r;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p)
               : "memory");
  return r;
}

// P6 task map. Row slab of this block (all blocks work), in chunks of P6_RC rows; tasks
// (row, expert s). With NW = 16 warps, warp w always takes expert s = w & 7 and chunk rows
// m = (w >> 3) + 2k, k = 0.. (7 dots per warp for a 14-row slab), so its tasks are rows
// of one expert. wd addresses need only sel_i (from P5's topk_softmax, ends synced).
__device__ __forceinline__ const bf16* p6_wbase(const bf16* __restrict__ wd_l, const int* sel_i,
                                                int lane, int warp) {
  return wd_l + (size_t)sel_i[warp & (TOPK - 1)] * H * I + lane * 8;
}

// P6 ring first fill: loads of the warp's tasks k = 0..P6_TPW-1 of the chunk at row c0
// (nr rows) into the ring slots. A missing task re-reads row nr-1 (clamped, unpredicated;
// its slot is never used). Kept separate so it can be issued before anything else of P6.
__device__ __forceinline__ void p6_first_fill(const bf16* __restrict__ wd_l, const int* sel_i, int c0,
                                              int nr, uint4 (&wv)[P6_TPW][I / 256]) {
  const int tid = tid_p36(), lane = tid & 31, warp = tid >> 5;
  const bf16* wb = p6_wbase(wd_l, sel_i, lane, warp);
  const int rw = warp >> 3;
#pragma unroll
  for (int j = 0; j < P6_TPW; ++j) {
    const bf16* w = wb + (size_t)(c0 + min(rw + 2 * j, nr - 1)) * I;
#pragma unroll
    for (int c = 0; c < I / 256; ++c) wv[j][c] = p6_ld_early(w + c * 256);
  }
  __syncwarp();
}

// P6 body: continuous P6_TPW-slot ring per warp. Slot j holds task k (k mod P6_TPW == j);
// as soon as its dot has consumed the slot, the slot is refilled with task k + P6_TPW, so
// loads never drain between batches (same in-flight depth as before). Per task the lane
// chunk order, dot8 chain and warp_sum are those of warp_dot<I>, and the per-row expert
// sum is in s order, so x is bitwise equal to the warp-per-row version.
// wv: the first fill of the first chunk (p6_first_fill(.., r0, min(P6_RC, r1 - r0), wv)).
// vec_s: hbuf (synced). dv_s: >= P6_RC * TOPK floats of smem dead during P6. Ends synced.
__device__ __forceinline__ void p6_down_slab(const bf16* __restrict__ wd_l, bf16* x, const int* sel_i,
                                             const float* sel_p, const bf16* vec_s, float* dv_s,
                                             uint4 (&wv)[P6_TPW][I / 256]) {
  static_assert(NW == 2 * TOPK, "P6 warp -> (expert, row parity) map");
  const int tid = tid_p36(), lane = tid & 31, warp = tid >> 5;
  const int s = warp & (TOPK - 1), rw = warp >> 3;
  const bf16* xs = vec_s + s * I + lane * 8;
  const bf16* wb = p6_wbase(wd_l, sel_i, lane, warp);
  int r0, r1;
  slab_rows_p36(r0, r1);
  for (int c0 = r0; c0 < r1; c0 += P6_RC) {
    const int nr = min(P6_RC, r1 - c0);
    if (c0 != r0) p6_first_fill(wd_l, sel_i, c0, nr, wv);
    const bf16 xr = tid < nr ? __ldcg(x + c0 + tid) : b(0.f);
    const int nt = nr > rw ? (nr - 1 - rw) / 2 + 1 : 0;
    for (int k0 = 0; k0 < nt; k0 += P6_TPW) {
#pragma unroll
      for (int j = 0; j < P6_TPW; ++j) {
        const int k = k0 + j;
        if (k < nt) {
          float acc = 0.f;
#pragma unroll
          for (int c = 0; c < I / 256; ++c)
            acc = dot8(wv[j][c], *reinterpret_cast<const uint4*>(xs + c * 256), acc);
          if (k + P6_TPW < nt) {
            const bf16* w = wb + (size_t)(c0 + rw + 2 * (k + P6_TPW)) * I;
#pragma unroll
            for (int c = 0; c < I / 256; ++c) wv[j][c] = ld_stream(w + c * 256);
          }
          acc = warp_sum(acc);
          if (lane == 0) dv_s[(rw + 2 * k) * TOPK + s] = acc;
        }
      }
    }
    __syncthreads();
    if (tid < nr) {
      float acc = 0.f;
#pragma unroll
      for (int k = 0; k < TOPK; ++k) acc = __fadd_rn(acc, __fmul_rn(rb(dv_s[tid * TOPK + k]), sel_p[k]));
      x[c0 + tid] = b(f(xr) + rb(acc));
    }
    __syncthreads();
  }
}

// P5-local gate/up stream (plan 8). Block b owns the hbuf row slab
// [b*6144/G, (b+1)*6144/G) (41-42 rows at G = 148: per-SM bytes balanced, vs 32 or 48
// rows with rows strided over all warps). Its 2*nr row dots j = 2*(r - r0) + m (m = 0 gate,
// m = 1 up) go to warp j mod NW, round j / NW (NW even: the gate and up of a row land on
// adjacent warps 2t, 2t+1 in the same round), at most ceil(2*nr / NW) = 6 dots per warp.
// Each dot keeps warp_dot<H>'s exact lane -> element mapping and fp32 chain (one
// accumulator over chunks 0..7 in order, then warp_sum), so gate/up and hbuf are bitwise
// equal. Loads: S stages of C uint4 per lane in flight (S = 1, C = 8: one whole dot at a
// time, as warp_dot; plan 8b's A/B j71/j74 measured every deeper pipeline slower, e.g.
// S=2,C=4 +3.4%). Dot values meet in dot_s (>= 2*nr floats of smem that is dead during
// P5); the epilogue (rb, silu, rb, *, b) is the original's. Ends with dot_s read.
#ifndef P5_S
#define P5_S 1
#endif
#ifndef P5_C
#define P5_C 8
#endif
template <int S, int C>
__device__ __forceinline__ void p5_stream_gateup(const bf16* __restrict__ wg, const bf16* __restrict__ wu,
                                                 const int* sel, float* sel_p, const bf16* xs,
                                                 float* dot_s, bf16* hbuf, int l) {
  constexpr int NU = (H / 256) / C;  // units per dot
  static_assert((H / 256) % C == 0 && NW % 2 == 0, "P5 unit / warp pairing");
  const int tid = tid_p36(), lane = tid & 31, warp = tid >> 5;
  unsigned bx, nb;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(bx));
  asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(nb));
  const int r0 = (int)((bx * (TOPK * I)) / nb), r1 = (int)(((bx + 1) * (TOPK * I)) / nb);
  const int nd = 2 * (r1 - r0);
  const int ndots = warp < nd ? (nd - 1 - warp) / NW + 1 : 0;
  const int nunits = ndots * NU;
  auto addr = [&](int u) -> const bf16* {
    const int k = u / NU, h = u - k * NU;
    const int j = warp + k * NW, r = r0 + (j >> 1);
    const int s = r / I, i = r - s * I;
    const size_t row = ((size_t)l * E + sel[s]) * I + i;
    return ((j & 1) ? wu : wg) + row * H + (size_t)(h * C * 32 + lane) * 8;
  };
  uint4 buf[S][C];
#pragma unroll
  for (int s = 0; s < S; ++s)
    if (s < nunits) {
      const bf16* a = addr(s);
#pragma unroll
      for (int c = 0; c < C; ++c) buf[s][c] = ld_stream(a + c * 256);
    }
  // Plan 34: the softmax of the top-8 values, after the first loads are in flight.
  // sel_p is complete for P6 after this phase's closing __syncthreads + grid barrier.
  if (tid == 0) p5_softmax_inplace(sel_p);
  float acc = 0.f;
  for (int u0 = 0; u0 < nunits; u0 += S) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
      const int u = u0 + s;
      if (u < nunits) {
        const int k = u / NU, h = u - k * NU;
#pragma unroll
        for (int c = 0; c < C; ++c) {
          uint4 xv = *reinterpret_cast<const uint4*>(xs + ((h * C + c) * 32 + lane) * 8);
          acc = dot8(buf[s][c], xv, acc);
        }
        if (u + S < nunits) {
          const bf16* a = addr(u + S);
#pragma unroll
          for (int c = 0; c < C; ++c) buf[s][c] = ld_stream(a + c * 256);
        }
        if (h == NU - 1) {
          const float v = warp_sum(acc);
          acc = 0.f;
          if (lane == 0) dot_s[warp + k * NW] = v;
        }
      }
    }
  }
  __syncthreads();
  if (tid < nd / 2) {
    float gb = rb(dot_s[2 * tid]), ub = rb(dot_s[2 * tid + 1]);
    float sl = rb(gb / (1.0f + expf(-gb)));
    hbuf[r0 + tid] = b(sl * ub);
  }
}

// P3 body. Row slab of this block (all blocks work). Row length QD = 4096 = NT x 8, so
// thread t owns 16-byte chunk t of every row and dots it with attn chunk t (kept in
// registers, no smem copy); the block sums each row: warp_sum, then the 16 warp partials
// in warp order. fp32 summation order inside the dot differs from warp_dot<QD>; the bf16
// rounding of the matmul output and of the residual add is the reference's.
// Loads: a per-thread ring of P3_K row chunks over the block's whole slab (up to P3_MAXR
// rows, 13-14 at 148 blocks): the first P3_K rows are issued at entry and row j + P3_K is
// issued into the slot of row j right after row j's dot, so the slab streams in one
// continuous round trip with one block reduce (2 syncs) instead of drained batches.
// part: >= P3_MAXR * NW floats of smem dead during P3. Ends synced.
constexpr int P3_MAXR = 14;  // rows per P3 pass (ceil(2048 / 148) = 14: one pass at 148 blocks)
#ifndef P3_K
#define P3_K 4
#endif
static_assert(P3_K >= 1 && P3_K <= P3_MAXR, "P3 ring size");
static_assert(P3_MAXR * NW <= 4 * D, "P3 partials fit part_s");
// P3-local copy of ld_stream, volatile so the ring refills stay in issue order.
__device__ __forceinline__ uint4 ld_stream_p3(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}
__device__ __forceinline__ void p3_wo_slab(const bf16* __restrict__ wo_l, const bf16* attn,
                                           const bf16* xin, bf16* x, float* part) {
  static_assert(QD == NT * 8, "P3: one 16-byte chunk per thread per row");
  const int tid = tid_p36(), lane = tid & 31, warp = tid >> 5;
  int r0, r1;
  slab_rows_p36(r0, r1);
  const bf16* wb = wo_l + tid * 8;
  for (int c0 = r0; c0 < r1; c0 += P3_MAXR) {
    const int nr = min(P3_MAXR, r1 - c0);
    uint4 wv[P3_K];
#pragma unroll
    for (int j = 0; j < P3_K; ++j)  // a missing row re-reads row nr-1 (unpredicated); unused
      wv[j] = ld_stream_p3(wb + (size_t)(c0 + min(j, nr - 1)) * QD);
    const uint4 av = __ldcg(reinterpret_cast<const uint4*>(attn) + tid);
#pragma unroll
    for (int j = 0; j < P3_MAXR; ++j) {
      float acc = warp_sum(dot8(wv[j % P3_K], av, 0.f));
      if (lane == 0 && j < nr) part[j * NW + warp] = acc;
      if (j + P3_K < P3_MAXR)
        wv[j % P3_K] = ld_stream_p3(wb + (size_t)(c0 + min(j + P3_K, nr - 1)) * QD);
    }
    __syncthreads();
    if (tid < nr) {
      float acc = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) acc += part[tid * NW + w];
      const int r = c0 + tid;
      x[r] = b(f(__ldcg(xin + r)) + rb(acc));
    }
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------------
__global__ void __launch_bounds__(NT, 1) moe_step_kernel(Params p) {
  __shared__ __align__(16) bf16 xn_s[H];
  __shared__ __align__(16) bf16 vec_s[TOPK * I];  // attn (4096) or hbuf (6144)
  __shared__ float red_s[NW];
  __shared__ float att_s[T + 3];
  __shared__ float tmp_s[2][D];
  __shared__ float qf_s[D], kf_s[D], vf_s[D];
  __shared__ float part_s[4][D];
  __shared__ int sel_i[TOPK];
  __shared__ float sel_p[TOPK];
  __shared__ float bv_s[NW];
  __shared__ int bi_s[NW];
  __shared__ unsigned long long bar_tgt_s, attn_base_s, rtr_base_s;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gw = blockIdx.x * NW + warp, nw = gridDim.x * NW;
  const int64_t tok = *p.token;
  const bf16* x0 = p.embed + tok * H;
  const float scale = 0.08838834764831845f;  // 128 ** -0.5
  if (tid == 0) {  // read/written by thread 0 only
    bar_tgt_s = grid_bar_base(p);
    attn_base_s = ld_acquire64(bar_ctr(p, 1));
    rtr_base_s = ld_acquire64(bar_ctr(p, 2));
  }

  for (int l = 0; l < L; ++l) {
    const bf16* xin = (l == 0) ? x0 : p.x;

    // ---------------- P1: RMSNorm(ln1) + QKV GEMV ----------------
    p2_prefetch_kv_l2(p, l);
    rms_to_smem(xin, p.ln1 + (size_t)l * H, xn_s, red_s);
    for (int r = gw; r < QKV; r += nw) {
      const bf16* w = r < QD        ? p.wq + ((size_t)l * QD + r) * H
                      : r < QD + KD ? p.wk + ((size_t)l * KD + (r - QD)) * H
                                    : p.wv + ((size_t)l * KD + (r - QD - KD)) * H;
      float s = warp_dot<H>(w, xn_s, lane);
      if (lane == 0) p.qkv[r] = b(s);
    }
    grid_sync(p, &bar_tgt_s);

    // ---------------- P2: q/k norm + RoPE + attention ----------------
    for (int h = blockIdx.x; h < QH; h += gridDim.x) {
      const int g = h / (QH / KVH);
      // KV rows of group g: position stride KVH * D elements.
      const bf16* kb = p.kcache + ((size_t)l * CTX * KVH + g) * D;
      const bf16* vb = p.vcache + ((size_t)l * CTX * KVH + g) * D;
      // (this layer's K/V slice was prefetched to L2 at the top of P1: p2_prefetch_kv_l2)
      // K rows of this warp's cached positions (pos = warp + NW*k, all < CTX), issued
      // before the q/k norm so their latency overlaps it.
      constexpr int KPW = CTX / NW;
      uint2 kr[KPW];
#pragma unroll
      for (int k = 0; k < KPW; ++k)
        kr[k] = __ldg(reinterpret_cast<const uint2*>(kb + (size_t)(warp + NW * k) * KVH * D + lane * 4));
      if (warp < 2) {
        const bf16* src = warp == 0 ? p.qkv + h * D : p.qkv + QD + g * D;
        const bf16* wn = (warp == 0 ? p.qn : p.kn) + (size_t)l * D;
        // Loads that do not depend on P1 (norm weights, RoPE table) are issued together
        // with the qkv load so they share one round trip instead of trailing it.
        const uint2 wraw = __ldg(reinterpret_cast<const uint2*>(wn + lane * 4));
        // RoPE table entries of this lane's 4 dims: copied L2 -> smem (vec_s, 16-B aligned;
        // dead from the end of P6, which ends synced, until P6's hbuf fill of this layer:
        // P1-P5 do not use it; one private 1 KB copy per warp) so they hold no registers.
        float2* cs_s = reinterpret_cast<float2*>(vec_s) + warp * D + lane * 4;
        if (l != 0) {
          cp_async_cg16(cs_s, g_rope_cs + lane * 4);
          cp_async_cg16(cs_s + 2, g_rope_cs + lane * 4 + 2);
        }
        uint2 raw = __ldcg(reinterpret_cast<const uint2*>(src + lane * 4));
        const bf16* rv = reinterpret_cast<const bf16*>(&raw);
        const bf16* wv4 = reinterpret_cast<const bf16*>(&wraw);
        float v[4], ss = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          v[j] = f(rv[j]);
          ss += v[j] * v[j];
        }
        ss = warp_sum(ss);
        float r = rsqrtf(ss / (float)D + EPS);
#pragma unroll
        for (int j = 0; j < 4; ++j) tmp_s[warp][lane * 4 + j] = rb(rb(v[j] * r) * f(wv4[j]));
        cp_async_wait_all();
        __syncwarp();
        float* out = warp == 0 ? qf_s : kf_s;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int d = lane * 4 + j;
          float c, s;
          if (l == 0) {
            rope_cs(d, c, s);
            g_rope_cs[d] = make_float2(c, s);
          } else {
            const float2 cs = cs_s[j];
            c = cs.x;
            s = cs.y;
          }
          float rot = d < D / 2 ? -tmp_s[warp][d + D / 2] : tmp_s[warp][d - D / 2];
          float o = rb(rb(tmp_s[warp][d] * c) + rb(rot * s));
          out[d] = o;
          if (warp == 1 && (h % (QH / KVH)) == 0) p.k_write[((size_t)l * KVH + g) * D + d] = b(o);
        }
      } else if (warp == 2) {
        const bf16* src = p.qkv + QD + KD + g * D;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int d = lane * 4 + j;
          bf16 v = __ldcg(src + d);
          vf_s[d] = f(v);
          if ((h % (QH / KVH)) == 0) p.v_write[((size_t)l * KVH + g) * D + d] = v;
        }
      }
      __syncthreads();
      // scores (same per-position arithmetic and order as before)
      {
        float q4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) q4[j] = qf_s[lane * 4 + j];
        // One transposed (recursive-halving) butterfly over the KPW = 8 per-lane partials:
        // the same pair tree as 8 warp_sum calls (levels 16, 8, 4, 2, 1; every add is
        // own partial + partner lane i^o partial of the same position, fp32 add commutes),
        // so every sum is the same bits; only which lanes keep which position changes.
        // Lane L ends with the sum of position k = (L >> 2) & 7.
        static_assert(KPW == 8, "transposed butterfly assumes 8 positions per warp");
        float a[KPW];
#pragma unroll
        for (int k = 0; k < KPW; ++k) {
          const bf16* kv = reinterpret_cast<const bf16*>(&kr[k]);
          float acc = 0.f;
#pragma unroll
          for (int j = 0; j < 4; ++j) acc = fmaf(q4[j], f(kv[j]), acc);
          a[k] = acc;
        }
        {
          const bool h16 = (lane & 16) != 0, h8 = (lane & 8) != 0, h4 = (lane & 4) != 0;
          float bq[4], cq[2];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float snd = h16 ? a[j] : a[j + 4];
            const float kep = h16 ? a[j + 4] : a[j];
            bq[j] = kep + __shfl_xor_sync(0xffffffffu, snd, 16);
          }
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float snd = h8 ? bq[j] : bq[j + 2];
            const float kep = h8 ? bq[j + 2] : bq[j];
            cq[j] = kep + __shfl_xor_sync(0xffffffffu, snd, 8);
          }
          float d;
          {
            const float snd = h4 ? cq[0] : cq[1];
            const float kep = h4 ? cq[1] : cq[0];
            d = kep + __shfl_xor_sync(0xffffffffu, snd, 4);
          }
          d += __shfl_xor_sync(0xffffffffu, d, 2);
          d += __shfl_xor_sync(0xffffffffu, d, 1);
          if ((lane & 3) == 0) att_s[warp + NW * ((lane >> 2) & 7)] = rb(rb(d) * scale);
        }
        if (warp == 0) {  // pos CTX: the new k
          float acc = 0.f;
#pragma unroll
          for (int j = 0; j < 4; ++j) acc = fmaf(q4[j], kf_s[lane * 4 + j], acc);
          acc = warp_sum(acc);
          if (lane == 0) att_s[CTX] = rb(rb(acc) * scale);
        }
      }
      // V values of this thread (dim d, positions grp + 4k), issued before the softmax.
      const int vd = tid & (D - 1), vgrp = tid >> 7;  // 4 groups of 128
      constexpr int VPT = CTX / 4;
      unsigned short vr[VPT];
      {
        const unsigned short* vp = reinterpret_cast<const unsigned short*>(vb) + vd;
#pragma unroll
        for (int k = 0; k < VPT; ++k) vr[k] = __ldg(vp + (size_t)(vgrp + 4 * k) * KVH * D);
      }
      __syncthreads();
      // Softmax, computed redundantly by every warp (no single-warp section, no sync):
      // the same per-lane positions (lane + 32 i), the same order and the same shuffle
      // trees as one warp would use, so every warp's probs are the same bits. Lane keeps
      // pr[i] = prob of pos lane + 32 i in registers (pr[4]: pos CTX, lane 0 only).
      constexpr int SPL = (T + 31) / 32;  // 5
      float pr[SPL];
      {
        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < SPL; ++i)
          if (lane + 32 * i < T) m = fmaxf(m, att_s[lane + 32 * i]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < SPL; ++i) {
          pr[i] = 0.f;
          if (lane + 32 * i < T) {
            const float e = expf(att_s[lane + 32 * i] - m);
            pr[i] = e;
            s += e;
          }
        }
        s = warp_sum(s);
#pragma unroll
        for (int i = 0; i < SPL; ++i) pr[i] = rb(pr[i] / s);
      }
      {
        // same fp32 chain as before: acc over pos = grp, grp+4, ..., then pos CTX (grp 0).
        // vgrp is warp-uniform; pos vgrp + 4k lives in lane vgrp + 4 (k & 7), slot k >> 3.
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < VPT; ++k)
          acc = fmaf(__shfl_sync(0xffffffffu, pr[k >> 3], vgrp + 4 * (k & 7)),
                     f(__ushort_as_bfloat16(vr[k])), acc);
        if (vgrp == 0) acc = fmaf(__shfl_sync(0xffffffffu, pr[SPL - 1], 0), vf_s[vd], acc);
        part_s[vgrp][vd] = acc;
      }
      __syncthreads();
      if (tid < D) {
        float o = part_s[0][tid] + part_s[1][tid] + part_s[2][tid] + part_s[3][tid];
        p.attn[h * D + tid] = b(o);
      }
      // No trailing sync: prod_arrive (after the loop) begins with __syncthreads, and a
      // further h iteration writes att_s / part_s only after its own syncs 1 and 2.
    }
    // P2 -> P3: only attn is handed on (qkv/x/router hazards are covered by the full
    // barriers around), so wait for the head blocks only.
    if (blockIdx.x < n_attn()) prod_arrive(p, 1);
    prod_wait(p, 1, attn_base_s + (unsigned long long)n_attn() * (l + 1));

    // ---------------- P3: wo GEMV + residual ----------------
    p3_wo_slab(p.wo + (size_t)l * H * QD, p.attn, xin, p.x, &part_s[0][0]);
    grid_sync(p, &bar_tgt_s);

    // ---------------- P4: RMSNorm(ln2) + fp32 router ----------------
    p4_router(p.wrt + (size_t)l * E * H, p.x, p.ln2 + (size_t)l * H, xn_s, red_s,
              p.router, warp, lane);
    // P4 -> P5: wait only for the router-row blocks. xn_s already holds
    // RMSNorm(x, ln2[l]) from P4 (same x, same weights) and is reused by P5.
    // Next layer's QKV to L2 (plan 26), per warp: each warp issues it as soon as its own
    // router rows (if any) are done, before the block-wide sync of prod_arrive, so warps
    // with no router row issue it while the router warps still compute.
    if (l + 1 < L) p1_prefetch_next_qkv(p, l + 1, gw, nw, lane);
    if (blockIdx.x < n_rtr()) prod_arrive(p, 2);
    prod_wait(p, 2, rtr_base_s + (unsigned long long)n_rtr() * (l + 1));

    // ---------------- P5: top-8 + gate/up GEMV + silu*up ----------------
    p5_topk_select(p.router, sel_i, sel_p);
    p5_stream_gateup<P5_S, P5_C>(p.wg, p.wu, sel_i, sel_p, xn_s, reinterpret_cast<float*>(vec_s), p.hbuf, l);
    // Plan 39: P6's first wd fill goes out before the P5 -> P6 barrier. Its addresses need
    // only sel_i (this layer's P5 select, synced) and l; wd is read-only for the launch, so
    // no cross-block data is read early. The hbuf copy stays after the barrier.
    const bf16* wd_l = p.wd + (size_t)l * E * H * I;
    uint4 wv6[P6_TPW][I / 256];
    // Plan 41 (B): boundary-local copy of grid_sync. Thread 0's red.release goes out
    // first, then every warp issues P6's first wd fill (wd is read-only in the launch,
    // addresses need only sel_i and l), then thread 0 spins: the release no longer waits
    // on warp 0's in-flight fill and all fills still overlap the spin.
    {
      __syncthreads();
      unsigned long long* c = bar_ctr(p, 0);
      unsigned long long t = 0;
      if (tid == 0) {
        t = bar_tgt_s + gridDim.x;
        bar_tgt_s = t;
        red_release_add64(c, 1ull);
      }
      int r0, r1;
      slab_rows_p36(r0, r1);
      p6_first_fill(wd_l, sel_i, r0, min(P6_RC, r1 - r0), wv6);
      if (tid == 0)
        while (ld_acquire64(c) < t) {
        }
      __syncthreads();
    }

    // ---------------- P6: down GEMV, fp32 weighted sum, residual ----------------
    // sel_i/sel_p: still those of P5's topk_softmax (same router; nothing writes them
    // between, P5's dot_s is vec_s). The ring's first wd loads went out before the barrier.
    {
      for (int i = tid; i < TOPK * I / 8; i += NT)
        reinterpret_cast<uint4*>(vec_s)[i] = __ldcg(reinterpret_cast<const uint4*>(p.hbuf) + i);
      __syncthreads();
      p6_down_slab(wd_l, p.x, sel_i, sel_p, vec_s, &part_s[0][0], wv6);
    }
    grid_sync(p, &bar_tgt_s);
  }

  // ---------------- F1: final norm + lm_head + block argmax ----------------
  rms_to_smem(p.x, p.fnorm, xn_s, red_s);
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int r = gw; r < V; r += nw) {
    float s = rb(warp_dot<H>(p.lm_head + (size_t)r * H, xn_s, lane));
    if (lane == 0) p.logits[r] = s;
    if (s > bv || (s == bv && r < bi)) {
      bv = s;
      bi = r;
    }
  }
  if (lane == 0) {
    bv_s[warp] = bv;
    bi_s[warp] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    for (int w = 1; w < NW; ++w)
      if (bv_s[w] > bv || (bv_s[w] == bv && bi_s[w] < bi)) {
        bv = bv_s[w];
        bi = bi_s[w];
      }
    p.amax_v[blockIdx.x] = bv;
    p.amax_i[blockIdx.x] = bi;
  }
  grid_sync(p, &bar_tgt_s);

  // ---------------- F2: grid argmax ----------------
  if (blockIdx.x == 0 && warp == 0) {
    bv = -INFINITY;
    bi = 0x7fffffff;
    for (int k = lane; k < (int)gridDim.x; k += 32) {
      float v = __ldcg(p.amax_v + k);
      int i = __ldcg(p.amax_i + k);
      if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) *p.next_token = (int64_t)bi;
  }
}

// ----------------------------------------------------------------------------------
static int g_grid = 0;

extern "C" int mk_init(int blocks_per_sm_cap) {
  int dev, sms, nb;
  if (cudaGetDevice(&dev) != cudaSuccess) return -1;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return -2;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, moe_step_kernel, NT, 0) != cudaSuccess) return -3;
  if (nb < 1) return -4;
  if (blocks_per_sm_cap > 0 && nb > blocks_per_sm_cap) nb = blocks_per_sm_cap;
  g_grid = sms * nb;
  if (g_grid > MAX_GRID) g_grid = MAX_GRID;
  // P5: dot_s (vec_s as floats) holds 2 * ceil(TOPK*I / grid) dot values.
  if (2 * ((TOPK * I + g_grid - 1) / g_grid) > TOPK * I / 2) return -5;
  return g_grid;
}

extern "C" int mk_launch(const unsigned long long* ptrs, int n, void* stream) {
  static_assert(sizeof(Params) % sizeof(void*) == 0, "params");
  if (n * sizeof(void*) != sizeof(Params) || g_grid <= 0) return -100;
  Params p;
  memcpy(&p, ptrs, sizeof(Params));
  void* args[] = {&p};
  cudaError_t e = cudaLaunchCooperativeKernel((const void*)moe_step_kernel, dim3(g_grid), dim3(NT), args, 0,
                                              (cudaStream_t)stream);
  return (int)e;
}
