// One persistent kernel for one Gemma-3-4B W4A16 decode step (batch 1).
//
// Every block keeps its own copy of the residual stream x in LDS and
// recomputes the (cheap) norms redundantly, so only the GEMV / attention
// outputs travel through global memory.  Phases are __device__ functions;
// the grid barrier between them lives in grid_barrier() only.
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <stdint.h>

#define H 2560
#define HD 256
#define QH 8
#define KVH 4
#define QDIM (QH * HD)      // 2048
#define KDIM (KVH * HD)     // 1024
#define QKV_ROWS (QDIM + 2 * KDIM)  // 4096
#define INTER 10240
#define VOCAB 262144
#define LAYERS 34
#define CTX 128
#ifndef NT
#define NT 768   // threads per block: 3 waves/SIMD; the W4 GEMVs and the LM head use all of them
#endif
#define NW (NT / 64)
#define NT0 256  // norms, residual, RoPE setup and attention run on the first NT0 threads
#define NW0 (NT0 / 64)
static_assert(NT % NT0 == 0, "NT0 mapping");
static_assert(NT == 512 || NT == 768, "per-phase chunks per thread are sized for NT 512/768");
#ifndef NPT_HALF
#define NPT_HALF 0  // 1: halve each GEMV's chunks per thread per pass (same pass count as NT=256)
#endif
// Chunks per thread per pass: n512 at NT=512 (nhalf with NPT_HALF), n768 at NT=768;
// sized so each GEMV phase is one pass per block at grid 256.
#define NPTX(n512, nhalf, n768) (NT == 768 ? (n768) : NPT_HALF ? (nhalf) : (n512))

typedef unsigned short bf16_t;
typedef __bf16 bf16x2_t __attribute__((ext_vector_type(2)));
typedef float float2_t __attribute__((ext_vector_type(2)));
#define PART_CAP ((NT == 768 ? 9 : 13) * NT)  // per-chunk fp32 partial sums of one block GEMV pass
#ifndef LMH_ATOMIC_ARGMAX
#define LMH_ATOMIC_ARGMAX 1  // per-block argmax folded by a 64-bit atomic max, no final barrier
#endif
#ifndef LMH_DBUF
#define LMH_DBUF (NT < 768)  // double-buffered LM-head row loop (does not fit 168 VGPRs at NT=768)
#endif

struct Params {
  const int64_t* token;
  const bf16_t* embed;
  const bf16_t *ln1, *ln2, *ln3, *ln4, *qn, *kn, *fnorm;
  const uint8_t *wq, *wk, *wv, *wo, *wg, *wu, *wd;
  const float *sq, *sk, *sv, *so, *sg, *su, *sd;
  const bf16_t *kcache, *vcache;
  float* logits;
  int64_t* next_token;
  bf16_t* kw;
  bf16_t* vw;
  float* qkv;    // [4096]  bf16-valued
  float* attn;   // [2048]  bf16-valued
  float* hbuf;   // [10240] bf16-valued
  float* obuf;   // [2560]  bf16-valued (o-proj, then down-proj output)
  float* bestv;  // [grid]
  int* besti;    // [grid]
  unsigned* bar; // [2..3]=argmax key, [4]=argmax arrivals, [256]=barrier count, [288]=barrier release,
                 // [32*(g+1)]=qkv rows of kv group g done (g < KVH; bar holds 1024)
};

// Per-kv-group qkv row counter (own 128 B line each), monotone within a step:
// group g's 1024 rows of layer l are all stored once it reaches 1024*(l+1).
__device__ __forceinline__ unsigned* grp_cnt(unsigned* bar, int g) { return bar + 32 * (g + 1); }
__device__ __forceinline__ int qkv_group(int r) {
  return r < QDIM ? (r / HD) >> 1 : r < QDIM + KDIM ? (r - QDIM) / HD : (r - QDIM - KDIM) / HD;
}

struct Smem {
  float xs[H];       // residual stream (bf16 values)
  unsigned vecb[INTER / 2];  // GEMV input vector, packed bf16 pairs (low = even k)
  float part[PART_CAP + 1];  // per-chunk partial dots of the current GEMV pass (+1 dummy slot)
  float red[64];
  float ks[HD];
  unsigned qp[2][HD / 2];     // normalized+roped q of both GQA heads, packed bf16 pairs
  float sc[2][CTX + 4];       // scores, then probabilities, per q head
  float rope[4][HD / 2];      // cos/sin (bf16 values): local cos, local sin, global cos, global sin
  int redi[NW];
};

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ float bf(float f) {  // round to bf16 (RNE), keep as float
  unsigned u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return f;
  u += 0x7fffu + ((u >> 16) & 1u);
  return __uint_as_float(u & 0xffff0000u);
}
__device__ __forceinline__ float b2f(bf16_t v) { return __uint_as_float(((unsigned)v) << 16); }
__device__ __forceinline__ bf16_t f2b(float f) { return (bf16_t)(__float_as_uint(bf(f)) >> 16); }

// Value of lane (lane ^ M) via VALU cross-lane ops (permlane swap / DPP)
// instead of ds_bpermute; same partner as __shfl_xor(v, M, 64).  All call
// sites are wave-uniform (full exec mask).
template <int CTRL>
__device__ __forceinline__ float dpp_mov(float v) {
  return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), CTRL, 0xF, 0xF, false));
}
template <int M>
__device__ __forceinline__ float xor_lane(float v) {
  static_assert(M == 32 || M == 16 || M == 8 || M == 4 || M == 2 || M == 1, "xor_lane");
  if constexpr (M == 32 || M == 16) {
    unsigned lane = threadIdx.x & 63;
    unsigned u = __builtin_bit_cast(unsigned, v);
    auto r = M == 32 ? __builtin_amdgcn_permlane32_swap(u, u, false, false)
                     : __builtin_amdgcn_permlane16_swap(u, u, false, false);
    return __builtin_bit_cast(float, (lane & M) == 0 ? (unsigned)r[1] : (unsigned)r[0]);
  } else if constexpr (M == 8) {
    return dpp_mov<0x128>(v);                  // row_ror:8
  } else if constexpr (M == 4) {
    return dpp_mov<0x1B>(dpp_mov<0x141>(v));   // row_half_mirror, quad_perm[3,2,1,0]
  } else if constexpr (M == 2) {
    return dpp_mov<0x4E>(v);                   // quad_perm[2,3,0,1]
  } else {
    return dpp_mov<0xB1>(v);                   // quad_perm[1,0,3,2]
  }
}
__device__ __forceinline__ float wave_sum(float v) {
  v += xor_lane<32>(v); v += xor_lane<16>(v); v += xor_lane<8>(v);
  v += xor_lane<4>(v);  v += xor_lane<2>(v);  v += xor_lane<1>(v);
  return v;
}
__device__ __forceinline__ float wave_max(float v) {
  v = fmaxf(v, xor_lane<32>(v)); v = fmaxf(v, xor_lane<16>(v)); v = fmaxf(v, xor_lane<8>(v));
  v = fmaxf(v, xor_lane<4>(v));  v = fmaxf(v, xor_lane<2>(v));  v = fmaxf(v, xor_lane<1>(v));
  return v;
}
__device__ float block_sum(float v, Smem& s) {
  v = wave_sum(v);
  int w = threadIdx.x >> 6, l = threadIdx.x & 63;
  __syncthreads();
  if (l == 0) s.red[w] = v;
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < NW0; ++i) t += s.red[i];
  return t;
}
__device__ float block_max(float v, Smem& s) {
  v = wave_max(v);
  int w = threadIdx.x >> 6, l = threadIdx.x & 63;
  __syncthreads();
  if (l == 0) s.red[w] = v;
  __syncthreads();
  float t = -INFINITY;
  for (int i = 0; i < NW0; ++i) t = fmaxf(t, s.red[i]);
  return t;
}

// Cross-block scratch (qkv/attn/hbuf/obuf/bestv/besti) is only ever accessed
// through these agent-scope relaxed atomics (global_load/store sc1) or the sc1
// dwordx4 load in ld_act4: they are coherent across the 8 XCDs' L2s by
// themselves, so the grid barrier needs no L2 writeback/invalidate
// (buffer_wbl2 / buffer_inv), only drained memory ops.
template <class T> __device__ __forceinline__ T sld(const T* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
template <class T> __device__ __forceinline__ void sst(T* p, T v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#define VM_DRAIN() asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory")

// The only grid barrier: a never-resetting, two-level monotone counter barrier.
// Blocks are grouped by x = blockIdx % 8 (one group per XCD under the usual
// round-robin placement; correctness does not depend on the mapping).  Each
// group has a counter Cx, there is one top counter T, and each group polls its
// own release flag Fx; every word sits on its own 128 B line in bar[256..1023].
// Counters are only ever incremented.  Barrier k+1 can only start after Fx
// reached k, which needs all arrivals of barrier k, so Cx == G*k and T == 8*k
// (mod 2^32, G = N/8) when barrier k starts: the arrival with (old+1) % G == 0
// is its group's last and bumps T, the one with (top+1) % 8 == 0 is the last
// group's and stores t = old/G + 1 (the same for every block) into all 8 Fx.
// N must be a power of two >= 8 (checked on the host) so G and 8 divide 2^32
// and the state is equivalent to zero after every launch: no reset needed.  Fx
// cannot pass t before this block arrives again, so polling Fx == t cannot
// miss.  Ordering as before: every thread drains its outstanding scratch
// loads/stores (vmcnt(0): stores acknowledged at the coherence point) before
// the block arrives; scratch reads after the barrier are sc1 loads issued
// after the release was observed.
#define BAR_T 256
#define BAR_CX(x) (512 + 32 * (x))
#define BAR_FX(x) (768 + 32 * (x))
__device__ __forceinline__ unsigned bar_arrive(unsigned* bar) {
  VM_DRAIN();
  __syncthreads();
  unsigned t = 0;
  if (threadIdx.x == 0) {
    unsigned g = gridDim.x >> 3;  // blocks per group (power of two)
    unsigned x = blockIdx.x & 7u;
    unsigned old = __hip_atomic_fetch_add(&bar[BAR_CX(x)], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    t = (old >> (31 - __builtin_clz(g))) + 1u;
    if (((old + 1u) & (g - 1u)) == 0u) {
      unsigned top = __hip_atomic_fetch_add(&bar[BAR_T], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if (((top + 1u) & 7u) == 0u) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sst(&bar[BAR_FX(i)], t);
      }
    }
  }
  return t;
}
__device__ __forceinline__ void bar_wait(unsigned* bar, unsigned t) {
  if (threadIdx.x == 0) {
    const unsigned* f = &bar[BAR_FX(blockIdx.x & 7u)];
    while (sld(f) != t) __builtin_amdgcn_s_sleep(1);
  }
  __syncthreads();
  asm volatile("" ::: "memory");
}
__device__ void grid_barrier(unsigned* bar) { bar_wait(bar, bar_arrive(bar)); }

// Gemma RMSNorm of n values (fp32 math, bf16 result): out = bf(x*rsqrt(mean+eps)*(1+w))
__device__ void rmsnorm_block(const float* in, const bf16_t* w, float* out, int n, Smem& s) {
  float ss = 0.f;
  if (threadIdx.x < NT0)
    for (int i = threadIdx.x; i < n; i += NT0) ss += in[i] * in[i];
  float r = rsqrtf(block_sum(ss, s) / n + 1e-6f);
  if (threadIdx.x < NT0)
    for (int i = threadIdx.x; i < n; i += NT0) out[i] = bf(in[i] * r * (1.f + b2f(w[i])));
}

// Activation (inter-phase scratch) loads go through these helpers only.
__device__ __forceinline__ float ld_act(const float* p) { return sld(p); }
// Empty asm that "uses" a loaded value: the compiler must issue every load of a
// group before the first wait, instead of serializing load -> wait -> use.
template <typename T> __device__ __forceinline__ void pin(T& x) { asm volatile("" : "+v"(x)); }
// threadIdx.x hidden from LICM: per-k addresses are formed at the use, not
// hoisted out of the layer loop as long-lived 64-bit VGPR pairs.
__device__ __forceinline__ int tid_local() { int t = threadIdx.x; asm volatile("" : "+v"(t)); return t; }
__device__ __forceinline__ void pin4(float4& x) { pin(x.x); pin(x.y); pin(x.z); pin(x.w); }
// Coherent (sc1) 16-byte scratch load.  The compiler does not track this load's
// vmcnt: callers must VM_WAIT() and then pin() every result before using it.
__device__ __forceinline__ float4 ld_act4(const float* p) {
  float4 v;
  asm volatile("global_load_dwordx4 %0, %1, off sc1" : "=v"(v) : "v"(p));
  return v;
}
#define VM_WAIT() asm volatile("s_waitcnt vmcnt(0)" ::: "memory")

// Norm weights of an H-vector as packed bf16 pairs: thread t < NT0 holds pair t + k*NT0.
constexpr int RPK = H / 2 / NT0;  // 5
static_assert(H % (2 * NT0) == 0, "rmsnorm_pack mapping");
__device__ __forceinline__ void ld_normw(const bf16_t* w, unsigned (&wp)[RPK]) {
  const unsigned* w2 = reinterpret_cast<const unsigned*>(w);
  const int t = tid_local();
#pragma unroll
  for (int k = 0; k < RPK; ++k) wp[k] = t < NT0 ? w2[t + k * NT0] : 0u;
}
// Gemma RMSNorm of the H-vector in (LDS) written as packed bf16 pairs into vb,
// with the norm weights already in registers (all loads issued before first use).
__device__ void rmsnorm_pack_pre(const float* in, const unsigned (&wp)[RPK], unsigned* vb, Smem& s) {
  float ss = 0.f;
  const bool act = threadIdx.x < NT0;
  if (act) {
#pragma unroll
    for (int k = 0; k < H / NT0; ++k) { int i = threadIdx.x + k * NT0; ss += in[i] * in[i]; }
  }
  float r = rsqrtf(block_sum(ss, s) / H + 1e-6f);
  if (act)
#pragma unroll
  for (int k = 0; k < RPK; ++k) {
    int i = threadIdx.x + k * NT0;
    unsigned lo = f2b(in[2 * i] * r * (1.f + b2f((bf16_t)(wp[k] & 0xffffu))));
    unsigned hi = f2b(in[2 * i + 1] * r * (1.f + b2f((bf16_t)(wp[k] >> 16))));
    vb[i] = lo | (hi << 16);
  }
}
__device__ void rmsnorm_pack(const float* in, const bf16_t* w, unsigned* vb, Smem& s) {
  unsigned wp[RPK];
  ld_normw(w, wp);
  rmsnorm_pack_pre(in, wp, vb, s);
}
// Pack N bf16-valued floats from global into vb: all float4 loads first, then
// ds_write_b64 of two packed pairs each.
template <int N>
__device__ __forceinline__ void pack_vec(const float* in, unsigned* vb) {
  constexpr int K = (N / 4 + NT - 1) / NT;
  static_assert(N % 4 == 0, "pack_vec mapping");
  float4 v[K];
  const int t = tid_local();
#pragma unroll
  for (int k = 0; k < K; ++k) v[k] = ld_act4(in + 4 * min(t + k * NT, N / 4 - 1));  // tail: clamped, not stored
  VM_WAIT();  // ld_act4 is inline asm: wait explicitly, then pin (ordered after it)
#pragma unroll
  for (int k = 0; k < K; ++k) pin4(v[k]);
#pragma unroll
  for (int k = 0; k < K; ++k) {
    int i = threadIdx.x + k * NT;
    if ((N / 4) % NT != 0 && i >= N / 4) break;
    uint2 o;
    o.x = (__float_as_uint(v[k].x) >> 16) | (__float_as_uint(v[k].y) & 0xffff0000u);
    o.y = (__float_as_uint(v[k].z) >> 16) | (__float_as_uint(v[k].w) & 0xffff0000u);
    reinterpret_cast<uint2*>(vb)[i] = o;
  }
}

typedef unsigned u32x4_t __attribute__((ext_vector_type(4)));
// Streamed (read-once) 16-byte weight load.
__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
  u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_t*>(p));
  return make_uint4(v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ float dot2bf(unsigned a, unsigned b, float c) {
#if defined(__gfx950__)
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2_t, a),
                                         __builtin_bit_cast(bf16x2_t, b), c, false);
#else
  c = fmaf(__uint_as_float(a << 16), __uint_as_float(b << 16), c);
  return fmaf(__uint_as_float(a & 0xffff0000u), __uint_as_float(b & 0xffff0000u), c);
#endif
}

// One 16-byte W4 chunk (32 weights, low nibble = even k) dotted with 32 packed-bf16
// activations.  w = bf16(fp32(q - 8) * scale) exactly: fma(q, s, -8s) rounds once
// like (q-8)*s (-8s is exact), then v_cvt_pk_bf16_f32 rounds to bf16 (RNE).
__device__ __forceinline__ float dot_w4_chunk(uint4 q, float sc, const uint4* xb) {
  float m8 = -8.f * sc;
  unsigned w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.f;
#pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    uint4 xv = xb[wi];
    unsigned xs[4] = {xv.x, xv.y, xv.z, xv.w};
    unsigned lo = w[wi] & 0x0f0f0f0fu, hi = (w[wi] >> 4) & 0x0f0f0f0fu;
    pin(lo); pin(hi);  // hide the masks from instcombine: v_cvt_f32_ubyteB, no v_bfe
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      float l = __builtin_fmaf((float)((lo >> (8 * b)) & 255u), sc, m8);
      float h = __builtin_fmaf((float)((hi >> (8 * b)) & 255u), sc, m8);
      unsigned pk = __builtin_bit_cast(unsigned, __builtin_convertvector((float2_t){l, h}, bf16x2_t));
      acc = dot2bf(pk, xs[b], acc);
    }
  }
  return acc;
}

// One block pass over nv contiguous (virtual) rows of CPR 16-byte chunks each.
// The pass's chunks are spread evenly over the block's threads; every thread
// issues all of its (up to NPT) chunk loads before it uses the first one.
// rowfn(j, ptr, scale) gives virtual row j.  Leaves part[j*CPR + c] filled, synced.
// ORD: compute every chunk unconditionally (load index is clamped, so valid) and
// send out-of-range results to the never-read dummy slot part[PART_CAP]; this
// keeps the compiler from sinking chunk 0's load into a predicated block, so
// the dots consume loads in issue order (progressive vmcnt waits).
template <int CPR, int NPT, bool ORD = false, class RowFn>
__device__ __forceinline__ void w4_pass(int nv, RowFn rowfn, const unsigned* vecb, float* part) {
  const int total = nv * CPR;
  for (int base = 0; base < total; base += NT * NPT) {
    uint4 q[NPT]; float sc[NPT];
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
      int v = min(base + (int)threadIdx.x + i * NT, total - 1);
      int r = v / CPR, c = v - r * CPR;
      const uint8_t* ptr; float scl;
      rowfn(r, ptr, scl);
      q[i] = ld_stream(reinterpret_cast<const uint4*>(ptr) + c);
      sc[i] = scl;
    }
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
      int v = base + (int)threadIdx.x + i * NT;
      int vc = min(v, total - 1), c = vc - (vc / CPR) * CPR;  // the loaded chunk's column, recomputed
      float d = dot_w4_chunk(q[i], sc[i], reinterpret_cast<const uint4*>(vecb) + c * 4);
      if (ORD) part[v < total ? v : PART_CAP] = d;
      else if (v < total) part[v] = d;
    }
  }
  __syncthreads();
}

// Sum of virtual row j's chunk partials, by one wave (full sum in every lane).
template <int CPR>
__device__ __forceinline__ float part_row(const float* part, int j, int lane) {
  float a = 0.f;
  for (int c = lane; c < CPR; c += 64) a += part[j * CPR + c];
  return wave_sum(a);
}

__device__ __forceinline__ float gelu_tanh(float x) {
  const float k = 0.7978845608028654f;
  return 0.5f * x * (1.f + tanhf(k * (x + 0.044715f * x * x * x)));
}

// ---------------------------------------------------------------- phases
__device__ void phase_embed(const Params& p, Smem& s) {
  int64_t tok = *p.token;
  float scale = bf(sqrtf((float)H));
  for (int i = threadIdx.x; i < H; i += NT) s.xs[i] = bf(b2f(p.embed[tok * H + i]) * scale);
  static_assert(NT0 == 2 * (HD / 2), "rope mapping");
  if (threadIdx.x < NT0) {  // RoPE cos/sin at position CTX, fp64 -> fp32 -> bf16 like common.rope, once per step
    int t = threadIdx.x, i = t & (HD / 2 - 1);
    bool local = t < HD / 2;
    double theta = local ? 10000.0 : 1000000.0;
    double factor = local ? 1.0 : 8.0;
    double inv = pow(theta, -(double)(2 * i) / (double)HD);
    double ph = ((double)CTX / factor) * inv;
    s.rope[local ? 0 : 2][i] = bf((float)cos(ph));
    s.rope[local ? 1 : 3][i] = bf((float)sin(ph));
  }
  __syncthreads();
}

// x -> rms(ln1) -> q,k,v rows; each block owns a contiguous range of the 4096 rows.
__device__ void phase_qkv(const Params& p, Smem& s, int l, int gw, int W) {
  rmsnorm_pack(s.xs, p.ln1 + l * H, s.vecb, s);
  __syncthreads();
  constexpr int CPR = H / 32, RMAX = PART_CAP / CPR;
  int lane = threadIdx.x & 63, wid = threadIdx.x >> 6;
  int r0 = (int)(((long)blockIdx.x * QKV_ROWS) / gridDim.x);
  int r1 = (int)(((long)(blockIdx.x + 1) * QKV_ROWS) / gridDim.x);
  for (int a = r0; a < r1; a += RMAX) {
    int n = min(RMAX, r1 - a);
    w4_pass<CPR, NPTX(3, 2, 2)>(n, [&](int j, const uint8_t*& w, float& sc) {
      int r = a + j;
      if (r < QDIM) { w = p.wq + ((size_t)l * QDIM + r) * (H / 2); sc = p.sq[l * QDIM + r]; }
      else if (r < QDIM + KDIM) { int rr = r - QDIM; w = p.wk + ((size_t)l * KDIM + rr) * (H / 2); sc = p.sk[l * KDIM + rr]; }
      else { int rr = r - QDIM - KDIM; w = p.wv + ((size_t)l * KDIM + rr) * (H / 2); sc = p.sv[l * KDIM + rr]; }
    }, s.vecb, s.part);
    for (int j = wid; j < n; j += NW) {
      float acc = part_row<CPR>(s.part, j, lane);
      if (lane == 0) sst(p.qkv + a + j, bf(acc));
    }
    __syncthreads();
  }
  // Release this block's rows to the attention blocks of their kv groups: same
  // ordering as grid_barrier (stores drained, then a relaxed agent-scope add).
  VM_DRAIN();
  __syncthreads();
  if (threadIdx.x == 0) {
    int r = r0;
    while (r < r1) {
      int g = qkv_group(r), e = r + 1;
      while (e < r1 && qkv_group(e) == g) ++e;
      __hip_atomic_fetch_add(grp_cnt(p.bar, g), (unsigned)(e - r), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      r = e;
    }
  }
}

// Reduce-scatter step: lanes differing in bit M swap halves of vals[0..2S).
template <int S, int M>
__device__ __forceinline__ void rs_step(float* v, int lane) {
  // bitwise select, so the compiler cannot turn it into a dynamically indexed
  // (scratch) access of v[]
  unsigned m = (lane & M) ? 0xffffffffu : 0u;
#pragma unroll
  for (int k = 0; k < S; ++k) {
    unsigned a = __float_as_uint(v[k]), b = __float_as_uint(v[k + S]);
    float keep = __uint_as_float((a & ~m) | (b & m));
    float send = __uint_as_float((b & ~m) | (a & m));
    v[k] = keep + xor_lane<M>(send);
  }
}

// qk-norm + rope + kv-write + attention.  64 blocks: block b = (kv head g = b/16,
// q head 2g+h with h = (b/8)%2, dim slice sl = b%8 of 32 dims).  Each block
// computes the scores of its one q head over all keys, then P.V for its 32-dim
// slice.  Only h == 0 blocks write the new K/V entries.  Every sum keeps the
// operands and order of the former two-head block.  All global loads are
// issued up front.
__device__ void phase_attention(const Params& p, Smem& s, int l) {
  const int b = blockIdx.x;
  if (b >= KVH * 16) return;
  const int g = b >> 4, h = (b >> 3) & 1, sl = b & 7;
  const int t = threadIdx.x, wid = t >> 6, lane = t & 63;
  const bool local = (l + 1) % 6 != 0;
  // ---- issue K (16 keys x 8 dims per thread) and V (2 positions x 8 dims) loads
  const int tl = tid_local();                 // load addresses formed per layer, not hoisted (VGPR budget)
  const int kc = tl & 31, kj = tl >> 5;        // dim chunk, first key
  const int vc = tl & 3, vj = tl >> 2;         // dim chunk in slice, first position
  const uint4* kbase = reinterpret_cast<const uint4*>(p.kcache + ((size_t)l * CTX * KVH + g) * HD);
  const uint4* vbase = reinterpret_cast<const uint4*>(p.vcache + ((size_t)l * CTX * KVH + g) * HD + sl * 32);
  constexpr int RS = KVH * HD / 8;             // uint4 stride between positions
  const bool act = wid < NW0;  // waves NW0.. only take part in the __syncthreads
  uint4 kr[16], vr[2];
  if (act) {
#pragma unroll
    for (int i = 0; i < 16; ++i) kr[i] = kbase[(size_t)(kj + 8 * i) * RS + kc];
    vr[0] = vbase[(size_t)vj * RS + vc];
    vr[1] = vbase[(size_t)(vj + 64) * RS + vc];
  }
  // ---- norm weights (inputs) before the wait as well
  float wv[4];
  if (wid < 2) {
    const bf16_t* w = (wid == 0 ? p.qn : p.kn) + l * HD;
#pragma unroll
    for (int i = 0; i < 4; ++i) wv[i] = b2f(w[lane + 64 * i]);
  }
  // ---- wait for the 1024 qkv rows of group g (written by other blocks this layer)
  if (t == 0) {
    while (sld(grp_cnt(p.bar, g)) < 1024u * (unsigned)(l + 1)) __builtin_amdgcn_s_sleep(1);
  }
  __syncthreads();
  asm volatile("" ::: "memory");
  // ---- q/k RMSNorm + RoPE: wave 0 = q head 2g+h; wave 1 = k head g.
  //      lane holds dims lane + 64*i; RoPE partner of i is i^2 (same lane).
  float vnew = 0.f, vn = 0.f;
  if (wid < 2) {
    const float* src = wid == 0 ? p.qkv + (2 * g + h) * HD : p.qkv + QDIM + g * HD;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = sld(src + lane + 64 * i);
    if (wid == 0) vn = sld(p.qkv + QDIM + KDIM + g * HD + sl * 32 + (lane & 31));  // epilogue's new V
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) ss += x[i] * x[i];
    float r = rsqrtf(wave_sum(ss) / HD + 1e-6f);
    float nv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) nv[i] = bf(x[i] * r * (1.f + wv[i]));
    const float* cs = s.rope[local ? 0 : 2];
    const float* sn = s.rope[local ? 1 : 3];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int d = lane + 64 * i, f = d & (HD / 2 - 1);
      float rot = i < 2 ? -nv[i + 2] : nv[i - 2];
      float res = bf(bf(nv[i] * cs[f]) + bf(rot * sn[f]));
      if (wid == 0) reinterpret_cast<bf16_t*>(s.qp[0])[d] = f2b(res);
      else s.ks[d] = res;
    }
  } else if (wid == 3 && lane < 32 && h == 0) {
    vnew = sld(p.qkv + QDIM + KDIM + g * HD + sl * 32 + lane);
  }
  __syncthreads();
  if (wid == 3 && lane < 32 && h == 0) {
    int d = sl * 32 + lane;
    p.kw[(l * KVH + g) * HD + d] = f2b(s.ks[d]);
    p.vw[(l * KVH + g) * HD + d] = f2b(vnew);
  }
  // ---- scores: thread dots its 8 dims of 16 keys with the q head
  if (act) {
    float v[16];
    uint4 q0 = reinterpret_cast<const uint4*>(s.qp[0])[kc];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      float a0 = 0.f;
      a0 = dot2bf(kr[i].x, q0.x, a0); a0 = dot2bf(kr[i].y, q0.y, a0);
      a0 = dot2bf(kr[i].z, q0.z, a0); a0 = dot2bf(kr[i].w, q0.w, a0);
      v[i] = a0;
    }
    // lane bits 4,3,2,1,0 summed in that order (as the two-head tree did)
    rs_step<8, 16>(v, lane);
    rs_step<4, 8>(v, lane);
    rs_step<2, 4>(v, lane);
    rs_step<1, 2>(v, lane);
    v[0] += xor_lane<1>(v[0]);
    // lane holds value index (kc>>1)&15: key kj + 8*((kc>>1)&15)
    if ((kc & 1) == 0) s.sc[0][kj + 8 * ((kc >> 1) & 15)] = bf(bf(v[0]) * 0.0625f);  // head_dim^-0.5
  }
  if (wid == 0) {  // the new key
    const bf16_t* q0 = reinterpret_cast<const bf16_t*>(s.qp[0]);
    float a0 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int d = lane + 64 * i;
      a0 += b2f(q0[d]) * s.ks[d];
    }
    a0 = wave_sum(a0);
    if (lane == 0) s.sc[0][CTX] = bf(bf(a0) * 0.0625f);
  }
  __syncthreads();
  // ---- softmax: wave 0 over the 129 scores
  if (wid == 0) {
    float* sc = s.sc[0];
    float x0 = sc[lane], x1 = sc[lane + 64], x2 = lane == 0 ? sc[CTX] : -INFINITY;
    float m = wave_max(fmaxf(fmaxf(x0, x1), x2));
    float e0 = expf(x0 - m), e1 = expf(x1 - m), e2 = lane == 0 ? expf(x2 - m) : 0.f;
    float sum = wave_sum(e0 + e1 + e2);
    sc[lane] = bf(e0 / sum);
    sc[lane + 64] = bf(e1 / sum);
    if (lane == 0) sc[CTX] = bf(e2 / sum);
  }
  __syncthreads();
  // ---- P.V over this block's 32 dims: thread (vc, vj) has positions vj, vj+64
  if (act) {
    float v[8];
    float p00 = s.sc[0][vj], p01 = s.sc[0][vj + 64];
    unsigned w0[4] = {vr[0].x, vr[0].y, vr[0].z, vr[0].w};
    unsigned w1[4] = {vr[1].x, vr[1].y, vr[1].z, vr[1].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float a_lo = __uint_as_float(w0[k] << 16), a_hi = __uint_as_float(w0[k] & 0xffff0000u);
      float b_lo = __uint_as_float(w1[k] << 16), b_hi = __uint_as_float(w1[k] & 0xffff0000u);
      v[2 * k] = fmaf(p01, b_lo, p00 * a_lo);
      v[2 * k + 1] = fmaf(p01, b_hi, p00 * a_hi);
    }
    // lane bits 5,4,3,2 summed in that order (as the two-head tree did)
    rs_step<4, 32>(v, lane);
    rs_step<2, 16>(v, lane);
    rs_step<1, 8>(v, lane);
    v[0] += xor_lane<4>(v[0]);
    // lane holds index ((lane>>5)&1)*4 + ((lane>>4)&1)*2 + ((lane>>3)&1)
    int idx = ((lane >> 5) & 1) * 4 + ((lane >> 4) & 1) * 2 + ((lane >> 3) & 1);
    if ((lane & 4) == 0) s.part[wid * 32 + vc * 8 + idx] = v[0];
  }
  __syncthreads();
  if (t < 32) {
    int d = t;
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < NW0; ++w) acc += s.part[w * 32 + d];
    acc += s.sc[0][CTX] * vn;
    sst(p.attn + (2 * g + h) * HD + sl * 32 + d, bf(acc));
  }
  __syncthreads();
}

__device__ void phase_oproj(const Params& p, Smem& s, int l, int gw, int W) {
  pack_vec<QDIM>(p.attn, s.vecb);
  __syncthreads();
  constexpr int CPR = QDIM / 32, RMAX = PART_CAP / CPR;
  int lane = threadIdx.x & 63, wid = threadIdx.x >> 6;
  int r0 = (int)(((long)blockIdx.x * H) / gridDim.x);
  int r1 = (int)(((long)(blockIdx.x + 1) * H) / gridDim.x);
  for (int a = r0; a < r1; a += RMAX) {
    int n = min(RMAX, r1 - a);
    w4_pass<CPR, NPTX(2, 1, 1)>(n, [&](int j, const uint8_t*& w, float& sc) {
      w = p.wo + ((size_t)l * H + a + j) * (QDIM / 2); sc = p.so[l * H + a + j];
    }, s.vecb, s.part);
    for (int j = wid; j < n; j += NW) {
      float acc = part_row<CPR>(s.part, j, lane);
      if (lane == 0) sst(p.obuf + a + j, bf(acc));
    }
    __syncthreads();
  }
}

// x = x + rms(obuf, w)   (every block, redundantly).  All obuf + w loads first.
__device__ __forceinline__ void residual_add(const Params& p, Smem& s, const bf16_t* w) {
  constexpr int K = H / NT0;  // 10
  float ov[K];
  bf16_t wv[K];
  const int t = tid_local();
  const bool act = threadIdx.x < NT0;
  float ss = 0.f;
  if (act) {
#pragma unroll
    for (int k = 0; k < K; ++k) {
      int i = t + k * NT0;
      ov[k] = ld_act(p.obuf + i);
      wv[k] = w[i];
    }
#pragma unroll
    for (int k = 0; k < K; ++k) { pin(ov[k]); pin(wv[k]); }
#pragma unroll
    for (int k = 0; k < K; ++k) ss += ov[k] * ov[k];
  }
  float r = rsqrtf(block_sum(ss, s) / H + 1e-6f);
  if (act)
#pragma unroll
  for (int k = 0; k < K; ++k) {
    int i = threadIdx.x + k * NT0;
    s.xs[i] = bf(s.xs[i] + bf(ov[k] * r * (1.f + b2f(wv[k]))));
  }
  __syncthreads();
}

// post-attn residual, rms(ln3), gate/up rows + gelu*up.  Virtual row 2i is gate
// row i, 2i+1 is up row i, so both halves of a row land in the same pass.
__device__ void phase_gateup(const Params& p, Smem& s, int l, int gw, int W) {
  unsigned w3[RPK];
  ld_normw(p.ln3 + l * H, w3);  // issued with residual_add's loads
  residual_add(p, s, p.ln2 + l * H);
  rmsnorm_pack_pre(s.xs, w3, s.vecb, s);
  __syncthreads();
  constexpr int CPR = H / 32, RMAX = PART_CAP / CPR / 2;
  int lane = threadIdx.x & 63, wid = threadIdx.x >> 6;
  int r0 = (int)(((long)blockIdx.x * INTER) / gridDim.x);
  int r1 = (int)(((long)(blockIdx.x + 1) * INTER) / gridDim.x);
  for (int a = r0; a < r1; a += RMAX) {
    int n = min(RMAX, r1 - a);
    w4_pass<CPR, NPTX(13, 7, 9), true>(2 * n, [&](int j, const uint8_t*& w, float& sc) {
      int r = a + (j >> 1);
      size_t off = ((size_t)l * INTER + r) * (H / 2);
      if (j & 1) { w = p.wu + off; sc = p.su[l * INTER + r]; }
      else { w = p.wg + off; sc = p.sg[l * INTER + r]; }
    }, s.vecb, s.part);
    for (int j = wid; j < n; j += NW) {
      float g = part_row<CPR>(s.part, 2 * j, lane);
      float u = part_row<CPR>(s.part, 2 * j + 1, lane);
      if (lane == 0) sst(p.hbuf + a + j, bf(bf(gelu_tanh(bf(g))) * bf(u)));
    }
    __syncthreads();
  }
}

__device__ void phase_down(const Params& p, Smem& s, int l, int gw, int W) {
  pack_vec<INTER>(p.hbuf, s.vecb);
  __syncthreads();
  constexpr int CPR = INTER / 32, RMAX = PART_CAP / CPR;
  int lane = threadIdx.x & 63, wid = threadIdx.x >> 6;
  int r0 = (int)(((long)blockIdx.x * H) / gridDim.x);
  int r1 = (int)(((long)(blockIdx.x + 1) * H) / gridDim.x);
  for (int a = r0; a < r1; a += RMAX) {
    int n = min(RMAX, r1 - a);
    w4_pass<CPR, NPTX(7, 4, 5), true>(n, [&](int j, const uint8_t*& w, float& sc) {
      w = p.wd + ((size_t)l * H + a + j) * (INTER / 2); sc = p.sd[l * H + a + j];
    }, s.vecb, s.part);
    for (int j = wid; j < n; j += NW) {
      float acc = part_row<CPR>(s.part, j, lane);
      if (lane == 0) sst(p.obuf + a + j, bf(acc));
    }
    __syncthreads();
  }
}

// final residual + final norm + LM head over the bf16 embedding, per-block argmax
__device__ void phase_lmhead(const Params& p, Smem& s, int gw, int W) {
  residual_add(p, s, p.ln4 + (LAYERS - 1) * H);
  rmsnorm_pack(s.xs, p.fnorm, s.vecb, s);
  __syncthreads();
  int lane = threadIdx.x & 63, wid = threadIdx.x >> 6;
  constexpr int CPL = H / 8 / 64;  // 16-byte chunks per lane per row (5)
  constexpr int U = 4;             // rows in flight per wave
  uint4 xr[CPL];
#pragma unroll
  for (int i = 0; i < CPL; ++i) xr[i] = reinterpret_cast<const uint4*>(s.vecb)[lane + 64 * i];
  float best = -INFINITY; int bi = 0x7fffffff;
#define LMH_LOAD(q, r0)                                                         \
  _Pragma("unroll") for (int u = 0; u < U; ++u) {                               \
    int rr = min((r0) + u * W, VOCAB - 1);                                      \
    const uint4* row = reinterpret_cast<const uint4*>(p.embed + (size_t)rr * H); \
    _Pragma("unroll") for (int i = 0; i < CPL; ++i) q[u][i] = ld_stream(row + lane + 64 * i); \
  }
#define LMH_COMPUTE(q, r0)                                                      \
  _Pragma("unroll") for (int u = 0; u < U; ++u) {                               \
    float acc = 0.f;                                                            \
    _Pragma("unroll") for (int i = 0; i < CPL; ++i) {                           \
      acc = dot2bf(q[u][i].x, xr[i].x, acc);                                    \
      acc = dot2bf(q[u][i].y, xr[i].y, acc);                                    \
      acc = dot2bf(q[u][i].z, xr[i].z, acc);                                    \
      acc = dot2bf(q[u][i].w, xr[i].w, acc);                                    \
    }                                                                           \
    acc = bf(wave_sum(acc));                                                    \
    int rr = (r0) + u * W;                                                      \
    if (rr < VOCAB) {                                                           \
      if (lane == 0) p.logits[rr] = acc;                                        \
      if (acc > best) { best = acc; bi = rr; } /* rows increase: first index wins ties */ \
    }                                                                           \
  }
#if LMH_DBUF
  // Double-buffered: the next U rows' loads are in flight while the current U
  // rows are reduced.  Rows past VOCAB are clamped loads, never stored.
  {
    uint4 qa[U][CPL], qb[U][CPL];
    LMH_LOAD(qa, gw);
    for (int r = gw; r < VOCAB; r += 2 * U * W) {
      LMH_LOAD(qb, r + U * W);
      LMH_COMPUTE(qa, r);
      LMH_LOAD(qa, r + 2 * U * W);
      LMH_COMPUTE(qb, r + U * W);
    }
  }
#else
  for (int r = gw; r < VOCAB; r += U * W) {
    uint4 q[U][CPL];
    LMH_LOAD(q, r);
    LMH_COMPUTE(q, r);
  }
#endif
#undef LMH_LOAD
#undef LMH_COMPUTE
  if (lane == 0) { s.red[wid] = best; s.redi[wid] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = s.red[0]; int bix = s.redi[0];
    for (int i = 1; i < NW; ++i)
      if (s.red[i] > bv || (s.red[i] == bv && s.redi[i] < bix)) { bv = s.red[i]; bix = s.redi[i]; }
#if LMH_ATOMIC_ARGMAX
    // Fold into one 64-bit key: high = order-preserving float bits (-0.0 folded
    // to +0.0, so equal values tie), low = ~index (smaller index wins ties).
    // bv is never NaN (only replaced on a strict >).  The last block to arrive
    // reads the max and resets the slot and the counter for the next launch.
    unsigned u = __float_as_uint(bv + 0.0f);
    unsigned ku = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    unsigned long long key = ((unsigned long long)ku << 32) | (unsigned)(~(unsigned)bix);
    unsigned long long* slot = reinterpret_cast<unsigned long long*>(p.bar + 2);
    unsigned* cnt = p.bar + 4;
    unsigned long long prev = __hip_atomic_fetch_max(slot, key, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    asm volatile("" :: "v"(prev));
    VM_DRAIN();
    unsigned arrived = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (arrived == gridDim.x - 1) {
      unsigned long long fin = __hip_atomic_exchange(slot, 0ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      sst(cnt, 0u);
      *p.next_token = (int64_t)(~(unsigned)fin);
    }
#else
    sst(p.bestv + blockIdx.x, bv); sst(p.besti + blockIdx.x, bix);
#endif
  }
}

#if !LMH_ATOMIC_ARGMAX
__device__ void phase_argmax(const Params& p, Smem& s) {
  if (blockIdx.x != 0) return;
  if (threadIdx.x == 0) {
    float bv = -INFINITY; int bix = 0x7fffffff;
    for (int i = 0; i < (int)gridDim.x; ++i) {
      float v = sld(p.bestv + i); int ix = sld(p.besti + i);
      if (v > bv || (v == bv && ix < bix)) { bv = v; bix = ix; }
    }
    *p.next_token = (int64_t)bix;
  }
}
#endif

// ---------------------------------------------------------------- kernel
// One block per CU by design: fewer grid-barrier participants is faster (256 vs 512
// blocks), and one wave per SIMD lets the compiler use the whole register file.
__global__ void __launch_bounds__(NT, 1) __attribute__((amdgpu_waves_per_eu(NT / 256, NT / 256))) gemma_step(Params p) {
  __shared__ Smem s;
  int W = gridDim.x * NW;
  int gw = blockIdx.x * NW + (threadIdx.x >> 6);
  phase_embed(p, s);
  for (int l = 0; l < LAYERS; ++l) {
    if (l > 0) residual_add(p, s, p.ln4 + (l - 1) * H);
    phase_qkv(p, s, l, gw, W);
    phase_attention(p, s, l);
    grid_barrier(p.bar);
    phase_oproj(p, s, l, gw, W);
    grid_barrier(p.bar);
    phase_gateup(p, s, l, gw, W);
    grid_barrier(p.bar);
    phase_down(p, s, l, gw, W);
    grid_barrier(p.bar);
  }
  // Every group-counter wait of this step (last: layer LAYERS-1 attention) and
  // every counter add (qkv, before the waits it satisfies) is behind the grid
  // barriers above; nothing touches the counters again in this launch: rearm
  // them for the next launch.
  if (blockIdx.x == 0 && threadIdx.x < KVH) sst(grp_cnt(p.bar, threadIdx.x), 0u);
  phase_lmhead(p, s, gw, W);
#if !LMH_ATOMIC_ARGMAX
  grid_barrier(p.bar);
  phase_argmax(p, s);
#endif
}

// ---------------------------------------------------------------- host
static int g_grid = 0;

int grid_size() {
  if (g_grid) return g_grid;
  int dev; hipGetDevice(&dev);
  hipDeviceProp_t prop; hipGetDeviceProperties(&prop, dev);
  int occ = 0;
  hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, gemma_step, NT, 0);
  TORCH_CHECK(occ >= 1, "gemma_step does not fit on a CU");
  g_grid = prop.multiProcessorCount;  // one block per CU, deliberately
  return g_grid;
}

#define PTR(T, t) reinterpret_cast<T>(t.data_ptr())

void step(std::vector<torch::Tensor> in, std::vector<torch::Tensor> out,
          std::vector<torch::Tensor> scratch) {
  Params p;
  int i = 0;
  p.token = PTR(const int64_t*, in[i++]);
  p.embed = PTR(const bf16_t*, in[i++]);
  p.ln1 = PTR(const bf16_t*, in[i++]); p.ln2 = PTR(const bf16_t*, in[i++]);
  p.ln3 = PTR(const bf16_t*, in[i++]); p.ln4 = PTR(const bf16_t*, in[i++]);
  p.qn = PTR(const bf16_t*, in[i++]); p.kn = PTR(const bf16_t*, in[i++]);
  p.fnorm = PTR(const bf16_t*, in[i++]);
  p.wq = PTR(const uint8_t*, in[i++]); p.wk = PTR(const uint8_t*, in[i++]);
  p.wv = PTR(const uint8_t*, in[i++]); p.wo = PTR(const uint8_t*, in[i++]);
  p.wg = PTR(const uint8_t*, in[i++]); p.wu = PTR(const uint8_t*, in[i++]);
  p.wd = PTR(const uint8_t*, in[i++]);
  p.sq = PTR(const float*, in[i++]); p.sk = PTR(const float*, in[i++]);
  p.sv = PTR(const float*, in[i++]); p.so = PTR(const float*, in[i++]);
  p.sg = PTR(const float*, in[i++]); p.su = PTR(const float*, in[i++]);
  p.sd = PTR(const float*, in[i++]);
  p.kcache = PTR(const bf16_t*, in[i++]); p.vcache = PTR(const bf16_t*, in[i++]);
  p.logits = PTR(float*, out[0]);
  p.next_token = PTR(int64_t*, out[1]);
  p.kw = PTR(bf16_t*, out[2]);
  p.vw = PTR(bf16_t*, out[3]);
  float* f = PTR(float*, scratch[0]);
  p.qkv = f; f += QKV_ROWS;
  p.attn = f; f += QDIM;
  p.hbuf = f; f += INTER;
  p.obuf = f; f += H;
  p.bestv = f; f += 1024;
  p.besti = reinterpret_cast<int*>(f);
  p.bar = PTR(unsigned*, scratch[1]);
  int grid = grid_size();
  TORCH_CHECK(grid <= 1024, "grid too large");
  TORCH_CHECK(grid >= 8 && (grid & (grid - 1)) == 0, "grid barrier needs a power-of-two grid >= 8");
  hipStream_t stream = at::hip::getCurrentHIPStream();
  void* args[] = {&p};
  hipError_t err = hipLaunchCooperativeKernel((const void*)gemma_step, dim3(grid), dim3(NT), args, 0, stream);
  TORCH_CHECK(err == hipSuccess, "launch failed: ", hipGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("step", &step);
  m.def("grid_size", &grid_size);
}
