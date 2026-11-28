// One persistent megakernel for a google/gemma-3-4b-it W4A16 decode step.
//
// Grid: every SM, (blocks that fit per SM), launched cooperatively so all
// blocks are co-resident.  Phases are separated by a generation-based grid
// barrier that needs no reset between calls.
//
// Per layer:
//   phase_qkv   : residual add of previous FFN output (or embedding), ln1
//                 RMSNorm (each block recomputes it), QKV int4 GEMV over all warps
//   phase_attn  : q/k RMSNorm + RoPE, k_write/v_write, attention over the
//                 128 cached tokens + the new one (32 blocks: KV head x dim slice)
//   phase_oproj : O-projection GEMV on the 116 non-attention blocks, from
//                 bf16 rows they unpacked into dynamic smem during attention
//   phase_mlp   : residual add of post-attn-normed O output, ln3 RMSNorm,
//                 each block: gate/up int4 GEMV + GeLU-tanh product for its
//                 own slice of h, then the split-K down partials of that
//                 slice, fp32-red-added into a raw-sum buffer (no barrier
//                 between gateup and down; the consumer applies the scale)
// Then:
//   phase_lmhead: residual add, final norm, BF16 LM head GEMV over all warps,
//                 per-block argmax
//   phase_argmax: block 0 reduces the per-block argmax.
//
// Activations are kept as BF16-rounded floats wherever the reference rounds
// to BF16.  GEMVs accumulate in FP32 and apply the per-row scale at the end.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

typedef __nv_bfloat16 bf16;

constexpr int H = 2560;
constexpr int NQH = 8;
constexpr int NKVH = 4;
constexpr int HD = 256;
constexpr int QD = NQH * HD;    // 2048
constexpr int KD = NKVH * HD;   // 1024
constexpr int INTER = 10240;
constexpr int VOCAB = 262144;
constexpr int CTX = 128;
constexpr int NL = 34;
constexpr int NT = 512;
constexpr int NW = NT / 32;
constexpr float EPS = 1e-6f;

struct Params {
  const int64_t* token;
  const bf16* embed;
  const bf16* ln1; const bf16* ln2; const bf16* ln3; const bf16* ln4;
  const bf16* qn; const bf16* kn; const bf16* fnorm;
  const uint8_t* wq; const float* wq_s;
  const uint8_t* wk; const float* wk_s;
  const uint8_t* wv; const float* wv_s;
  const uint8_t* wo; const float* wo_s;
  const uint8_t* wg; const float* wg_s;
  const uint8_t* wu; const float* wu_s;
  const uint8_t* wd; const float* wd_s;
  const bf16* kcache; const bf16* vcache;
  float* logits; int64_t* next_token; bf16* k_write; bf16* v_write;
  float* scratch; unsigned* bar;
};

// scratch layout (floats)
constexpr int S_XA = 0;
constexpr int S_XB = S_XA + H;
constexpr int S_QKV = S_XB + H;
constexpr int S_ATTN = S_QKV + QD + 2 * KD;
constexpr int S_O = S_ATTN + QD;
constexpr int S_HB = S_O + H;
constexpr int S_D = S_HB + INTER;
constexpr int S_BESTV = S_D + 2 * H;   // S_D: two raw down-sum buffers (layer parity)
static_assert(S_D % 4 == 0, "S_D must be 16-byte aligned for v4 red");
constexpr int S_BESTI = S_BESTV + 1024;
constexpr int S_TOTAL = S_BESTI + 1024;

struct __align__(16) Smem {
  float xs[INTER];      // permuted GEMV input vector (also attention scratch)
  float red[64];
  float bv[NW];
  int bi[NW];
};

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ float rb(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float ldf(const float* p) { return __ldcg(p); }

__device__ __forceinline__ uint4 ld_stream(const void* p) {
  uint4 r;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

// Same load, but volatile: kept in program order relative to the volatile
// acquire spin of a wait, so it is issued before the wait instead of being
// sunk to its first use after it.
__device__ __forceinline__ uint4 ld_stream_v(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ float ld_bf16_v(const bf16* p) {
  unsigned short r;
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(r) : "l"(p));
  return __uint_as_float((unsigned)r << 16);
}
__device__ __forceinline__ float ld_f32_v(const float* p) {
  float r;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ float2 ld_f2_v(const float2* p) {
  float2 r;
  asm volatile("ld.global.nc.v2.f32 {%0,%1}, [%2];" : "=f"(r.x), "=f"(r.y) : "l"(p));
  return r;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ float block_sum(float v, float* red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float t = lane < NW ? red[lane] : 0.f;
    t = warp_sum(t);
    if (lane == 0) red[NW] = t;
  }
  __syncthreads();
  return red[NW];
}

// Grid barrier on one monotonic 64-bit arrival counter (bar[0..1]).
// Every launch adds exactly NBAR * gridDim.x arrivals, and launches on a
// stream are ordered, so at each launch start the counter is a multiple of
// NBAR * gridDim.x: a block rounds the value it reads at start down to that
// multiple (no block of this launch can have completed all its arrivals
// before every block has read it). Barrier k of the launch completes when the
// counter reaches base + (k + 1) * gridDim.x. Per block: one release-add
// (cumulative over the block's writes, which the __syncthreads orders before
// it) and an acquire spin; no reset, no last-arriver chain. (A separate
// last-arriver flag line and a per-block slot array were both slower here.)
// Neither the qkv->attn boundary (see qkv_arrive), nor the attn->oproj one
// (see attn_arrive), nor gateup->down (phase_mlp) is a grid barrier: per
// layer attn+oproj and mlp end in one, plus the lmhead one.
constexpr int NBAR = NL * 2 + 1;

__device__ __forceinline__ unsigned long long ld_acquire64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ unsigned long long grid_sync_base(unsigned* bar) {
  __shared__ unsigned long long base_s;
  if (threadIdx.x == 0) {
    const unsigned long long c = ld_acquire64(reinterpret_cast<const unsigned long long*>(bar));
    const unsigned long long per = (unsigned long long)NBAR * gridDim.x;
    base_s = c - c % per;
  }
  __syncthreads();
  return base_s;
}

// target: in = previous target, out = this barrier's target.
__device__ __forceinline__ void grid_arrive(unsigned* bar, unsigned long long& target) {
  target += gridDim.x;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long* cnt = reinterpret_cast<unsigned long long*>(bar);
    asm volatile("red.release.gpu.global.add.u64 [%0], %1;" :: "l"(cnt), "l"(1ull) : "memory");
  }
}
// Wait for a barrier this block already arrived at (target from grid_arrive).
__device__ __forceinline__ void grid_wait(unsigned* bar, unsigned long long target) {
  if (threadIdx.x == 0) {
    const unsigned long long* cnt = reinterpret_cast<const unsigned long long*>(bar);
    while (ld_acquire64(cnt) < target) { }
  }
  __syncthreads();
}
__device__ __forceinline__ void grid_sync(unsigned* bar, unsigned long long& target) {
  grid_arrive(bar, target);
  grid_wait(bar, target);
}

// Permuted smem layouts so lane l of a warp reads 16 contiguous bytes at
// consecutive addresses (bank-conflict free).
// int4 rows: one uint4 = 32 columns; chunk k (0..7) = 4 columns.
__device__ __forceinline__ int perm32(int c) {
  int u = c >> 5;
  return ((((u >> 5) << 3) + ((c & 31) >> 2)) << 7) + ((u & 31) << 2) + (c & 3);
}
// bf16 rows: one uint4 = 8 columns; chunk k (0..1) = 4 columns.
__device__ __forceinline__ int perm8(int c) {
  int u = c >> 3;
  return ((((u >> 5) << 1) + ((c & 7) >> 2)) << 7) + ((u & 31) << 2) + (c & 3);
}

// x scaled for the magic-number unpack in dot_int4: column c is stored as
// x * 16^-(c & 3) (exact: power-of-two scaling).
__device__ __forceinline__ float int4_xscale(int c, float x) {
  return x * __uint_as_float((127u - 4u * (unsigned)(c & 3)) << 23);
}

// Magic-number unpack: 0x4B000000 | (nibble << 4j) is the float
// 2^23 + 16^j*q exactly, so adding -(2^23 + 8*16^j) gives 16^j*(q-8)
// exactly; xs holds x * 16^-j (exact power-of-two scaling), so each product
// equals (q-8)*x.  Packed fp32 (FADD2/FFMA2): p.x sums even columns, p.y odd.
__device__ __forceinline__ float2 int4_fma4(float2 p, unsigned s, float4 xv) {
  const float2 c01 = make_float2(-8388616.f, -8388736.f);
  const float2 c23 = make_float2(-8390656.f, -8421376.f);
  const float2 m01 = make_float2(__uint_as_float((s & 0x000Fu) | 0x4B000000u),
                                 __uint_as_float((s & 0x00F0u) | 0x4B000000u));
  const float2 m23 = make_float2(__uint_as_float((s & 0x0F00u) | 0x4B000000u),
                                 __uint_as_float((s & 0xF000u) | 0x4B000000u));
  p = __ffma2_rn(__fadd2_rn(m01, c01), make_float2(xv.x, xv.y), p);
  p = __ffma2_rn(__fadd2_rn(m23, c23), make_float2(xv.z, xv.w), p);
  return p;
}

// int4_fma4 with the magic 0x4B000000 in a register mg (set once per phase
// by mg_magic) and the nibble mask as the LOP3 immediate: the same bits
// (s & mask) | 0x4B000000 and the same FADD2/FFMA2 sequence, but ptxas no
// longer rematerializes a mask register before every LOP3 (phase_mlp).
__device__ __forceinline__ unsigned mg_magic() {
  unsigned mg;
  asm volatile("mov.b32 %0, 0x4B000000;" : "=r"(mg));
  return mg;
}
template <unsigned MASK>
__device__ __forceinline__ unsigned lop3_mask_or(unsigned s, unsigned mg) {
  unsigned r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(s), "n"(MASK), "r"(mg));   // (s & MASK) | mg
  return r;
}
__device__ __forceinline__ float2 int4_fma4m(float2 p, unsigned s, float4 xv, unsigned mg) {
  const float2 c01 = make_float2(-8388616.f, -8388736.f);
  const float2 c23 = make_float2(-8390656.f, -8421376.f);
  const float2 m01 = make_float2(__uint_as_float(lop3_mask_or<0x000Fu>(s, mg)),
                                 __uint_as_float(lop3_mask_or<0x00F0u>(s, mg)));
  const float2 m23 = make_float2(__uint_as_float(lop3_mask_or<0x0F00u>(s, mg)),
                                 __uint_as_float(lop3_mask_or<0xF000u>(s, mg)));
  p = __ffma2_rn(__fadd2_rn(m01, c01), make_float2(xv.x, xv.y), p);
  p = __ffma2_rn(__fadd2_rn(m23, c23), make_float2(xv.z, xv.w), p);
  return p;
}

// acc[r] += w[r][i] . x for the lane's uint4 i0+i (i < NU, only where the
// column index (i0+i)*32+lane < NUR0 + i0*32, i.e. inside the row).
template <int NU, int NUR0, int R>
__device__ __forceinline__ void int4_mac(const uint4 (&w)[R][NU], const float* xs, int i0, float2* acc) {
  const int lane = threadIdx.x & 31;
  const float4* xs4 = reinterpret_cast<const float4*>(xs);
  const unsigned mg = mg_magic();   // magic 0x4B000000, one live register (int4_fma4m)
#pragma unroll
  for (int i = 0; i < NU; ++i) {
    if (NUR0 >= (i + 1) * 32 || i * 32 + lane < NUR0) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float4 xv = xs4[((i0 + i) * 8 + k) * 32 + lane];
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const unsigned word = (k >> 1) == 0 ? w[r][i].x : (k >> 1) == 1 ? w[r][i].y
                              : (k >> 1) == 2 ? w[r][i].z : w[r][i].w;
          acc[r] = int4_fma4m(acc[r], word >> ((k & 1) * 16), xv, mg);
        }
      }
    }
  }
}

// R row dot products of int4 rows (K columns) with xs (perm32 layout,
// values pre-scaled by int4_xscale).
// Returns raw sums of (q-8)*x; all lanes get the result.
template <int K, int R>
__device__ __forceinline__ void dot_int4(const uint8_t* const* rows, const float* xs, float* out) {
  constexpr int NUR = K / 32;
  constexpr int NU = (NUR + 31) / 32;
  const int lane = threadIdx.x & 31;
  uint4 w[R][NU];
#pragma unroll
  for (int i = 0; i < NU; ++i) {
    const int u = i * 32 + lane;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (NUR % 32 == 0 || u < NUR) w[r][i] = ld_stream(rows[r] + (size_t)u * 16);
      else w[r][i] = make_uint4(0, 0, 0, 0);
    }
  }
  float2 acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = make_float2(0.f, 0.f);
  int4_mac<NU, NUR, R>(w, xs, 0, acc);
#pragma unroll
  for (int r = 0; r < R; ++r) out[r] = warp_sum(acc[r].x + acc[r].y);
}

// Row stream over a warp's rows gw, gw+W, ... of an N-row int4 GEMV,
// software-pipelined: the loads of the next stage (NUS uint4 per lane per
// row) are in flight while the current stage is computed.  Each row of NUR
// uint4 is S stages; after the last stage emit(row, sums[R]) runs with the
// warp-reduced sums (all lanes).
template <int NUR, int S, int R, typename RowPtr, typename ScalePtr, typename Emit>
__device__ __forceinline__ void int4_rows_pipelined(int N, RowPtr rowptr, ScalePtr scaleptr,
                                                    const float* xs, Emit emit) {
  constexpr int NUS = (NUR + 32 * S - 1) / (32 * S);
  const int lane = threadIdx.x & 31;
  const int gw = (threadIdx.x >> 5) * gridDim.x + blockIdx.x;  // warp-major
  const int W = gridDim.x * NW;
  if (gw >= N) return;
  const int T = ((N - 1 - gw) / W + 1) * S;
  uint4 wa[R][NUS], wb[R][NUS];
  float sa = 0.f, sb = 0.f;  // lane r < R: scale of row r, loaded with the weights
  auto load = [&](uint4 (&w)[R][NUS], float& sv, int t) {
    const int row = gw + (t / S) * W, s = t % S;
    if (s == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r) if (lane == r) sv = *scaleptr(row, r);
    }
#pragma unroll
    for (int i = 0; i < NUS; ++i) {
      const int u = (s * NUS + i) * 32 + lane;
#pragma unroll
      for (int r = 0; r < R; ++r)
        w[r][i] = (NUR % (32 * S * NUS) == 0 || u < NUR) ? ld_stream(rowptr(row, r) + (size_t)u * 16)
                                                         : make_uint4(0, 0, 0, 0);
    }
  };
  float2 acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = make_float2(0.f, 0.f);
  load(wa, sa, 0);
  for (int t = 0; t < T; ++t) {
    if (t + 1 < T) load(wb, sb, t + 1);
    const int s = t % S;
    static_assert(S == 1 || NUR % (32 * S * NUS) == 0, "stages must tile the row");
    int4_mac<NUS, (S == 1 ? NUR : NUS * 32), R>(wa, xs, s * NUS, acc);
    if (s == S - 1) {
      float sums[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        sums[r] = warp_sum(acc[r].x + acc[r].y);
        acc[r] = make_float2(0.f, 0.f);
      }
      emit(gw + (t / S) * W, sums, sa);
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int i = 0; i < NUS; ++i) wa[r][i] = wb[r][i];
    if (t % S == S - 1) sa = sb;
  }
}

// R row dot products of bf16 rows of length H with xs (perm8 layout).
template <int R>
__device__ __forceinline__ void dot_bf16_h(const bf16* const* rows, const float* xs, float* out) {
  constexpr int NU = H / 8 / 32;  // 10
  const int lane = threadIdx.x & 31;
  uint4 w[R][NU];
#pragma unroll
  for (int i = 0; i < NU; ++i)
#pragma unroll
    for (int r = 0; r < R; ++r) w[r][i] = ld_stream(rows[r] + (size_t)(i * 32 + lane) * 8);
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  const float4* xs4 = reinterpret_cast<const float4*>(xs);
#pragma unroll
  for (int i = 0; i < NU; ++i) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const float4 xv = xs4[(i * 2 + k) * 32 + lane];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const unsigned a = k ? w[r][i].z : w[r][i].x;
        const unsigned b = k ? w[r][i].w : w[r][i].y;
        acc[r] += __uint_as_float(a << 16) * xv.x;
        acc[r] += __uint_as_float(a & 0xffff0000u) * xv.y;
        acc[r] += __uint_as_float(b << 16) * xv.z;
        acc[r] += __uint_as_float(b & 0xffff0000u) * xv.w;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) out[r] = warp_sum(acc[r]);
}

constexpr int PER = H / NT;  // 5 elements of the hidden vector per thread

// v = bf16(xin + bf16(rms(delta) * (1 + w)))
// EARLY (phase_qkv): xin, w and dscale are loaded before the block reduction,
// so their latency overlaps it (same values, same arithmetic).
// dscale != nullptr: delta holds raw sums, delta[i] = bf16(raw[i] * dscale[i]).
template <bool EARLY = false>
__device__ void residual_add(const float* xin, const float* delta, const bf16* w, float* v, float* red,
                             const float* dscale = nullptr) {
  float dv[PER], xe[PER], we[PER];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int i = threadIdx.x + j * NT;
    dv[j] = dscale ? rb(ldf(delta + i) * dscale[i]) : ldf(delta + i);
    if (EARLY) {
      xe[j] = ldf(xin + i);
      we[j] = ld_bf16_v(w + i);
    }
  }
#pragma unroll
  for (int j = 0; j < PER; ++j) ss += dv[j] * dv[j];
  ss = block_sum(ss, red);
  const float r = rsqrtf(ss / H + EPS);
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int i = threadIdx.x + j * NT;
    const float xi = EARLY ? xe[j] : ldf(xin + i);
    const float wi = EARLY ? we[j] : bf(w[i]);
    v[j] = rb(xi + rb(dv[j] * r * (1.f + wi)));
  }
}

// xs[perm(i)] = bf16(rms(v) * (1 + w))
// EARLY (phase_qkv): w is loaded before the block reduction.
template <bool LM, bool EARLY = false>
__device__ void rms_to_smem(const float* v, const bf16* w, float* xs, float* red) {
  float we[PER];
  if (EARLY)
#pragma unroll
    for (int j = 0; j < PER; ++j) we[j] = ld_bf16_v(w + threadIdx.x + j * NT);
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) ss += v[j] * v[j];
  ss = block_sum(ss, red);
  const float r = rsqrtf(ss / H + EPS);
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int i = threadIdx.x + j * NT;
    const float y = rb(v[j] * r * (1.f + (EARLY ? we[j] : bf(w[i]))));
    if (LM) xs[perm8(i)] = y;
    else xs[perm32(i)] = int4_xscale(i, y);
  }
  __syncthreads();
}

// ------------------------------------------------- qkv -> attn producer map
// phase_qkv computes NB items of R rows of [q | k | v]; global warp
// gw = warp * gridDim.x + block (warp-major) runs items gw, gw + W, ...
// (W = gridDim.x * NW). The attention blocks of KV head h
// need q rows [GQ*HD*h, +GQ*HD), k rows QD + [HD*h, +HD), v rows QD + KD +
// [HD*h, +HD). Instead of a grid barrier after phase_qkv, every block that
// produced a row of KV head h release-adds 1 to that head's counter QCNT(h),
// and the attention blocks of head h wait for qkv_nprod(h) arrivals per
// layer. qkv_kvh_mask is the one place that knows the qkv row distribution:
// if phase_qkv's distribution changes, change it here too.
constexpr int QKV_R = 2;
constexpr int QKV_NB = (QD + 2 * KD) / QKV_R;
__device__ __forceinline__ int qkv_row_kvh(int row) {
  return row < QD ? row / (NQH / NKVH * HD) : row < QD + KD ? (row - QD) / HD : (row - QD - KD) / HD;
}
// Bit h set: block `blk` computes at least one row KV head h needs.
__device__ unsigned qkv_kvh_mask(int blk) {
  unsigned m = 0;
  const int W = gridDim.x * NW;
  for (int w = 0; w < NW; ++w)
    for (int b = w * (int)gridDim.x + blk; b < QKV_NB; b += W)   // phase_qkv's gw
      for (int r = 0; r < QKV_R; ++r) m |= 1u << qkv_row_kvh(b * QKV_R + r);
  return m;
}
// Counters: 64-bit, each on its own 128 B line of bar.
__device__ __forceinline__ unsigned long long* qcnt(unsigned* bar, int h) {
  return reinterpret_cast<unsigned long long*>(bar + 64 + 32 * h);
}
struct QkvSync {
  unsigned long long base[NKVH];   // this launch's base of each counter
  unsigned nprod[NKVH];            // qkv_nprod(h): producer blocks of head h
  unsigned mask;                   // this block's qkv_kvh_mask
};
// Every launch adds exactly NL * nprod(h) arrivals to QCNT(h). A block reads
// the counters at kernel start, before its first arrival anywhere; at most
// layer 0's nprod(h) arrivals of this launch can precede that read (layer 1's
// need the layer-0 attn+oproj->mlp grid barrier, which needs this block),
// so rounding down to a multiple of NL * nprod(h) gives this launch's base.
__device__ void qkv_sync_init(unsigned* bar, QkvSync& q) {
  if (threadIdx.x < NKVH) q.nprod[threadIdx.x] = 0;
  __syncthreads();
  for (int b = threadIdx.x; b < (int)gridDim.x; b += NT) {
    const unsigned m = qkv_kvh_mask(b);
    if (b == (int)blockIdx.x) q.mask = m;
    for (int h = 0; h < NKVH; ++h)
      if ((m >> h) & 1u) atomicAdd(&q.nprod[h], 1u);
  }
  __syncthreads();
  if (threadIdx.x < NKVH) {
    const unsigned long long c = ld_acquire64(qcnt(bar, threadIdx.x));
    const unsigned long long per = (unsigned long long)NL * q.nprod[threadIdx.x];
    q.base[threadIdx.x] = per ? c - c % per : c;
  }
  __syncthreads();
}
__device__ __forceinline__ void qkv_arrive(unsigned* bar, const QkvSync& q) {
  __syncthreads();
  if (threadIdx.x < NKVH && ((q.mask >> threadIdx.x) & 1u))
    asm volatile("red.release.gpu.global.add.u64 [%0], %1;" :: "l"(qcnt(bar, threadIdx.x)), "l"(1ull) : "memory");
}
// Wait (whole block) until layer l's q/k/v rows of KV head h are written.
__device__ __forceinline__ void qkv_wait(unsigned* bar, const QkvSync& q, int h, int l) {
  if (threadIdx.x == 0) {
    const unsigned long long target = q.base[h] + (unsigned long long)(l + 1) * q.nprod[h];
    while (ld_acquire64(qcnt(bar, h)) < target) { }
  }
  __syncthreads();
}

// --------------------------------------------------------------- phases
// Item b of phase_qkv: rows [b*R, +R) of [q | k | v] (same split as
// qkv_row_kvh) and their scales.
__device__ __forceinline__ void qkv_item(const Params& p, int l, int b, const uint8_t** rows,
                                         const float** scale) {
  const int row = b * QKV_R;
  const uint8_t* base; const float* sp; int r0, n;
  if (row < QD) { base = p.wq; sp = p.wq_s; r0 = row; n = QD; }
  else if (row < QD + KD) { base = p.wk; sp = p.wk_s; r0 = row - QD; n = KD; }
  else { base = p.wv; sp = p.wv_s; r0 = row - QD - KD; n = KD; }
#pragma unroll
  for (int r = 0; r < QKV_R; ++r) rows[r] = base + ((size_t)l * n + r0 + r) * (H / 2);
  *scale = sp + (size_t)l * n + r0;
}

// Volatile L2 (.cg) float load: kept in program order (see ld_stream_v).
__device__ __forceinline__ float ld_cg_v(const float* p) {
  float r;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
  return r;
}

// L2-prefetch the qkv prologue's input-independent operands of layer l + 1
// (wd_s[l] as dscale, ln4[l], and ln1[l + 1], or fnorm after the last layer:
// the lmhead prologue) while this block waits at the mlp->qkv grid barrier.
// Nobody else reads these lines, so without this they are DRAM first touches
// on the prologue's critical path. Warp 1 issues them (thread 0 spins).
constexpr int PF_WD = H * 4 / 128, PF_LN = H * 2 / 128;   // 128 B lines
__device__ __noinline__ void qkv_prefetch(const Params& p, int l) {
  const int t = (int)threadIdx.x - 32;
  if (t < 0 || t >= 2) return;
  const int k = (int)blockIdx.x + t * (int)gridDim.x;
  const char* a;
  if (k < PF_WD) a = reinterpret_cast<const char*>(p.wd_s + (size_t)l * H) + k * 128;
  else if (k < PF_WD + PF_LN) a = reinterpret_cast<const char*>(p.ln4 + (size_t)l * H) + (k - PF_WD) * 128;
  else if (k < PF_WD + 2 * PF_LN) {
    const bf16* w = l + 1 < NL ? p.ln1 + (size_t)(l + 1) * H : p.fnorm;
    a = reinterpret_cast<const char*>(w) + (k - PF_WD - PF_LN) * 128;
  } else return;
  asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
}

// qkv-local block sum with one __syncthreads: every warp reduces the NW
// warp partials itself, with the same operands in the same order as
// block_sum's warp 0 (an xor butterfly leaves identical bits in every
// lane), so the result is bitwise block_sum's. No leading sync: phase_qkv's
// two calls use disjoint slots (red[0..NW) and red[QKV_RED2..+NW)), and
// every earlier reader of those slots is behind the grid barrier's (or
// kernel start's) trailing __syncthreads, every later writer behind
// phase_qkv's xs __syncthreads.
constexpr int QKV_RED2 = 16;
static_assert(QKV_RED2 >= NW && QKV_RED2 + NW <= 64, "Smem.red slots");
__device__ __forceinline__ float qkv_block_sum(float v, float* red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float t = lane < NW ? red[lane] : 0.f;
  return warp_sum(t);
}
// qkv-local copies of residual_add<true> and rms_to_smem<false, true> (same
// loads in the same order, same arithmetic) on qkv_block_sum.
__device__ __forceinline__ void qkv_residual_add(const float* xin, const float* delta, const bf16* w,
                                                 float* v, float* red, const float* dscale) {
  float dv[PER], xe[PER], we[PER];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int i = threadIdx.x + j * NT;
    dv[j] = rb(ldf(delta + i) * dscale[i]);
    xe[j] = ldf(xin + i);
    we[j] = ld_bf16_v(w + i);
  }
#pragma unroll
  for (int j = 0; j < PER; ++j) ss += dv[j] * dv[j];
  ss = qkv_block_sum(ss, red);
  const float r = rsqrtf(ss / H + EPS);
#pragma unroll
  for (int j = 0; j < PER; ++j) v[j] = rb(xe[j] + rb(dv[j] * r * (1.f + we[j])));
}
__device__ __forceinline__ void qkv_rms_to_smem(const float* v, const bf16* w, float* xs, float* red) {
  float we[PER];
#pragma unroll
  for (int j = 0; j < PER; ++j) we[j] = ld_bf16_v(w + threadIdx.x + j * NT);
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) ss += v[j] * v[j];
  ss = qkv_block_sum(ss, red);
  const float r = rsqrtf(ss / H + EPS);
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int i = threadIdx.x + j * NT;
    xs[perm32(i)] = int4_xscale(i, rb(v[j] * r * (1.f + we[j])));
  }
  __syncthreads();
}

__device__ __noinline__ void phase_qkv(const Params& p, int l, Smem& sm) {
  float* sc = p.scratch;
  const int lane = threadIdx.x & 31;
  // warp-major: consecutive items go to different blocks, so every SM
  // gets an equal share of the rows (and of the last, partial round)
  const int gw = (threadIdx.x >> 5) * gridDim.x + blockIdx.x;
  const int W = gridDim.x * NW;
  constexpr int R = QKV_R;      // qkv_kvh_mask follows this distribution
  constexpr int NB = QKV_NB;
  constexpr int NUR = H / 32;
  constexpr int NU = (NUR + 31) / 32;
  // The weights and scales of this warp's first item do not depend on the
  // prologue: issue them first (volatile, so they are not sunk below the
  // prologue's block reductions) and let their DRAM latency overlap it.
  // The item's R = 2 rows are contiguous (2 x 80 uint4): flat unit
  // f = 32*i + lane (i < QKV_NUL) covers both rows once, all lanes busy.
  static_assert(R == 2 && NUR == 80 && NU == 3, "qkv busy-lane map: 2 rows x 80 uint4");
  constexpr int NUL = R * NUR / 32;   // 5 units per lane
  uint4 w[NUL];
  float sv = 0.f;
  if (gw < NB) {
    const uint8_t* rows[R]; const float* scale;
    qkv_item(p, l, gw, rows, &scale);
#pragma unroll
    for (int i = 0; i < NUL; ++i) w[i] = ld_stream_v(rows[0] + (size_t)(32 * i + lane) * 16);
    if ((lane & 15) == 0) sv = ld_f32_v(scale + (lane >> 4));
  }

  float v[PER];
  if (l == 0) {
    const int64_t tok = *p.token;
    const bf16* e = p.embed + tok * (int64_t)H;
    const float s = rb(sqrtf((float)H));
#pragma unroll
    for (int j = 0; j < PER; ++j) v[j] = rb(bf(e[threadIdx.x + j * NT]) * s);
  } else {
    qkv_residual_add(sc + S_XB, sc + S_D + ((l - 1) & 1) * H, p.ln4 + (l - 1) * H, v, sm.red,
                     p.wd_s + (size_t)(l - 1) * H);
  }
  if (blockIdx.x == 0)
#pragma unroll
    for (int j = 0; j < PER; ++j) sc[S_XA + threadIdx.x + j * NT] = v[j];
  qkv_rms_to_smem(v, p.ln1 + l * H, sm.xs, sm.red + QKV_RED2);

  for (int b = gw; b < NB; b += W) {
    if (b != gw) {   // later items (only when NB > W): same mapping, plain loads
      const uint8_t* rows[R]; const float* scale;
      qkv_item(p, l, b, rows, &scale);
#pragma unroll
      for (int i = 0; i < NUL; ++i) w[i] = ld_stream(rows[0] + (size_t)(32 * i + lane) * 16);
      sv = (lane & 15) == 0 ? scale[lane >> 4] : 0.f;
    }
    // opaque zero: keep the 40 xs loads inside the item (hoisting them out
    // of the loop would need 160 registers)
    int z = 0;
    asm volatile("" : "+r"(z));
    const float4* xs4 = reinterpret_cast<const float4*>(sm.xs) + z;
    const bool lo = lane < 16;
    const unsigned mg = mg_magic();   // magic 0x4B000000, one live register (int4_fma4m)
    float2 a0 = make_float2(0.f, 0.f), a1 = a0, t = a0;
#pragma unroll
    for (int i = 0; i < NUL; ++i) {
      const int f = 32 * i + lane;
      const int un = i < 2 ? f : i == 2 ? (lo ? f : f - NUR) : f - NUR;   // unit within its row
      float2& pa = i < 2 ? a0 : i == 2 ? t : a1;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float4 xv = xs4[((un >> 5) * 8 + k) * 32 + (un & 31)];
        const int j = k >> 1;
        const unsigned word = j == 0 ? w[i].x : j == 1 ? w[i].y : j == 2 ? w[i].z : w[i].w;
        pa = int4_fma4m(pa, word >> ((k & 1) * 16), xv, mg);
      }
    }
    float s0 = a0.x + a0.y, s1 = a1.x + a1.y;
    const float ts = t.x + t.y;
    if (lo) s0 += ts; else s1 += ts;
    // xor 16 transpose: lanes < 16 keep row 0, lanes >= 16 keep row 1
    float v2 = (lo ? s0 : s1) + __shfl_xor_sync(0xffffffffu, lo ? s1 : s0, 16);
    v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
    v2 += __shfl_xor_sync(0xffffffffu, v2, 4);
    v2 += __shfl_xor_sync(0xffffffffu, v2, 2);
    v2 += __shfl_xor_sync(0xffffffffu, v2, 1);
    if ((lane & 15) == 0) sc[S_QKV + b * R + (lane >> 4)] = rb(v2 * sv);
  }
}

// RoPE inverse frequencies divided by pi, as double-float (hi, lo), for the
// local (theta 1e4) and global (theta 1e6) layers.  Set once by build() from
// geometry only (theta, head_dim); the position multiply happens per call.
// Global (not __constant__): a warp's 32 lanes read 32 distinct entries,
// which the constant cache would serialize; here it is one coalesced load.
__device__ float2 g_rope_inv_pi[2][HD / 2];

// Attention: 4 KV heads x ASL dim slices = 32 blocks.  Each block recomputes
// all 129 scores of both GQA query heads of its KV head (K loaded once, up
// front, shared by both heads), does the exact softmax (bf16 probs as the
// reference), then P@V over its 32-dim slice of V.  No cross-block merge.
constexpr int ASL = 8;            // dim slices per KV head
constexpr int ASD = HD / ASL;     // 32 dims per slice
constexpr int GQ = NQH / NKVH;    // 2 query heads per KV head
static_assert(GQ == 2 && ASD == 32 && CTX == 128 && NT == 512, "attn layout");

// Transpose-reduce: N values per lane summed over the lanes selected by the
// xor offsets 16..STOP; afterwards lane holds sums for N >> levels values.
template <int N>
__device__ __forceinline__ void xreduce_step(float* v, int o, bool up) {
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    const float send = up ? v[i] : v[i + N / 2];
    const float keep = up ? v[i + N / 2] : v[i];
    v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
  }
}

// O-projection rows owned by an oproj block (blocks NA.. of the grid): the
// 2560 rows are split into contiguous ranges over the gridDim.x - NA blocks.
constexpr int NA = NKVH * ASL;          // attention blocks
constexpr int OP_ROW_U2 = QD / 4;       // uint2 (4 bf16 columns) per unpacked row: 512
// Dynamic smem: OP_ROW_U2 uint2 per row for oproj_maxr() rows, then the
// rows' scales (oproj_maxr() floats).
__device__ __forceinline__ int oproj_maxr() {
  const int nob = gridDim.x - NA;
  return (H + nob - 1) / nob;
}
__device__ __forceinline__ void oproj_rows(int& r0, int& nr) {
  const int nob = gridDim.x - NA, j = blockIdx.x - NA;
  const int base = H / nob, rem = H % nob;
  r0 = j * base + min(j, rem);
  nr = base + (j < rem ? 1 : 0);
}

// Runs on the oproj blocks while the attention blocks run: load this block's
// int4 o-proj rows of layer l and unpack them to bf16 (q - 8, exact) in
// dynamic smem. Layout: row r, unit u = i*32 + lane, chunk k (4 columns) at
// uint2 index r*512 + (i*8 + k)*32 + lane, matching perm32 of xs.
__device__ __noinline__ void oproj_prefetch(const Params& p, int l, uint2* ws) {
  int r0, nr;
  oproj_rows(r0, nr);
  if (threadIdx.x < nr)
    reinterpret_cast<float*>(ws + oproj_maxr() * OP_ROW_U2)[threadIdx.x] =
        __ldg(p.wo_s + (size_t)l * H + r0 + threadIdx.x);
  const uint8_t* src = p.wo + ((size_t)l * H + r0) * (QD / 2);
  const int n = nr * (QD / 32);   // uint4 units: 64 per row
  for (int b = threadIdx.x; b < n; b += 3 * NT) {
    uint4 w[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int idx = b + j * NT;
      if (idx < n) w[j] = ld_stream(src + (size_t)idx * 16);
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int idx = b + j * NT;
      if (idx < n) {
        const int r = idx >> 6, u = idx & 63;
        uint2* dst = ws + r * OP_ROW_U2 + (u >> 5) * 256 + (u & 31);
        const unsigned words[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const unsigned s = words[k >> 1] >> ((k & 1) * 16);
          unsigned e[4];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            e[q] = __float_as_uint((float)((int)((s >> (4 * q)) & 15u) - 8)) >> 16;
          dst[k * 32] = make_uint2(e[0] | (e[1] << 16), e[2] | (e[3] << 16));
        }
      }
    }
  }
}

// attn -> oproj: only the NA attention blocks produce S_ATTN, so instead of
// a grid barrier the attention blocks release-add to a second monotonic
// counter (bar[32..33], its own 128 B line) and the oproj blocks acquire-spin
// on it; the attention blocks go straight on to the oproj->mlp barrier.
// Every launch adds exactly NL * NA arrivals; a block reads the counter at
// kernel start, before its first grid barrier arrival, so at most layer 0's
// NA arrivals of this launch precede the read, and rounds down to a multiple
// of NL * NA.
// Layer l's attention is done when it reaches base + (l + 1) * NA.
constexpr int ACNT = 32;   // offset in bar (unsigned) of the attention counter
__device__ __forceinline__ unsigned long long attn_base(unsigned* bar) {
  __shared__ unsigned long long abase_s;
  if (threadIdx.x == 0) {
    const unsigned long long c = ld_acquire64(reinterpret_cast<const unsigned long long*>(bar + ACNT));
    const unsigned long long per = (unsigned long long)NL * NA;
    abase_s = c - c % per;
  }
  __syncthreads();
  return abase_s;
}
__device__ __forceinline__ void attn_arrive(unsigned* bar) {
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long* cnt = reinterpret_cast<unsigned long long*>(bar + ACNT);
    asm volatile("red.release.gpu.global.add.u64 [%0], %1;" :: "l"(cnt), "l"(1ull) : "memory");
  }
}
__device__ __forceinline__ void attn_wait(unsigned* bar, unsigned long long target) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned long long* cnt = reinterpret_cast<const unsigned long long*>(bar + ACNT);
    while (ld_acquire64(cnt) < target) { }
  }
  __syncthreads();
}

// The attention blocks issue every load that does not depend on this
// layer's q/k/v, then wait for their KV head's qkv producers (qkv_wait).
// The other blocks do not wait: they prefetch their o-proj rows.
__device__ __noinline__ void phase_attn(const Params& p, int l, Smem& sm, uint2* ws,
                                        const QkvSync& qs) {
  if (blockIdx.x >= NA) { oproj_prefetch(p, l, ws); return; }
  float* sc = p.scratch;
  const int kvh = blockIdx.x / ASL, sl = blockIdx.x % ASL;
  const int t = threadIdx.x;
  const int lane = t & 31, warp = t >> 5;
  float* qn_s = sm.xs;          // 512: normed q, both heads
  float* kn_s = sm.xs + 512;    // 256
  float* qr = sm.xs + 768;      // 512: roped q
  float* kr = sm.xs + 1280;     // 256
  float* pr = sm.xs + 1536;     // 2 x 129 scores / probs (stride 160)
  float* vn = sm.xs + 1856;     // 32: new v of this slice
  float* red2 = sm.xs + 2048;   // 16 warps x 64

  // Issue the input-independent loads first (volatile: before the wait).
  // K: warp w holds keys 8w..8w+7, lane holds dims 8*lane..8*lane+7.
  uint4 kv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    kv[i] = ld_stream_v(p.kcache + (((size_t)l * CTX + warp * 8 + i) * NKVH + kvh) * HD + lane * 8);
  // V: thread t holds key t>>2, dims sl*32 + (t&3)*8 .. +7.
  const int vkey = t >> 2, vq = t & 3;
  const uint4 vv = ld_stream_v(p.vcache + (((size_t)l * CTX + vkey) * NKVH + kvh) * HD + sl * ASD + vq * 8);
  const int h = t >> 8, d = t & (HD - 1);
  const float qw = 1.f + ld_bf16_v(p.qn + l * HD + d);
  const float kw = 1.f + ld_bf16_v(p.kn + l * HD + d);
  const bool local = (l + 1) % 6 != 0;
  const float2 iv = ld_f2_v(&g_rope_inv_pi[local ? 0 : 1][d & (HD / 2 - 1)]);

  // RoPE cos/sin for pair index j: phase/pi = pos/factor * inv/pi, reduced
  // mod 2 exactly in double-float, then FP32 sincospif.
  float c, s;
  {
    const float P = local ? (float)CTX : (float)CTX / 8.f;   // power of two: exact
    const float xh = P * iv.x, xl = P * iv.y;                 // exact
    const float n = rintf(xh);
    const float r = (xh - n) + xl;                            // xh - n exact
    float sn, cn;
    sincospif(r, &sn, &cn);
    const bool odd = ((int)n) & 1;
    c = rb(odd ? -cn : cn);
    s = rb(odd ? -sn : sn);
  }

  qkv_wait(p.bar, qs, kvh, l);

  const float q = ldf(sc + S_QKV + (kvh * GQ + h) * HD + d);
  const float k = t < HD ? ldf(sc + S_QKV + QD + kvh * HD + d) : 0.f;
  if (t < ASD) {
    const float v = ldf(sc + S_QKV + QD + KD + kvh * HD + sl * ASD + t);
    vn[t] = v;
    p.v_write[(l * NKVH + kvh) * HD + sl * ASD + t] = __float2bfloat16(v);
  }
  {
    // q*q of head h (warps 0-7: head 0, 8-15: head 1), k*k on warps 0-7.
    const float a = warp_sum(q * q), b = warp_sum(k * k);
    if (lane == 0) { sm.red[warp] = a; sm.red[16 + warp] = b; }
  }
  __syncthreads();
  float sq = 0.f, sk = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) { sq += sm.red[h * 8 + w]; sk += sm.red[16 + w]; }
  qn_s[t] = rb(q * rsqrtf(sq / HD + EPS) * qw);
  if (t < HD) kn_s[t] = rb(k * rsqrtf(sk / HD + EPS) * kw);
  __syncthreads();
  {
    const int hb = h * HD;
    const float qrot = d < HD / 2 ? -qn_s[hb + d + HD / 2] : qn_s[hb + d - HD / 2];
    qr[t] = rb(rb(qn_s[t] * c) + rb(qrot * s));
    if (t < HD) {
      const float krot = d < HD / 2 ? -kn_s[d + HD / 2] : kn_s[d - HD / 2];
      const float ko = rb(rb(kn_s[d] * c) + rb(krot * s));
      kr[d] = ko;
      if ((d >> 5) == sl) p.k_write[(l * NKVH + kvh) * HD + d] = __float2bfloat16(ko);
    }
  }
  __syncthreads();
  // scores: 8 cached keys x 2 heads per warp, transpose-reduced
  {
    float q0[8], q1[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) { q0[e] = qr[lane * 8 + e]; q1[e] = qr[HD + lane * 8 + e]; }
    float acc[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const unsigned ws[4] = {kv[i].x, kv[i].y, kv[i].z, kv[i].w};
      float d0 = 0.f, d1 = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float lo = __uint_as_float(ws[e] << 16), hi = __uint_as_float(ws[e] & 0xffff0000u);
        d0 += lo * q0[2 * e]; d0 += hi * q0[2 * e + 1];
        d1 += lo * q1[2 * e]; d1 += hi * q1[2 * e + 1];
      }
      acc[2 * i] = d0; acc[2 * i + 1] = d1;
    }
    xreduce_step<16>(acc, 16, lane & 16);
    xreduce_step<8>(acc, 8, lane & 8);
    xreduce_step<4>(acc, 4, lane & 4);
    xreduce_step<2>(acc, 2, lane & 2);
    const float tot = acc[0] + __shfl_xor_sync(0xffffffffu, acc[0], 1);
    if (!(lane & 1)) {
      const int idx = ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
      pr[(idx & 1) * 160 + warp * 8 + (idx >> 1)] = rb(rb(tot) * 0.0625f);
    }
    if (warp == NW - 1) {  // the new key
      float d0 = 0.f, d1 = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { const float kk = kr[lane * 8 + e]; d0 += kk * q0[e]; d1 += kk * q1[e]; }
      d0 = warp_sum(d0); d1 = warp_sum(d1);
      if (lane == 0) { pr[CTX] = rb(rb(d0) * 0.0625f); pr[160 + CTX] = rb(rb(d1) * 0.0625f); }
    }
  }
  __syncthreads();
  // Softmax stats: every warp computes max and sum of both heads itself
  // (same per-lane order as a single warp would), so no extra sync is needed.
  float m0 = -INFINITY, m1 = -INFINITY, su0 = 0.f, su1 = 0.f;
  {
    float x0[5], x1[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int j = lane + 32 * i;
      x0[i] = j <= CTX ? pr[j] : -INFINITY;
      x1[i] = j <= CTX ? pr[160 + j] : -INFINITY;
      m0 = fmaxf(m0, x0[i]); m1 = fmaxf(m1, x1[i]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int j = lane + 32 * i;
      su0 += j <= CTX ? expf(x0[i] - m0) : 0.f;
      su1 += j <= CTX ? expf(x1[i] - m1) : 0.f;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      su0 += __shfl_xor_sync(0xffffffffu, su0, o);
      su1 += __shfl_xor_sync(0xffffffffu, su1, o);
    }
  }
  // P@V over this block's 32 dims: thread = (key, quarter of 8 dims)
  {
    const float p0 = rb(expf(pr[vkey] - m0) / su0), p1 = rb(expf(pr[160 + vkey] - m1) / su1);
    const unsigned ws[4] = {vv.x, vv.y, vv.z, vv.w};
    float acc[16];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float lo = __uint_as_float(ws[e] << 16), hi = __uint_as_float(ws[e] & 0xffff0000u);
      acc[2 * e] = p0 * lo; acc[2 * e + 1] = p0 * hi;
      acc[8 + 2 * e] = p1 * lo; acc[8 + 2 * e + 1] = p1 * hi;
    }
    xreduce_step<16>(acc, 16, lane & 16);
    xreduce_step<8>(acc, 8, lane & 8);
    xreduce_step<4>(acc, 4, lane & 4);
    const int base = ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2;
    red2[warp * 64 + vq * 16 + base] = acc[0];
    red2[warp * 64 + vq * 16 + base + 1] = acc[1];
  }
  __syncthreads();
  if (t < GQ * ASD) {
    const int hh = t >> 5, dd = t & 31;
    const int m = hh * 8 + (dd & 7), qq = dd >> 3;
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) a += red2[w * 64 + qq * 16 + m];
    const float pn = hh ? rb(expf(pr[160 + CTX] - m1) / su1) : rb(expf(pr[CTX] - m0) / su0);
    a += pn * vn[dd];
    sc[S_ATTN + (kvh * GQ + hh) * HD + sl * ASD + dd] = rb(a);
  }
}

// O-projection from the bf16 rows oproj_prefetch left in dynamic smem.
// Same column order and FP32 accumulation order as dot_int4<QD, R>, so the
// result is bitwise the same. Warp w does rows w and w + NW of the block.
__device__ __noinline__ void phase_oproj(const Params& p, int l, Smem& sm, const uint2* ws) {
  if (blockIdx.x < NA) return;
  float* sc = p.scratch;
  static_assert(QD == 4 * NT, "one float4 of S_ATTN per thread");
  {
    // 4 consecutive columns stay contiguous under perm32
    const float4 a = __ldcg(reinterpret_cast<const float4*>(sc + S_ATTN) + threadIdx.x);
    *reinterpret_cast<float4*>(sm.xs + perm32(4 * threadIdx.x)) = a;
  }
  const float* osc = reinterpret_cast<const float*>(ws + oproj_maxr() * OP_ROW_U2);
  int r0, nr;
  oproj_rows(r0, nr);
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const float4* xs4 = reinterpret_cast<const float4*>(sm.xs);
  for (int ra = warp; ra < nr; ra += 2 * NW) {
    const int rb2 = ra + NW;
    const bool two = rb2 < nr;
    const uint2* wa = ws + ra * OP_ROW_U2 + lane;
    const uint2* wb = ws + (two ? rb2 : ra) * OP_ROW_U2 + lane;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int c = 0; c < QD / 128; ++c) {   // (i*8 + k) over 2 units x 8 chunks
      const float4 xv = xs4[c * 32 + lane];
      const uint2 u0 = wa[c * 32];
      const uint2 u1 = wb[c * 32];
      a0 += __uint_as_float(u0.x << 16) * xv.x;
      a0 += __uint_as_float(u0.x & 0xffff0000u) * xv.y;
      a0 += __uint_as_float(u0.y << 16) * xv.z;
      a0 += __uint_as_float(u0.y & 0xffff0000u) * xv.w;
      a1 += __uint_as_float(u1.x << 16) * xv.x;
      a1 += __uint_as_float(u1.x & 0xffff0000u) * xv.y;
      a1 += __uint_as_float(u1.y << 16) * xv.z;
      a1 += __uint_as_float(u1.y & 0xffff0000u) * xv.w;
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    if (lane == 0) {
      const int row = r0 + ra;
      sc[S_O + row] = rb(a0 * osc[ra]);
    }
    if (lane == 1 && two) {
      const int row = r0 + rb2;
      sc[S_O + row] = rb(a1 * osc[rb2]);
    }
  }
}

__device__ __forceinline__ float gelu_tanh(float x) {
  const float kBeta = 0.7978845608028654f;  // sqrt(2/pi)
  const float kKappa = 0.044715f;
  const float inner = kBeta * (x + kKappa * x * x * x);
  return 0.5f * x * (1.f + tanhf(inner));
}

// Fused gateup + down (no grid barrier between them). Block b owns the byte
// columns [b0, b0 + nb) of the down weight rows (nb = 34 or 35 on 148 SMs),
// i.e. h columns [2*b0, 2*b0 + 2*nb): it computes those h values from rows
// of Wg/Wu (one R=2 row pair per byte column; the pairs left after the full
// rounds of 16 warps go out as single columns), keeps them in smem, and adds
// its split-K partial down sums Wd[:, slice] @ h[slice] into the raw-sum
// buffer S_D + (l&1)*H with fp32 vector reds. The per-row scale and the bf16
// rounding are applied by the consumer (residual_add with dscale). Down
// reads its 16-byte chunks straight from global after gateup: an L2
// prefetch or a cp.async smem stage of the slice issued at phase start was
// slower (the early down traffic delays gateup's loads).
constexpr int MLP_NB_MAX = 36;                    // byte columns per block, max
constexpr int MLP_NC = 4;                         // 16-byte chunks per row piece, max
static_assert(15 + MLP_NB_MAX <= 16 * MLP_NC, "row piece fits MLP_NC chunks");
constexpr int MLP_HZ = MLP_NC * 32;               // h slots, zero padded (128)
constexpr int MLP_U = 4;                          // row groups per warp iteration
constexpr int MLP_HZ_OFF = 8192;                  // hz lives in sm.xs[8192..)
static_assert(MLP_HZ_OFF >= H && MLP_HZ_OFF + MLP_HZ <= INTER, "hz placement");
static_assert(MLP_HZ_OFF % 4 == 0, "hz float4 aligned");

// gateup item of phase_mlp: two adjacent h columns (Wg and Wu rows row,
// row+1; each pair of rows is 2 x 80 contiguous uint4).  Flat unit
// f = 32*i + lane (i < 5) covers both rows of a matrix exactly once, so all
// 32 lanes work on every step; one xs load per (unit, k) serves g and u.
// Transpose-butterfly reduce (6 shuffles + 1 gather): lane 0 returns
// (g0, u0) and lane 8 returns (g1, u1) in *g / *u.
__device__ __forceinline__ void gateup_pair(const uint8_t* gp, const uint8_t* up, const float* xs,
                                            float* g, float* u, unsigned mg) {
  const int lane = threadIdx.x & 31;
  // opaque zero: the xs loads do not depend on the item, and hoisting all
  // 40 of them out of the item loop (160 registers) spills
  int z = 0;
  asm volatile("" : "+r"(z));
  const float4* xs4 = reinterpret_cast<const float4*>(xs) + z;
  uint4 wg[5], wu[5];
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    wg[i] = ld_stream(gp + (size_t)(32 * i + lane) * 16);
    wu[i] = ld_stream(up + (size_t)(32 * i + lane) * 16);
  }
  const bool lo = lane < 16;
  float2 ag0 = make_float2(0.f, 0.f), au0 = ag0, ag1 = ag0, au1 = ag0, tg = ag0, tu = ag0;
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int f = 32 * i + lane;
    const int un = i < 2 ? f : i == 2 ? (lo ? f : f - 80) : f - 80;   // unit within its row
    float2& pg = i < 2 ? ag0 : i == 2 ? tg : ag1;
    float2& pu = i < 2 ? au0 : i == 2 ? tu : au1;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float4 xv = xs4[((un >> 5) * 8 + k) * 32 + (un & 31)];
      const int j = k >> 1, sh = (k & 1) * 16;
      const unsigned sgw = j == 0 ? wg[i].x : j == 1 ? wg[i].y : j == 2 ? wg[i].z : wg[i].w;
      const unsigned suw = j == 0 ? wu[i].x : j == 1 ? wu[i].y : j == 2 ? wu[i].z : wu[i].w;
      pg = int4_fma4m(pg, sgw >> sh, xv, mg);
      pu = int4_fma4m(pu, suw >> sh, xv, mg);
    }
  }
  float a = ag0.x + ag0.y, b = au0.x + au0.y, c = ag1.x + ag1.y, d = au1.x + au1.y;
  const float t1 = tg.x + tg.y, t2 = tu.x + tu.y;
  if (lo) { a += t1; b += t2; } else { c += t1; d += t2; }
  // xor 16: lanes < 16 keep pair 0 (a, b), lanes >= 16 keep pair 1 (c, d)
  const float s0 = lo ? c : a, s1 = lo ? d : b;
  float x = (lo ? a : c) + __shfl_xor_sync(0xffffffffu, s0, 16);
  float y = (lo ? b : d) + __shfl_xor_sync(0xffffffffu, s1, 16);
  // xor 8: lanes with bit 3 clear keep the g sum, set keep the u sum
  const bool h8 = (lane & 8) != 0;
  float v = (h8 ? y : x) + __shfl_xor_sync(0xffffffffu, h8 ? x : y, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  // lane 0: g0, 8: u0, 16: g1, 24: u1 -> lane 0 (g0,u0), lane 8 (g1,u1)
  const float g1v = __shfl_down_sync(0xffffffffu, v, 8);    // lane 8 <- 16
  const float u1v = __shfl_down_sync(0xffffffffu, v, 16);   // lane 8 <- 24
  *g = lane == 0 ? v : g1v;
  *u = lane == 0 ? g1v : u1v;
}

// gateup tail item of phase_mlp: one h column (Wg row and Wu row, 80
// contiguous uint4 each).  Flat unit f = 32*i + lane (i < 5) covers g for
// f < 80 and u (unit f - 80) otherwise, so all 32 lanes work on every step.
// Transpose-butterfly reduce (5 shuffles + 1 gather): lane 0 returns (g, u).
__device__ __forceinline__ void gateup_single(const uint8_t* gp, const uint8_t* up, const float* xs,
                                              float* g, float* u, unsigned mg) {
  const int lane = threadIdx.x & 31;
  const bool lo = lane < 16;
  // opaque zero (as in gateup_pair): keeps the 40 xs loads inside the loop
  int z = 0;
  asm volatile("" : "+r"(z));
  const float4* xs4 = reinterpret_cast<const float4*>(xs) + z;
  uint4 w[5];
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int f = 32 * i + lane;
    const uint8_t* src = i < 2 ? gp + (size_t)f * 16
                       : i == 2 ? (lo ? gp + (size_t)f * 16 : up + (size_t)(f - 80) * 16)
                       : up + (size_t)(f - 80) * 16;
    w[i] = ld_stream(src);
  }
  float2 ag = make_float2(0.f, 0.f), au = ag, at = ag;
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int f = 32 * i + lane;
    const int un = i < 2 ? f : i == 2 ? (lo ? f : f - 80) : f - 80;   // unit within its row
    float2& pa = i < 2 ? ag : i == 2 ? at : au;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float4 xv = xs4[((un >> 5) * 8 + k) * 32 + (un & 31)];
      const int j = k >> 1, sh = (k & 1) * 16;
      const unsigned sw = j == 0 ? w[i].x : j == 1 ? w[i].y : j == 2 ? w[i].z : w[i].w;
      pa = int4_fma4m(pa, sw >> sh, xv, mg);
    }
  }
  float a = ag.x + ag.y, b = au.x + au.y;
  const float t = at.x + at.y;
  if (lo) a += t; else b += t;
  // xor 16: lanes < 16 keep the g sum, lanes >= 16 the u sum
  float v = (lo ? a : b) + __shfl_xor_sync(0xffffffffu, lo ? b : a, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  *g = v;
  *u = __shfl_down_sync(0xffffffffu, v, 16);   // lane 0 <- 16
}

__device__ __forceinline__ void red_add_v2(float* p, float a, float b) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(a), "f"(b) : "memory");
}
__device__ __forceinline__ void red_add_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

// Byte slice [b0, b0+nb) of a Wd row for block b, chosen so that the piece
// never straddles more than 3 16-byte chunks (off + nb <= 48).  G = 148:
// pieces 35,35,35,35,35,33 repeat every 208 bytes (offsets 0,3,..,15), 24
// periods then 4 pieces of 32.  Other grids: the even split, which the host
// (mlp_grid_ok) only accepts when it also fits 3 chunks.
__host__ __device__ __forceinline__ void mlp_piece(int b, int G, int& b0, int& nb) {
  constexpr int NBYTES = INTER / 2;
  if (G == 148) {
    if (b < 144) { const int q = b / 6, r = b - 6 * q; b0 = 208 * q + 35 * r; nb = r == 5 ? 33 : 35; }
    else { b0 = 4992 + 32 * (b - 144); nb = 32; }
  } else {
    const int per = NBYTES / G, rem = NBYTES % G;
    nb = per + (b < rem ? 1 : 0);
    b0 = b * per + min(b, rem);
  }
}
static_assert(INTER / 2 == 24 * 208 + 4 * 32, "G = 148 partition covers the row");

// L2-prefetch phase_mlp's prologue weights ln2[l] and ln3[l] (2 x 40 lines)
// while this block waits at the oproj->mlp grid barrier. Weights only:
// S_XA (block 0, phase_qkv) and S_O (oproj blocks) are not final before the
// wait and are not touched here. Warp 1 issues them (thread 0 spins).
__device__ __noinline__ void mlp_prefetch(const Params& p, int l) {
  const int t = (int)threadIdx.x - 32;
  if (t < 0 || t >= 2) return;
  const int k = (int)blockIdx.x + t * (int)gridDim.x;
  const char* a;
  if (k < PF_LN) a = reinterpret_cast<const char*>(p.ln2 + (size_t)l * H) + k * 128;
  else if (k < 2 * PF_LN) a = reinterpret_cast<const char*>(p.ln3 + (size_t)l * H) + (k - PF_LN) * 128;
  else return;
  asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
}

__device__ __noinline__ void phase_mlp(const Params& p, int l, Smem& sm) {
  float* sc = p.scratch;
  const int G = gridDim.x;
  const int b = blockIdx.x;
  int nb, b0;
  mlp_piece(b, G, b0, nb);
  const int u0 = b0 >> 4;               // first 16-byte chunk of the row piece
  const int off = b0 & 15;              // byte offset of b0 within it
  const int nc = (off + nb + 15) >> 4;  // chunks of the row piece (<= 3)
  float* hz = sm.xs + MLP_HZ_OFF;
  if (threadIdx.x < MLP_HZ) hz[threadIdx.x] = 0.f;
  float v[PER];
  // EARLY: S_XA, ln2 and ln3 loads issue before the block reductions (same
  // values, same arithmetic). S_XA/S_O are read only after the oproj->mlp
  // barrier's wait (this function runs behind it).
  // One-sync block sums (qkv_block_sum, bitwise block_sum): disjoint slots
  // red[0..NW) and red[QKV_RED2..+NW); every earlier reader of them is behind
  // grid_wait's trailing __syncthreads, every later one behind the xs sync.
  {
    float dv[PER], xe[PER], we[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const int i = threadIdx.x + j * NT;
      dv[j] = ldf(sc + S_O + i);
      xe[j] = ldf(sc + S_XA + i);
      we[j] = ld_bf16_v(p.ln2 + l * H + i);
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < PER; ++j) ss += dv[j] * dv[j];
    ss = qkv_block_sum(ss, sm.red);
    const float r = rsqrtf(ss / H + EPS);
#pragma unroll
    for (int j = 0; j < PER; ++j) v[j] = rb(xe[j] + rb(dv[j] * r * (1.f + we[j])));
  }
  if (blockIdx.x == 0)
#pragma unroll
    for (int j = 0; j < PER; ++j) sc[S_XB + threadIdx.x + j * NT] = v[j];
  qkv_rms_to_smem(v, p.ln3 + l * H, sm.xs, sm.red + QKV_RED2);   // ends with __syncthreads

  // ---- gateup: rows [2*b0, 2*b0 + 2*nb) of Wg and Wu, one pair per item.
  // (plan 5's FFMA2 dot_int4; its cross-item pipelined row stream was
  // timed here and was slower: 1.534 vs 1.515 ms, plan 14 j164/j170.)
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  constexpr int R = 2;
  // Full rounds of R=2 pairs, then the leftover pairs split into single
  // columns (gate+up row of one h column) so the tail round is half as long.
  const int nfull = nb / NW * NW;
  const unsigned mg = mg_magic();   // magic 0x4B000000, one live register (int4_fma4m)
  static_assert(R == 2 && H == 2560, "gateup_pair: 2 rows of 80 uint4 = 5 units per lane");
  for (int it = warp; it < nfull; it += NW) {
    const int row = 2 * (b0 + it);
    float ga, ua;
    gateup_pair(p.wg + ((size_t)l * INTER + row) * (H / 2), p.wu + ((size_t)l * INTER + row) * (H / 2),
                sm.xs, &ga, &ua, mg);
    if ((lane & ~8) == 0) {
      const int lr = lane >> 3;
      const size_t ri = (size_t)l * INTER + row + lr;
      const float g = rb(ga * p.wg_s[ri]);
      const float u = rb(ua * p.wu_s[ri]);
      hz[2 * (off + it) + lr] = rb(rb(gelu_tanh(g)) * u);
    }
  }
  for (int col = 2 * nfull + warp; col < 2 * nb; col += NW) {
    const int row = 2 * b0 + col;
    float ga, ua;
    gateup_single(p.wg + ((size_t)l * INTER + row) * (H / 2), p.wu + ((size_t)l * INTER + row) * (H / 2),
                  sm.xs, &ga, &ua, mg);
    if (lane == 0) {
      const size_t ri = (size_t)l * INTER + row;
      const float g = rb(ga * p.wg_s[ri]);
      const float u = rb(ua * p.wu_s[ri]);
      hz[2 * off + col] = rb(rb(gelu_tanh(g)) * u);
    }
  }

  // ---- down: split-K partials over this block's h slice. Lane = c*10 + rr:
  // 10 rows per warp step, lane reads 16-byte chunk c (< 3) of row piece rr,
  // the 3 chunk lanes reduce by shuffle, lanes 0,2,..,8 red-add 2 rows each
  // (lanes 30, 31 idle).  4 iterations of MLP_U row groups per warp; the
  // first iteration's Wd words do not depend on hz, so they are issued
  // (volatile, not sunk past the barrier) after this warp's gateup loads and
  // before __syncthreads.
  float* dst = sc + S_D + (l & 1) * H;
  const int c = lane / 10, rr = lane - 10 * c;
  const bool act = c < nc;
  const uint8_t* wbase = p.wd + (size_t)l * H * (INTER / 2) + 16 * (u0 + c);
  static_assert(H / 10 == 4 * NW * MLP_U, "down row groups: 4 iterations per warp");
  uint4 wv[MLP_U];
#pragma unroll
  for (int u = 0; u < MLP_U; ++u) {
    const int row = (warp + u * NW) * 10 + rr;
    wv[u] = act ? ld_stream_v(wbase + (size_t)row * (INTER / 2))
                : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
  }
  __syncthreads();

  float hr[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) hr[k] = int4_xscale(k, hz[c * 32 + k]);   // for int4_fma4
#pragma unroll 1
  for (int it = 0; it < 4; ++it) {
    const int g0 = warp + it * NW * MLP_U;
    if (it > 0) {
#pragma unroll
      for (int u = 0; u < MLP_U; ++u) {
        const int row = (g0 + u * NW) * 10 + rr;
        wv[u] = act ? ld_stream(wbase + (size_t)row * (INTER / 2))
                    : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
      }
    }
#pragma unroll
    for (int u = 0; u < MLP_U; ++u) {
      // plan 5's packed unpack: nibble m of word j is column 8j+m
      float2 a2v = make_float2(0.f, 0.f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned s = j == 0 ? wv[u].x : j == 1 ? wv[u].y : j == 2 ? wv[u].z : wv[u].w;
        a2v = int4_fma4m(a2v, s, make_float4(hr[8 * j], hr[8 * j + 1], hr[8 * j + 2], hr[8 * j + 3]), mg);
        a2v = int4_fma4m(a2v, s >> 16, make_float4(hr[8 * j + 4], hr[8 * j + 5], hr[8 * j + 6], hr[8 * j + 7]), mg);
      }
      float acc = a2v.x + a2v.y;
      const float c1 = __shfl_down_sync(0xffffffffu, acc, 10);
      const float c2 = __shfl_down_sync(0xffffffffu, acc, 20);
      acc += c1 + c2;                                   // lanes < 10: chunks 0+1+2
      const float a1 = __shfl_down_sync(0xffffffffu, acc, 1);
      if (lane < 10 && (lane & 1) == 0) red_add_v2(dst + (g0 + u * NW) * 10 + rr, acc, a1);
    }
  }
}

__device__ __noinline__ void phase_lmhead(const Params& p, Smem& sm) {
  float* sc = p.scratch;
  float v[PER];
  // EARLY loads + one-sync block sums, as phase_mlp's prologue: S_D, dscale,
  // S_XB, ln4 and fnorm loads issue before the block reductions (same values,
  // same arithmetic as residual_add / rms_to_smem<true>). qkv_block_sum uses
  // disjoint slots red[0..NW) and red[QKV_RED2..+NW); every earlier reader of
  // them is behind grid_wait's trailing __syncthreads, every later one behind
  // the xs sync below (phase_argmax is behind a grid_sync).
  {
    const float* delta = sc + S_D + ((NL - 1) & 1) * H;
    const float* dscale = p.wd_s + (size_t)(NL - 1) * H;
    const bf16* w4 = p.ln4 + (NL - 1) * H;
    float dv[PER], xe[PER], we[PER], wf[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const int i = threadIdx.x + j * NT;
      dv[j] = rb(ldf(delta + i) * dscale[i]);
      xe[j] = ldf(sc + S_XB + i);
      we[j] = ld_bf16_v(w4 + i);
      wf[j] = ld_bf16_v(p.fnorm + i);
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < PER; ++j) ss += dv[j] * dv[j];
    ss = qkv_block_sum(ss, sm.red);
    float r = rsqrtf(ss / H + EPS);
#pragma unroll
    for (int j = 0; j < PER; ++j) v[j] = rb(xe[j] + rb(dv[j] * r * (1.f + we[j])));
    ss = 0.f;
#pragma unroll
    for (int j = 0; j < PER; ++j) ss += v[j] * v[j];
    ss = qkv_block_sum(ss, sm.red + QKV_RED2);
    r = rsqrtf(ss / H + EPS);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const int i = threadIdx.x + j * NT;
      sm.xs[perm8(i)] = rb(v[j] * r * (1.f + wf[j]));
    }
    __syncthreads();
  }

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gw = blockIdx.x * NW + warp;
  const int W = gridDim.x * NW;
  constexpr int R = 2;
  float best = -INFINITY;
  int besti = 0x7fffffff;
  for (int b = gw; b < VOCAB / R; b += W) {
    const int row = b * R;
    const bf16* rows[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rows[r] = p.embed + (size_t)(row + r) * H;
    float acc[R];
    dot_bf16_h<R>(rows, sm.xs, acc);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        p.logits[row + r] = acc[r];
        if (acc[r] > best || (acc[r] == best && row + r < besti)) { best = acc[r]; besti = row + r; }
      }
    }
  }
  if (lane == 0) { sm.bv[warp] = best; sm.bi[warp] = besti; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = sm.bv[0]; int bi = sm.bi[0];
    for (int w = 1; w < NW; ++w)
      if (sm.bv[w] > bv || (sm.bv[w] == bv && sm.bi[w] < bi)) { bv = sm.bv[w]; bi = sm.bi[w]; }
    sc[S_BESTV + blockIdx.x] = bv;
    reinterpret_cast<int*>(sc + S_BESTI)[blockIdx.x] = bi;
  }
}

__device__ __noinline__ void phase_argmax(const Params& p, Smem& sm) {
  if (blockIdx.x != 0 || threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  const float* sc = p.scratch;
  float bv = -INFINITY; int bi = 0x7fffffff;
  for (int b = lane; b < gridDim.x; b += 32) {
    const float v = ldf(sc + S_BESTV + b);
    const int i = __ldcg(reinterpret_cast<const int*>(sc + S_BESTI) + b);
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) *p.next_token = (int64_t)bi;
}

__global__ void __launch_bounds__(NT, 1) gemma_step(const __grid_constant__ Params params) {
  __shared__ Smem sm;
  extern __shared__ uint2 ows[];   // oproj rows, bf16-unpacked (oproj blocks)
  // Phases take the parameters by reference; keep a copy in shared memory so
  // the reference is an ordinary generic address.
  __shared__ Params p;
  if (threadIdx.x == 0) p = params;
  __syncthreads();
  __shared__ QkvSync qs;
  qkv_sync_init(p.bar, qs);
  const unsigned long long ab = attn_base(p.bar);
  unsigned long long bt = grid_sync_base(p.bar);
  for (int l = 0; l < NL; ++l) {
    // Zero this layer's raw down-sum buffer (parity l&1). Its last reader
    // was phase_qkv of layer l-1 (residual_add), which every block finished
    // before arriving at layer l-1's oproj->mlp grid barrier, which precedes
    // this point. phase_qkv(l) reads the other buffer. The first red.add
    // into this one is in phase_mlp of layer l, behind the oproj->mlp grid
    // barrier below, at which these stores are released (no qkv barrier is
    // needed: the qkv->attn counters order nothing here).
    if (blockIdx.x < H / NT) p.scratch[S_D + (l & 1) * H + blockIdx.x * NT + threadIdx.x] = 0.f;
    phase_qkv(p, l, sm);
    qkv_arrive(p.bar, qs);
    phase_attn(p, l, sm, ows, qs);   // oproj blocks: prefetch their o-proj rows
    if (blockIdx.x < NA) {
      attn_arrive(p.bar);
    } else {
      attn_wait(p.bar, ab + (unsigned long long)(l + 1) * NA);
      phase_oproj(p, l, sm, ows);
    }
    grid_arrive(p.bar, bt);   // oproj->mlp barrier: arrive, prefetch, wait
    mlp_prefetch(p, l);
    grid_wait(p.bar, bt);
    phase_mlp(p, l, sm);
    grid_arrive(p.bar, bt);   // mlp->qkv barrier: arrive, prefetch, wait
    qkv_prefetch(p, l);
    grid_wait(p.bar, bt);
  }
  phase_lmhead(p, sm);
  grid_sync(p.bar, bt);
  phase_argmax(p, sm);
}

// ---------------------------------------------------------------- host API
extern "C" int mk_scratch_floats() { return S_TOTAL; }

// inv_pi: [2][HD/2][2] floats (hi, lo) of theta^(-2j/HD)/pi for theta 1e4, 1e6.
extern "C" int mk_set_rope(const float* inv_pi) {
  return (int)cudaMemcpyToSymbol(g_rope_inv_pi, inv_pi, sizeof(float2) * 2 * (HD / 2));
}

// Dynamic smem: the largest oproj row range of a block, unpacked to bf16.
static size_t op_dyn_smem(int grid) {
  const int nob = grid - NA;
  const size_t maxr = (H + nob - 1) / nob;
  return maxr * OP_ROW_U2 * sizeof(uint2) + (maxr * sizeof(float) + 15) / 16 * 16;
}

extern "C" int mk_grid(int device) {
  int sms = 0, occ = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return -1;
  if (sms <= NA) return -4;
  if ((INTER / 2 + sms - 1) / sms > MLP_NB_MAX) return -6;   // phase_mlp slice size
  for (int b = 0; b < sms; ++b) {   // phase_mlp down reads <= 3 chunks per row piece
    int b0, nb;
    mlp_piece(b, sms, b0, nb);
    if ((b0 & 15) + nb > 48) return -6;
  }
  const size_t dyn = op_dyn_smem(sms);
  if (cudaFuncSetAttribute(gemma_step, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn) != cudaSuccess) return -5;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, gemma_step, NT, dyn) != cudaSuccess) return -2;
  if (occ < 1) return -3;
  return sms;   // one block per SM
}

extern "C" int mk_launch(const uint64_t* a, int grid, uint64_t stream) {
  Params p;
  int i = 0;
  p.token = (const int64_t*)a[i++];
  p.embed = (const bf16*)a[i++];
  p.ln1 = (const bf16*)a[i++]; p.ln2 = (const bf16*)a[i++];
  p.ln3 = (const bf16*)a[i++]; p.ln4 = (const bf16*)a[i++];
  p.qn = (const bf16*)a[i++]; p.kn = (const bf16*)a[i++]; p.fnorm = (const bf16*)a[i++];
  p.wq = (const uint8_t*)a[i++]; p.wq_s = (const float*)a[i++];
  p.wk = (const uint8_t*)a[i++]; p.wk_s = (const float*)a[i++];
  p.wv = (const uint8_t*)a[i++]; p.wv_s = (const float*)a[i++];
  p.wo = (const uint8_t*)a[i++]; p.wo_s = (const float*)a[i++];
  p.wg = (const uint8_t*)a[i++]; p.wg_s = (const float*)a[i++];
  p.wu = (const uint8_t*)a[i++]; p.wu_s = (const float*)a[i++];
  p.wd = (const uint8_t*)a[i++]; p.wd_s = (const float*)a[i++];
  p.kcache = (const bf16*)a[i++]; p.vcache = (const bf16*)a[i++];
  p.logits = (float*)a[i++]; p.next_token = (int64_t*)a[i++];
  p.k_write = (bf16*)a[i++]; p.v_write = (bf16*)a[i++];
  p.scratch = (float*)a[i++]; p.bar = (unsigned*)a[i++];
  void* args[] = {&p};
  cudaError_t e = cudaLaunchCooperativeKernel((const void*)gemma_step, dim3(grid), dim3(NT), args,
                                              op_dyn_smem(grid),
                                              (cudaStream_t)stream);
  return (int)e;
}
