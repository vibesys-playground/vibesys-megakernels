// pi0.5 (lerobot/pi05_base) 10-step flow-matching action chunk as ONE persistent HIP kernel.
//
// Grid = one 512-thread block per CU (256, all co-resident: ~137 KiB static LDS => 1 block/CU).
// Grid barrier (grid_sync): hierarchical per XCD (HW_REG_XCC_ID). Blocks arrive on their XCD
// counter; one leader per XCD does the agent-scope release (L2 writeback), arrives on the
// global counter, does the agent-scope acquire (L2 invalidate) and releases its XCD; the other
// blocks only invalidate L1 (buffer_inv sc0). All counters are reset in-kernel by the last
// block to exit. -DPI05_FLAT_BARRIER selects the flat cooperative-groups-style barrier.
//
// Phase list (in order; ids are the timeline indices, see PI05_TIMELINE below):
//   0  TIME_IN   : zero fp32 accumulators; RoPE cos/sin table for positions valid+t;
//                  x <- noise; h0 = bf16(action_in(x)) (block = token);
//                  t1[s] = silu(time_in(sincos(t_s))) for all 10 steps (wave per row)
//   1  TIME_OUT  : cond[s] = silu(time_out(t1[s]))                     (wave per row)
//   2  MOD       : mod[s][norm] = Linear_norm(cond[s]) for 37 norms x 10 steps (wave per row,
//                  one pass over the 453 MB of FP32 adaRMS weights)
//   per step s, per layer l (5 phases):
//   3+91s+5l+0 QKV  : n1 = adaRMS(h1) from h1 and the 64 per-tile ssq partials that the
//                     previous DOWN merge (l > 0) or action_in_store in TIME_IN / FINAL
//                     (l == 0: h1 = h2) finalized (every block, into LDS);
//                     qkv = n1 @ [wq;wk;wv]^T  (160 tiles of 16 rows, full K)
//            +1 ATTN : 256 units = (head, 16-query tile, 128-slot chunk: 121 prefix + 6-7 suffix keys); RoPE from the table;
//                     chunk-local softmax + unnormalised P@V partial; dim slice s of the
//                     partial goes to unit (head, tile, s), which polls its 7 peers' zero-
//                     sentinel slots, resets them, merges and writes bf16 mixed dims
//                     [32s, 32s+32). l = 17 also zeroes acc_d.
//            +2 O    : acc = mixed @ wo^T             (64 row tiles x 4 K-splits); K-split kq
//                     owns tokens [16kq, 16kq+16): it sends its other 3 slices to the peers'
//                     zero-sentinel part_o slots, polls/resets its 3 incoming slots, sums in
//                     fixed order and writes h2 = h1 + bf16(bf16(acc)*gate_attn) and the
//                     per-(token, tile) ssq (o_merge)
//            +3 GU   : n2 = adaRMS(h2) (norm_tile); act = gelu(n2 wg^T) * (n2 wu^T)  (256 tiles)
//            +4 DOWN : acc = act @ wd^T               (64 row tiles x 4 K-splits);
//                     l < 17: sliced merge as O (second MB of part_o) writes h1 = h2 +
//                     gated acc and ssq_part[1]; l = 17: fp32 atomics into acc_d
//   3+91s+90  FINAL : block = token: h = h2 + gated acc_d; final adaRMS; v = action_out;
//                     x += dt*v; (if not last step) h2 = bf16(action_in(x))
// GEMM tiles use MFMA 16x16x16 bf16 with tokens (50 padded to 64) as M, 16 weight rows as
// N; the 8 waves of a block split K and reduce through LDS. Weights are streamed with
// 16-byte loads, each weight byte read exactly once per step.
//
// PI05_TIMELINE (compile-time define, set when build() runs with env PI05_TIMELINE=1):
//   timeline buffer uint64[gridDim.x][PI05_NSTAMP], PI05_NSTAMP = 914.
//   entry 0 = wall_clock64() at kernel start; entry i+1 = wall_clock64() when block finished
//   phase i (before the barrier). wall_clock64 ticks at 100 MHz on MI300/MI350.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <vector>
#include <cstdint>

#define T_ 50
#define H_ 1024
#define QD_ 2048
#define NQKV_ 2560
#define FF_ 4096
#define NPRE_ 968
#define NKEY_ 1018
#define NL_ 18
#define NS_ 10
#define AD_ 32
#define NNORM_ 37
#define MW_ 3072
#define NT_ 512
#define NW_ 8
#define XS_LD 1032
#define PI05_NPHASE (3 + NS_ * 91)
#define PI05_NSTAMP (PI05_NPHASE + 1)

typedef unsigned short us;
typedef short s16x4 __attribute__((ext_vector_type(4)));
typedef short s16x8 __attribute__((ext_vector_type(8)));
typedef float f32x4 __attribute__((ext_vector_type(4)));

struct Params {
  const float *ain_w, *ain_b, *ti_w, *ti_b, *to_w, *to_b, *aout_w, *aout_b;
  const us *wq, *wk, *wv, *wo, *wg, *wu, *wd;
  const float *an_w, *an_b, *fn_w, *fn_b, *fin_w, *fin_b;
  const float *noise;
  const us *pk, *pv;
  const unsigned char *mask;
  float *out;
  float *t1, *cond, *mod;
  us *h1, *h2;
  float *acc_o, *acc_d;
  us *qkv, *mixed, *act;
  unsigned *bar;
  unsigned long long *timeline;
  float *rope;     // [50][128][2] bf16-rounded cos, sin at positions valid+t
  float *part_o;   // [32 groups][8 slices][8 chunks][16][32] attention partial outputs (0 = empty)
  float *part_ml;  // [32 groups][8 slices][8 chunks][16][2] partial (max, sum) (0 = empty)
  unsigned *cnt;   // unused
  float *ssq_part; // [2 edges][64 tokens][64 tiles] fp32 sum of squares of bf16 h per tile
  unsigned *cnt2;  // unused
};

__device__ __forceinline__ float bf2f(us v) { return __uint_as_float(((unsigned)v) << 16); }
__device__ __forceinline__ us f2bf(float f) {
  unsigned u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (us)((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (us)(u >> 16);
}
__device__ __forceinline__ float bfr(float f) { return bf2f(f2bf(f)); }

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
  return v;
}

__device__ __forceinline__ void grid_sync_flat(unsigned* bar, unsigned& target) {
  // Cooperative-groups pattern: block-level barrier (completes this block's stores to L2),
  // then one thread publishes with an agent-scope release (L2 writeback), spins with
  // relaxed loads (no per-iteration cache invalidation), and acquires once.
  __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");  // every wave's stores reached L2
  __syncthreads();
  target += gridDim.x;
  if (threadIdx.x == 0) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __hip_atomic_fetch_add(bar, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    while (__hip_atomic_load(bar, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target)
      __builtin_amdgcn_s_sleep(1);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  }
  __syncthreads();
}

// Barrier memory layout (uint32 words, one 256-byte line per counter):
//   [0] flat counter, [64] exit counter, [128+64x] XCD x arrivals, [640+64x] XCD x release
//   generation, [1152+64x] XCD x membership count (kernel start). All reset at kernel exit.
#define BAR_XARR(x) (128 + 64 * (x))
#define BAR_XREL(x) (640 + 64 * (x))
#define BAR_XMEM(x) (1152 + 64 * (x))
struct BarState {
  unsigned gen;      // barrier generation
  unsigned xsize;    // blocks on this XCD
  unsigned ngroups;  // XCDs with at least one block
  int xcd;
  bool leader;
  unsigned flat_target;
};

// Hierarchical barrier: blocks of one XCD share its L2, so only one leader per XCD writes
// back / invalidates L2 (agent-scope release/acquire) around a global arrival over the
// leaders; the other blocks of the XCD only invalidate their L1 (buffer_inv sc0).
__device__ __forceinline__ void grid_sync(unsigned* bar, BarState& bs) {
#ifdef PI05_FLAT_BARRIER
  grid_sync_flat(bar, bs.flat_target);
#else
  __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  bs.gen++;
  if (threadIdx.x == 0) {
    __hip_atomic_fetch_add(bar + BAR_XARR(bs.xcd), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (bs.leader) {
      while (__hip_atomic_load(bar + BAR_XARR(bs.xcd), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
             bs.gen * bs.xsize)
        __builtin_amdgcn_s_sleep(1);
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
      __hip_atomic_fetch_add(bar, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      while (__hip_atomic_load(bar, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < bs.flat_target + bs.gen * bs.ngroups)
        __builtin_amdgcn_s_sleep(1);
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      __hip_atomic_store(bar + BAR_XREL(bs.xcd), bs.gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    } else {
      while (__hip_atomic_load(bar + BAR_XREL(bs.xcd), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < bs.gen)
        __builtin_amdgcn_s_sleep(1);
      __asm__ volatile("buffer_inv sc0" ::: "memory");
    }
  }
  __syncthreads();
#endif
}

__device__ void bar_init(unsigned* bar, BarState& bs) {
  __shared__ unsigned s_info[3];
  bs.gen = 0;
  bs.flat_target = 0;
  bs.xcd = __builtin_amdgcn_s_getreg((3 << 11) | 20) & 7;  // HW_REG_XCC_ID
  if (threadIdx.x == 0) {
    unsigned idx = __hip_atomic_fetch_add(bar + BAR_XMEM(bs.xcd), 1u, __ATOMIC_RELAXED,
                                          __HIP_MEMORY_SCOPE_AGENT);
    s_info[0] = idx;
  }
  grid_sync_flat(bar, bs.flat_target);
  if (threadIdx.x == 0) {
    unsigned ng = 0;
    for (int x = 0; x < 8; x++)
      ng += __hip_atomic_load(bar + BAR_XMEM(x), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) ? 1 : 0;
    s_info[1] = __hip_atomic_load(bar + BAR_XMEM(bs.xcd), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    s_info[2] = ng;
  }
  __syncthreads();
  bs.leader = s_info[0] == 0;
  bs.xsize = s_info[1];
  bs.ngroups = s_info[2];
  // the flat counter (bar[0]) is reused by the leaders; continue from its current base
  bs.flat_target = gridDim.x;
  __syncthreads();
}

#ifdef PI05_TIMELINE
#define STAMP()                                                                        \
  do {                                                                                 \
    if (threadIdx.x == 0) p.timeline[(size_t)blockIdx.x * PI05_NSTAMP + (++stamp)] =  \
        wall_clock64();                                                                \
  } while (0)
#else
#define STAMP() do {} while (0)
#endif
#define PHASE_END() do { STAMP(); grid_sync(p.bar, bs); } while (0)

// ---------------------------------------------------------------------------------------
// Tile GEMM: one wave, output 64(tokens) x 16(weight rows) over NSTEP 32-wide K steps,
// steps strided by NW_*32. wp points at W[n0 + r][kbase + w*32 + g*8]; xs at
// Xs[0][krel + w*32 + g*8] (row stride XS_LD).
template <int NSTEP>
__device__ __forceinline__ void mma_tile(f32x4 acc[4], const us* __restrict__ wp, const us* xs,
                                         int r) {
  s16x8 b[NSTEP];
#pragma unroll
  for (int i = 0; i < NSTEP; i++) b[i] = *(const s16x8*)(wp + i * (NW_ * 32));
#pragma unroll
  for (int i = 0; i < NSTEP; i++) {
    s16x4 blo = __builtin_shufflevector(b[i], b[i], 0, 1, 2, 3);
    s16x4 bhi = __builtin_shufflevector(b[i], b[i], 4, 5, 6, 7);
#pragma unroll
    for (int mt = 0; mt < 4; mt++) {
      int tok = mt * 16 + r;
      s16x8 a = (s16x8)(0);
      if (mt < 3 || tok < T_) a = *(const s16x8*)(xs + tok * XS_LD + i * (NW_ * 32));
      s16x4 alo = __builtin_shufflevector(a, a, 0, 1, 2, 3);
      s16x4 ahi = __builtin_shufflevector(a, a, 4, 5, 6, 7);
      acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(alo, blo, acc[mt], 0, 0, 0);
      acc[mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ahi, bhi, acc[mt], 0, 0, 0);
    }
  }
}

// QKV-idle MALL warm (plan 19): blocks with no QKV tile read part `part` of `nparts` of
// this layer's wg and wu (16-byte chunks) straight into dead LDS at byte offset lds_off
// (8 KB: wave w writes lds_off + w*1024; the data is never read). GU's own W loads two
// phases later then hit the Infinity Cache (MALL). Tracked by vmcnt only; PHASE_END's
// s_waitcnt vmcnt(0) retires them before the barrier. -DPI05_NO_WARM switches it off.
#ifndef PI05_WARM_AUX
#define PI05_WARM_AUX 0  // plain loads (nt=2 does not keep the lines in the MALL, j198)
#endif
__device__ __attribute__((noinline)) void warm_rows(const us* a, const us* b, unsigned part,
                                                    unsigned nparts, unsigned lds_off) {
#if defined(__HIP_DEVICE_COMPILE__)
  unsigned tx = threadIdx.x;
  __asm__ volatile("" : "+v"(tx));
  const unsigned C = (unsigned)((size_t)FF_ * H_ * sizeof(us) / 16u);  // chunks per tensor
  unsigned c0 = (unsigned)(((unsigned long long)part * C) / nparts);
  unsigned c1 = (unsigned)(((unsigned long long)(part + 1u) * C) / nparts);
  unsigned d = __builtin_amdgcn_readfirstlane(lds_off + (tx >> 6) * 1024u);
  __attribute__((address_space(3))) void* dst = (__attribute__((address_space(3))) void*)(size_t)d;
  const uint4* pa = (const uint4*)a;
  const uint4* pb = (const uint4*)b;
  for (unsigned c = c0 + tx; c < c1; c += NT_) {
    __builtin_amdgcn_global_load_lds((const void*)(pa + c), dst, 16, 0, PI05_WARM_AUX);
    __builtin_amdgcn_global_load_lds((const void*)(pb + c), dst, 16, 0, PI05_WARM_AUX);
  }
#endif
}

// Store a wave's tile accumulators to red[w][64][16]; after sync, sum over waves.
__device__ __forceinline__ void red_store(const f32x4 acc[4], float* red, int w, int lane) {
  int r = lane & 15, g = lane >> 4;
#pragma unroll
  for (int mt = 0; mt < 4; mt++)
#pragma unroll
    for (int j = 0; j < 4; j++) red[(w * 64 + mt * 16 + 4 * g + j) * 16 + r] = acc[mt][j];
}
__device__ __forceinline__ float red_sum(const float* red, int idx) {
  float s = 0.f;
#pragma unroll
  for (int w = 0; w < NW_; w++) s += red[w * 1024 + idx];
  return s;
}

#define PI05_GLB __attribute__((address_space(1)))
#define PI05_LDS __attribute__((address_space(3)))
// Sum of v over the 64 lanes of a wave, returned as a wave-uniform value: DPP butterflies
// within each 16-lane row, then the 4 row sums read as scalars (fixed order, deterministic).
__device__ __forceinline__ float wave_sum_dpp(float v) {
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x141, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x140, 0xF, 0xF, false));
  return (__int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0)) +
          __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16))) +
         (__int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 32)) +
          __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 48)));
}
// Round-to-nearest-even fp32 -> bf16 with the gfx950 packed convert (v_cvt_pk_bf16_f32),
// branch-free; the same rounding as f2bf for every finite and infinite value.
typedef float pr_f32x2 __attribute__((ext_vector_type(2)));
typedef __bf16 pr_bf16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ unsigned pk_bf16(float a, float b) {
  pr_bf16x2 r = __builtin_convertvector((pr_f32x2){a, b}, pr_bf16x2);
  return __builtin_bit_cast(unsigned, r);
}
__device__ __forceinline__ s16x8 pack_bf16x8(const float v[8]) {
  typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
  u32x4 w = {pk_bf16(v[0], v[1]), pk_bf16(v[2], v[3]), pk_bf16(v[4], v[5]), pk_bf16(v[6], v[7])};
  return __builtin_bit_cast(s16x8, w);
}
// bfr() of 8 values: bf16-round then widen back to fp32
__device__ __forceinline__ void bfr8(float v[8]) {
#pragma unroll
  for (int e = 0; e < 8; e += 2) {
    unsigned p = pk_bf16(v[e], v[e + 1]);
    v[e] = __uint_as_float(p << 16);
    v[e + 1] = __uint_as_float(p & 0xffff0000u);
  }
}
template <typename T>
__device__ __forceinline__ T* uniform_ptr(T* q) {
  uint64_t a = (uint64_t)q;
  unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)a);
  unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(a >> 32));
  return (T*)(((uint64_t)hi << 32) | lo);
}
#define PI05_PR_ROWS 13  // rows r0 + 4k, k < 13, cover t < 50 for r0 = 0..3
// Stage X[t][k0 .. k0+KL) (bf16, row stride ld) into Xs; all loads issued first.
template <int KL>
__device__ __forceinline__ void stage_rows(us* Xs, const us* __restrict__ src, int ld, int k0) {
  constexpr int per = KL / 8, total = T_ * per, n = (total + NT_ - 1) / NT_;
  s16x8 v[n];
  // Recompute the per-thread offsets here: left alone, the compiler hoists all 2n of them
  // out of the step loop, where they pin ~40 VGPRs and spill (serialized scratch reloads).
  unsigned tx = threadIdx.x;
  __asm__ volatile("" : "+v"(tx));
#pragma unroll
  for (int j = 0; j < n; j++) {
    const unsigned idx = tx + j * NT_;
    if ((j + 1) * NT_ <= total || idx < (unsigned)total)
      v[j] = *(const s16x8*)(src + (idx / per) * ld + k0 + (idx % per) * 8);
  }
#pragma unroll
  for (int j = 0; j < n; j++) {
    const unsigned idx = tx + j * NT_;
    if ((j + 1) * NT_ <= total || idx < (unsigned)total) *(s16x8*)(Xs + (idx / per) * XS_LD + (idx % per) * 8) = v[j];
  }
}

// ATTN merge hand-off: agent-scope (sc1) stores and loads of the attention partials, so
// they are coherent across XCD L2s without agent-scope release/acquire fences.
__device__ __forceinline__ void attn_st(float* q, float v) {
  __hip_atomic_store(q, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ __amdgpu_buffer_rsrc_t attn_rsrc(const float* base) {
  return __builtin_amdgcn_make_buffer_rsrc((void*)base, 0, 0x7fffffff, 0x00020000);
}
__device__ __forceinline__ f32x4 attn_ld4(__amdgpu_buffer_rsrc_t rs, int idx) {
  return __builtin_amdgcn_raw_buffer_load_b128(rs, idx * 4, 0, 16 /* sc1 */);
}
__device__ __forceinline__ float attn_ld(const float* q) {
  return __hip_atomic_load(q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// Zero-sentinel hand-off: slots are all-zero when unpublished; a published value with all
// bits 0 (+0.0) is sent as -0.0, which no merge result can tell apart from +0.0.
__device__ __forceinline__ unsigned attn_canon(float x) {
  unsigned b = __float_as_uint(x);
  return b == 0u ? 0x80000000u : b;
}
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));
// sc1 buffer stores/loads of the hand-off slots; soffset carries the (uniform) slot offset.
// The poll loop re-issues its loads behind an asm memory clobber.
__device__ __forceinline__ void attn_bst(__amdgpu_buffer_rsrc_t rs, unsigned v, unsigned vo, unsigned so) {
  __builtin_amdgcn_raw_buffer_store_b32(v, rs, vo, so, 16 /* sc1 */);
}
__device__ __forceinline__ void attn_bst2(__amdgpu_buffer_rsrc_t rs, u32x2 v, unsigned vo, unsigned so) {
  __builtin_amdgcn_raw_buffer_store_b64(v, rs, vo, so, 16 /* sc1 */);
}
__device__ __forceinline__ unsigned attn_bld(__amdgpu_buffer_rsrc_t rs, unsigned vo, unsigned so) {
  return __builtin_amdgcn_raw_buffer_load_b32(rs, vo, so, 16 /* sc1 */);
}
__device__ __forceinline__ u32x2 attn_bld2(__amdgpu_buffer_rsrc_t rs, unsigned vo, unsigned so) {
  return __builtin_amdgcn_raw_buffer_load_b64(rs, vo, so, 16 /* sc1 */);
}

// ATTN key map: chunk kc (0..7) holds 121 prefix keys (968 = 8 x 121) in slots 0..120,
// then ns(kc) = 6 + (kc < 2) suffix keys (50 = 7 + 7 + 6 x 6) from suffix sb(kc) on, in
// slots 121..; the remaining slots are pad (NKEY_: masked to -inf, V = 0).
__device__ __forceinline__ unsigned attn_ns(unsigned kc) { return kc < 2u ? 7u : 6u; }
__device__ __forceinline__ unsigned attn_sb(unsigned kc) { return 6u * kc + (kc < 2u ? kc : 2u); }
__device__ __forceinline__ unsigned attn_key(unsigned kc, unsigned slot) {
  return slot < 121u ? kc * 121u + slot
                     : (slot - 121u < attn_ns(kc) ? (unsigned)NPRE_ + attn_sb(kc) + (slot - 121u)
                                                  : (unsigned)NKEY_);
}

// ATTN bf16 rounding with the gfx950 v_cvt_pk_bf16_f32 instruction: round-to-nearest-
// even with quiet NaN, bit-identical to f2bf for all 2^32 inputs (checked exhaustively),
// at a fraction of its ALU cost.
__device__ __forceinline__ us attn_f2bf(float f) {
  __bf16 b = (__bf16)f;
  return __builtin_bit_cast(us, b);
}
__device__ __forceinline__ float attn_bfr(float f) { return bf2f(attn_f2bf(f)); }

__device__ __forceinline__ float rope_inv(int i) {
  return 1.0f / powf(10000.0f, (float)(2 * i) / 256.0f);
}

__device__ __forceinline__ float gelu_tanh(float x) {
  const float kBeta = 0.7978845608028654f, kKappa = 0.044715f;
  return 0.5f * x * (1.0f + tanhf(kBeta * (x + kKappa * x * x * x)));
}

// FP32 wave-per-row linear against NV vectors held in LDS (vec[v][1024]), in two halves so
// the row's weights (4 f32x4 per lane) can be loaded before vec is ready.
__device__ __forceinline__ void row_load(const float* wrow, int lane, f32x4 wv4[4]) {
  const PI05_GLB float* __restrict__ wq = (const PI05_GLB float*)wrow;
#pragma unroll
  for (int m = 0; m < 4; m++) wv4[m] = *(const PI05_GLB f32x4*)(wq + lane * 4 + 256 * m);
}
template <int NV>
__device__ __forceinline__ void row_dot_regs(const f32x4 wv4[4], const float* vec, int lane,
                                             float out[NV]) {
  const PI05_LDS float* vl = (const PI05_LDS float*)vec;
#pragma unroll
  for (int v = 0; v < NV; v++) {
    float s = 0.f;
#pragma unroll
    for (int m = 0; m < 4; m++) {
      f32x4 e = *(const PI05_LDS f32x4*)(vl + v * H_ + lane * 4 + 256 * m);
      s += wv4[m][0] * e[0] + wv4[m][1] * e[1] + wv4[m][2] * e[2] + wv4[m][3] * e[3];
    }
    out[v] = wave_sum_dpp(s);
  }
}

// Token-row helper for INIT / FINAL: h2[t] = h1[t] = bf16(action_in(x_t)), x_t in LDS xs[32],
// and the token's 64 per-tile ssq partials into ssq_part[1] (read by QKV l == 0).
// Split in two so the weight loads (rows n = tid, tid + 512: 16 f32x4 + 2 biases) can be
// issued before the barrier that publishes xs; the store half reads xs and writes h2.
struct AinRegs { f32x4 w[2][AD_ / 4]; float b[2]; };
__device__ __forceinline__ void action_in_load(const Params& p, AinRegs& r) {
  const PI05_GLB float* __restrict__ aw = (const PI05_GLB float*)uniform_ptr(p.ain_w);
  const PI05_GLB float* __restrict__ ab = (const PI05_GLB float*)uniform_ptr(p.ain_b);
  int tx = threadIdx.x;
  __asm__ volatile("" : "+v"(tx));  // local address math (no hoisted, spilled offsets)
#pragma unroll
  for (int q = 0; q < 2; q++) {
    const int n = tx + q * NT_;
#pragma unroll
    for (int a = 0; a < AD_ / 4; a++) r.w[q][a] = *(const PI05_GLB f32x4*)(aw + n * AD_ + a * 4);
    r.b[q] = ab[n];
  }
}
__device__ __forceinline__ void action_in_store(const Params& p, const AinRegs& r,
                                                const float* xs, int t) {
  PI05_GLB us* __restrict__ h2 = (PI05_GLB us*)uniform_ptr(p.h2);
  PI05_GLB us* __restrict__ h1 = (PI05_GLB us*)uniform_ptr(p.h1);
  PI05_GLB float* __restrict__ ssqp = (PI05_GLB float*)uniform_ptr(p.ssq_part + 64 * 64);
  const PI05_LDS float* xl = (const PI05_LDS float*)xs;
  float sv[2];
#pragma unroll
  for (int q = 0; q < 2; q++) {
    float s = 0.f;
#pragma unroll
    for (int a = 0; a < AD_; a += 4) {
      const f32x4 v = r.w[q][a / 4];
      const f32x4 x = *(const PI05_LDS f32x4*)(xl + a);
      s += v[0] * x[0] + v[1] * x[1] + v[2] * x[2] + v[3] * x[3];
    }
    sv[q] = s + r.b[q];
  }
  const unsigned pk = pk_bf16(sv[0], sv[1]);
  h2[t * H_ + threadIdx.x] = (us)(pk & 0xffffu);
  h2[t * H_ + threadIdx.x + NT_] = (us)(pk >> 16);
  h1[t * H_ + threadIdx.x] = (us)(pk & 0xffffu);
  h1[t * H_ + threadIdx.x + NT_] = (us)(pk >> 16);
  // per-(token, tile) fp32 sum of squares of the 16 bf16 h values of tile tid>>4 (q = 0)
  // and (tid+512)>>4 (q = 1): 16-lane DPP row reduction, same as o_merge
  const float x[2] = {__uint_as_float(pk << 16), __uint_as_float(pk & 0xffff0000u)};
#pragma unroll
  for (int q = 0; q < 2; q++) {
    float v = x[q] * x[q];
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x141, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x140, 0xF, 0xF, false));
    if ((threadIdx.x & 15u) == 0) ssqp[t * 64 + ((threadIdx.x + q * NT_) >> 4)] = v;
  }
}
__device__ __forceinline__ void action_in_row(const Params& p, const float* xs, int t) {
  AinRegs r;
  action_in_load(p, r);
  action_in_store(p, r, xs, t);
}

// Fused adaRMS prologue + tile GEMM (QKV and GU), one call per tile: the loads of
// the prologue and the tile's weight vectors (mma_tile<4> addresses) are issued together at
// entry, so the weight round trip overlaps the prologue's instead of following it. The
// prologue's row loads use a clamped token (no branch), so the normalize waits only for
// them (vmcnt(>= NWT * 4)) with the weights still in flight. Then the normalize and
// ds_write, ONE __syncthreads, the MFMAs in mma_tile<4> order (tile 0 over all K steps,
// then tile 1), and the caller's epilogue unchanged. Same operands, MFMA order, reduction
// order and rounding points as a separate prologue + mma_tile + epilogue.
template <int NWT>
__device__ __forceinline__ void norm_tile(PI05_LDS us* Xs, const us* hsrc_, const float* ssqp_,
                                          const float* modv_, const us* const wt_[NWT],
                                          f32x4 acc[NWT][4]) {
  const PI05_GLB us* __restrict__ hsrc = (const PI05_GLB us*)uniform_ptr(hsrc_);
  const PI05_GLB float* __restrict__ ssqp = (const PI05_GLB float*)uniform_ptr(ssqp_);
  const PI05_GLB float* __restrict__ modv = (const PI05_GLB float*)uniform_ptr(modv_);
  const unsigned tid = threadIdx.x;
  const int cb = (tid & 127) * 8;
  const int r0 = __builtin_amdgcn_readfirstlane(tid >> 7);
  const int lane = tid & 63, r = lane & 15, g = lane >> 4;
  const int w = __builtin_amdgcn_readfirstlane(tid >> 6);
  // ---- all loads: mod, h rows + ssq partials (clamped rows), then the weight vectors
  f32x4 mv[2], mu[2];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    mv[h] = *(const PI05_GLB f32x4*)(modv + cb + h * 4);
    mu[h] = *(const PI05_GLB f32x4*)(modv + H_ + cb + h * 4);
  }
  s16x8 hx[PI05_PR_ROWS];
#pragma unroll
  for (int k = 0; k < PI05_PR_ROWS; k++) {
    int t = min(r0 + 4 * k, T_ - 1);
    hx[k] = *(const PI05_GLB s16x8*)(hsrc + t * H_ + cb);
  }
  // ssq partials, transposed: lane l takes row k = l >> 2 (clamped to 12) and quarter
  // q = l & 3, i.e. the 16 partials [16q, 16q + 16) of row t_k; one rsqrt per wave
  const unsigned kq = min((unsigned)lane >> 2, (unsigned)(PI05_PR_ROWS - 1));
  const unsigned tq = min((unsigned)r0 + 4u * kq, (unsigned)(T_ - 1));
  f32x4 sq[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    sq[i] = *(const PI05_GLB f32x4*)(ssqp + tq * 64u + ((unsigned)lane & 3u) * 16u + i * 4);
#ifndef PI05_W_EARLY
  // the prologue's loads land first: issuing the weights with them (PI05_W_EARLY) made GU
  // slower (j146: 11.77 -> 12.61 us), so the weights follow the landed h/ssq/mod loads and
  // overlap the normalize and the barrier
  __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
#endif
  const int woff = r * H_ + w * 32 + g * 8;
  s16x8 b[NWT][4];
#pragma unroll
  for (int j = 0; j < NWT; j++) {
    const PI05_GLB us* __restrict__ wt = (const PI05_GLB us*)uniform_ptr(wt_[j]);
#pragma unroll
    for (int i = 0; i < 4; i++) b[j][i] = *(const PI05_GLB s16x8*)(wt + woff + i * (NW_ * 32));
  }
  // ---- normalize
  float sc[8], sh[8];
#pragma unroll
  for (int e = 0; e < 8; e++) { sc[e] = 1.0f + mv[e >> 2][e & 3]; sh[e] = mu[e >> 2][e & 3]; }
  // row sum of squares: fixed order (4 quarters of 16 partials each, then a quad DPP
  // butterfly), the same value in the 4 lanes of a quad; lane 4k holds row k's rs
  float rsv;
  {
    const f32x4 s4 = (sq[0] + sq[1]) + (sq[2] + sq[3]);
    float s = (s4[0] + s4[1]) + (s4[2] + s4[3]);
    s += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(s), 0xB1, 0xF, 0xF, false));
    s += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(s), 0x4E, 0xF, 0xF, false));
    rsv = rsqrtf(s * (1.0f / H_) + 1e-6f);
  }
  // branch-free rows: k < 12 always valid (r0 + 44 < 50); only row 12 (r0 < 2) is guarded
#pragma unroll
  for (int k = 0; k < PI05_PR_ROWS; k++) {
    const int t = r0 + 4 * k;
    const float rs = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(rsv), 4 * k));
    s16x8 raw = hx[k];
    float o[8];
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = (bf2f((us)raw[e]) * rs) * sc[e] + sh[e];
    if (k < PI05_PR_ROWS - 1 || t < T_) *(PI05_LDS s16x8*)(Xs + t * XS_LD + cb) = pack_bf16x8(o);
  }
  __syncthreads();
  // ---- MFMAs (mma_tile<4> order, tile by tile)
  const PI05_LDS us* xs = Xs + w * 32 + g * 8;
#pragma unroll
  for (int j = 0; j < NWT; j++) {
#pragma unroll
    for (int mt = 0; mt < 4; mt++) acc[j][mt] = (f32x4){0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s16x4 blo = __builtin_shufflevector(b[j][i], b[j][i], 0, 1, 2, 3);
      s16x4 bhi = __builtin_shufflevector(b[j][i], b[j][i], 4, 5, 6, 7);
#pragma unroll
      for (int mt = 0; mt < 4; mt++) {
        int tok = mt * 16 + r;
        s16x8 a = (s16x8)(0);
        if (mt < 3 || tok < T_) a = *(const PI05_LDS s16x8*)(xs + tok * XS_LD + i * (NW_ * 32));
        s16x4 alo = __builtin_shufflevector(a, a, 0, 1, 2, 3);
        s16x4 ahi = __builtin_shufflevector(a, a, 4, 5, 6, 7);
        acc[j][mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(alo, blo, acc[j][mt], 0, 0, 0);
        acc[j][mt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ahi, bhi, acc[j][mt], 0, 0, 0);
      }
    }
  }
}
__device__ __forceinline__ void red_store_l(PI05_LDS float* red, const f32x4 acc[4]) {
  const unsigned tid = threadIdx.x;
  const int lane = tid & 63, r = lane & 15, g = lane >> 4;
  const int w = __builtin_amdgcn_readfirstlane(tid >> 6);
#pragma unroll
  for (int mt = 0; mt < 4; mt++)
#pragma unroll
    for (int j = 0; j < 4; j++) red[(w * 64 + mt * 16 + 4 * g + j) * 16 + r] = acc[mt][j];
}
// red_store_l without the dead token rows 50..63 (mt == 3: only rows 48, 49, i.e. g == 0,
// j < 2, are live); readers discard tok >= T_.
__device__ __forceinline__ void red_store_lv(PI05_LDS float* red, const f32x4 acc[4]) {
  const unsigned tid = threadIdx.x;
  const int lane = tid & 63, r = lane & 15, g = lane >> 4;
  const int w = __builtin_amdgcn_readfirstlane(tid >> 6);
#pragma unroll
  for (int mt = 0; mt < 4; mt++)
#pragma unroll
    for (int j = 0; j < 4; j++)
      if (mt < 3 || (j < T_ - 48 && g == 0)) red[(w * 64 + mt * 16 + 4 * g + j) * 16 + r] = acc[mt][j];
}
__device__ __forceinline__ float red_sum_l(const PI05_LDS float* red, int idx) {
  float s = 0.f;
#pragma unroll
  for (int ww = 0; ww < NW_; ww++) s += red[ww * 1024 + idx];
  return s;
}
// O split-K hand-off as a zero-sentinel sliced merge, called by every O unit (tile, K-split
// kq) after red_store + sync. Unit kq owns tokens [16kq, 16kq+16) of the tile. Slots (first
// 1 MB of part_o, all zero between ATTN's merge resets and the next ATTN publish):
// part_o[tile][dst slice][src kq][16 tok][16 col] fp32. Each unit stores its 3 foreign
// slices (sc1, +0.0 sent as -0.0, no wait), then lanes tid < 256 (element e = tid: tok
// 16kq + e/16, col e%16) poll their 3 incoming dwords until nonzero, reset them to 0 (this
// lane is the only reader), sum the 4 K-splits in fixed order s = 0..3 starting from +0.0,
// and write h' = bf16(h_old + bf16(bf16(acc)*bf16(gate))) to hdst and the token's ssq over
// the tile's 16 cols to ssqp[tok*64 + tile]. Tokens >= T_ are neither stored nor polled.
__device__ __attribute__((noinline)) void o_merge(const float* red_, float* part_, const us* __restrict__ hsrc_,
                                                  const float* __restrict__ gate_,
                                                  us* __restrict__ hdst_, float* __restrict__ ssqp_,
                                                  int tile, int kq) {
  const PI05_LDS float* red = (const PI05_LDS float*)red_;
  const PI05_GLB us* __restrict__ hsrc = (const PI05_GLB us*)uniform_ptr(hsrc_);
  const PI05_GLB float* __restrict__ gate = (const PI05_GLB float*)uniform_ptr(gate_);
  PI05_GLB us* __restrict__ hdst = (PI05_GLB us*)uniform_ptr(hdst_);
  PI05_GLB float* __restrict__ ssqp = (PI05_GLB float*)uniform_ptr(ssqp_);
  float* part = uniform_ptr(part_);
  tile = __builtin_amdgcn_readfirstlane(tile);
  kq = __builtin_amdgcn_readfirstlane(kq);
  const unsigned tid = threadIdx.x, e = tid & 255u, c = tid & 15u, n0 = tile * 16;
  const unsigned wsl = __builtin_amdgcn_readfirstlane(tid >> 8);  // 0 or 1, wave-uniform
  // publish: idx = tid + 512j, slice s = wsl + 2j
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const unsigned s = wsl + 2 * j;
    const unsigned idx = tid + 512 * j;
    if (s != (unsigned)kq && (idx >> 4) < (unsigned)T_) {
      const float v = red_sum_l(red, idx);
      attn_bst(attn_rsrc(part + (tile * 4 + s) * 1024), attn_canon(v), e * 4, kq * 1024);
    }
  }
  const unsigned tok = kq * 16 + (e >> 4);
  if (tid < 256 && tok < (unsigned)T_) {
    const us ho = hsrc[tok * H_ + n0 + c];
    const float gt = gate[n0 + c];
    const float own = red_sum_l(red, kq * 256 + e);
    const __amdgpu_buffer_rsrc_t rp = attn_rsrc(part + (tile * 4 + kq) * 1024);
    unsigned pv[4];
    while (true) {
#pragma unroll
      for (int s = 0; s < 4; s++) pv[s] = s == kq ? 1u : attn_bld(rp, e * 4, s * 1024);
      unsigned z = 0u;
#pragma unroll
      for (int s = 0; s < 4; s++) z |= (unsigned)(pv[s] == 0u);
      if (__ballot(z != 0u) == 0ull) break;
      __builtin_amdgcn_s_sleep(1);
      __asm__ volatile("" ::: "memory");
    }
#pragma unroll
    for (int s = 0; s < 4; s++)
      if (s != kq) attn_bst(rp, 0u, e * 4, s * 1024);
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < 4; s++) a += s == kq ? own : __uint_as_float(pv[s]);
    const unsigned pa = pk_bf16(a, gt);
    const float m = __uint_as_float(pa << 16) * __uint_as_float(pa & 0xffff0000u);
    const unsigned pm = pk_bf16(m, m);
    const float h = bf2f(ho) + __uint_as_float(pm << 16);
    const unsigned ph = pk_bf16(h, h);
    const float x = __uint_as_float(ph << 16);
    float v = x * x;
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x141, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x140, 0xF, 0xF, false));
    hdst[tok * H_ + n0 + c] = (us)(ph & 0xffffu);
    if (c == 0) ssqp[tok * 64 + tile] = v;
  }
}

// GU tile: act[t][n] = bf16(bfr(gelu(bfr(g))) * bfr(u)); wg_/wu_ point at this layer's
// weight row n0, act_ at act + n0.
__device__ __attribute__((noinline)) void gu_tile(us* Xs_, float* red_, const us* __restrict__ hsrc_,
                                                  const float* __restrict__ ssqp_,
                                                  const float* __restrict__ modv_,
                                                  const us* __restrict__ wg_,
                                                  const us* __restrict__ wu_, us* __restrict__ act_) {
  PI05_LDS us* Xs = (PI05_LDS us*)Xs_;
  PI05_LDS float* red = (PI05_LDS float*)red_;
  PI05_GLB us* __restrict__ act = (PI05_GLB us*)uniform_ptr(act_);
  const us* wt[2] = {wg_, wu_};
  f32x4 acc[2][4];
  norm_tile<2>(Xs, hsrc_, ssqp_, modv_, wt, acc);
  const unsigned tid = threadIdx.x;
  // one reduction pass: gate partials into red, up partials into the Xs region (32 KB of
  // its 103200 B). B1 follows every wave's red_store of acc[0], which needs its MFMAs and
  // hence all its Xs reads complete, so after B1 Xs is dead for this tile; the caller's
  // trailing __syncthreads orders these writes before the next prologue's Xs writes.
  PI05_LDS float* red2 = (PI05_LDS float*)Xs;
  red_store_lv(red, acc[0]);
  __syncthreads();  // B1
  red_store_lv(red2, acc[1]);
  float gs[2];
#pragma unroll
  for (int q = 0; q < 2; q++) gs[q] = red_sum_l(red, tid + q * NT_);
  __syncthreads();  // B2
#pragma unroll
  for (int q = 0; q < 2; q++) {
    int idx = tid + q * NT_, tok = idx >> 4, n = idx & 15;
    float us_ = bfr(red_sum_l(red2, idx));
    float gg = bfr(gelu_tanh(bfr(gs[q])));
    if (tok < T_) act[tok * FF_ + n] = f2bf(gg * us_);
  }
}
// QKV tile (l > 0): qkv[t][n] = bf16(n1 @ W^T); w_ points at the tile's weight row n0 (in
// wq, wk or wv), out_ at qkv + n0.
__device__ __attribute__((noinline)) void qkv_tile(us* Xs_, float* red_, const us* __restrict__ hsrc_,
                                                   const float* __restrict__ ssqp_,
                                                   const float* __restrict__ modv_,
                                                   const us* __restrict__ w_, us* __restrict__ out_) {
  PI05_LDS us* Xs = (PI05_LDS us*)Xs_;
  PI05_LDS float* red = (PI05_LDS float*)red_;
  PI05_GLB us* __restrict__ out = (PI05_GLB us*)uniform_ptr(out_);
  const us* wt[1] = {w_};
  f32x4 acc[1][4];
  norm_tile<1>(Xs, hsrc_, ssqp_, modv_, wt, acc);
  const unsigned tid = threadIdx.x;
  red_store_l(red, acc[0]);
  __syncthreads();
#pragma unroll
  for (int q = 0; q < 2; q++) {
    int idx = tid + q * NT_, tok = idx >> 4, n = idx & 15;
    if (tok < T_) out[tok * NQKV_ + n] = f2bf(red_sum_l(red, idx));
  }
}

extern "C" __global__ void __launch_bounds__(NT_, 1) pi05_kernel(Params p) {
  __shared__ __attribute__((aligned(16))) unsigned char smem[137216];
  __shared__ int s_valid;
  __shared__ float s_red[NW_];
  const int tid = threadIdx.x, lane = tid & 63, w = tid >> 6;
  const int r = lane & 15, g = lane >> 4;
  const int bid = blockIdx.x, nb = gridDim.x;
  const int gw = bid * NW_ + w, ngw = nb * NW_;
  BarState bs;
#ifdef PI05_TIMELINE
  int stamp = 0;
  if (tid == 0) p.timeline[(size_t)bid * PI05_NSTAMP] = wall_clock64();
#endif

  if (tid == 0) s_valid = 0;
  __syncthreads();
  {
    int c = 0;
    for (int i = tid; i < NPRE_; i += NT_) c += p.mask[i] ? 1 : 0;
    atomicAdd(&s_valid, c);
  }
  __syncthreads();
  const int pos0 = s_valid;
  bar_init(p.bar, bs);

  // ---------------- Phase 0: TIME_IN + init ----------------
  {
    // Every global load of the phase goes out first: this wave's time_in row and bias, and
    // (blocks t < 50) the noise row and the action_in weights; the fp64 embedding below
    // runs while they land.
    f32x4 tw[4];
    float tb = 0.f;
    if (gw < H_) { row_load(p.ti_w + (size_t)gw * H_, lane, tw); tb = p.ti_b[gw]; }
    AinRegs ar0;
    float nz = 0.f;
    if (bid < T_) {
      action_in_load(p, ar0);
      if (tid < AD_) nz = p.noise[bid * AD_ + tid];
    }
    for (int i = bid * NT_ + tid; i < T_ * H_; i += nb * NT_) { p.acc_o[i] = 0.f; p.acc_d[i] = 0.f; }
    for (int i = bid * NT_ + tid; i < T_ * 128; i += nb * NT_) {
      int t = i >> 7, f = i & 127;
      float ph = (float)(pos0 + t) * rope_inv(f);
      p.rope[i * 2] = bfr(cosf(ph));
      p.rope[i * 2 + 1] = bfr(sinf(ph));
    }
    float* xs = (float*)smem;
    for (int t = bid; t < T_; t += nb) {
      __syncthreads();
      if (tid < AD_) {
        const float v = t == bid ? nz : p.noise[t * AD_ + tid];
        xs[tid] = v;
        p.out[t * AD_ + tid] = v;
      }
      __syncthreads();
      if (t == bid) action_in_store(p, ar0, xs, t);
      else action_in_row(p, xs, t);
    }
    __syncthreads();
    float* emb = (float*)smem;  // [10][1024]
    // Only blocks with time_in rows (n = gw < 1024, i.e. bid < 128) need the embedding.
    // Thread tid owns frequency kk = tid: one fp64 pow for its period, then one fp64
    // sincos per step gives emb[s][kk] (sin) and emb[s][kk + 512] (cos), as torch does.
    if (bid * NW_ < H_) {
      const int kk = tid;
      const double frac =
          (kk < 256) ? (double)kk * (1.0 / 511.0) : 1.0 - (double)(511 - kk) * (1.0 / 511.0);
      const double period = 4e-3 * pow(4.0 / 4e-3, frac);
      const double inv = 1.0 / period * 2.0 * 3.14159265358979323846;
#pragma unroll 2
      for (int s = 0; s < NS_; s++) {
        const float tf = (float)(1.0 + (double)s * (-1.0 / NS_));
        double sn, cs;
        sincos((double)tf * inv, &sn, &cs);
        emb[s * H_ + kk] = (float)sn;
        emb[s * H_ + kk + 512] = (float)cs;
      }
    }
    __syncthreads();
    for (int n = gw; n < H_; n += ngw) {
      if (n != gw) { row_load(p.ti_w + (size_t)n * H_, lane, tw); tb = p.ti_b[n]; }
      float o[NS_];
      row_dot_regs<NS_>(tw, emb, lane, o);
      if (lane < NS_) {
        float v = 0.f;
#pragma unroll
        for (int s = 0; s < NS_; s++) if (s == lane) v = o[s];
        v += tb;
        p.t1[lane * H_ + n] = v / (1.0f + expf(-v));
      }
    }
  }
  PHASE_END();
  // ---------------- Phase 1: TIME_OUT ----------------
  {
    float* vec = (float*)smem;
    f32x4 tw[4];
    float tb = 0.f;
    if (gw < H_) { row_load(p.to_w + (size_t)gw * H_, lane, tw); tb = p.to_b[gw]; }
    for (int i = tid; i < NS_ * H_; i += NT_) vec[i] = p.t1[i];
    __syncthreads();
    for (int n = gw; n < H_; n += ngw) {
      if (n != gw) { row_load(p.to_w + (size_t)n * H_, lane, tw); tb = p.to_b[n]; }
      float o[NS_];
      row_dot_regs<NS_>(tw, vec, lane, o);
      if (lane < NS_) {
        float v = 0.f;
#pragma unroll
        for (int s = 0; s < NS_; s++) if (s == lane) v = o[s];
        v += tb;
        p.cond[lane * H_ + n] = v / (1.0f + expf(-v));
      }
    }
  }
  PHASE_END();
  // ---------------- Phase 2: MOD ----------------
  {
    float* vec = (float*)smem;
    for (int i = tid; i < NS_ * H_; i += NT_) vec[i] = p.cond[i];
    __syncthreads();
    // Wave gw owns rows R = gw + ngw*i; it takes them in pairs (R, R + ngw), so each vec
    // f32x4 read from LDS feeds two rows, and the next pair's weights and biases are loaded
    // before the current pair is reduced (two rows in flight beyond the pair in use).
    // Rows past the end are clamped to the last row (loaded, never stored).
    int ltid = tid;
    __asm__ volatile("" : "+v"(ltid));  // keep MOD address math local
    const int ml = ltid & 63;
    const int NR = NNORM_ * MW_;
    const PI05_LDS float* vl = (const PI05_LDS float*)vec;
    auto mod_row = [&](int R, f32x4 wv[4], float& bias) {
      const int Rc = R < NR ? R : NR - 1;
      const int norm = Rc / MW_, j = Rc % MW_;
      // branch-free base select (norm 36 = final norm, odd = ffn, even = attn; layer norm>>1)
      const int li = norm == 36 ? 0 : (norm >> 1);
      const float* wb0 = norm == 36 ? p.fin_w : (norm & 1) ? p.fn_w : p.an_w;
      const float* br = (norm == 36 ? p.fin_b : (norm & 1) ? p.fn_b : p.an_b) + li * MW_ + j;
      const PI05_GLB float* __restrict__ wq =
          (const PI05_GLB float*)(wb0 + ((size_t)li * MW_ + j) * H_);
#pragma unroll
      for (int m = 0; m < 4; m++) wv[m] = *(const PI05_GLB f32x4*)(wq + ml * 4 + 256 * m);
      bias = *(const PI05_GLB float*)br;
    };
    f32x4 wa[4], wb[4], na[4], nb4[4];
    float ba, bb, nba, nbb;
    const int gwu = __builtin_amdgcn_readfirstlane(gw);  // wave-uniform row index (SGPR)
    mod_row(gwu, wa, ba);
    mod_row(gwu + ngw, wb, bb);
    for (int R = gwu; R < NR; R += 2 * ngw) {
      mod_row(R + 2 * ngw, na, nba);
      mod_row(R + 3 * ngw, nb4, nbb);
      float va = 0.f, vb = 0.f;  // lane v < 10 keeps the reductions of vector v
#pragma unroll 5
      for (int v = 0; v < NS_; v++) {
        float x = 0.f, y = 0.f;
#pragma unroll
        for (int m = 0; m < 4; m++) {
          const f32x4 e = *(const PI05_LDS f32x4*)(vl + v * H_ + ml * 4 + 256 * m);
          x += wa[m][0] * e[0] + wa[m][1] * e[1] + wa[m][2] * e[2] + wa[m][3] * e[3];
          y += wb[m][0] * e[0] + wb[m][1] * e[1] + wb[m][2] * e[2] + wb[m][3] * e[3];
        }
        const float rx = wave_sum_dpp(x), ry = wave_sum_dpp(y);
        va = ml == v ? rx : va;
        vb = ml == v ? ry : vb;
      }
      if (ml < NS_) {
        PI05_GLB float* __restrict__ mo = (PI05_GLB float*)p.mod;
        {
          const int norm = R / MW_, j = R % MW_;
          mo[((size_t)ml * NNORM_ + norm) * MW_ + j] = va + ba;
        }
        const int R2 = R + ngw;
        if (R2 < NR) {
          const int norm = R2 / MW_, j = R2 % MW_;
          mo[((size_t)ml * NNORM_ + norm) * MW_ + j] = vb + bb;
        }
      }
#pragma unroll
      for (int m = 0; m < 4; m++) { wa[m] = na[m]; wb[m] = nb4[m]; }
      ba = nba; bb = nbb;
    }
  }
  PHASE_END();

  us* Xs = (us*)smem;
  float* red = (float*)(smem + 103424);
  const float dtf = (float)(-1.0 / NS_);

  for (int step = 0; step < NS_; step++) {
    const float* mstep = p.mod + (size_t)step * NNORM_ * MW_;
    for (int l = 0; l < NL_; l++) {
      // ---------------- QKV ----------------
      if (bid < NQKV_ / 16) {
        const float* ma = mstep + (2 * l) * MW_;
        // h1 and its ssq partials (ssq_part[1]) were written by the previous layer's DOWN
        // merge (l > 0) or by action_in_store in TIME_IN / FINAL (l == 0). One qkv_tile per
        // tile, prologue and weight loads issued together (with nb >= 160 the prologue runs
        // once per block; a smaller grid redoes it per tile)
        for (int u = bid; u < NQKV_ / 16; u += nb) {
          int n0 = u * 16;
          const us* W = n0 < QD_ ? p.wq + ((size_t)l * QD_ + n0) * H_
                      : n0 < QD_ + 256 ? p.wk + ((size_t)l * 256 + n0 - QD_) * H_
                                       : p.wv + ((size_t)l * 256 + n0 - QD_ - 256) * H_;
          qkv_tile(Xs, red, p.h1, p.ssq_part + 64 * 64, ma, W, p.qkv + n0);
          __syncthreads();
        }
      }
#ifndef PI05_NO_WARM
      else {
        // no QKV tile: warm this layer's GU weights (wg, wu) into the MALL
        warm_rows(p.wg + (size_t)l * FF_ * H_, p.wu + (size_t)l * FF_ * H_,
                  (unsigned)(bid - NQKV_ / 16), (unsigned)(nb - NQKV_ / 16),
                  (unsigned)(size_t)(__attribute__((address_space(3))) unsigned char*)smem);
      }
#endif
      PHASE_END();
      // ---------------- ATTN ----------------
#if defined(PI05_TIMELINE) && defined(PI05_ATTNSTAMP)
      // ATTN sub-stamps (instrumentation only, off by default): appended after the main
      // [grid][PI05_NSTAMP] stamps as [grid][NS_*NL_][4] = loads landed, scores+softmax
      // done, partial published, merge done (of the block's last unit).
#define ASTAMP(k)                                                                        \
  do {                                                                                   \
    if (tid == 0) p.timeline[(size_t)gridDim.x * PI05_NSTAMP + ((size_t)bid * NS_ * NL_ + \
                             step * NL_ + l) * 4 + (k)] = wall_clock64();                \
  } while (0)
#else
#define ASTAMP(k) do {} while (0)
#endif
      // unit u = (head hh, 16-query tile qt, 128-slot key chunk kc (attn_key)): 256 units. Each computes
      // chunk-local softmax stats and an unnormalised P@V partial, sends dim slice s of it
      // to unit (hh, qt, s), and merges slice kc of the 8 partials into bf16 mixed. The
      // merge polls its peers, so all 256 units must be co-resident (build() checks).
      {
        us* Qs = (us*)smem;                          // [16][264]
        float* Ss = (float*)(smem + 34848);          // [16][132]
        us* Ps = (us*)(smem + 43296);                // [16][136]
        us* Vs = (us*)(smem + 69632);                // [128][264]
        const us* pk = p.pk + (size_t)l * NPRE_ * 256;
        const us* pv = p.pv + (size_t)l * NPRE_ * 256;
        for (int u = bid; u < 256; u += nb) {
          const int hh = u >> 5, qt = (u >> 3) & 3, kc = u & 7, grp = u >> 3;
          // All of the unit's global loads are issued in one batch, before any use: this
          // lane's prefix score key, the V chunk, the Q pair and its rope cos/sin, and (one
          // pair of dims per thread, issued first) the raw suffix K and rope of the chunk's ns
          // suffix keys.
          // The suffix keys are RoPE'd cooperatively into KsS and read back after the sync.
          us* KsS = (us*)(smem + 8448);                // [7][264], between Qs and Ss
          const unsigned ukc = (unsigned)kc;
          unsigned stid = (unsigned)tid;
          __asm__ volatile("" : "+v"(stid));  // keep the key-map address math local
          const unsigned slot = ((stid >> 6) << 4) + (stid & 15u);
          const unsigned key = attn_key(ukc, slot);
          const bool ksuf = slot >= 121u && key < (unsigned)NKEY_;
          // Q tile first (its RoPE is the first use): thread = (query row tid>>5, 8 dims d0..d0+7)
          const int qi = tid >> 5, qd0 = (tid & 31) * 8, qtok = qt * 16 + qi;
          s16x8 qx = (s16x8)(0), qpr = (s16x8)(0);
          f32x4 qcs[4];
          if (qtok < T_) {
            const us* qr = p.qkv + qtok * NQKV_ + hh * 256;
            qx = *(const s16x8*)(qr + qd0);
            qpr = *(const s16x8*)(qr + (qd0 ^ 128));
            const f32x4* cs = (const f32x4*)(p.rope + (qtok * 128 + (qd0 & 127)) * 2);
#pragma unroll
            for (int j = 0; j < 4; j++) qcs[j] = cs[j];
          }
          // suffix K + rope next (fresh qkv rows, longest latency): thread -> suffix key
          // sj = tid>>6, dims sd, sd+1 and sd+128, sd+129
          const unsigned sj = stid >> 6, sd = 2u * (stid & 63u);
          const bool srope = sj < attn_ns(ukc);
          unsigned kxl = 0, kxh = 0;
          f32x4 kcs = {0.f, 0.f, 0.f, 0.f};
          if (srope) {
            const unsigned st = attn_sb(ukc) + sj;
            const us* kq = p.qkv + st * NQKV_ + QD_ + sd;
            kxl = *(const unsigned*)kq;
            kxh = *(const unsigned*)(kq + 128);
            kcs = *(const f32x4*)(p.rope + (st * 128u + sd) * 2u);
          }
          s16x8 kb[8];
          {
            const us* kp = pk + key * 256u;
#pragma unroll
            for (int ds = 0; ds < 8; ds++)
              kb[ds] = key < (unsigned)NPRE_ ? *(const s16x8*)(kp + ds * 32 + g * 8) : (s16x8)(0);
          }
          s16x8 v[8];
#pragma unroll
          for (int j = 0; j < 8; j++) {
            unsigned idx = (unsigned)tid + j * NT_, i = idx >> 5, c = (idx & 31) * 8;
            unsigned kv = attn_key(ukc, i);
            if (kv < (unsigned)NPRE_) v[j] = *(const s16x8*)(pv + kv * 256u + c);
            else if (kv < (unsigned)NKEY_) v[j] = *(const s16x8*)(p.qkv + (kv - NPRE_) * NQKV_ + QD_ + 256 + c);
            else v[j] = (s16x8)(0);
          }
          // acc_d zeroing after the load batch: its stores would otherwise sit ahead of the
          // loads in the in-order vmcnt queue (bid < 256 covers all T_*H_ elements). Only the
          // last layer: acc_d's sole writer is DOWN l = 17's atomics, its sole reader FINAL.
          if (l == NL_ - 1)
            for (int i = bid * NT_ + tid; i < T_ * H_; i += nb * NT_) p.acc_d[i] = 0.f;
          // RoPE and LDS stores after all loads are in flight
          {
            s16x8 o = (s16x8)(0);
            if (qtok < T_) {
#pragma unroll
              for (int e = 0; e < 8; e++) {
                float c = qcs[e >> 1][(e & 1) * 2], s = qcs[e >> 1][(e & 1) * 2 + 1];
                float rot = qd0 < 128 ? -bf2f((us)qpr[e]) : bf2f((us)qpr[e]);
                o[e] = (short)attn_f2bf(attn_bfr(bf2f((us)qx[e]) * c) + attn_bfr(rot * s));
              }
            }
            *(s16x8*)(Qs + qi * 264 + qd0) = o;
          }
#pragma unroll
          for (int j = 0; j < 8; j++) {
            int idx = tid + j * NT_;
            *(s16x8*)(Vs + (idx >> 5) * 264 + (idx & 31) * 8) = v[j];
          }
          if (srope) {
            unsigned lo = 0, hi = 0;
#pragma unroll
            for (int e = 0; e < 2; e++) {
              float c = kcs[2 * e], s = kcs[2 * e + 1];
              float xl = bf2f((us)(kxl >> (16 * e))), xh = bf2f((us)(kxh >> (16 * e)));
              lo |= (unsigned)attn_f2bf(attn_bfr(xl * c) + attn_bfr(-xh * s)) << (16 * e);
              hi |= (unsigned)attn_f2bf(attn_bfr(xh * c) + attn_bfr(xl * s)) << (16 * e);
            }
            *(unsigned*)(KsS + sj * 264u + sd) = lo;
            *(unsigned*)(KsS + sj * 264u + sd + 128u) = hi;
          }
          __syncthreads();
          if (ksuf) {
#pragma unroll
            for (int ds = 0; ds < 8; ds++)
              kb[ds] = *(const s16x8*)(KsS + (slot - 121u) * 264u + ds * 32 + g * 8);
          }
          ASTAMP(0);
          {  // scores: wave w -> 16 keys
            f32x4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ds = 0; ds < 8; ds++) {
              s16x8 qa = *(const s16x8*)(Qs + r * 264 + ds * 32 + g * 8);
              acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                  __builtin_shufflevector(qa, qa, 0, 1, 2, 3),
                  __builtin_shufflevector(kb[ds], kb[ds], 0, 1, 2, 3), acc, 0, 0, 0);
              acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                  __builtin_shufflevector(qa, qa, 4, 5, 6, 7),
                  __builtin_shufflevector(kb[ds], kb[ds], 4, 5, 6, 7), acc, 0, 0, 0);
            }
            bool ok = key < (unsigned)NKEY_ && (key >= (unsigned)NPRE_ || p.mask[key]);
#pragma unroll
            for (int j = 0; j < 4; j++)
              Ss[(4 * g + j) * 132 + w * 16 + r] = ok ? attn_bfr(acc[j]) * 0.0625f : -INFINITY;
          }
          __syncthreads();
          {  // chunk softmax stats: row = tid/32, 4 columns per thread
            int row = tid >> 5, c0 = tid & 31;
            float sv[4], m = -INFINITY;
#pragma unroll
            for (int q = 0; q < 4; q++) { sv[q] = Ss[row * 132 + c0 + 32 * q]; m = fmaxf(m, sv[q]); }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
            float sum = 0.f;
#pragma unroll
            for (int q = 0; q < 4; q++) {
              float e = (m == -INFINITY) ? 0.f : expf(sv[q] - m);
              sum += e;
              Ps[row * 136 + c0 + 32 * q] = attn_f2bf(e);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
            if (c0 == 0) {  // stash (m, sum) of the row in LDS (Qs is dead after the score sync)
              float* st = (float*)smem + row * 2;
              st[0] = m; st[1] = sum;
            }
          }
          __syncthreads();
          ASTAMP(1);
          {  // partial PV: wave w -> dims [32w, 32w+32)
            f32x4 oacc[2] = {};
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
              s16x8 a = *(const s16x8*)(Ps + r * 136 + ks * 32 + g * 8);
              s16x4 alo = __builtin_shufflevector(a, a, 0, 1, 2, 3);
              s16x4 ahi = __builtin_shufflevector(a, a, 4, 5, 6, 7);
#pragma unroll
              for (int q = 0; q < 2; q++) {
                int dim = (2 * w + q) * 16 + r;
                s16x4 blo, bhi;
#pragma unroll
                for (int e = 0; e < 4; e++) {
                  blo[e] = (short)Vs[(ks * 32 + g * 8 + e) * 264 + dim];
                  bhi[e] = (short)Vs[(ks * 32 + g * 8 + 4 + e) * 264 + dim];
                }
                oacc[q] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(alo, blo, oacc[q], 0, 0, 0);
                oacc[q] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(ahi, bhi, oacc[q], 0, 0, 0);
              }
            }
            // publish slice w of this chunk's partial to its merger, unit (grp, kc = w):
            // part_o[grp][slice w][chunk kc][16][32] and part_ml[grp][w][kc][16] (m, sum),
            // plain agent-scope (sc1) stores into zeroed slots, +0.0 sent as -0.0 so that
            // nonzero = published. Wave kc keeps its own slice in LDS ([16][33] fp32 at
            // smem+128, over the dead Qs; the (m, sum) stash is at smem+0).
            // opaque thread id: keeps the hand-off address math here, not hoisted out of
            // the layer loop (plan 12 regalloc lesson)
            unsigned tx = threadIdx.x;
            __asm__ volatile("" : "+v"(tx));
            const unsigned xr = tx & 15u, xg = (tx >> 4) & 3u, xl = tx & 63u;
            const int tq0 = qt * 16;
            if (w == kc) {
              float* os = (float*)(smem + 128);
#pragma unroll
              for (int q = 0; q < 2; q++)
#pragma unroll
                for (int j = 0; j < 4; j++) os[(4 * xg + j) * 33 + q * 16 + xr] = oacc[q][j];
            } else {
              const __amdgpu_buffer_rsrc_t rpo = attn_rsrc(p.part_o + ((unsigned)(grp * 8 + w) * 8 + kc) * 512);
              const unsigned vo = (xg * 128u + xr) * 4u;
#pragma unroll
              for (int q = 0; q < 2; q++)
#pragma unroll
                for (int j = 0; j < 4; j++)
                  if (tq0 + 4 * (int)xg + j < T_) attn_bst(rpo, attn_canon(oacc[q][j]), vo, (j * 32 + q * 16) * 4);
              if (xl < 16u && tq0 + (int)xl < T_) {
                const float* st = (const float*)smem + xl * 2;
                u32x2 v = {attn_canon(st[0]), attn_canon(st[1])};
                attn_bst2(attn_rsrc(p.part_ml + ((unsigned)(grp * 8 + w) * 8 + kc) * 32), v, xl * 8u, 0);
              }
            }
          }
          // LDS-only block barrier (own slice + stash); no wait on the publish stores
          __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
          ASTAMP(2);
          {
            // merge slice kc of the group: lane = (row 2w + lane/32, dim lane%32). Poll the
            // 7 peer slots (sc1 loads) until every dword is nonzero, then reset them to 0
            // (each dword has this lane as its only reader), then the fixed-order c = 0..7
            // merge, own chunk from LDS. Unit kc is the only writer of these mixed dims.
            unsigned mx = threadIdx.x;
            __asm__ volatile("" : "+v"(mx));
            const unsigned mrow = mx >> 5, md = mx & 31u, t = qt * 16 + mrow;
            if (t < T_) {
              const __amdgpu_buffer_rsrc_t rpo = attn_rsrc(p.part_o + (unsigned)(grp * 8 + kc) * 8 * 512);
              const __amdgpu_buffer_rsrc_t rpm = attn_rsrc(p.part_ml + (unsigned)(grp * 8 + kc) * 8 * 32);
              const unsigned vo = (mrow * 32 + md) * 4, vm = mrow * 8;
              const unsigned need = 0xffu & ~(1u << kc);
              unsigned ov[8];
              u32x2 mlv[8];
              while (true) {
#pragma unroll
                for (int c = 0; c < 8; c++) { ov[c] = attn_bld(rpo, vo, c * 2048); mlv[c] = attn_bld2(rpm, vm, c * 128); }
                unsigned z = 0u;
#pragma unroll
                for (int c = 0; c < 8; c++)
                  z |= (unsigned)((ov[c] == 0u) | (mlv[c][0] == 0u) | (mlv[c][1] == 0u)) << c;
                if (__ballot((z & need) != 0u) == 0ull) break;
                __builtin_amdgcn_s_sleep(1);
                __asm__ volatile("" ::: "memory");
              }
#pragma unroll
              for (int c = 0; c < 8; c++)
                if (c != kc) {
                  attn_bst(rpo, 0u, vo, c * 2048);
                  if (md == 0) attn_bst2(rpm, (u32x2){0u, 0u}, vm, c * 128);
                }
              const float* st = (const float*)smem + mrow * 2;
              const float om = st[0], ol = st[1];
              const float oo = ((const float*)(smem + 128))[mrow * 33 + md];
              float mc[8], lc[8], oc[8];
#pragma unroll
              for (int c = 0; c < 8; c++) {
                mc[c] = c == kc ? om : __uint_as_float(mlv[c][0]);
                lc[c] = c == kc ? ol : __uint_as_float(mlv[c][1]);
                oc[c] = c == kc ? oo : __uint_as_float(ov[c]);
              }
              float M = -INFINITY;
#pragma unroll
              for (int c = 0; c < 8; c++) M = fmaxf(M, mc[c]);
              float L = 0.f, O = 0.f;
#pragma unroll
              for (int c = 0; c < 8; c++) {
                float sc = (mc[c] == -INFINITY) ? 0.f : expf(mc[c] - M);
                L += lc[c] * sc;
                O += oc[c] * sc;
              }
              float iL = 1.0f / L;
              p.mixed[t * QD_ + hh * 256 + kc * 32 + md] = attn_f2bf(O * iL);
            }
          }
          __syncthreads();
          ASTAMP(3);
        }
      }
      PHASE_END();
      // ---------------- O ----------------
      for (int u = bid; u < 256; u += nb) {
        int n0 = (u >> 2) * 16, kq = u & 3;
        stage_rows<512>(Xs, p.mixed, QD_, kq * 512);
        __syncthreads();
        f32x4 acc[4] = {};
        mma_tile<2>(acc, p.wo + ((size_t)l * H_ + n0 + r) * QD_ + kq * 512 + w * 32 + g * 8,
                    Xs + w * 32 + g * 8, r);
        red_store(acc, red, w, lane);
        __syncthreads();
        o_merge(red, p.part_o, p.h1, mstep + (2 * l) * MW_ + 2 * H_, p.h2, p.ssq_part, u >> 2, kq);
        __syncthreads();
      }
      PHASE_END();
      // ---------------- GU ----------------
      {
        // one gu_tile per tile: prologue and weight loads issued together. With nb == 256
        // (one tile per block, u == bid) the prologue runs once; a smaller grid redoes it
        // per tile (same Xs), which keeps a single call site.
        for (int u = bid; u < FF_ / 16; u += nb) {
          gu_tile(Xs, red, p.h2, p.ssq_part, mstep + (2 * l + 1) * MW_,
                  p.wg + ((size_t)l * FF_ + u * 16) * H_, p.wu + ((size_t)l * FF_ + u * 16) * H_,
                  p.act + u * 16);
          __syncthreads();
        }
      }
      PHASE_END();
      // ---------------- DOWN ----------------
      {
        for (int u = bid; u < 256; u += nb) {
          int n0 = (u >> 2) * 16, kq = u & 3;
          stage_rows<1024>(Xs, p.act, FF_, kq * 1024);
          __syncthreads();
          f32x4 acc[4] = {};
          mma_tile<4>(acc, p.wd + ((size_t)l * H_ + n0 + r) * FF_ + kq * 1024 + w * 32 + g * 8,
                      Xs + w * 32 + g * 8, r);
          red_store(acc, red, w, lane);
          __syncthreads();
          if (l < NL_ - 1) {
            // sliced zero-sentinel merge (as O) in the second MB of part_o: h1 = h2 + gated
            // acc and ssq_part[1]
            o_merge(red, p.part_o + 64 * 4 * 4 * 256, p.h2, mstep + (2 * l + 1) * MW_ + 2 * H_, p.h1,
                    p.ssq_part + 64 * 64, u >> 2, kq);
          } else {
            // the last layer's h stays h2 + acc_d (zeroed in this layer's ATTN), which FINAL reads
            for (int idx = tid; idx < 1024; idx += NT_) {
              int tok = idx >> 4, n = idx & 15;
              if (tok < T_) atomicAdd(p.acc_d + tok * H_ + n0 + n, red_sum(red, idx));
            }
          }
          __syncthreads();
        }
      }
      PHASE_END();
    }
    // ---------------- FINAL ----------------
    // Block = token t < 50. Every global load of the token (h2, acc_d, gate, final-norm
    // scale/shift, out, aout_b and the wave's 4 action_out rows as 16 f32x4) is issued in
    // one batch through __restrict__ locals; bf16 rounding is the packed v_cvt_pk_bf16_f32.
    {
      float* nrm = (float*)smem;          // [1024]
      float* xs = (float*)(smem + 4096);  // [32]
      const PI05_GLB float* __restrict__ gate =
          (const PI05_GLB float*)uniform_ptr(mstep + (2 * NL_ - 1) * MW_ + 2 * H_);
      const PI05_GLB float* __restrict__ mf = (const PI05_GLB float*)uniform_ptr(mstep + 36 * MW_);
      const PI05_GLB us* __restrict__ h2r = (const PI05_GLB us*)uniform_ptr(p.h2);
      const PI05_GLB float* __restrict__ accr = (const PI05_GLB float*)uniform_ptr(p.acc_d);
      const PI05_GLB float* __restrict__ aw = (const PI05_GLB float*)uniform_ptr(p.aout_w);
      const PI05_GLB float* __restrict__ ab = (const PI05_GLB float*)uniform_ptr(p.aout_b);
      PI05_GLB float* __restrict__ outp = (PI05_GLB float*)uniform_ptr(p.out);
      PI05_LDS float* nrl = (PI05_LDS float*)nrm;
      for (int t = bid; t < T_; t += nb) {
        int tid = threadIdx.x;
        __asm__ volatile("" : "+v"(tid));  // keep the FINAL addresses local (no hoisted spills)
        const int lane = tid & 63, w = tid >> 6;
        const int k0 = tid, k1 = tid + NT_;
        const us hb0 = h2r[t * H_ + k0], hb1 = h2r[t * H_ + k1];
        const float ac0 = accr[t * H_ + k0], ac1 = accr[t * H_ + k1];
        const float g0 = gate[k0], g1 = gate[k1];
        const float sc0 = mf[k0], sc1 = mf[k1], sh0 = mf[H_ + k0], sh1 = mf[H_ + k1];
        const int a0 = w * 4;
        f32x4 wa[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int m = 0; m < 4; m++)
            wa[j][m] = *(const PI05_GLB f32x4*)(aw + (a0 + j) * H_ + lane * 4 + 256 * m);
        const int la = a0 + (lane & 3);
        const float xo = outp[t * AD_ + la];
        const float bo = ab[la];
        // h = bf16(h2 + bf16(bf16(acc) * bf16(gate)))
        float hv[2];
        {
          unsigned pa = pk_bf16(ac0, ac1), pg = pk_bf16(g0, g1);
          float m0 = __uint_as_float(pa << 16) * __uint_as_float(pg << 16);
          float m1 = __uint_as_float(pa & 0xffff0000u) * __uint_as_float(pg & 0xffff0000u);
          unsigned pm = pk_bf16(m0, m1);
          float x0 = bf2f(hb0) + __uint_as_float(pm << 16);
          float x1 = bf2f(hb1) + __uint_as_float(pm & 0xffff0000u);
          unsigned px = pk_bf16(x0, x1);
          hv[0] = __uint_as_float(px << 16);
          hv[1] = __uint_as_float(px & 0xffff0000u);
        }
        float ss = wave_sum_dpp(hv[0] * hv[0] + hv[1] * hv[1]);
        if (lane == 0) s_red[w] = ss;
        __syncthreads();
        ss = 0.f;
        for (int i = 0; i < NW_; i++) ss += s_red[i];
        const float rs = rsqrtf(ss * (1.0f / H_) + 1e-6f);
        {
          float n0 = (hv[0] * rs) * (1.0f + sc0) + sh0;
          float n1 = (hv[1] * rs) * (1.0f + sc1) + sh1;
          unsigned pn = pk_bf16(n0, n1);
          nrl[k0] = __uint_as_float(pn << 16);
          nrl[k1] = __uint_as_float(pn & 0xffff0000u);
        }
        __syncthreads();
        f32x4 nv[4];
#pragma unroll
        for (int m = 0; m < 4; m++) nv[m] = *(const PI05_LDS f32x4*)(nrl + lane * 4 + 256 * m);
        float sj[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          float s = 0.f;
#pragma unroll
          for (int m = 0; m < 4; m++)
            s += wa[j][m][0] * nv[m][0] + wa[j][m][1] * nv[m][1] + wa[j][m][2] * nv[m][2] +
                 wa[j][m][3] * nv[m][3];
          sj[j] = wave_sum_dpp(s);
        }
        if (lane < 4) {
          const float s = lane == 0 ? sj[0] : lane == 1 ? sj[1] : lane == 2 ? sj[2] : sj[3];
          const float xn = xo + dtf * (s + bo);
          outp[t * AD_ + la] = xn;
          xs[la] = xn;
        }
        __syncthreads();
        if (step + 1 < NS_) action_in_row(p, xs, t);
        __syncthreads();
      }
    }
    if (step + 1 < NS_) PHASE_END();
  }
  STAMP();
  // reset barrier state: the last block to exit (all others are past their final wait)
  __syncthreads();
  if (tid == 0) {
    unsigned old = __hip_atomic_fetch_add(p.bar + 64, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (old == (unsigned)nb - 1) {
      for (int x = 0; x < 8; x++) {
        __hip_atomic_store(p.bar + BAR_XARR(x), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(p.bar + BAR_XREL(x), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(p.bar + BAR_XMEM(x), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
      __hip_atomic_store(p.bar, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(p.bar + 64, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

void launch(std::vector<int64_t> ptrs, int64_t nblocks, int64_t stream) {
  Params p;
  const void** f = (const void**)&p;
  for (size_t i = 0; i < ptrs.size(); i++) f[i] = (const void*)ptrs[i];
  hipLaunchKernelGGL(pi05_kernel, dim3((unsigned)nblocks), dim3(NT_), 0, (hipStream_t)stream, p);
}
