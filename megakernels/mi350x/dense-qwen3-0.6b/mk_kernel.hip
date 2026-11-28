// Qwen3-0.6B decode step (batch 1, context 128) as one persistent megakernel.
//
// One block per CU (256 blocks), no grid barriers. Every cross-block
// activation is written as a tagged 64-bit word {fp32 value, epoch} into a
// buffer that is written exactly once per call (one buffer per layer and
// phase), and consumers spin on the tags of exactly the words they need
// (dataflow). The epoch comes from a monotonic per-call arrival counter, so
// nothing is ever reset by the host.
//
// Per layer:
//   A  rmsnorm(ln1) (redundant, per block) + QKV matvec   -> QKV[l]
//   B  qk-norm + rope + kv write + attention (16 blocks)  -> ATT[l]
//   C  o-proj + residual                                  -> X1[l]
//   D  rmsnorm(ln2) (redundant) + gate/up + silu*up       -> H[l]
//   E  down + residual                                    -> X[l+1]
// then F: final rmsnorm + LM head + per-block argmax, G: global argmax.
//
// Each block's weight slice for the next phase is loaded into registers
// before the block waits for that phase's inputs (split arrive/wait), so the
// weight stream overlaps the dependency latency.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define HID 1024
#define NQH 16
#define NKVH 8
#define HD 128
#define QDIM (NQH * HD)
#define KDIM (NKVH * HD)
#define QKVDIM (QDIM + 2 * KDIM)
#define INTER 3072
#define NLAYER 28
#define VOCAB 151936
#define CTX 128
#define NBLK 256
#define NTHREADS 512
#define NWAVES (NTHREADS / 64)
#define EPS 1e-6f

#define NPHASE_PER_LAYER 5
#define TL_SLOTS (1 + NLAYER * NPHASE_PER_LAYER + 2)

typedef uint16_t bf16_t;

__device__ __forceinline__ float bf2f(uint32_t u16) { return __uint_as_float(u16 << 16); }
__device__ __forceinline__ bf16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest even (no NaN inputs here)
  return (bf16_t)(u >> 16);
}

struct Params {
  const int64_t* token;
  const bf16_t *ln1, *wq, *wk, *wv, *qn, *kn, *wo, *ln2, *wg, *wu, *wd, *fnorm, *embed;
  const bf16_t *kcache, *vcache;
  float* logits;
  int64_t* next_token;
  bf16_t *k_write, *v_write;
  uint64_t* ws;                    // tagged workspace
  unsigned long long* bar;         // monotonic per-call arrival counter
  unsigned long long* timeline;    // [2][grid][TL_SLOTS] end, start marks (MK_TIMELINE only)
};

// tagged workspace layout (64-bit words)
#define L_QKV 0
#define L_ATT (L_QKV + QKVDIM)
#define L_X1 (L_ATT + QDIM)
#define L_H (L_X1 + HID)
#define L_X (L_H + INTER)          // output of E = input of next layer
#define L_SIZE (L_X + HID)
#define WS_BEST (NLAYER * L_SIZE)  // [NBLK][2] (value, index)

#ifdef MK_TIMELINE
// Start marks are kept in LDS (thread 0) and written to global memory by the
// next tl_mark/tl_start: a global store right after a poll would sit in the
// wave's vmcnt and be waited for by the phase's next s_waitcnt vmcnt(0), so
// the instrumentation would stretch the phase it measures (plan 35).
__shared__ unsigned long long tl_pend_t;
__shared__ int tl_pend_slot;
__device__ __forceinline__ void tl_flush(const Params& p) {
  if (tl_pend_slot >= 0) {
    p.timeline[(gridDim.x + blockIdx.x) * TL_SLOTS + tl_pend_slot] = tl_pend_t;
    tl_pend_slot = -1;
  }
}
#endif
__device__ __forceinline__ void tl_init() {
#ifdef MK_TIMELINE
  if (threadIdx.x == 0) tl_pend_slot = -1;
#endif
}

__device__ __forceinline__ void tl_mark(const Params& p, int slot) {
#ifdef MK_TIMELINE
  if (threadIdx.x == 0) {
    const unsigned long long t = wall_clock64();
    tl_flush(p);
    p.timeline[blockIdx.x * TL_SLOTS + slot] = t;
  }
#endif
}

// start-of-phase mark (taken once the phase's inputs have arrived), second plane
__device__ __forceinline__ void tl_start(const Params& p, int slot) {
#ifdef MK_TIMELINE
  if (threadIdx.x == 0) {
    const unsigned long long t = wall_clock64();
    tl_flush(p);
    tl_pend_t = t;
    tl_pend_slot = slot;
  }
#endif
}

// Agent-scope (device-coherent) 64-bit accesses: bypass the non-coherent
// per-XCD caches, and a 64-bit word is single-copy atomic, so value and tag
// are always seen together.
__device__ __forceinline__ uint64_t ld_tag(const uint64_t* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void st_tag(uint64_t* p, float v, uint32_t ep) {
  __hip_atomic_store(p, ((uint64_t)ep << 32) | __float_as_uint(v), __ATOMIC_RELAXED,
                     __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ bool tag_ok(uint64_t v, uint32_t ep) { return (uint32_t)(v >> 32) == ep; }

// Wait for NE*NTHREADS tagged words src[0..) of this epoch and copy the values
// to LDS dst. All loads are issued at once; only stale words are re-polled.
template <int NE>
__device__ __forceinline__ void wait_vec(const uint64_t* src, float* dst, uint32_t ep) {
  uint64_t v[NE];
#pragma unroll
  for (int k = 0; k < NE; ++k) v[k] = ld_tag(src + threadIdx.x + k * NTHREADS);
  while (true) {
    bool ok = true;
#pragma unroll
    for (int k = 0; k < NE; ++k) ok &= tag_ok(v[k], ep);
    if (ok) break;
    __builtin_amdgcn_s_sleep(1);
#pragma unroll
    for (int k = 0; k < NE; ++k)
      if (!tag_ok(v[k], ep)) v[k] = ld_tag(src + threadIdx.x + k * NTHREADS);
  }
  __syncthreads();  // previous users of dst are done
#pragma unroll
  for (int k = 0; k < NE; ++k) dst[threadIdx.x + k * NTHREADS] = __uint_as_float((uint32_t)v[k]);
  __syncthreads();
}

#ifndef H_DELAY
#define H_DELAY 55  // wall-clock ticks (10 ns) from t_ref to E's first H poll
#endif
// wait_vec for E's H input: the first poll round is held until H_DELAY ticks
// after t_ref (taken right after D's s_gu barrier, when this block's own H
// store issues), so it reads memory once H is visible; stale words are still
// tag-checked and re-polled, with no s_sleep between rounds.
// pre() runs after the first round of loads is issued, before the poll loop
// (work that overlaps the wait). No barrier before the LDS writes: the only
// caller's last reads of dst (D's dots) are ordered by D's s_gu barrier.
template <int NE, class F>
__device__ __forceinline__ void wait_vec_h(const uint64_t* src, float* dst, uint32_t ep,
                                           uint64_t t_ref, F pre) {
  while (wall_clock64() - t_ref < (uint64_t)H_DELAY) __builtin_amdgcn_s_sleep(1);
  uint64_t v[NE];
#pragma unroll
  for (int k = 0; k < NE; ++k) v[k] = ld_tag(src + threadIdx.x + k * NTHREADS);
  pre();
  while (true) {
    bool ok = true;
#pragma unroll
    for (int k = 0; k < NE; ++k) ok &= tag_ok(v[k], ep);
    if (ok) break;
#pragma unroll
    for (int k = 0; k < NE; ++k)
      if (!tag_ok(v[k], ep)) v[k] = ld_tag(src + threadIdx.x + k * NTHREADS);
  }
#pragma unroll
  for (int k = 0; k < NE; ++k) dst[threadIdx.x + k * NTHREADS] = __uint_as_float((uint32_t)v[k]);
  __syncthreads();
}

#ifndef ATT_CA
#define ATT_CA 30  // ticks (10 ns) from attention blocks' post-phase_attn stamp to C's first ATT poll (sweep: 0 loses the gain, 30 -1.0%, 60 -0.9%)
#endif
#ifndef ATT_CN
#define ATT_CN 280  // ticks (10 ns) from non-attention blocks' B-start stamp t0 to C's first ATT poll (sweep: 220-340 flat -0.8..-1.0%, 420 +2.1%)
#endif
// wait_vec for C's ATT input: the first poll round is held until `delay`
// ticks after t_ref; stale words are still tag-checked and re-polled, with no
// s_sleep between rounds. Only timing: correctness does not depend on delay.
template <int NE>
__device__ __forceinline__ void wait_vec_t(const uint64_t* src, float* dst, uint32_t ep,
                                           uint64_t t_ref, uint64_t delay) {
  while (wall_clock64() - t_ref < delay) __builtin_amdgcn_s_sleep(1);
  uint64_t v[NE];
#pragma unroll
  for (int k = 0; k < NE; ++k) v[k] = ld_tag(src + threadIdx.x + k * NTHREADS);
  while (true) {
    bool ok = true;
#pragma unroll
    for (int k = 0; k < NE; ++k) ok &= tag_ok(v[k], ep);
    if (ok) break;
#pragma unroll
    for (int k = 0; k < NE; ++k)
      if (!tag_ok(v[k], ep)) v[k] = ld_tag(src + threadIdx.x + k * NTHREADS);
  }
  __syncthreads();  // previous users of dst are done
#pragma unroll
  for (int k = 0; k < NE; ++k) dst[threadIdx.x + k * NTHREADS] = __uint_as_float((uint32_t)v[k]);
  __syncthreads();
}

// Wave reductions for phase B on DPP and readlane instead of ds_bpermute
// (__shfl_xor): each ds_bpermute is an LDS round trip, and B's critical path
// had chains of them. dpp_add<ctrl>(v) = v + v[lane permuted by ctrl].
template <int ctrl>
__device__ __forceinline__ float dpp_mov(float v) {
  return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), ctrl, 0xf, 0xf, false));
}
#define DPP_XOR1 0xb1      // quad_perm [1,0,3,2]
#define DPP_XOR2 0x4e      // quad_perm [2,3,0,1]
#define DPP_HMIRROR 0x141  // row_half_mirror: lane i <-> 7-i in each 8
#define DPP_MIRROR 0x140   // row_mirror: lane i <-> 15-i in each row of 16
// Sum over the wave as a butterfly over xor 1, 2, 4, 8, then the rows as
// (0+1)+(2+3): after xor 1 and 2 the lanes of a quad are equal, so the mirrors
// pair each lane with an equal of its xor 4 and xor 8 partner. Same values as
// wave_sum up to fp32 summation order (wave_sum goes xor 32 first). The result
// is wave-uniform.
__device__ __forceinline__ float wave_sum_dpp(float v) {
  v += dpp_mov<DPP_XOR1>(v);
  v += dpp_mov<DPP_XOR2>(v);
  v += dpp_mov<DPP_HMIRROR>(v);
  v += dpp_mov<DPP_MIRROR>(v);
  const float r0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
  const float r1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
  const float r2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 32));
  const float r3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 48));
  return (r0 + r1) + (r2 + r3);
}
// Max over a wave whose lanes are equal within each quad (xor 4 .. 32).
__device__ __forceinline__ float wave_max4_dpp(float m) {
  m = fmaxf(m, dpp_mov<DPP_HMIRROR>(m));
  m = fmaxf(m, dpp_mov<DPP_MIRROR>(m));
  const float r0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m), 0));
  const float r1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m), 16));
  const float r2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m), 32));
  const float r3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m), 48));
  return fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
}

// One argmax combine step on (value, index) pairs with the partner lane
// given by the DPP control: larger value wins, lowest index on ties.
template <int ctrl>
__device__ __forceinline__ void argmax_step(float& b, int& i) {
  const float ob = dpp_mov<ctrl>(b);
  const int oi = __builtin_amdgcn_update_dpp(0, i, ctrl, 0xf, 0xf, false);
  if (ob > b || (ob == b && oi < i)) { b = ob; i = oi; }
}
// Wave argmax (lowest index on ties), wave-uniform result. After the quad
// steps the lanes of a quad hold equal pairs, so the mirrors combine each lane
// with its xor 4 / xor 8 group; then the 4 rows are combined in scalars. The
// combine is commutative and associative (a total order on (value, -index)),
// so the result equals the xor-butterfly one.
__device__ __forceinline__ void wave_argmax_dpp(float& b, int& i) {
  argmax_step<DPP_XOR1>(b, i);
  argmax_step<DPP_XOR2>(b, i);
  argmax_step<DPP_HMIRROR>(b, i);
  argmax_step<DPP_MIRROR>(b, i);
  float bb = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(b), 0));
  int bi = __builtin_amdgcn_readlane(i, 0);
#pragma unroll
  for (int r = 16; r < 64; r += 16) {
    const float ob = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(b), r));
    const int oi = __builtin_amdgcn_readlane(i, r);
    if (ob > bb || (ob == bb && oi < bi)) { bb = ob; bi = oi; }
  }
  b = bb;
  i = bi;
}

__shared__ float s_red[NWAVES];

// wait_vec for an rmsnorm input (HID words, 2 per thread) with the norm folded
// into the LDS copy: dst = x * w (not yet scaled by rstd), res[0..3] = raw
// x[r0 .. r0+3] (the residual rows of this block), and each wave's partial
// sum of squares in s_red. After the return (one barrier),
// rstd_from_red() gives the rms factor, applied to the dot products instead of
// x: dot(w, x*ln) * rstd. Stale words are re-polled with no s_sleep
// between rounds (as in wait_vec_t); the callers' timed first polls stay.
// This removes rms_inplace's LDS pass and its two
// barriers, and wait_vec's first barrier, from the path between the input
// poll and the first dot.
// s_red: the previous reader (rstd_from_red of the previous A/D or block_sum)
// is separated from this write by at least one barrier.
__device__ __forceinline__ void wait_vec_rms(const uint64_t* src, float* dst, uint32_t ep,
                                             const float (&nw)[HID / NTHREADS], float* res, int r0) {
  constexpr int NE = HID / NTHREADS;
  uint64_t v[NE];
#pragma unroll
  for (int k = 0; k < NE; ++k) v[k] = ld_tag(src + threadIdx.x + k * NTHREADS);
  while (true) {
    bool ok = true;
#pragma unroll
    for (int k = 0; k < NE; ++k) ok &= tag_ok(v[k], ep);
    if (ok) break;
#pragma unroll
    for (int k = 0; k < NE; ++k)
      if (!tag_ok(v[k], ep)) v[k] = ld_tag(src + threadIdx.x + k * NTHREADS);
  }
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < NE; ++k) { const float x = __uint_as_float((uint32_t)v[k]); ss += x * x; }
  ss = wave_sum_dpp(ss);
  // No barrier before the writes (unlike wait_vec): both callers follow a
  // phase (C, E) whose last act read is followed by a block barrier, res is
  // a per-phase buffer (A: s_resA, read in C; D: s_resD, read in E), and the
  // last s_red read (rstd_from_red of the other phase) is also behind one.
#pragma unroll
  for (int k = 0; k < NE; ++k) {
    const int i = threadIdx.x + k * NTHREADS;
    const float x = __uint_as_float((uint32_t)v[k]);
    dst[i] = x * nw[k];
    if ((unsigned)(i - r0) < 4u) res[i - r0] = x;
  }
  if ((threadIdx.x & 63) == 0) s_red[threadIdx.x >> 6] = ss;
  __syncthreads();
}
// Same as wait_vec_rms for an x already in LDS (layer 0's embedding row).
__device__ __forceinline__ void fold_rms_lds(float* xs, const float (&nw)[HID / NTHREADS], float* res,
                                             int r0) {
  constexpr int NE = HID / NTHREADS;
  float x[NE];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < NE; ++k) { x[k] = xs[threadIdx.x + k * NTHREADS]; ss += x[k] * x[k]; }
  ss = wave_sum_dpp(ss);
  __syncthreads();
#pragma unroll
  for (int k = 0; k < NE; ++k) {
    const int i = threadIdx.x + k * NTHREADS;
    xs[i] = x[k] * nw[k];
    if ((unsigned)(i - r0) < 4u) res[i - r0] = x[k];
  }
  if ((threadIdx.x & 63) == 0) s_red[threadIdx.x >> 6] = ss;
  __syncthreads();
}
__device__ __forceinline__ float rstd_from_red() {
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NWAVES; ++i) t += s_red[i];
  return rsqrtf(t / HID + EPS);
}

// 8 bf16 weights . 8 fp32 activations
__device__ __forceinline__ float dot8(uint4 w, const float* x) {
  float4 x0 = *(const float4*)x, x1 = *(const float4*)(x + 4);
  float acc = bf2f(w.x & 0xffff) * x0.x + bf2f(w.x >> 16) * x0.y;
  acc += bf2f(w.y & 0xffff) * x0.z + bf2f(w.y >> 16) * x0.w;
  acc += bf2f(w.z & 0xffff) * x1.x + bf2f(w.z >> 16) * x1.y;
  acc += bf2f(w.w & 0xffff) * x1.z + bf2f(w.w >> 16) * x1.w;
  return acc;
}
// dot8 on pre-unpacked fp32 weights (same expression shape, term for term)
__device__ __forceinline__ float dot8f(const float* k, const float* x) {
  float4 x0 = *(const float4*)x, x1 = *(const float4*)(x + 4);
  float acc = k[0] * x0.x + k[1] * x0.y;
  acc += k[2] * x0.z + k[3] * x0.w;
  acc += k[4] * x1.x + k[5] * x1.y;
  acc += k[6] * x1.z + k[7] * x1.w;
  return acc;
}
__device__ __forceinline__ uint4 ldw(const bf16_t* p) { return *(const uint4*)p; }

__device__ __forceinline__ float block_sum(float v) {
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  // No barrier before the s_red write: every caller (rms_inplace) is entered
  // after a barrier that follows the previous block_sum's s_red reads
  // (rms_inplace ends with one).
  v = wave_sum_dpp(v);
  if (lane == 0) s_red[wave] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NWAVES; ++i) t += s_red[i];
  return t;
}

// xs (raw x, HID floats in LDS) -> rmsnorm(x) * w, in place. The norm weights
// (2 per thread, i = tid + k*NTHREADS) are loaded by the caller before it
// issues any next-phase weight prefetch: loads complete in order, so a global
// load issued after the prefetch would wait for it.
__device__ __forceinline__ void ld_norm(const bf16_t* w, float (&nw)[HID / NTHREADS]) {
#pragma unroll
  for (int k = 0; k < HID / NTHREADS; ++k) nw[k] = bf2f(w[threadIdx.x + k * NTHREADS]);
}
__device__ __forceinline__ void rms_inplace(float* xs, const float (&nw)[HID / NTHREADS]) {
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < HID / NTHREADS; ++k) { float v = xs[threadIdx.x + k * NTHREADS]; ss += v * v; }
  float r = rsqrtf(block_sum(ss) / HID + EPS);
#pragma unroll
  for (int k = 0; k < HID / NTHREADS; ++k) {
    const int i = threadIdx.x + k * NTHREADS;
    xs[i] = xs[i] * r * nw[k];
  }
  __syncthreads();
}

// ---------------- weight slices (block b, wave w, lane) ----------------
// QKV: rows 16b + 2w + {0,1}, K = HID (2 x uint4 per row per lane)
__device__ __forceinline__ const bf16_t* qkv_row(const Params& p, int l, int r) {
  if (r < QDIM) return p.wq + ((size_t)l * QDIM + r) * HID;
  if (r < QDIM + KDIM) return p.wk + ((size_t)l * KDIM + (r - QDIM)) * HID;
  return p.wv + ((size_t)l * KDIM + (r - QDIM - KDIM)) * HID;
}
__device__ __forceinline__ void load_qkv(const Params& p, int l, uint4 (&w)[4]) {
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  const int r0 = blockIdx.x * 16 + wave * 2;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const bf16_t* row = qkv_row(p, l, r0 + j);
    w[2 * j] = ldw(row + lane * 8);
    w[2 * j + 1] = ldw(row + 512 + lane * 8);
  }
}
// O: row 4b + w/2, K half (w&1) of QDIM -> 2 x uint4
__device__ __forceinline__ void load_o(const Params& p, int l, uint4 (&w)[2]) {
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  const bf16_t* row = p.wo + ((size_t)l * HID + blockIdx.x * 4 + (wave >> 1)) * QDIM + (wave & 1) * 1024;
  w[0] = ldw(row + lane * 8);
  w[1] = ldw(row + 512 + lane * 8);
}
// gate/up: list i in [0,24): i<12 gate row 12b+i, else up row 12b+i-12; wave w does 3w..3w+2
// Staged in LDS (plan 27): 6 uint4 per lane (rows 3w+j, K halves), moved
// by LDS DMA (global_load_lds dwordx4, no VGPRs) into gu_lds laid out
// [wave][j][half][lane], so each wave writes and later reads only its own
// 6 x 64 uint4. Issued a phase window ahead (in B's idle window), so D's X1
// poll is not queued behind 48 KB/block of weight loads; lds_gu copies the
// wave's rows to registers after the X1 store.
#ifndef POLL_D1
#define POLL_D1 45  // wall-clock ticks (10 ns) from own X1 store to D's first X1 poll (sweep: 30 -0.9%, 45/60 -1.6%, 75 -1.2%)
#endif
#ifndef POLL_D
#define POLL_D 110  // wall-clock ticks (10 ns) from own X store to A's first X poll (sweep: 85-125 gain, 140+ loses)
#endif
#ifndef GU_DELAY
#define GU_DELAY 100  // wall-clock ticks (10 ns)
#endif
#ifndef GU_STEP
#define GU_STEP 20
#endif
__device__ __forceinline__ void dma_gu(const Params& p, int l, uint4* gu_lds) {
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int i = wave * 3 + j;
    const bf16_t* row = (i < 12 ? p.wg + ((size_t)l * INTER + blockIdx.x * 12 + i) * HID
                                : p.wu + ((size_t)l * INTER + blockIdx.x * 12 + i - 12) * HID);
#pragma unroll
    for (int h = 0; h < 2; ++h)
      __builtin_amdgcn_global_load_lds(
          (__attribute__((address_space(1))) void*)(row + h * 512 + lane * 8),
          (__attribute__((address_space(3))) void*)(gu_lds + ((wave * 3 + j) * 2 + h) * 64), 16, 0, 0);
  }
}
__device__ __forceinline__ void lds_gu(const uint4* gu_lds, uint4 (&w)[6]) {
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // this wave's DMA has landed
#pragma unroll
  for (int k = 0; k < 6; ++k) w[k] = gu_lds[(wave * 6 + k) * 64 + lane];
}
// down: row 4b + w/2, K half (w&1) of INTER -> 3 x uint4
__device__ __forceinline__ void load_d(const Params& p, int l, uint4 (&w)[3]) {
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  const bf16_t* row = p.wd + ((size_t)l * HID + blockIdx.x * 4 + (wave >> 1)) * INTER + (wave & 1) * 1536;
#pragma unroll
  for (int it = 0; it < 3; ++it) w[it] = ldw(row + it * 512 + lane * 8);
}

// RoPE cos/sin at the decode position (CTX) for frequency index j < 64:
// rope_cs[j] = cos(CTX * 1e6^(-2j/HD)), rope_cs[64 + j] = sin(...), computed in fp64
// and rounded to fp32 exactly as the reference rope_tables. A constant of the model
// geometry (theta, head_dim, position); regenerate with tools/gen_rope_table.py.
__constant__ float rope_cs[128] = {
     -0x1.62c33e0000000p-1f,  -0x1.bb1baa0000000p-1f,   0x1.0c3ec00000000p-3f,  -0x1.10d0a60000000p-1f,
     -0x1.af082c0000000p-1f,   0x1.c4e6060000000p-1f,  -0x1.c2b9ca0000000p-1f,  -0x1.ffcc1e0000000p-1f,
     -0x1.6f466a0000000p-1f,   0x1.bf98220000000p-1f,  -0x1.336bf40000000p-1f,   0x1.9606820000000p-1f,
     -0x1.f847d40000000p-1f,   0x1.e639960000000p-4f,   0x1.ff5c300000000p-1f,   0x1.38f08e0000000p-2f,
     -0x1.3bcd800000000p-1f,  -0x1.fc4dd80000000p-1f,  -0x1.be12b60000000p-1f,  -0x1.0a777e0000000p-1f,
     -0x1.15e5480000000p-3f,   0x1.8d6ee60000000p-3f,   0x1.c8c4d40000000p-2f,   0x1.40f9940000000p-1f,
      0x1.80fe3c0000000p-1f,   0x1.ac41c40000000p-1f,   0x1.c9143a0000000p-1f,   0x1.dc1b320000000p-1f,
      0x1.e898200000000p-1f,   0x1.f0c27c0000000p-1f,   0x1.f615fe0000000p-1f,   0x1.f98dfe0000000p-1f,
      0x1.fbcfba0000000p-1f,   0x1.fd475a0000000p-1f,   0x1.fe3b780000000p-1f,   0x1.feda140000000p-1f,
      0x1.ff411a0000000p-1f,   0x1.ff84060000000p-1f,   0x1.ffaf7e0000000p-1f,   0x1.ffcbb80000000p-1f,
      0x1.ffde0c0000000p-1f,   0x1.ffe9f40000000p-1f,   0x1.fff1ae0000000p-1f,   0x1.fff6b40000000p-1f,
      0x1.fff9f60000000p-1f,   0x1.fffc140000000p-1f,   0x1.fffd740000000p-1f,   0x1.fffe580000000p-1f,
      0x1.fffeee0000000p-1f,   0x1.ffff4e0000000p-1f,   0x1.ffff8c0000000p-1f,   0x1.ffffb40000000p-1f,
      0x1.ffffd00000000p-1f,   0x1.ffffe00000000p-1f,   0x1.ffffec0000000p-1f,   0x1.fffff20000000p-1f,
      0x1.fffff80000000p-1f,   0x1.fffffa0000000p-1f,   0x1.fffffc0000000p-1f,   0x1.fffffe0000000p-1f,
      0x1.fffffe0000000p-1f,   0x1.fffffe0000000p-1f,   0x1.0000000000000p+0f,   0x1.0000000000000p+0f,
      0x1.712bda0000000p-1f,   0x1.00837e0000000p-1f,   0x1.fb96d60000000p-1f,  -0x1.b143120000000p-1f,
     -0x1.1453300000000p-1f,  -0x1.dd9b300000000p-2f,  -0x1.e5c2260000000p-2f,   0x1.ccf2e80000000p-6f,
     -0x1.64b9b60000000p-1f,  -0x1.f134aa0000000p-2f,   0x1.996f020000000p-1f,  -0x1.37e8c20000000p-1f,
     -0x1.624a480000000p-3f,   0x1.fc613a0000000p-1f,  -0x1.996ffa0000000p-5f,  -0x1.e7814c0000000p-1f,
     -0x1.9301260000000p-1f,  -0x1.eb43da0000000p-4f,   0x1.f6a4ee0000000p-2f,   0x1.b531ea0000000p-1f,
      0x1.fb43bc0000000p-1f,   0x1.f6444c0000000p-1f,   0x1.ca3da00000000p-1f,   0x1.8ee5ba0000000p-1f,
      0x1.5186da0000000p-1f,   0x1.189b460000000p-1f,   0x1.cd66b40000000p-2f,   0x1.78a7260000000p-2f,
      0x1.3211dc0000000p-2f,   0x1.eff6ea0000000p-3f,   0x1.9112d40000000p-3f,   0x1.43f02e0000000p-3f,
      0x1.056dc40000000p-3f,   0x1.a5be9e0000000p-4f,   0x1.5412320000000p-4f,   0x1.1227820000000p-4f,
      0x1.b9f7560000000p-5f,   0x1.6437320000000p-5f,   0x1.1f15d80000000p-5f,   0x1.ceb9620000000p-6f,
      0x1.74e6680000000p-6f,   0x1.2c81f60000000p-6f,   0x1.e455420000000p-7f,   0x1.864d0c0000000p-7f,
      0x1.3a860a0000000p-7f,   0x1.faea5e0000000p-8f,   0x1.987ece0000000p-8f,   0x1.492efa0000000p-8f,
      0x1.0945360000000p-8f,   0x1.ab88520000000p-9f,   0x1.5886200000000p-9f,   0x1.15a1cc0000000p-9f,
     0x1.bf74900000000p-10f,  0x1.6894140000000p-10f,  0x1.2291c00000000p-10f,  0x1.d44e5e0000000p-11f,
     0x1.79617e0000000p-11f,  0x1.301c020000000p-11f,  0x1.ea20de0000000p-12f,  0x1.8af7560000000p-12f,
     0x1.3e47c80000000p-12f,  0x1.007bd80000000p-12f,  0x1.9d5ef20000000p-13f,  0x1.4d1c980000000p-13f,
};

// Rotate one head vector at position CTX (HF rotate_half layout): lane j holds
// x[j] in a and x[j + 64] in b; returns the rotated pair in place.
__device__ __forceinline__ void rope_ctx(float& a, float& b, int lane) {
  const float c = rope_cs[lane], s = rope_cs[64 + lane];
  // Explicit fmas: the contraction the compiler chose for c5ab540 (bitwise).
  const float ra = __builtin_fmaf(c, a, -(b * s));  // j = lane:     x*cos + (-x[j+64])*sin
  const float rb = __builtin_fmaf(c, b, a * s);     // j = lane+64:  x*cos + x[j-64]*sin
  a = ra;
  b = rb;
}

// Wave-local softmax + PV for one wave's 16 cached keys (and optionally one
// extra key), without a block barrier. Interface:
//   sc     score of key (lane >> 2) of this wave, scale applied (equal in the
//          4 lanes of each group)
//   vr[i]  bf16 pair of V (dims 2*lane, 2*lane+1) for this wave's key i
//   extra  wave-uniform: also attend to (sx, vx0, vx1), the key at position CTX
// Writes this wave's unnormalized output o_w (dims 2*lane, 2*lane+1) to
// part[2*lane..], and (m_w, s_w) = (max score, sum exp(score - m_w)) to ms[0..1].
// Combine across waves with attn_combine after a block barrier.
__device__ __forceinline__ void wave_softmax_pv(float sc, const uint32_t (&vr)[16], bool extra,
                                                float sx, float vx0, float vx1, float* part,
                                                float* ms, int lane) {
  float m = wave_max4_dpp(sc);
  if (extra) m = fmaxf(m, sx);
  const float pl = __expf(sc - m);
  float a0 = 0.f, a1 = 0.f, s = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float pi = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pl), 4 * i));
    s += pi;
    // explicit fma: pins the contraction the compiler chose before (the SLP
    // vectorizer may otherwise pair products as v_pk_mul + add, changing bits)
    a0 = __builtin_fmaf(pi, bf2f(vr[i] & 0xffff), a0);
    a1 = __builtin_fmaf(pi, bf2f(vr[i] >> 16), a1);
  }
  if (extra) {
    const float px = __expf(sx - m);
    s += px;
    a0 += px * vx0;
    a1 += px * vx1;
  }
  *(float2*)(part + 2 * lane) = make_float2(a0, a1);
  if (lane == 0) {
    ms[0] = m;
    ms[1] = s;
  }
}

// o[d] = sum_w exp(m_w - M) part[w][d] / sum_w exp(m_w - M) s_w, for one dim d.
template <int NW>
__device__ __forceinline__ float attn_combine(const float* part, const float* ms, int d) {
  float M = ms[0];
#pragma unroll
  for (int w = 1; w < NW; ++w) M = fmaxf(M, ms[2 * w]);
  float o = 0.f, den = 0.f;
#pragma unroll
  for (int w = 0; w < NW; ++w) {
    const float e = __expf(ms[2 * w] - M);
    o += e * part[w * HD + d];
    den += e * ms[2 * w + 1];
  }
  return o / den;
}

// ---------------- Phase B: qk-norm + rope + attention ----------------
// Block attn_block(h) handles q head h. Its K/V cache registers arrive loaded
// (load_kv, issued one phase ahead: they do not depend on this step).
__device__ __forceinline__ int attn_head(int b) {
  // heads spread over XCDs (b % 8 under round-robin dispatch): b = 16h + (h & 7)
  const int h = b >> 4;
  return (b & 15) == (h & 7) ? h : -1;
}

// K/V cache loads of one attention block (q head h) for layer l: per lane
//   kr[i]  uint4 i of key kt = tid>>2, dims kq*32 + 8i .. (kq = tid&3)
//   vr[i]  bf16 pair of V (dims 2*lane, 2*lane+1) of key wave*16 + i
// Issued one phase ahead of B (in E of the previous layer, layer 0 at entry),
// so B's q/k/v poll does not return behind 64 KB/block of K/V loads.
__device__ __forceinline__ void load_kv(const Params& p, int l, int h, uint4 (&kr)[4],
                                        uint32_t (&vr)[16]) {
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int kvh = h / (NQH / NKVH);
  const int kt = tid >> 2, kq = tid & 3;
  const bf16_t* kbase = p.kcache + ((size_t)l * CTX * NKVH + kvh) * HD;  // uniform
  const uint4* kp = (const uint4*)(kbase + (unsigned)(kt * NKVH * HD + kq * 32));
#pragma unroll
  for (int i = 0; i < 4; ++i) kr[i] = kp[i];
  const bf16_t* vbase = p.vcache + ((size_t)l * CTX * NKVH + kvh) * HD;  // uniform
#pragma unroll
  for (int i = 0; i < 16; ++i)
    vr[i] = *(const uint32_t*)(vbase + (unsigned)((wave * 16 + i) * NKVH * HD + 2 * lane));
}

// L2 warming of one XCD's layer-l K/V lines (plan 22). Speed only: the value
// is discarded and feeds no math; correctness does not depend on placement.
// Called by wave 0 of non-attention blocks of odd rank r = b >> 3 (attention
// blocks b = 16h + (h & 7) have even rank 2h). Under b % 8 round-robin XCD
// dispatch, XCD x = b & 7 holds attention heads x and x + 8; its 16 odd-rank
// blocks j = r >> 1 cover those heads' kv heads: 512 lines (K 128 keys x 2 +
// V 128 keys x 2) per kv head, one dword load per 128 B line.
__device__ __forceinline__ uint32_t warm_kv(const Params& p, int l, int b) {
  const int lane = threadIdx.x & 63;
  const int x = b & 7, j = (b >> 3) >> 1;
  const int h = (j < 8) ? x : x + 8;
  const int kvh = h / (NQH / NKVH);
  const int idx = (j & 7) * 64 + lane;  // 0..511
  const int li = idx & 255;
  const int key = li >> 1, half = li & 1;
  const bf16_t* base = idx < 256 ? p.kcache : p.vcache;
  const size_t off = ((size_t)(l * CTX + key) * NKVH + kvh) * HD + half * 64;
  return *(const uint32_t*)(base + off);
}

__device__ void phase_attn(const Params& p, int l, int h, float* lds, uint32_t ep,
                           const uint4 (&kr)[4], const uint32_t (&vr)[16]) {
  float* q = lds;              // 128
  float* k = lds + 128;        // 128 (new key)
  float* v = lds + 256;        // 128 (new value)
  float* part = lds + 384;     // 8 x 128
  float* ms = lds + 384 + NWAVES * HD;  // 8 x (m, s)
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int kvh = h / (NQH / NKVH);
  const int kq = tid & 3;  // quarter of head_dim of key tid >> 2 (see load_kv)
  // Waves 0, 1, 2 poll q[h], k[kvh], v[kvh] themselves, 2 words per lane in
  // the norm/rope layout (dims lane, lane + 64), and start on their own vector
  // as soon as it is valid: no block barrier and no LDS hop before the norm.
  // Waves 3..7 go straight to the barrier below. The q/k/v LDS slots were last
  // read in B(l-1), before barriers of C/D/E.
  // k_write/v_write (outputs only, read by nothing in the kernel) are stored by
  // waves 1/2 after the ATT store: issued here, their acks would be waited for
  // by the s_waitcnt vmcnt(0) after the first barrier (vmcnt counts stores on
  // gfx9), behind the concurrent gate/up DMA (plan 35).
  // K bf16 -> fp32 unpack (exact), off the post-barrier body: waves 0..2
  // do it while their q/k/v poll loads fly, waves 3..7 at once (they only
  // wait at the barrier). The empty volatile asm pins it before the barrier.
  float kf[32];
  auto unpack = [&]() {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      kf[8 * i + 0] = bf2f(kr[i].x & 0xffff); kf[8 * i + 1] = bf2f(kr[i].x >> 16);
      kf[8 * i + 2] = bf2f(kr[i].y & 0xffff); kf[8 * i + 3] = bf2f(kr[i].y >> 16);
      kf[8 * i + 4] = bf2f(kr[i].z & 0xffff); kf[8 * i + 5] = bf2f(kr[i].z >> 16);
      kf[8 * i + 6] = bf2f(kr[i].w & 0xffff); kf[8 * i + 7] = bf2f(kr[i].w >> 16);
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+v"(kf[i]));
  };
  float kva = 0.f, kvb = 0.f;
  if (wave >= 3) unpack();
  if (wave < 3) {
    const uint64_t* qkv = p.ws + (size_t)l * L_SIZE + L_QKV;
    const uint64_t* src = wave == 0 ? qkv + h * HD
                        : wave == 1 ? qkv + QDIM + kvh * HD
                                    : qkv + QDIM + KDIM + kvh * HD;
    src += lane;
    // norm weights issued unconditionally (wave 2 loads kn and ignores it) so
    // the loads fly with the poll instead of being waited for in a branch.
    const bf16_t* nw = (wave == 0 ? p.qn : p.kn) + l * HD;
    const bf16_t nw0 = nw[lane], nw1 = nw[lane + 64];
    uint64_t x0 = ld_tag(src), x1 = ld_tag(src + 64);
    unpack();
    while (true) {
      const bool ok0 = tag_ok(x0, ep), ok1 = tag_ok(x1, ep);
      if (ok0 && ok1) break;
      __builtin_amdgcn_s_sleep(1);
      if (!ok0) x0 = ld_tag(src);
      if (!ok1) x1 = ld_tag(src + 64);
    }
    tl_start(p, 1 + l * NPHASE_PER_LAYER + 1);
    float a = __uint_as_float((uint32_t)x0), b = __uint_as_float((uint32_t)x1);
    if (wave < 2) {
      // waves 0,1: q / k norm + rope
      // explicit fma: the contraction of c5ab540 (bitwise)
      float r = rsqrtf(wave_sum_dpp(__builtin_fmaf(a, a, b * b)) / HD + EPS);
      a = a * r * bf2f(nw0);
      b = b * r * bf2f(nw1);
      rope_ctx(a, b, lane);
      float* dst = wave == 0 ? q : k;
      dst[lane] = a;
      dst[lane + 64] = b;
    } else {
      // wave 2: v
      v[lane] = a;
      v[lane + 64] = b;
    }
    kva = a;
    kvb = b;
  }
  __syncthreads();
  const float scale = 0.08838834764831845f;  // 128^-0.5
  // Wave w scores keys 16w..16w+15 and holds the same keys' V, so softmax + PV
  // run per wave and one block barrier combines the 8 parts.
  const float* qq = q + kq * 32;
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) acc += dot8f(kf + 8 * i, qq + i * 8);
  acc += dpp_mov<DPP_XOR1>(acc);  // sum over the 4 lanes of a key
  acc += dpp_mov<DPP_XOR2>(acc);
  const bool last = wave == NWAVES - 1;  // also attends to the new key at CTX
  float sx = 0.f, vx0 = 0.f, vx1 = 0.f;
  if (last) {
    sx = wave_sum_dpp(q[lane] * k[lane] + q[lane + 64] * k[lane + 64]) * scale;
    vx0 = v[2 * lane];
    vx1 = v[2 * lane + 1];
  }
  wave_softmax_pv(acc * scale, vr, last, sx, vx0, vx1, part + wave * HD, ms + 2 * wave, lane);
  __syncthreads();
  if (tid < HD)
    st_tag(p.ws + (size_t)l * L_SIZE + L_ATT + h * HD + tid, attn_combine<NWAVES>(part, ms, tid), ep);
  if ((wave == 1 || wave == 2) && (h % (NQH / NKVH)) == 0) {
    bf16_t* kvw = (wave == 1 ? p.k_write : p.v_write) + ((size_t)l * NKVH + kvh) * HD;
    kvw[lane] = f2bf(kva);
    kvw[lane + 64] = f2bf(kvb);
  }
}

// ---------------- Phase F: LM head ----------------
// Each wave owns a contiguous run of vocab rows (74 or 75) and streams it in
// tiles of LMH_R rows: all of a tile's loads are issued before any of its math,
// and the next tile's loads are issued before the current tile is reduced, so
// each wave keeps 2 * LMH_R * 2 KB of the embed stream in flight.
#ifndef LMH_R
#define LMH_R 4
#endif
static_assert(LMH_R == 4 || LMH_R == 8 || LMH_R == 16, "LMH_R");

typedef unsigned int u32x4_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 lmh_ld(const bf16_t* q) {
  // Nontemporal: the 311 MB stream is read once.
  u32x4_t v = __builtin_nontemporal_load((const u32x4_t*)q);
  return make_uint4(v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ void lmh_load(uint4 (&w)[LMH_R][2], const bf16_t* __restrict__ embed,
                                         int r0, int last, int lane) {
#pragma unroll
  for (int i = 0; i < LMH_R; ++i) {
    const bf16_t* row = embed + (size_t)min(r0 + i, last) * HID + lane * 8;
    w[i][0] = lmh_ld(row);
    w[i][1] = lmh_ld(row + 512);
  }
}

__device__ __forceinline__ float lmh_part(const uint4 (&w)[2], const float (&x)[16]) {
  float acc = 0.f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const float* xx = x + it * 8;
    acc += bf2f(w[it].x & 0xffff) * xx[0] + bf2f(w[it].x >> 16) * xx[1];
    acc += bf2f(w[it].y & 0xffff) * xx[2] + bf2f(w[it].y >> 16) * xx[3];
    acc += bf2f(w[it].z & 0xffff) * xx[4] + bf2f(w[it].z >> 16) * xx[5];
    acc += bf2f(w[it].w & 0xffff) * xx[6] + bf2f(w[it].w >> 16) * xx[7];
  }
  return acc;
}

// Reduce LMH_R per-lane partials to LMH_R row sums with a transpose-reduce:
// each xor step halves the rows a lane carries. Returns the full sum of row
// lmh_row(lane) (valid in every lane).
__device__ __forceinline__ float lmh_reduce(float (&a)[LMH_R], int lane) {
  static_assert(LMH_R == 4, "transpose steps are the xor 32 and xor 16 swaps");
  // permlaneN_swap(x, y) exchanges the upper half of x with the lower half of
  // y within each 2N-lane group, so with x = a[i] (the low lane's keep) and
  // y = a[i + n] (the low lane's give) the two results sum to
  // keep + partner's give in every lane: the xor-N transpose step, no LDS.
  {
    const auto s0 = __builtin_amdgcn_permlane32_swap(__float_as_uint(a[0]), __float_as_uint(a[2]), false, false);
    const auto s1 = __builtin_amdgcn_permlane32_swap(__float_as_uint(a[1]), __float_as_uint(a[3]), false, false);
    a[0] = __uint_as_float(s0[0]) + __uint_as_float(s0[1]);
    a[1] = __uint_as_float(s1[0]) + __uint_as_float(s1[1]);
  }
  {
    const auto s0 = __builtin_amdgcn_permlane16_swap(__float_as_uint(a[0]), __float_as_uint(a[1]), false, false);
    a[0] = __uint_as_float(s0[0]) + __uint_as_float(s0[1]);
  }
  // sum over the 16 lanes of a row (xor 1, 2, then the mirrors on equal quads)
  float v = a[0];
  v += dpp_mov<DPP_XOR1>(v);
  v += dpp_mov<DPP_XOR2>(v);
  v += dpp_mov<DPP_HMIRROR>(v);
  v += dpp_mov<DPP_MIRROR>(v);
  return v;
}
// Row (within the tile) whose sum lane holds after lmh_reduce.
__device__ __forceinline__ int lmh_row(int lane) {
  int j = 0;
#pragma unroll
  for (int o = 32, b = LMH_R / 2; o >= 64 / LMH_R; o >>= 1, b >>= 1)
    if (lane & o) j += b;
  return j;
}

extern "C" __global__ void __launch_bounds__(NTHREADS) mk_step(Params p) {
  __shared__ __attribute__((aligned(16))) float act[INTER];
  __shared__ __attribute__((aligned(16))) float alds[1544];
  __shared__ float s_resA[4], s_resD[4], s_part[NWAVES], s_gu[24];
  __shared__ uint32_t s_ep;
  __shared__ __attribute__((aligned(16))) uint4 gu_lds[NWAVES * 6 * 64];  // 48 KB
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, b = blockIdx.x;
  tl_init();
  tl_mark(p, 0);
  tl_start(p, 0);

  const int64_t tok = *p.token;  // uniform, before any store: s_load_dwordx2
  // Layer-0 critical path first: embedding row and ln1 into registers before
  // the QKV/KV weight loads and the arrival atomic queue behind them.
  uint32_t xe[HID / NTHREADS];
  float nw0[HID / NTHREADS];
  {
    const bf16_t* xb = p.embed + (size_t)tok * HID;
#pragma unroll
    for (int k = 0; k < HID / NTHREADS; ++k) xe[k] = xb[tid + k * NTHREADS];
  }
  ld_norm(p.ln1, nw0);
  __builtin_amdgcn_sched_barrier(0);
  uint4 wqkv[4], wo[2], wgu[6], wd[3];
  load_qkv(p, 0, wqkv);
  const int ah = attn_head(b);
  uint4 kr[4];
  uint32_t vr[16];
  if (ah >= 0) load_kv(p, 0, ah, kr, vr);
  if (tid == 0) {
    unsigned long long old = __hip_atomic_fetch_add(p.bar, 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    s_ep = (uint32_t)(old / NBLK) + 1u;
  }
  // layer 0 input: embedding row (computed locally by every block)
#pragma unroll
  for (int k = 0; k < HID / NTHREADS; ++k) act[tid + k * NTHREADS] = bf2f(xe[k]);
  __syncthreads();
  const uint32_t ep = s_ep;
  // ln1 weights of the next layer (dword holding the bf16), loaded at E's end
  // ahead of its QKV prefetch, converted in A after the poll is issued.
  uint32_t nr1[HID / NTHREADS];
  uint64_t t_x = 0;  // wall clock at this block's X store
  uint64_t t_x1 = 0;  // wall clock at this block's X1 store (POLL_D1)

  for (int l = 0; l < NLAYER; ++l) {
    const int s = 1 + l * NPHASE_PER_LAYER;
    uint64_t* lw = p.ws + (size_t)l * L_SIZE;
    // ---- A: rmsnorm + QKV (input x in act) ----
    float nw[HID / NTHREADS];
    if (l > 0) {
      // First X poll timed from the own X store (no vmem wait): reading before
      // the producers' words are visible returns stale and costs a second
      // round. Only timing: the poll is still tag-checked and re-polled.
      while (wall_clock64() - t_x < (uint64_t)POLL_D) __builtin_amdgcn_s_sleep(1);
#pragma unroll
      for (int k = 0; k < HID / NTHREADS; ++k)
        nw[k] = __uint_as_float((threadIdx.x & 1) ? (nr1[k] & 0xffff0000u) : (nr1[k] << 16));
      wait_vec_rms(p.ws + (size_t)(l - 1) * L_SIZE + L_X, act, ep, nw, s_resA, b * 4);
    } else {
#pragma unroll
      for (int k = 0; k < HID / NTHREADS; ++k) nw[k] = nw0[k];
      fold_rms_lds(act, nw, s_resA, b * 4);
    }
    tl_start(p, s + 0);
    {
      float d0 = dot8(wqkv[0], act + lane * 8) + dot8(wqkv[1], act + 512 + lane * 8);
      float d1 = dot8(wqkv[2], act + lane * 8) + dot8(wqkv[3], act + 512 + lane * 8);
      const float r = rstd_from_red();
      d0 = wave_sum_dpp(d0) * r;
      d1 = wave_sum_dpp(d1) * r;
      const int r0 = b * 16 + wave * 2;
      if (lane == 0) st_tag(lw + L_QKV + r0, d0, ep);
      if (lane == 1) st_tag(lw + L_QKV + r0 + 1, d1, ep);
    }
    // o-proj prefetch for C issued after the QKV store (store first, as in C).
    load_o(p, l, wo);
    tl_mark(p, s + 0);
    // ---- B: attention ----
    // gate/up for D(l) go into LDS during B. Attention blocks issue after
    // their ATT store. Non-attention blocks (idle in B) issue 1.0 us + 0.2 us
    // per wave after their QKV store: issued at once, 12 MB of DMA slows the
    // attention blocks' q/k/v poll (A->B +0.85 us/layer); the delay and the
    // per-wave stagger only time the issue, every block loads every row.
    uint64_t t_c;  // reference for C's first ATT poll
    if (ah >= 0) {
      phase_attn(p, l, ah, alds, ep, kr, vr);
      t_c = wall_clock64();
      dma_gu(p, l, gu_lds);
    } else {
      tl_start(p, s + 1);
      const uint64_t t0 = wall_clock64();  // 100 MHz
      t_c = t0;
      const uint64_t dl = (uint64_t)(GU_DELAY + GU_STEP * wave);
      while (wall_clock64() - t0 < dl) __builtin_amdgcn_s_sleep(2);
      dma_gu(p, l, gu_lds);
    }
    tl_mark(p, s + 1);
    // ---- C: o-proj + residual ----
    wait_vec_t<QDIM / NTHREADS>(lw + L_ATT, act, ep, t_c, ah >= 0 ? (uint64_t)ATT_CA : (uint64_t)ATT_CN);
    tl_start(p, s + 2);
    {
      float d = dot8(wo[0], act + (wave & 1) * 1024 + lane * 8) +
                dot8(wo[1], act + (wave & 1) * 1024 + 512 + lane * 8);
      d = wave_sum_dpp(d);
      if (lane == 0) s_part[wave] = d;
      __syncthreads();
      t_x1 = wall_clock64();
      if (tid < 4) st_tag(lw + L_X1 + b * 4 + tid, s_resA[tid] + s_part[2 * tid] + s_part[2 * tid + 1], ep);
    }
    // gate/up for D: LDS -> registers after the X1 store (before warm_kv, so
    // the vmcnt(0) waits only for the DMA and the X1 store).
    lds_gu(gu_lds, wgu);
    // L2 warm of layer l+1's K/V for this XCD's attention blocks (E(l) load_kv).
    uint32_t warm = 0;
    if (l + 1 < NLAYER && ah < 0 && ((b >> 3) & 1) && wave == 0) warm = warm_kv(p, l + 1, b);
    tl_mark(p, s + 2);
    // ---- D: rmsnorm + gate/up + silu*up ----
    ld_norm(p.ln2 + l * HID, nw);
    // hold the first X1 poll a fixed time after this block's own X1 store:
    // fewer stale early rounds from waves 1-7 (bounded by the clock; the poll
    // stays tag-checked and re-polls, so correctness does not depend on it)
    while (wall_clock64() - t_x1 < (uint64_t)POLL_D1) __builtin_amdgcn_s_sleep(1);
    wait_vec_rms(lw + L_X1, act, ep, nw, s_resD, b * 4);
    asm volatile("" ::"v"(warm));  // sink: landed behind the (younger) poll loads
    tl_start(p, s + 3);
    load_d(p, l, wd);
    uint64_t t_h;  // reference for E's first H poll
    {
      const float r = rstd_from_red();
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        float d = dot8(wgu[2 * j], act + lane * 8) + dot8(wgu[2 * j + 1], act + 512 + lane * 8);
        d = wave_sum_dpp(d) * r;
        if (lane == 0) s_gu[wave * 3 + j] = d;
      }
      __syncthreads();
      t_h = wall_clock64();
      if (tid < 12) {
        float g = s_gu[tid], u = s_gu[12 + tid];
        st_tag(lw + L_H + b * 12 + tid, g / (1.f + __expf(-g)) * u, ep);
      }
    }
    tl_mark(p, s + 3);
    // ---- E: down + residual ----
    // The down weights are unpacked bf16 -> fp32 (exact bit ops) while the H
    // words are polled, so the post-poll dot is only mul/fma/add. No barrier
    // before the LDS writes of H: the last reads of act are D's dots, which all
    // waves finish before D's __syncthreads (before the H store); nothing reads
    // act between that barrier and these writes.
    float wf[24];
    wait_vec_h<INTER / NTHREADS>(lw + L_H, act, ep, t_h, [&]() {
#pragma unroll
      for (int it = 0; it < 3; ++it) {
        const uint32_t u[4] = {wd[it].x, wd[it].y, wd[it].z, wd[it].w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          wf[8 * it + 2 * w] = bf2f(u[w] & 0xffff);
          wf[8 * it + 2 * w + 1] = bf2f(u[w] >> 16);
        }
      }
      // pin the unpack here: otherwise it is sunk past the poll to its use
#pragma unroll
      for (int i = 0; i < 24; ++i) asm volatile("" : "+v"(wf[i]));
    });
    if (ah >= 0 && l + 1 < NLAYER) load_kv(p, l + 1, ah, kr, vr);  // K/V for B(l+1)
    tl_start(p, s + 4);
    {
      const float* x = act + (wave & 1) * 1536 + lane * 8;
      float d = dot8f(wf, x) + dot8f(wf + 8, x + 512) + dot8f(wf + 16, x + 1024);
      d = wave_sum_dpp(d);
      if (lane == 0) s_part[wave] = d;
      __syncthreads();
      if (tid < 4) st_tag(lw + L_X + b * 4 + tid, s_resD[tid] + s_part[2 * tid] + s_part[2 * tid + 1], ep);
      t_x = wall_clock64();
    }
    // next layer's ln1 then QKV prefetch, issued after the X store. Norm
    // first (loads return in order); each thread loads the aligned dword that
    // holds its bf16 and keeps it raw, so nothing waits on it before A's poll
    // (a 16-bit load is zero-extended at the loop latch, forcing a vmcnt wait).
    if (l + 1 < NLAYER) {
#pragma unroll
      for (int k = 0; k < HID / NTHREADS; ++k)
        nr1[k] = *(const uint32_t*)(p.ln1 + (l + 1) * HID + ((threadIdx.x + k * NTHREADS) & ~1));
      load_qkv(p, l + 1, wqkv);
    }
    tl_mark(p, s + 4);
  }

  // ---- F: final norm + LM head + block argmax ----
  {
    // Wave index made provably uniform so the row bounds and the tile loop
    // counter live in SGPRs (a scalar loop: no exec-masked loads, counted waits).
    const int wvu = __builtin_amdgcn_readfirstlane(wave);
    const int gw = b * NWAVES + wvu, nwv = NBLK * NWAVES;
    const int per = VOCAB / nwv, rem = VOCAB % nwv;
    const int beg = gw * per + min(gw, rem), end = beg + per + (gw < rem ? 1 : 0);
    // Every wave runs the same LMH_NT tiles; rows past end are clamped to the
    // wave's last row by lmh_load (L2 re-reads) and never stored.
    constexpr int LMH_NT = ((VOCAB + NBLK * NWAVES - 1) / (NBLK * NWAVES) + LMH_R - 1) / LMH_R;
    static_assert(LMH_NT >= 4, "pipeline prologue/epilogue assume >= 4 tiles");
    uint4 w0[LMH_R][2], w1[LMH_R][2], w2[LMH_R][2];
    float fnw[HID / NTHREADS];
    ld_norm(p.fnorm, fnw);
    lmh_load(w0, p.embed, beg, end - 1, lane);  // first tile before the wait
    wait_vec<HID / NTHREADS>(p.ws + (size_t)(NLAYER - 1) * L_SIZE + L_X, act, ep);
    lmh_load(w1, p.embed, beg + LMH_R, end - 1, lane);  // second tile right after it
    tl_start(p, TL_SLOTS - 2);
    rms_inplace(act, fnw);
    float x[16];
#pragma unroll
    for (int it = 0; it < 2; ++it)
#pragma unroll
      for (int k = 0; k < 8; ++k) x[it * 8 + k] = act[it * 512 + lane * 8 + k];
    const int myrow = lmh_row(lane);
    const bool owner = (lane & (64 / LMH_R - 1)) == 0;
    float best = -INFINITY;
    int bidx = 0x7fffffff;
    // Math of the tile at row r0 from buffer w; a lane's rows increase
    // monotonically, so `d > best` keeps the lowest index on ties.
    auto tile = [&](const uint4 (&w)[LMH_R][2], int r0) {
      float a[LMH_R];
#pragma unroll
      for (int i = 0; i < LMH_R; ++i) a[i] = lmh_part(w[i], x);
      const float d = lmh_reduce(a, lane);
      const int r = r0 + myrow;
      if (owner && r < end) {
        p.logits[r] = d;
        if (d > best) { best = d; bidx = r; }
      }
    };
    // Three rotating buffers: tile t+2 is issued into buffer (t+2)%3 before
    // tile t (buffer t%3) is consumed, so two tiles stay in flight per wave.
    constexpr int LMH_NK = (LMH_NT - 4) / 3;  // full rotations with loads
    int r0 = beg;
    for (int k = 0; k < LMH_NK; ++k, r0 += 3 * LMH_R) {
      lmh_load(w2, p.embed, r0 + 2 * LMH_R, end - 1, lane);
      tile(w0, r0);
      lmh_load(w0, p.embed, r0 + 3 * LMH_R, end - 1, lane);
      tile(w1, r0 + LMH_R);
      lmh_load(w1, p.embed, r0 + 4 * LMH_R, end - 1, lane);
      tile(w2, r0 + 2 * LMH_R);
    }
    // Epilogue: w0 = tile 3*NK, w1 = tile 3*NK+1; LMH_NT - 3*NK in {4, 5, 6} tiles left.
    constexpr int LMH_LEFT = LMH_NT - 3 * LMH_NK;
    lmh_load(w2, p.embed, r0 + 2 * LMH_R, end - 1, lane);
    tile(w0, r0);
    lmh_load(w0, p.embed, r0 + 3 * LMH_R, end - 1, lane);
    tile(w1, r0 + LMH_R);
    if constexpr (LMH_LEFT >= 5) lmh_load(w1, p.embed, r0 + 4 * LMH_R, end - 1, lane);
    tile(w2, r0 + 2 * LMH_R);
    if constexpr (LMH_LEFT >= 6) lmh_load(w2, p.embed, r0 + 5 * LMH_R, end - 1, lane);
    tile(w0, r0 + 3 * LMH_R);
    if constexpr (LMH_LEFT >= 5) tile(w1, r0 + 4 * LMH_R);
    if constexpr (LMH_LEFT >= 6) tile(w2, r0 + 5 * LMH_R);
    wave_argmax_dpp(best, bidx);
    float* sb = alds;
    int* si = (int*)(alds + NWAVES);
    if (lane == 0) { sb[wave] = best; si[wave] = bidx; }
    __syncthreads();
    if (tid == 0) {
      float bb = sb[0];
      int bi = si[0];
      for (int w = 1; w < NWAVES; ++w)
        if (sb[w] > bb || (sb[w] == bb && si[w] < bi)) { bb = sb[w]; bi = si[w]; }
      st_tag(p.ws + WS_BEST + 2 * b, bb, ep);
      st_tag(p.ws + WS_BEST + 2 * b + 1, __int_as_float(bi), ep);
    }
  }
  tl_mark(p, TL_SLOTS - 2);
  tl_start(p, TL_SLOTS - 1);

  // ---- G: global argmax (block 0 polls every block's partial) ----
  if (b == 0 && tid < 64) {
    float bb = -INFINITY;
    int bi = 0x7fffffff;
    // All NBLK/64 partials of a lane are loaded at once; only stale words are
    // re-polled. They are then folded in the same i order as before.
    constexpr int NG = NBLK / 64;
    const uint64_t* src = p.ws + WS_BEST + 2 * lane;
    uint64_t v[NG], x[NG];
#pragma unroll
    for (int j = 0; j < NG; ++j) { v[j] = ld_tag(src + 128 * j); x[j] = ld_tag(src + 128 * j + 1); }
    while (true) {
      bool ok = true;
#pragma unroll
      for (int j = 0; j < NG; ++j) ok &= tag_ok(v[j], ep) & tag_ok(x[j], ep);
      if (ok) break;
      __builtin_amdgcn_s_sleep(1);
#pragma unroll
      for (int j = 0; j < NG; ++j) {
        if (!tag_ok(v[j], ep)) v[j] = ld_tag(src + 128 * j);
        if (!tag_ok(x[j], ep)) x[j] = ld_tag(src + 128 * j + 1);
      }
    }
#pragma unroll
    for (int j = 0; j < NG; ++j) {
      float fv = __uint_as_float((uint32_t)v[j]);
      int vi = (int)(uint32_t)x[j];
      if (fv > bb || (fv == bb && vi < bi)) { bb = fv; bi = vi; }
    }
    wave_argmax_dpp(bb, bi);
    if (lane == 0) *p.next_token = (int64_t)bi;
  }
  tl_mark(p, TL_SLOTS - 1);
}
