// One-launch megakernel for one google/gemma-3-4b-it W8A16 decode step
// (batch 1, context 128, 34 layers) on MI350X (gfx950).
//
// Structure: a persistent grid of G blocks (one per CU, all co-resident),
// NT threads each. Every block keeps its own copy of the residual stream x
// (fp32) in LDS and recomputes the cheap vector ops (RMSNorm, residual adds)
// redundantly, so only GEMV / attention outputs cross blocks through global
// scratch. Phases are separated by a software grid barrier (self-resetting
// count + generation counter, so it never needs zeroing between launches).
//
// Per layer:  QKV > ATTN > OPROJ | GATEUP | DOWN  (3 grid barriers, '>' = dataflow counter:
//             QKV->ATTN waits only in the 64 attention blocks, ATTN->OPROJ per head)
// Then:       LOGITS | ARGMAX                       (1 grid barrier)
//
// Every phase is one device function phase_*(); the barrier wait sits
// outside the phase. The grid barrier is split into arrive and wait; each
// GEMV phase's first-iteration weight rows (and scales) are loaded into VGPRs
// by a preload_*() issued around the barrier, before the phase's
// activation-dependent prologue (RMSNorm etc.). With -DMK_TIMELINE each phase occurrence on each block
// records {phase id, start, end} (wall_clock64, 100 MHz) into p.timeline.

#include <hip/hip_runtime.h>
#include <stdint.h>

#define H 2560
#define NQ 8
#define NKV 4
#define HD 256
#define QD (NQ * HD)    // 2048
#define KD (NKV * HD)   // 1024
#define QKVD (QD + 2 * KD)  // 4096
#define FF 10240
#define VOCAB 262144
#define CTX 128
#define NL 34
#define NT 512
#define NW (NT / 64)
#define NSPLIT 8
#define NKEYS (CTX + 1)
#define SPLIT_LEN ((NKEYS + NSPLIT - 1) / NSPLIT)  // 17
#define PART_STRIDE (HD + 2)
#define TL_MAX 256
#define OSLICE (H / 32)  // O-proj rows per block (split by head: 8 heads x 32 slices)
#define CTR_PAD 64       // counters 256 B apart

enum Phase { PH_EMBED = 0, PH_QKV = 1, PH_ATTN = 2, PH_OPROJ = 3, PH_GATEUP = 4,
             PH_DOWN = 5, PH_LOGITS = 6, PH_ARGMAX = 7, PH_WAIT_QKV = 8, PH_WAIT_HEAD = 9 };

struct Params {
  const int64_t* token;
  const uint16_t* embed;
  const uint16_t *ln1, *ln2, *ln3, *ln4, *qn, *kn, *fnorm;
  const int8_t *wq, *wk, *wv, *wo, *wg, *wu, *wd;
  const float *sq, *sk, *sv, *so, *sg, *su, *sd;
  const uint16_t *kcache, *vcache;
  float* logits;
  int64_t* next_token;
  uint16_t* kw;
  uint16_t* vw;
  float* qkv;     // [QKVD]
  float* part;    // [NQ*NSPLIT][PART_STRIDE]
  float* opart;   // [NQ][H] O-proj partial of each head (scaled), summed in head order
  float* hbuf;    // [FF]
  float* dbuf;    // [H]
  float* amax_v;  // [G]
  int* amax_i;    // [G]
  unsigned* bar;  // [b*16] arrival flag of block b
  unsigned* ctr;  // dataflow counters, CTR_PAD apart: [l] QKV arrivals, [NL + l*NQ + h] head h done
  unsigned* qflag;  // [b*16] QKV-done flag of block b: seq*NL + l + 1 after layer l's QKV rows
  unsigned long long* timeline;  // [G][TL_MAX][3] (MK_TIMELINE only)
  float emb_scale;
  unsigned epoch;  // distinct per launch; barrier k of this launch uses epoch*256+k+1
  unsigned seq;    // launches so far including this one (mod 2^32); counters are never reset:
                   // a counter bumped N times per launch reaches seq*N at the end of this launch
};

struct Smem {
  float x[H];
  float xs[FF];
  float red[2 * NW];
  int redi[NW];
  float dpart[NW / 2 * 10];  // phase_down: [K quarter][row of the block]
};

// TID through an opaque move: per-lane values derived from it cannot
// be hoisted out of the layer loop (see opaque() below), so they are
// recomputed where used instead of living in spilled VGPRs for the whole step.
__device__ __forceinline__ int tid_opaque() {
  int t = threadIdx.x;
  asm volatile("" : "+v"(t));
  return t;
}
#define TID tid_opaque()

// Cross-block scratch traffic (qkv, part, opart, hbuf, dbuf, amax_*) and the
// syncs that order it. Every scratch access is a relaxed agent-scope atomic,
// which on gfx942/gfx950 is a plain global_load/global_store with sc1=1 (LLVM
// AMDGPUUsage, memory model GFX942: "load/store atomic monotonic agent").
// Those are coherent across the per-XCD L2s by themselves, so a sync needs no
// L2 maintenance (no buffer_wbl2 sc1 on release, no buffer_inv sc1 on acquire,
// which an agent-scope fence would emit and which also drop the cached
// weights): it only has to order. Release: every wave waits for its own
// scratch accesses to complete (s_waitcnt vmcnt(0), i.e. performed at agent
// scope) before the block's __syncthreads, then one thread stores the flag
// (sc1). Acquire: one thread polls the flag (sc1) to the target value, waits
// for it, then __syncthreads; all later scratch loads are sc1 and so cannot
// hit a stale line in L1 or in another XCD's L2. Weights, the KV cache and
// the outputs keep plain accesses (read-only, or written once and flushed at
// kernel end).
template <typename T>
__device__ __forceinline__ T ld_s(const T* a) {
  return __hip_atomic_load(a, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
template <typename T>
__device__ __forceinline__ void st_s(T* a, T v) {
  __hip_atomic_store(a, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// Four consecutive scratch floats, base + 4*i4 .. +3 (16-byte aligned), as one
// buffer_load_dwordx4 with sc1: the same coherence as ld_s (the GFX942 memory
// model's agent-scope monotonic load is a buffer/global load with sc1=1),
// in one VMEM instruction instead of four. bytes: the extent of base.
__device__ __forceinline__ float4 ld_s4(const float* base, unsigned bytes, int i4) {
  const __amdgpu_buffer_rsrc_t r =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<float*>(base), 0, (int)bytes, 0x00020000);
  return __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(r, i4 * 16, 0, 16 /* sc1 */));
}
// Wait for this wave's vector memory operations (the workgroup fences below
// omit vmcnt(0) outside tgsplit mode, so it is explicit); the memory clobber
// and the workgroup fences keep the compiler from moving accesses across.
#define WAIT_VM() asm volatile("s_waitcnt vmcnt(0)" ::: "memory")
#define FENCE_REL() do { WAIT_VM(); __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); } while (0)
#define FENCE_ACQ() do { WAIT_VM(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); } while (0)
#define FENCE_AR() do { WAIT_VM(); __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup"); } while (0)

__device__ __forceinline__ float bf2f(uint16_t u) { return __uint_as_float(((unsigned)u) << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
  unsigned u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

// Lane i gets v from lane i ^ O. O = 1, 2, 8 are exact DPP exchanges inside a
// 16-lane row (quad_perm [1,0,3,2], quad_perm [2,3,0,1], row_ror:8, every lane
// valid), so they skip the LDS ds_bpermute round trip; other O use __shfl_xor.
template <int O>
__device__ __forceinline__ float xor_shfl(float v) {
  if constexpr (O == 1)
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xF, 0xF, false));
  else if constexpr (O == 2)
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, false));
  else if constexpr (O == 8)
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x128, 0xF, 0xF, false));
  else
    return __shfl_xor(v, O, 64);
}

__device__ __forceinline__ float wave_sum(float v) {
  v += xor_shfl<32>(v);
  v += xor_shfl<16>(v);
  v += xor_shfl<8>(v);
  v += xor_shfl<4>(v);
  v += xor_shfl<2>(v);
  v += xor_shfl<1>(v);
  return v;
}

// Tail of wave_sum from xor distance O down to 1.
template <int O>
__device__ __forceinline__ float wave_sum_from(float v) {
  if constexpr (O > 0) {
    v += xor_shfl<O>(v);
    return wave_sum_from<O / 2>(v);
  } else {
    return v;
  }
}

// Reduce-scatter of N per-lane rows over the wave, starting at xor distance O.
// Every row is summed by exactly wave_sum's xor tree (own + partner at
// o = 32, 16, ..., 1), but each step only exchanges the half of the rows the
// partner keeps: lanes with bit O clear keep the even rows of each pair, lanes
// with it set the odd ones (an odd count pads with an unused row). N = 10
// costs 5+3+2+1+1+1 = 13 shuffles instead of 60. run() returns the full sum
// of row row(lane); it is valid when row(lane) < N, and every lane whose bits
// below the last split differ holds the same value.
template <int N, int O>
struct WaveRS {
  static_assert(O > 0, "too many rows for one wave");
  static constexpr int M = (N + 1) / 2;
  __device__ static __forceinline__ float run(const float* a, int lane) {
    float b[M];
    const bool hi = (lane & O) != 0;
#pragma unroll
    for (int j = 0; j < M; j++) {
      const float x = a[2 * j];
      const float y = 2 * j + 1 < N ? a[2 * j + 1] : 0.f;
      b[j] = (hi ? y : x) + xor_shfl<O>(hi ? x : y);
    }
    return WaveRS<M, O / 2>::run(b, lane);
  }
  __device__ static __forceinline__ int row(int lane) {
    return ((lane & O) ? 1 : 0) + 2 * WaveRS<M, O / 2>::row(lane);
  }
  // lanes whose bits below the last split are zero: one holder per row
  static constexpr int LOW = WaveRS<M, O / 2>::LOW;
};
template <int O>
struct WaveRS<1, O> {
  __device__ static __forceinline__ float run(const float* a, int lane) {
    return wave_sum_from<O>(a[0]);
  }
  __device__ static __forceinline__ int row(int) { return 0; }
  static constexpr int LOW = 2 * O - 1;
};

// Sum over the whole block; every thread gets the same total.
__device__ __forceinline__ float block_sum(float v, Smem& s) {
  v = wave_sum(v);
  const int lane = TID & 63, wave = TID >> 6;
  if (lane == 0) s.red[wave] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NW; i++) t += s.red[i];
  __syncthreads();
  return t;
}

// Gemma RMSNorm: dst = src * rsqrt(mean(src^2) + eps) * (1 + w). dst may alias src.
__device__ void rms_block(float* dst, const float* src, int n, const uint16_t* w, Smem& s) {
  float ss = 0.f;
  for (int i = TID; i < n; i += NT) { float v = src[i]; ss += v * v; }
  const float tot = block_sum(ss, s);
  const float r = rsqrtf(tot / (float)n + 1e-6f);
  for (int i = TID; i < n; i += NT) dst[i] = src[i] * r * (1.f + bf2f(w[i]));
  __syncthreads();
}

__device__ __forceinline__ float i8dot8(int lo, int hi, float4 a, float4 b, float acc) {
  acc += (float)((lo << 24) >> 24) * a.x + (float)((lo << 16) >> 24) * a.y +
         (float)((lo << 8) >> 24) * a.z + (float)(lo >> 24) * a.w;
  acc += (float)((hi << 24) >> 24) * b.x + (float)((hi << 16) >> 24) * b.y +
         (float)((hi << 8) >> 24) * b.z + (float)(hi >> 24) * b.w;
  return acc;
}

// R int8 rows (K bytes each) held in VGPRs: lane holds bytes [8*(lane+64*i), +8)
// of each row. Loads are issued by load_i8 and consumed by dot_i8_loaded, so a
// caller can issue them early (before a grid barrier's wait) and use them later.
template <int K, int R>
struct I8Rows {
  static_assert(K % 512 == 0, "K must be a multiple of 512");
  int2 v[R][K / 512];
};

template <int K, int R>
__device__ __forceinline__ void load_i8(const int8_t* const (&w)[R], int lane, I8Rows<K, R>& b) {
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int i = 0; i < K / 512; i++)
      b.v[r][i] = reinterpret_cast<const int2*>(w[r])[lane + 64 * i];
}

// Wave-wide dots of the R loaded rows with the fp32 vector xs in LDS. Each LDS
// read of xs is shared by the R rows. Lane 0's out[] is what callers use.
template <int K, int R>
__device__ __forceinline__ void dot_i8_loaded(const I8Rows<K, R>& b, const float* xs, int lane,
                                              float (&out)[R]) {
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; r++) acc[r] = 0.f;
#pragma unroll
  for (int i = 0; i < K / 512; i++) {
    const float4* xa = reinterpret_cast<const float4*>(xs + (lane + 64 * i) * 8);
    const float4 a = xa[0], c = xa[1];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = i8dot8(b.v[r][i].x, b.v[r][i].y, a, c, acc[r]);
  }
#pragma unroll
  for (int r = 0; r < R; r++) out[r] = wave_sum(acc[r]);
}

// R int8 rows of K = 2560 bytes held in VGPRs with wide loads: lane holds
// bytes [16*(lane+64*i), +16) for i < 2 (the first 2048) and [2048 + 8*lane, +8)
// (the tail), so a row costs 3 VMEM instructions (2 dwordx4 + 1 dwordx2)
// instead of 5 dwordx2.
template <int R>
struct I8RowsW {
  int4 v[R][2];
  int2 t[R];
};

template <int R>
__device__ __forceinline__ void load_i8w(const int8_t* const (&w)[R], int lane, I8RowsW<R>& b) {
#pragma unroll
  for (int r = 0; r < R; r++) {
#pragma unroll
    for (int i = 0; i < 2; i++) b.v[r][i] = reinterpret_cast<const int4*>(w[r])[lane + 64 * i];
    b.t[r] = reinterpret_cast<const int2*>(w[r] + 2048)[lane];
  }
}

// Per-lane partial dots (un-reduced) of R rows.
template <int R>
__device__ __forceinline__ void dot_i8w_acc(const I8RowsW<R>& b, const float* xs, int lane,
                                            float (&acc)[R]) {
#pragma unroll
  for (int r = 0; r < R; r++) acc[r] = 0.f;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const float4* xa = reinterpret_cast<const float4*>(xs + (lane + 64 * i) * 16);
    const float4 a0 = xa[0], a1 = xa[1], a2 = xa[2], a3 = xa[3];
#pragma unroll
    for (int r = 0; r < R; r++) {
      acc[r] = i8dot8(b.v[r][i].x, b.v[r][i].y, a0, a1, acc[r]);
      acc[r] = i8dot8(b.v[r][i].z, b.v[r][i].w, a2, a3, acc[r]);
    }
  }
  {
    const float4* xa = reinterpret_cast<const float4*>(xs + 2048 + lane * 8);
    const float4 a = xa[0], c = xa[1];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = i8dot8(b.t[r].x, b.t[r].y, a, c, acc[r]);
  }
}

template <int R>
__device__ __forceinline__ void dot_i8w_loaded(const I8RowsW<R>& b, const float* xs, int lane,
                                               float (&out)[R]) {
  float acc[R];
  dot_i8w_acc<R>(b, xs, lane, acc);
#pragma unroll
  for (int r = 0; r < R; r++) out[r] = wave_sum(acc[r]);
}

// R bf16 rows (K elements each) held in VGPRs, as I8Rows.
template <int K, int R>
struct BF16Rows {
  static_assert(K % 512 == 0, "K must be a multiple of 512");
  uint4 v[R][K / 512];
};

template <int K, int R>
__device__ __forceinline__ void load_bf16(const uint16_t* const (&w)[R], int lane, BF16Rows<K, R>& b) {
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int i = 0; i < K / 512; i++) b.v[r][i] = reinterpret_cast<const uint4*>(w[r])[lane + 64 * i];
}

template <int K, int R>
__device__ __forceinline__ void dot_bf16_loaded(const BF16Rows<K, R>& b, const float* xs, int lane,
                                                float (&out)[R]) {
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; r++) acc[r] = 0.f;
#pragma unroll
  for (int i = 0; i < K / 512; i++) {
    const float4* xa = reinterpret_cast<const float4*>(xs + (lane + 64 * i) * 8);
    const float4 a = xa[0], c = xa[1];
#pragma unroll
    for (int r = 0; r < R; r++) {
      const uint4 u = b.v[r][i];
      acc[r] += __uint_as_float(u.x << 16) * a.x + __uint_as_float(u.x & 0xffff0000u) * a.y +
                __uint_as_float(u.y << 16) * a.z + __uint_as_float(u.y & 0xffff0000u) * a.w +
                __uint_as_float(u.z << 16) * c.x + __uint_as_float(u.z & 0xffff0000u) * c.y +
                __uint_as_float(u.w << 16) * c.z + __uint_as_float(u.w & 0xffff0000u) * c.w;
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++) out[r] = wave_sum(acc[r]);
}

// First row of this wave in a grid-strided GEMV; the wave's rows are
// first_row() + j * TW for TW = gridDim.x * NW.
__device__ __forceinline__ int first_row() { return blockIdx.x * NW + (TID >> 6); }

// Registers of one GEMV iteration (R rows of W and their scales), loaded
// either ahead of the phase (preload, between barrier arrive and wait) or by
// the phase's own loop.
template <int K, int R>
struct GemvPre {
  I8Rows<K, R> b;
  float sc[R];
};

// Load rows r0 + j*TW (clamped to N-1) of a row-major int8 matrix and their scales.
template <int K, int R>
__device__ __forceinline__ void gemv_i8_load(const int8_t* W, const float* scale, int N, int r0,
                                             GemvPre<K, R>& g) {
  const int TW = gridDim.x * NW;
  const int8_t* w[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    const int row = min(r0 + r * TW, N - 1);
    w[r] = W + (size_t)row * K;
    g.sc[r] = scale[row];
  }
  load_i8<K, R>(w, TID & 63, g.b);
}

// out[row] = scale[row] * (W[row,:] . xs) for rows [0, N), rows spread over
// every wave of the grid, R rows in flight per wave. g holds the wave's first
// iteration, loaded by gemv_i8_load(W, scale, N, first_row(), g).
template <int K, int R>
__device__ __forceinline__ void gemv_i8(const int8_t* W, const float* scale, int N, const float* xs,
                                        float* out, GemvPre<K, R>& g) {
  const int lane = TID & 63;
  const int TW = gridDim.x * NW;
  for (int r0 = first_row(); r0 < N;) {
    float d[R];
    dot_i8_loaded<K, R>(g.b, xs, lane, d);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; r++)
        if (r0 + r * TW < N) st_s(out + r0 + r * TW, d[r] * g.sc[r]);
    }
    r0 += R * TW;
    if (r0 >= N) break;
    gemv_i8_load<K, R>(W, scale, N, r0, g);
  }
}

// Software grid barrier with per-block arrival flags, split into arrive and
// wait so that a block can issue loads that do not depend on the barrier
// (the next phase's weights) in between. Block b publishes the barrier's
// value in its own flag; wave 0 of every block polls all the flags itself
// (one hop: no master, no release word). Values are epoch*256 + k + 1 for
// the k-th barrier of the launch, so nothing ever has to be reset between
// launches. A block that has passed barrier k may already have stored k+1
// in its flag while another still polls for k, so the test is wrap-safe >=
// (a flag is at most one barrier ahead; values of an earlier launch are
// behind, also across the epoch wrap).
__device__ __forceinline__ unsigned barrier_arrive(const Params& p, unsigned& k) {
  const unsigned v = p.epoch * 256u + (++k);
  WAIT_VM();
  __syncthreads();
  if (TID == 0) {
    FENCE_REL();
    __hip_atomic_store(p.bar + blockIdx.x * 16, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  return v;
}

__device__ __forceinline__ void barrier_wait(const Params& p, unsigned v) {
  if (TID < 64) {
    for (;;) {
      bool ok = true;
      // Four flags per lane per round: all four sc1 loads are issued before
      // one wait, so a poll round costs one round trip instead of four.
      for (int b0 = TID; b0 < (int)gridDim.x; b0 += 256) {
        // Out-of-range slots reload flag b0 (in range) and are ignored, so
        // the loads need no branches.
        unsigned f[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int b = b0 + 64 * j;
          const int bb = b < (int)gridDim.x ? b : b0;
          f[j] = __hip_atomic_load(p.bar + bb * 16, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) ok &= (b0 + 64 * j >= (int)gridDim.x) || (int)(f[j] - v) >= 0;
      }
      if (__all(ok)) break;
      __builtin_amdgcn_s_sleep(1);
    }
    if (TID == 0) FENCE_ACQ();
  }
  __syncthreads();
}

// Dataflow counters (one hop). arrive: after the block's stores, one thread
// releases them at agent scope and bumps the counter. wait: one thread polls
// until the counter reaches the target (wrap-safe), then acquires.
// Release / acquire of the one-hop dataflow syncs (counters and flags); every
// dataflow helper goes through these two, so their fence pattern lives here.
// (plan 12: ordering only; scratch traffic is sc1-coherent, see ld_s/st_s.)
__device__ __forceinline__ void sync_release() { FENCE_REL(); }
__device__ __forceinline__ void sync_acquire() { FENCE_ACQ(); }
__device__ __forceinline__ void ctr_arrive(unsigned* c) {
  WAIT_VM();
  __syncthreads();
  if (TID == 0) {
    sync_release();
    __hip_atomic_fetch_add(c, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}
__device__ __forceinline__ void ctr_wait(const unsigned* c, unsigned target) {
  if (TID == 0) {
    while ((int)(__hip_atomic_load(c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - target) < 0)
      __builtin_amdgcn_s_sleep(1);
    sync_acquire();
  }
  __syncthreads();
}
// Per-producer flags (one hop, no shared atomic). flag_signal: after the
// block's stores, one thread releases them and stores v in the block's own
// flag. flag_wait: lane i of wave 0 polls the flag of producer b0 + i
// (n <= 64) until it reaches v (wrap-safe), then acquires.
__device__ __forceinline__ void flag_signal(unsigned* f, unsigned v) {
  WAIT_VM();
  __syncthreads();
  if (TID == 0) {
    sync_release();
    __hip_atomic_store(f + blockIdx.x * 16, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}
__device__ __forceinline__ void flag_wait(const unsigned* f, int b0, int n, unsigned v) {
  if (TID < 64) {
    const unsigned* fl = f + (b0 + min(TID, n - 1)) * 16;
    while (!__all((int)(__hip_atomic_load(fl, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - v) >= 0))
      __builtin_amdgcn_s_sleep(1);
    if (TID == 0) sync_acquire();
  }
  __syncthreads();
}
__device__ __forceinline__ unsigned* ctr_qkv(const Params& p, int l) { return p.ctr + l * CTR_PAD; }
__device__ __forceinline__ unsigned* ctr_head(const Params& p, int l, int h) {
  return p.ctr + (NL + l * NQ + h) * CTR_PAD;
}


// x += rms(d, wa); s.xs = rms(x, wb). Every global read (d, wa, wb) is issued
// at entry, so both RMSNorms run from registers with no global round trip
// between them. Thread tid owns elements tid + NT*j (rms_block's order).
// a * b rounded, never fused into a neighbouring add (rms_block's separate
// store, then +=, as the PyTorch-order paths that keep it bit-identical).
__device__ __forceinline__ float mul_nc(float a, float b) {
#pragma clang fp contract(off)
  return a * b;
}
struct NoMid { __device__ void operator()() const {} };
template <typename Mid = NoMid, bool NC = false>
__device__ __forceinline__ void resid_d_rms(const Params& p, Smem& s, const uint16_t* wa, const uint16_t* wb,
                                            Mid mid = Mid()) {
  const int tid = TID;
  float o[5]; uint16_t w1[5], w2[5];
#pragma unroll
  for (int j = 0; j < 5; j++) { const int i = tid + NT * j; o[j] = ld_s(p.dbuf + i); w1[j] = wa[i]; w2[j] = wb[i]; }
  mid();
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 5; j++) ss += o[j] * o[j];
  const float r1 = rsqrtf(block_sum(ss, s) / (float)H + 1e-6f);
  float ss2 = 0.f;
#pragma unroll
  for (int j = 0; j < 5; j++) { const int i = tid + NT * j; const float x = s.x[i] + (NC ? mul_nc(mul_nc(o[j], r1), 1.f + bf2f(w1[j])) : __fmul_rn(o[j] * r1, 1.f + bf2f(w1[j]))); s.x[i] = x; o[j] = x; ss2 += x * x; }
  const float r2 = rsqrtf(block_sum(ss2, s) / (float)H + 1e-6f);
#pragma unroll
  for (int j = 0; j < 5; j++) s.xs[tid + NT * j] = NC ? mul_nc(mul_nc(o[j], r2), 1.f + bf2f(w2[j])) : o[j] * r2 * (1.f + bf2f(w2[j]));
  __syncthreads();
}
// ---------------------------------------------------------------- phases

// x = embed[token] * bf16(sqrt(H))
__device__ void phase_embed(const Params& p, Smem& s) {
  const int64_t tok = *p.token;
  const uint16_t* row = p.embed + (size_t)tok * H;
  for (int i = TID; i < H; i += NT) s.x[i] = bf2f(row[i]) * p.emb_scale;
  __syncthreads();
}

// rows [0,QD) of wq, then wk, then wv, as one row space of QKVD rows
constexpr int QKV_R = 2;
using PreQKV = GemvPre<H, QKV_R>;

// Group-local row ownership (grid of exactly QKV_G blocks): the QKVD/NKV = 1024
// rows of kv group g (q heads 2g, 2g+1; k and v head g) are computed by blocks
// g*64 .. g*64+63, so an attention block waits only on those 64 producers.
// Wave w of block b (group g = b/64, local lb = b%64) owns local rows
// i = k*512 + lb*NW + w (k < QKV_R); local row i is q row g*512 + i (i < 512),
// k row QD + g*256 + i-512 (i < 768), else v row QD + KD + g*256 + i-768.
// qkv[] layout is unchanged.
constexpr int QKV_G = QKVD / (NW * QKV_R);       // 256
constexpr int QKV_GB = QKV_G / NKV;              // 64 producer blocks per kv group
constexpr int QKV_GROWS = QKVD / NKV;            // 1024 rows per kv group
static_assert(QKV_GB * NW * QKV_R == QKV_GROWS && QKV_GB <= 64, "QKV row map");
__device__ __forceinline__ int qkv_row(int k) {
  const int g = blockIdx.x / QKV_GB, lb = blockIdx.x % QKV_GB;
  const int i = k * (QKV_GB * NW) + lb * NW + (TID >> 6);
  return i < 2 * HD ? g * 2 * HD + i : i < 3 * HD ? QD + g * HD + (i - 2 * HD) : QD + KD + g * HD + (i - 3 * HD);
}

__device__ __forceinline__ void preload_qkv(const Params& p, int l, PreQKV& g) {
  const int8_t* w[QKV_R];
#pragma unroll
  for (int k = 0; k < QKV_R; k++) {
    const int r = qkv_row(k);
    if (r < QD) { w[k] = p.wq + ((size_t)l * QD + r) * H; g.sc[k] = p.sq[l * QD + r]; }
    else if (r < QD + KD) { const int rr = r - QD; w[k] = p.wk + ((size_t)l * KD + rr) * H; g.sc[k] = p.sk[l * KD + rr]; }
    else { const int rr = r - QD - KD; w[k] = p.wv + ((size_t)l * KD + rr) * H; g.sc[k] = p.sv[l * KD + rr]; }
  }
  load_i8<H, QKV_R>(w, TID & 63, g.b);
}

// x += rms(d_prev, ln4[l-1]) (l > 0); xn = rms(x, ln1[l]); qkv = [wq; wk; wv] xn
// g: the wave's rows, preload_qkv(p, l, g) (all of them: one iteration).
__device__ __forceinline__ void phase_qkv(const Params& p, Smem& s, int l, PreQKV& g) {
  if (l > 0) resid_d_rms(p, s, p.ln4 + (size_t)(l - 1) * H, p.ln1 + (size_t)l * H);
  else rms_block(s.xs, s.x, H, p.ln1 + (size_t)l * H, s);
  const int lane = TID & 63;
  float d[QKV_R];
  dot_i8_loaded<H, QKV_R>(g.b, s.xs, lane, d);
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < QKV_R; k++) st_s(p.qkv + qkv_row(k), d[k] * g.sc[k]);
  }
}

// Blocks 0..NQ*NSPLIT-1: q/k RMSNorm + RoPE, one split of the 129 keys of one
// q head; writes unnormalized partial (o, m, l). Also writes k_write/v_write.
// Every global load of the phase (q/k/v-new from qkv, the qn/kn weight, the
// split's K rows and V values, clamped to valid rows) is issued at entry as
// uniform base + 32-bit lane offset, so the phase pays one memory round trip
// before its LDS-only math.
__device__ void phase_attn(const Params& p, Smem& s, int l) {
  if (blockIdx.x >= NQ * NSPLIT) return;
  const int tid = TID, lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);  // wave-uniform
  const int hq = blockIdx.x / NSPLIT, sp = blockIdx.x % NSPLIT, kvh = hq / (NQ / NKV);
  float* qs = s.xs;          // [256]
  float* ks = s.xs + 256;    // [256]
  float* sc = s.xs + 512;    // [SPLIT_LEN]
  float* oh = s.xs + 1024;   // [256] second-half partial o
  const bool local = ((l + 1) % 6) != 0;
  const float log2_theta = local ? 13.287712379549449f : 19.931568569324174f;  // log2(1e4), log2(1e6)
  const float factor = local ? 1.f : 8.f;

  // threads 0..255: q head hq; threads 256..511: new k of kv head kvh
  const int j = tid & 255;
  const bool isq = wave < NW / 2;  // uniform per wave
  const int t0 = sp * SPLIT_LEN;
  const int t1 = min(NKEYS, t0 + SPLIT_LEN);
  const int n = t1 - t0;
  // o: thread j handles dim j; the two halves of the block split the keys
  const int half = isq ? 0 : 1;
  const int mid = (n + 1) / 2;
  const int ia = half ? mid : 0, ib = half ? n : mid;
  constexpr int KPW = (SPLIT_LEN + NW - 1) / NW;
  constexpr int HALF_MAX = (SPLIT_LEN + 1) / 2;

  // ---- all loads, one batch
  const float raw = ld_s(p.qkv + (unsigned)(isq ? hq * HD + j : QD + kvh * HD + j));
  const float vnew = ld_s(p.qkv + (unsigned)(QD + KD + kvh * HD + j));
  const uint16_t wnr = (isq ? p.qn : p.kn)[(unsigned)(l * HD + j)];
  uint2 kv[KPW];
#pragma unroll
  for (int u = 0; u < KPW; u++) {
    const int t = min(t0 + wave + u * NW, CTX - 1);
    kv[u] = *reinterpret_cast<const uint2*>(
        p.kcache + (unsigned)(((l * CTX + t) * NKV + kvh) * HD + lane * 4));
  }
  uint16_t vr[HALF_MAX];
#pragma unroll
  for (int u = 0; u < HALF_MAX; u++) {
    const int t = min(t0 + ia + u, CTX - 1);
    vr[u] = p.vcache[(unsigned)(((l * CTX + t) * NKV + kvh) * HD + j)];
  }

  // RoPE angle (input independent), overlaps the loads
  const int ri = j & 127;
  // phase = (pos / factor) * theta^(-2i/HD), as the reference (fp64 there)
  const float inv = exp2f(-(float)(2 * ri) / (float)HD * log2_theta);
  const float ph = ((float)CTX / factor) * inv;
  float sn, c;
  sincosf(ph, &sn, &c);

  {
    float v = wave_sum(raw * raw);
    if (lane == 0) s.red[wave] = v;
    __syncthreads();
    float tot = 0.f;
    const int w0 = isq ? 0 : NW / 2;
#pragma unroll
    for (int i = 0; i < NW / 2; i++) tot += s.red[w0 + i];
    const float r = rsqrtf(tot / (float)HD + 1e-6f);
    const float nv = raw * r * (1.f + bf2f(wnr));
    if (isq) qs[j] = nv; else ks[j] = nv;
    __syncthreads();
  }
  {
    const float* src = isq ? qs : ks;
    const float rot = j < 128 ? -src[j + 128] : src[j - 128];
    const float val = src[j] * c + rot * sn;
    __syncthreads();
    if (isq) qs[j] = val; else ks[j] = val;
    __syncthreads();
    if (!isq && sp == NSPLIT - 1 && (hq % (NQ / NKV)) == 0) {
      p.kw[(unsigned)((l * NKV + kvh) * HD + j)] = f2bf(val);
      p.vw[(unsigned)((l * NKV + kvh) * HD + j)] = f2bf(vnew);
    }
  }
  // scores: keys t0+wave, t0+wave+NW, ..., 4 dims per lane; the KPW wave
  // reductions are interleaved
  {
    const float4 q4 = *reinterpret_cast<const float4*>(qs + lane * 4);
    const float4 k4 = *reinterpret_cast<const float4*>(ks + lane * 4);
    float a[KPW];
#pragma unroll
    for (int u = 0; u < KPW; u++) {
      const int t = t0 + wave + u * NW;
      if (t < CTX)
        a[u] = q4.x * __uint_as_float(kv[u].x << 16) + q4.y * __uint_as_float(kv[u].x & 0xffff0000u) +
               q4.z * __uint_as_float(kv[u].y << 16) + q4.w * __uint_as_float(kv[u].y & 0xffff0000u);
      else
        a[u] = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
    }
#pragma unroll
    for (int u = 0; u < KPW; u++) a[u] += xor_shfl<32>(a[u]);
#pragma unroll
    for (int u = 0; u < KPW; u++) a[u] += xor_shfl<16>(a[u]);
#pragma unroll
    for (int u = 0; u < KPW; u++) a[u] += xor_shfl<8>(a[u]);
#pragma unroll
    for (int u = 0; u < KPW; u++) a[u] += xor_shfl<4>(a[u]);
#pragma unroll
    for (int u = 0; u < KPW; u++) a[u] += xor_shfl<2>(a[u]);
#pragma unroll
    for (int u = 0; u < KPW; u++) a[u] += xor_shfl<1>(a[u]);
    if (lane == 0) {
#pragma unroll
      for (int u = 0; u < KPW; u++) {
        const int t = t0 + wave + u * NW;
        if (t < t1) sc[t - t0] = a[u] * 0.0625f;  // 256^-0.5
      }
    }
  }
  __syncthreads();
  float scv[SPLIT_LEN];
#pragma unroll
  for (int i = 0; i < SPLIT_LEN; i++) scv[i] = sc[i];
  float m = -INFINITY;
#pragma unroll
  for (int i = 0; i < SPLIT_LEN; i++) if (i < n) m = fmaxf(m, scv[i]);
  float lsum = 0.f;
#pragma unroll
  for (int i = 0; i < SPLIT_LEN; i++) if (i < n) lsum += __expf(scv[i] - m);
  float acc = 0.f;
#pragma unroll
  for (int u = 0; u < HALF_MAX; u++) {
    const int t = t0 + ia + u;
    const float v = t < CTX ? bf2f(vr[u]) : vnew;
    const float e = __expf(sc[ia + u] - m);
    if (ia + u < ib) acc += e * v;
  }
  if (half) oh[j] = acc;
  __syncthreads();
  if (!half) {
    float* out = p.part + (unsigned)((hq * NSPLIT + sp) * PART_STRIDE);
    st_s(out + j, acc + oh[j]);
    if (j == 0) { st_s(out + HD, m); st_s(out + HD + 1, lsum); }
  }
}

// Split by head: block b handles head h = b % NQ and the OSLICE output rows of
// slice b / NQ. attn_h = combine(head h's partials);
// opart[h][rows] = so[rows] * (wo[rows, h*HD:(h+1)*HD] attn_h). Plain stores.
__device__ void phase_oproj(const Params& p, Smem& s, int l) {
  const int h = blockIdx.x % NQ, slice = blockIdx.x / NQ;
  if (slice * OSLICE >= H) return;
  constexpr int RPW = OSLICE / NW;  // 10 rows per wave, 256 B each
  const int lane = TID & 63, wave = TID >> 6;
  const int row0 = slice * OSLICE + wave * RPW;
  // The wo rows and the so scale depend only on the weights: issue them
  // first, so they share one round trip with the partial reads below.
  const int8_t* W = p.wo + (size_t)l * H * QD + h * HD + lane * 4;
  int v[RPW];
#pragma unroll
  for (int r = 0; r < RPW; r++) v[r] = *reinterpret_cast<const int*>(W + (size_t)(row0 + r) * QD);
  // the lane that ends up holding row myr of the reduce-scatter loads its scale
  using RS = WaveRS<RPW, 32>;
  const int myr = RS::row(lane);
  const float sc = p.so[l * H + row0 + min(myr, RPW - 1)];
  if (TID < HD) {
    const int d = TID;
    const float* base = p.part + (size_t)h * NSPLIT * PART_STRIDE;
    float M = -INFINITY;
#pragma unroll
    for (int k = 0; k < NSPLIT; k++) M = fmaxf(M, ld_s(base + k * PART_STRIDE + HD));
    float L = 0.f, o = 0.f;
#pragma unroll
    for (int k = 0; k < NSPLIT; k++) {
      const float e = __expf(ld_s(base + k * PART_STRIDE + HD) - M);
      L += ld_s(base + k * PART_STRIDE + HD + 1) * e;
      o += ld_s(base + k * PART_STRIDE + d) * e;
    }
    s.xs[d] = o / L;
  }
  __syncthreads();
  const float4 a = *reinterpret_cast<const float4*>(s.xs + lane * 4);
  float acc[RPW];
#pragma unroll
  for (int r = 0; r < RPW; r++) {
    const int q = v[r];
    // Explicit fmas in the order the compiler chose for the contracted
    // expression before (x*a.x + y*a.y + ...  ->  fma(x, a.x, y*a.y), ...),
    // so the rounding is pinned whatever the reduction below looks like.
    acc[r] = __builtin_fmaf((float)(q >> 24), a.w,
             __builtin_fmaf((float)((q << 8) >> 24), a.z,
             __builtin_fmaf((float)((q << 24) >> 24), a.x, (float)((q << 16) >> 24) * a.y)));
  }
  const float d = RS::run(acc, lane);
  if (myr < RPW && (lane & RS::LOW) == 0) st_s(p.opart + h * H + row0 + myr, d * sc);
}

__device__ __forceinline__ float gelu_tanh(float g) {
  const float k0 = 0.7978845608028654f;  // sqrt(2/pi)
  return 0.5f * g * (1.f + tanhf(k0 * (g + 0.044715f * g * g * g)));
}

// R2 rows of wg and the same R2 rows of wu in flight per wave
constexpr int GU_R2 = 3;
static_assert(H == 2560, "wide gateup rows assume H = 2560");
template <int R> using GURows = I8RowsW<R>;
struct PreGateup {
  GURows<2 * GU_R2> b;
  float sg[GU_R2], su[GU_R2];
};

// Rows r0 + k*TW, k < R2 (clamped to FF-1) of wg and wu of layer l, and their scales.
template <int R2>
__device__ __forceinline__ void load_gateup(const Params& p, int l, int r0, GURows<2 * R2>& b,
                                            float (&sg)[R2], float (&su)[R2]) {
  const int TW = gridDim.x * NW;
  const int8_t* w[2 * R2];
#pragma unroll
  for (int k = 0; k < R2; k++) {
    // r0 is wave-uniform: read the scales with scalar loads (lgkmcnt, not
    // vmcnt) through the constant address space (sg/su are read-only inputs).
    const size_t row = (size_t)l * FF + min(__builtin_amdgcn_readfirstlane(r0) + k * TW, FF - 1);
    typedef const __attribute__((address_space(4))) float cfloat;
    sg[k] = *(cfloat*)(p.sg + row);
    su[k] = *(cfloat*)(p.su + row);
    w[2 * k] = p.wg + row * H;
    w[2 * k + 1] = p.wu + row * H;
  }
  load_i8w<2 * R2>(w, TID & 63, b);
}

__device__ __forceinline__ void preload_gateup(const Params& p, int l, int r0, PreGateup& g) {
  load_gateup<GU_R2>(p, l, r0, g.b, g.sg, g.su);
}

// hbuf[r0 + k*TW] = gelu(wg xn) * (wu xn) for the R2 loaded row pairs.
template <int R2>
__device__ __forceinline__ void gateup_rows(const Params& p, const float* xs, int r0,
                                            const GURows<2 * R2>& b, const float (&sg)[R2],
                                            const float (&su)[R2]) {
  const int lane = TID & 63;
  const int TW = gridDim.x * NW;
  float acc[2 * R2];
  dot_i8w_acc<2 * R2>(b, xs, lane, acc);
  // Reduce-scatter: row 2k (gate k) lands on lanes with bit 32 clear, row
  // 2k+1 (up k) on the partner lane ^ 32; each row is summed by wave_sum's tree.
  using RS = WaveRS<2 * R2, 32>;
  const float d = RS::run(acc, lane);
  const float u = xor_shfl<32>(d);
  const int myr = RS::row(lane);
  if ((lane & 32) == 0 && (lane & RS::LOW) == 0 && myr < 2 * R2) {
    const int k = myr >> 1;
    float g = sg[0], h = su[0];
#pragma unroll
    for (int q = 1; q < R2; q++) {
      g = k == q ? sg[q] : g;
      h = k == q ? su[q] : h;
    }
    const int r = r0 + k * TW;
    if (r < FF) st_s(p.hbuf + r, gelu_tanh(d * g) * (u * h));
  }
}

// Row pairs per wave issued by phase_gateup itself, on top of the GU_R2 pairs
// preloaded right after the barrier: with the 256-block grid (TW = 2048) the
// wave's FF / TW = 5 pairs are all in flight at once, with no clamped duplicate.
constexpr int GU_R2B = 2;
constexpr int GU_PER = H / NT;  // 5 elements of x per thread
static_assert(H % NT == 0, "H must be a multiple of NT");

// x += rms(o, ln2[l]); xn = rms(x, ln3[l]); h = gelu(wg xn) * (wu xn)
// g: the wave's first iteration, preload_gateup(p, l, first_row(), g).
// Every global read of the phase (the NQ head partials of o, ln2, ln3 and the
// remaining weight rows) is issued at entry, so the prologue's two RMSNorms run
// from registers with no global round trip between their reductions.
__device__ __forceinline__ void phase_gateup(const Params& p, Smem& s, int l, PreGateup& g) {
  const int tid = TID;
  float v[GU_PER][NQ];
  uint16_t w2[GU_PER], w3[GU_PER];
  // Thread tid owns elements 4*tid + j (j < 4) and 4*NT + tid (j = 4), so each
  // head's partial is one sc1 dwordx4 + one sc1 dword, and ln2/ln3 one
  // dwordx2 + one ushort each.
  static_assert(GU_PER == 5 && H == 5 * NT, "prologue ownership assumes H = 5 * NT");
#define GU_IDX(j) ((j) < 4 ? 4 * tid + (j) : 4 * NT + tid)
#pragma unroll
  for (int h = 0; h < NQ; h++) {
    const float4 q = ld_s4(p.opart, NQ * H * 4, h * (H / 4) + tid);
    v[0][h] = q.x; v[1][h] = q.y; v[2][h] = q.z; v[3][h] = q.w;
    v[4][h] = ld_s(p.opart + h * H + 4 * NT + tid);
  }
  {
    const uint2 a2 = reinterpret_cast<const uint2*>(p.ln2 + (size_t)l * H)[tid];
    const uint2 a3 = reinterpret_cast<const uint2*>(p.ln3 + (size_t)l * H)[tid];
    w2[0] = a2.x & 0xffffu; w2[1] = a2.x >> 16; w2[2] = a2.y & 0xffffu; w2[3] = a2.y >> 16;
    w3[0] = a3.x & 0xffffu; w3[1] = a3.x >> 16; w3[2] = a3.y & 0xffffu; w3[3] = a3.y >> 16;
    w2[4] = p.ln2[(size_t)l * H + 4 * NT + tid];
    w3[4] = p.ln3[(size_t)l * H + 4 * NT + tid];
  }
  const int TW = gridDim.x * NW;
  const int r0b = first_row() + GU_R2 * TW;
  GURows<2 * GU_R2B> b2;
  float sg2[GU_R2B], su2[GU_R2B];
  load_gateup<GU_R2B>(p, l, r0b, b2, sg2, su2);

  // o = sum of the NQ head partials in head order; x += rms(o, ln2)
  float o[GU_PER];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < GU_PER; j++) {
    float t = v[j][0];
#pragma unroll
    for (int h = 1; h < NQ; h++) t += v[j][h];
    o[j] = t;
    ss += t * t;
  }
  const float r2 = rsqrtf(block_sum(ss, s) / (float)H + 1e-6f);
  float ss3 = 0.f;
#pragma unroll
  for (int j = 0; j < GU_PER; j++) {
    const int i = GU_IDX(j);
    // rounded product, then the add (as rms_block's store and the separate +=)
    const float x = s.x[i] + __fmul_rn(o[j] * r2, 1.f + bf2f(w2[j]));
    s.x[i] = x;
    o[j] = x;
    ss3 += x * x;
  }
  // xn = rms(x, ln3)
  const float r3 = rsqrtf(block_sum(ss3, s) / (float)H + 1e-6f);
#pragma unroll
  for (int j = 0; j < GU_PER; j++) s.xs[GU_IDX(j)] = o[j] * r3 * (1.f + bf2f(w3[j]));
#undef GU_IDX
  __syncthreads();

  const int r0 = first_row();
  {
    // One dot over all the wave's rows (the preloaded pairs, then b2): xs is
    // read from LDS once instead of once per group. Same per-row dot order.
    GURows<2 * (GU_R2 + GU_R2B)> ba;
    float sga[GU_R2 + GU_R2B], sua[GU_R2 + GU_R2B];
#pragma unroll
    for (int k = 0; k < 2 * GU_R2; k++) {
      ba.v[k][0] = g.b.v[k][0]; ba.v[k][1] = g.b.v[k][1]; ba.t[k] = g.b.t[k];
    }
#pragma unroll
    for (int k = 0; k < 2 * GU_R2B; k++) {
      ba.v[2 * GU_R2 + k][0] = b2.v[k][0]; ba.v[2 * GU_R2 + k][1] = b2.v[k][1];
      ba.t[2 * GU_R2 + k] = b2.t[k];
    }
#pragma unroll
    for (int k = 0; k < GU_R2; k++) { sga[k] = g.sg[k]; sua[k] = g.su[k]; }
#pragma unroll
    for (int k = 0; k < GU_R2B; k++) { sga[GU_R2 + k] = sg2[k]; sua[GU_R2 + k] = su2[k]; }
    // r0b = r0 + GU_R2 * TW, so pair k of ba is row r0 + k * TW.
    gateup_rows<GU_R2 + GU_R2B>(p, s.xs, r0, ba, sga, sua);
  }
  // Rows beyond the first GU_R2 + GU_R2B pairs (none with the 256-block grid).
  for (int rr = r0b + GU_R2B * TW; rr < FF; rr += GU_R2B * TW) {
    load_gateup<GU_R2B>(p, l, rr, b2, sg2, su2);
    gateup_rows<GU_R2B>(p, s.xs, rr, b2, sg2, su2);
  }
}

// Down, block-local split-K-4 (grid G = H / DOWN_BR = 256): block b owns rows
// [DOWN_BR*b, +DOWN_BR); wave w takes K quarter q = w / 2 (DOWN_KQ columns) of
// the DOWN_RW rows DOWN_BR*b + DOWN_RW*(w & 1) + j. Every wave loads exactly
// DOWN_RW * DOWN_KQ bytes (12.8 KB), with no clamped duplicate rows; the four
// quarter partials of each row are summed in LDS in quarter order.
constexpr int DOWN_BR = 10;        // rows per block
constexpr int DOWN_RW = 5;         // rows per wave
constexpr int DOWN_NQ = NW / 2;    // 4 K quarters
constexpr int DOWN_KQ = FF / DOWN_NQ;  // 2560
static_assert(DOWN_BR == 2 * DOWN_RW && DOWN_KQ % 512 == 0, "down tiling");
using PreDown = I8Rows<DOWN_KQ, DOWN_RW>;
__device__ __forceinline__ bool down_blocklocal() { return gridDim.x * DOWN_BR == H; }

// Rows j in [J0, J1) of the wave's DOWN_RW. Issued unconditionally (a branch
// here costs ~57 VGPRs kernel-wide); with other grids the row index is clamped
// to stay in bounds and phase_down ignores g.
template <int J0, int J1>
__device__ __forceinline__ void preload_down_rows(const Params& p, int l, PreDown& g) {
  const int w = TID >> 6, lane = TID & 63;
  const int r0 = DOWN_BR * blockIdx.x + DOWN_RW * (w & 1);
  const int8_t* base = p.wd + (size_t)l * H * FF + (w >> 1) * DOWN_KQ;
#pragma unroll
  for (int j = J0; j < J1; j++)
#pragma unroll
    for (int i = 0; i < DOWN_KQ / 512; i++)
      g.v[j][i] = reinterpret_cast<const int2*>(base + (size_t)min(r0 + j, H - 1) * FF)[lane + 64 * i];
}
// The down phase's activation loads (hbuf, sc1) and its row scales, issued
// right after the barrier and BEFORE the weight preload: vector memory
// returns in issue order (vmcnt), so loads issued after the 25 weight loads
// per lane would wait for all of them. Issued first, phase_down's use of
// them waits with vmcnt(25) and the weights keep streaming.
constexpr int DOWN_HP = FF / NT;  // 20 hbuf values per thread
static_assert(FF % NT == 0, "FF must be a multiple of NT");
struct PreDownH {
  float h[DOWN_HP];
  float sc;
};
__device__ __forceinline__ void preload_down(const Params& p, int l, PreDown& g, PreDownH& a) {
  const int tid = TID;
#pragma unroll
  for (int j = 0; j < DOWN_HP; j++) a.h[j] = ld_s(p.hbuf + tid + NT * j);
  a.sc = 0.f;
  if (tid < DOWN_BR) a.sc = p.sd[l * H + DOWN_BR * blockIdx.x + tid];
  preload_down_rows<0, DOWN_RW>(p, l, g);
}

// d = wd h
__device__ __forceinline__ void phase_down(const Params& p, Smem& s, int l, PreDown& g,
                                           const PreDownH& a) {
  const int tid = TID;
#pragma unroll
  for (int j = 0; j < DOWN_HP; j++) s.xs[tid + NT * j] = a.h[j];
  if (!down_blocklocal()) {
    // Other grids: one full row per wave per iteration, loaded in the loop
    // (not used with the 256-block grid submission.py launches).
    __syncthreads();
    const int lane = tid & 63;
    for (int r = first_row(); r < H; r += gridDim.x * NW) {
      const int2* wr = reinterpret_cast<const int2*>(p.wd + (size_t)l * H * FF + (size_t)r * FF);
      float acc = 0.f;
#pragma unroll 4
      for (int i = 0; i < FF / 512; i++) {
        const int2 v = wr[lane + 64 * i];
        const float4* xa = reinterpret_cast<const float4*>(s.xs + (lane + 64 * i) * 8);
        acc = i8dot8(v.x, v.y, xa[0], xa[1], acc);
      }
      acc = wave_sum(acc);
      if (lane == 0) st_s(p.dbuf + r, acc * p.sd[l * H + r]);
    }
    return;
  }
  const int row0 = DOWN_BR * blockIdx.x;
  const float sc = a.sc;
  __syncthreads();
  const int w = tid >> 6, lane = tid & 63;
  float d[DOWN_RW];
  dot_i8_loaded<DOWN_KQ, DOWN_RW>(g, s.xs + (w >> 1) * DOWN_KQ, lane, d);
  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < DOWN_RW; j++) s.dpart[(w >> 1) * DOWN_BR + DOWN_RW * (w & 1) + j] = d[j];
  }
  __syncthreads();
  if (tid < DOWN_BR) {
    float t = s.dpart[tid];
#pragma unroll
    for (int q = 1; q < DOWN_NQ; q++) t += s.dpart[q * DOWN_BR + tid];
    st_s(p.dbuf + row0 + tid, t * sc);
  }
}

constexpr int LOGITS_R = 4;  // VOCAB is a multiple of R * TW for TW = 2048
using PreLogits = BF16Rows<H, LOGITS_R>;
__device__ __forceinline__ void preload_logits(const Params& p, int r0, PreLogits& g) {
  const int TW = gridDim.x * NW;
  const uint16_t* w[LOGITS_R];
#pragma unroll
  for (int k = 0; k < LOGITS_R; k++) w[k] = p.embed + (size_t)min(r0 + k * TW, VOCAB - 1) * H;
  load_bf16<H, LOGITS_R>(w, TID & 63, g);
}

// x += rms(d, ln4[last]); xn = rms(x, fnorm); logits = embed xn; per-block argmax
// g: the wave's first iteration, preload_logits(p, first_row(), g).
__device__ __forceinline__ void phase_logits(const Params& p, Smem& s, PreLogits& g) {
  // d, ln4[last] and fnorm are loaded before the first logits rows, so the
  // two RMSNorms wait only for them while the rows stream (vmcnt in order).
  auto mid = [&]() { preload_logits(p, first_row(), g); };
  resid_d_rms<decltype(mid), true>(p, s, p.ln4 + (size_t)(NL - 1) * H, p.fnorm, mid);
  const int lane = TID & 63, wave = TID >> 6;
  const int TW = gridDim.x * NW;
  float best = -INFINITY;
  int besti = 0x7fffffff;
  constexpr int R = LOGITS_R;
  for (int r0 = blockIdx.x * NW + wave; r0 < VOCAB; r0 += R * TW) {
    float d[R];
    dot_bf16_loaded<H, R>(g, s.xs, lane, d);
    if (r0 + R * TW < VOCAB) preload_logits(p, r0 + R * TW, g);
#pragma unroll
    for (int k = 0; k < R; k++) {
      const int r = r0 + k * TW;
      if (r < VOCAB) {
        if (lane == 0) p.logits[r] = d[k];
        if (d[k] > best) { best = d[k]; besti = r; }  // rows ascend per wave: first max wins
      }
    }
  }
  if (lane == 0) { s.red[wave] = best; s.redi[wave] = besti; }
  __syncthreads();
  if (TID == 0) {
    float b = s.red[0];
    int bi = s.redi[0];
    for (int w = 1; w < NW; w++)
      if (s.red[w] > b || (s.red[w] == b && s.redi[w] < bi)) { b = s.red[w]; bi = s.redi[w]; }
    st_s(p.amax_v + blockIdx.x, b);
    st_s(p.amax_i + blockIdx.x, bi);
  }
}

// Block 0 reduces the per-block argmax candidates.
__device__ void phase_argmax(const Params& p, Smem& s) {
  if (blockIdx.x != 0 || TID >= 64) return;
  const int lane = TID;
  float b = -INFINITY;
  int bi = 0x7fffffff;
  // Four candidates per lane per pass, all loaded before the compares
  // (ascending k, so the first-max tie rule is unchanged).
  constexpr int AU = 4;
  for (int k0 = lane; k0 < (int)gridDim.x; k0 += 64 * AU) {
    float v[AU]; int i[AU];
#pragma unroll
    for (int u = 0; u < AU; u++) {
      const int k = k0 + 64 * u;
      v[u] = -INFINITY; i[u] = 0x7fffffff;
      if (k < (int)gridDim.x) { v[u] = ld_s(p.amax_v + k); i[u] = ld_s(p.amax_i + k); }
    }
#pragma unroll
    for (int u = 0; u < AU; u++)
      if (k0 + 64 * u < (int)gridDim.x && (v[u] > b || (v[u] == b && i[u] < bi))) { b = v[u]; bi = i[u]; }
  }
#pragma unroll
  for (int o = 32; o > 0; o >>= 1) {
    const float v = __shfl_xor(b, o, 64);
    const int i = __shfl_xor(bi, o, 64);
    if (v > b || (v == b && i < bi)) { b = v; bi = i; }
  }
  if (lane == 0) *p.next_token = (int64_t)bi;
}

// ---------------------------------------------------------------- kernel

#ifdef MK_TIMELINE
#define PHASE(id, call)                                                          \
  do {                                                                           \
    __syncthreads();                                                             \
    const unsigned long long _t0 = wall_clock64();                               \
    call;                                                                        \
    __syncthreads();                                                             \
    if (TID == 0 && _ev < TL_MAX) {                                      \
      unsigned long long* _e = p.timeline + ((size_t)blockIdx.x * TL_MAX + _ev) * 3; \
      _e[0] = (id); _e[1] = _t0; _e[2] = wall_clock64();                         \
    }                                                                            \
    _ev++;                                                                       \
  } while (0)
#else
#ifdef MK_SKIP_PHASES
#define PHASE(id, call) do {} while (0)
#else
#define PHASE(id, call) call
#endif
#endif

// Grid barrier; `pre` (the next phase's weight loads, which do not depend on
// the barrier) is issued between arrive and wait, after the arrive's release
// fence and flag store, so its latency overlaps the wait.
#define BARRIER_PRELOAD(pre)                                \
  do {                                                      \
    const unsigned _v = barrier_arrive(p, _bk);             \
    pre;                                                    \
    barrier_wait(p, _v);                                    \
  } while (0)

// Grid barrier, then `pre` right after the wait (still before the next
// phase's activation-dependent prologue). Measured: overlapping the larger
// preloads (OPROJ 5 MB, GATEUP 31 MB, DOWN 21 MB, LOGITS 21 MB per step of
// the grid) with the wait slows the barrier itself by more than it saves;
// only the QKV preload gains from the overlap.
#define BARRIER_THEN(pre)                                   \
  do {                                                      \
    const unsigned _v = barrier_arrive(p, _bk);             \
    barrier_wait(p, _v);                                    \
    pre;                                                    \
  } while (0)

// Returns a copy of p whose pointers the compiler cannot see through, so that
// per-lane addresses derived from them are recomputed in each layer instead of
// being hoisted out of the layer loop (which spills them to scratch and puts a
// scratch reload, an L2 round trip after each barrier's L1 invalidate, on the
// critical path of every phase).
__device__ __forceinline__ Params opaque(const Params& p) {
  Params q = p;
  constexpr int nptr = offsetof(Params, emb_scale) / sizeof(void*);
  void** f = reinterpret_cast<void**>(&q);
#pragma unroll
  for (int i = 0; i < nptr; i++) {
    // Through a global (addrspace 1) pointer, so the compiler still knows
    // every access is global and emits global_* rather than flat_* memory
    // ops (flat loads also count in lgkmcnt and would stall LDS waits).
    __attribute__((address_space(1))) char* g = (__attribute__((address_space(1))) char*)f[i];
    asm volatile("" : "+s"(g));
    f[i] = (void*)g;
  }
  return q;
}

extern "C" __global__ __launch_bounds__(NT) void mk_gemma_step(Params p0) {
  const Params& p = p0;
  __shared__ Smem s;
  unsigned _bk = 0;
#ifdef MK_TIMELINE
  int _ev = 0;
#endif
  PreQKV g_qkv;
  PreGateup g_gateup;
  PreDown g_down;
  PreDownH a_down;
  PreLogits g_logits;
  preload_qkv(opaque(p0), 0, g_qkv);
  PHASE(PH_EMBED, phase_embed(p, s));
  for (int l = 0; l < NL; l++) {
    const Params p = opaque(p0);
    PHASE(PH_QKV, phase_qkv(p, s, l, g_qkv));
    // QKV -> ATTN: every block flags its rows done; attention block of q head
    // hq waits only on the QKV_GB producers of kv group hq / (NQ/NKV).
    flag_signal(p.qflag, p.seq * NL + l + 1);
    PHASE(PH_WAIT_QKV, if (blockIdx.x < NQ * NSPLIT)
                           flag_wait(p.qflag, (blockIdx.x / NSPLIT) / (NQ / NKV) * QKV_GB, QKV_GB,
                                     p.seq * NL + l + 1));
    PHASE(PH_ATTN, phase_attn(p, s, l));
    // ATTN -> OPROJ: head h's NSPLIT attention blocks release the blocks of head h.
    if (blockIdx.x < NQ * NSPLIT) ctr_arrive(ctr_head(p, l, blockIdx.x / NSPLIT));
    PHASE(PH_WAIT_HEAD, ctr_wait(ctr_head(p, l, blockIdx.x % NQ), p.seq * NSPLIT));
    PHASE(PH_OPROJ, phase_oproj(p, s, l));
    BARRIER_THEN(preload_gateup(p, l, first_row(), g_gateup));
    PHASE(PH_GATEUP, phase_gateup(p, s, l, g_gateup));
    BARRIER_THEN(preload_down(p, l, g_down, a_down));
    PHASE(PH_DOWN, phase_down(p, s, l, g_down, a_down));
    if (l + 1 < NL) BARRIER_PRELOAD(preload_qkv(p, l + 1, g_qkv));
  }
  BARRIER_THEN((void)0);
  PHASE(PH_LOGITS, phase_logits(p, s, g_logits));
  BARRIER_THEN((void)0);
  PHASE(PH_ARGMAX, phase_argmax(p, s));
}

// ---------------------------------------------------------------- host

#include <vector>
#include <stdexcept>

void launch(std::vector<int64_t> ptrs, double emb_scale, int64_t epoch, int64_t seq, int64_t stream,
            int64_t grid) {
  Params p;
  void** dst = reinterpret_cast<void**>(&p);
  const size_t nptr = offsetof(Params, emb_scale) / sizeof(void*);
  if (ptrs.size() != nptr) throw std::runtime_error("mk_gemma: wrong pointer count");
  for (size_t i = 0; i < nptr; i++) dst[i] = reinterpret_cast<void*>(ptrs[i]);
  p.emb_scale = (float)emb_scale;
  p.epoch = (unsigned)epoch;
  p.seq = (unsigned)seq;
  hipLaunchKernelGGL(mk_gemma_step, dim3((unsigned)grid), dim3(NT), 0,
                     reinterpret_cast<hipStream_t>(stream), p);
  hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

int64_t timeline_max() { return TL_MAX; }

int64_t wall_clock_khz() {
  int dev = 0, khz = 0;
  hipGetDevice(&dev);
  hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev);
  return khz;
}
