// Megakernel for one sesame/csm-1b audio_frame step (batch 1, context 128), gfx950.
//
// One persistent cooperative launch runs every phase; phases are separated by a
// sense-reversing atomic grid barrier. Every phase lives in its own __device__
// function (phase_*) so that it can be owned and tuned separately.
//
// Numerics follow reference/megabench/tasks/csm.py: activations are rounded to
// BF16 after every matmul / elementwise op, norms and softmax reduce in FP32.
// Activations are stored in scratch as FP32 values that are exactly BF16.
//
// Phase sequence (one grid barrier after each phase):
//   EMBED
//   16 x [BB_QKV, BB_ATTN_O, BB_MLP]      (MLP = GATEUP + DOWN fused, timeline id GATEUP)
//   LMHEAD_PROJ0                         (lm_head logits + depth_proj of hidden)
//   position 0:      4 x [D_QKV, D_ATTN_O, D_MLP]
//   position 1..31:  D_PROJ, 4 x [D_QKV, D_ATTN_O, D_MLP], D_HEAD
//   FINAL                                (code 31; no barrier after)
//
// Cross-phase contracts (scratch, all FP32 holding BF16 values unless noted):
//   xa/xb  backbone residual (xa: layer input / down output, xb: after attention)
//   q,k,v  raw (un-roped) projections of the current layer
//   oacc   FP32 partial sums of attn @ Wo^T (atomics; rounded by the gateup phase)
//   dacc   FP32 partial sums of the MLP down projection, [parity][NCP][H] (atomics; the next
//          QKV / LMHEAD / D_HEAD adds the residual and rounds; QKV stores the result to xa/ya)
//   ya/yb  depth residual, dq/dk/dv depth projections, dK/dV depth frame cache (roped K)
//   hacc   FP32 partial sums of the codebook heads (atomics; rounded by the reader)

#include <hip/hip_runtime.h>
#include <stdint.h>

typedef unsigned short bf16_t;

// ---------------------------------------------------------------- geometry
constexpr int NT = 512;            // threads per block
constexpr int NWB = NT / 64;       // waves per block
constexpr int CTX = 128, NB = 32, V = 2051;
constexpr int H = 2048, QH = 32, KVH = 8, HD = 64, INTER = 8192, L = 16;
constexpr int DH = 1024, DQH = 8, DKVH = 2, DD = 128, DINTER = 8192, DL = 4;
constexpr int BB_RC = 8;           // O-proj row chunks per backbone head
constexpr int D_RC = 32;           // O-proj row chunks per depth head
constexpr int HEAD_CG = (V + 63) / 64;   // codebook-head column groups
constexpr int HEAD_RS = 8;               // codebook-head row slices

// scratch offsets (floats)
constexpr size_t S_XA = 0, S_XB = S_XA + H, S_Q = S_XB + H, S_K = S_Q + QH * HD,
                 S_V = S_K + KVH * HD, S_OACC = S_V + KVH * HD, S_H = S_OACC + H,
                 S_YA = S_H + INTER, S_YB = S_YA + DH, S_DQ = S_YB + DH, S_DK = S_DQ + DQH * DD,
                 S_DV = S_DK + DKVH * DD, S_KC = S_DV + DKVH * DD,
                 S_VC = S_KC + (size_t)DL * NB * DKVH * DD, S_HACC = S_VC + (size_t)DL * NB * DKVH * DD,
                 S_DACC = S_HACC + (size_t)(NB - 1) * V,
                 S_TOTAL = S_DACC + (size_t)2 * 8 * H;
// MLP down-projection accumulator: dacc[parity][NCP copies][H] FP32 partial sums. Block b adds
// into copy b % NCP (spreads same-address atomic contention); readers sum the copies.
constexpr int NCP = 8;
constexpr int MLP_SL = 32;         // intermediate columns per fused-MLP unit

enum PhaseId {
  PH_EMBED = 0, PH_BB_QKV, PH_BB_ATTN_O, PH_BB_GATEUP, PH_BB_DOWN, PH_LMHEAD_PROJ0,
  PH_D_PROJ, PH_D_QKV, PH_D_ATTN_O, PH_D_GATEUP, PH_D_DOWN, PH_D_HEAD, PH_FINAL
};
#define MK_MAXEV 1024

struct Params {
  const int64_t* prev_codes;
  const bf16_t *embed, *fnorm, *lm_head, *depth_proj, *depth_fnorm, *heads;
  const bf16_t *ln1, *ln2, *wq, *wk, *wv, *wo, *wg, *wu, *wd;
  const bf16_t *dln1, *dln2, *dwq, *dwk, *dwv, *dwo, *dwg, *dwu, *dwd;
  const bf16_t *kcache, *vcache;
  const float *rope_b, *rope_d;    // [cos(64) sin(64)], [32][cos(128) sin(128)]
  int64_t* codes; float* logits; bf16_t* k_write; bf16_t* v_write;
  float* scratch;
  unsigned* bar;                   // barrier flags, see grid_barrier
  unsigned epoch_base;             // first epoch of this launch minus one (host counter)
  unsigned long long* tl;          // timeline buffer (MK_TIMELINE builds only)
};

struct Smem {
  float xs[8192];
  float red[64];
  int redi[64];
  float qr[128], kr[128], vr[128], att_out[128];
  float s[160];
  float part[NT];
  int xmem[1024];                  // blocks on this block's XCD (xbar), ascending
  int xn;                          // their count
  unsigned xmask;                  // XCC ids that hold at least one block
};

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ float bf2f(bf16_t h) { return __uint_as_float(((unsigned)h) << 16); }
__device__ __forceinline__ float rbf(float f) {
  unsigned u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return __uint_as_float(u & 0xffff0000u);
}
__device__ __forceinline__ bf16_t f2bf(float f) { return (bf16_t)(__float_as_uint(rbf(f)) >> 16); }

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o);
  return v;
}

__device__ __forceinline__ float dot8(uint4 w, const float* x) {
  float a = 0.f;
  a += __uint_as_float(w.x << 16) * x[0] + __uint_as_float(w.x & 0xffff0000u) * x[1];
  a += __uint_as_float(w.y << 16) * x[2] + __uint_as_float(w.y & 0xffff0000u) * x[3];
  a += __uint_as_float(w.z << 16) * x[4] + __uint_as_float(w.z & 0xffff0000u) * x[5];
  a += __uint_as_float(w.w << 16) * x[6] + __uint_as_float(w.w & 0xffff0000u) * x[7];
  return a;
}

// One wave: dot(w[0:K], xs[0:K]) with 16 B loads per lane; result in all lanes.
template <int K>
__device__ __forceinline__ float wave_dot(const bf16_t* __restrict__ w, const float* xs, int lane) {
  constexpr int IT = K / 512;
  uint4 r[IT];
#pragma unroll
  for (int i = 0; i < IT; i++) r[i] = *reinterpret_cast<const uint4*>(w + i * 512 + lane * 8);
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < IT; i++) acc += dot8(r[i], xs + i * 512 + lane * 8);
  return wave_sum(acc);
}

__device__ __forceinline__ float block_sum(float v, Smem& sm) {
  v = wave_sum(v);
  int w = threadIdx.x >> 6, lane = threadIdx.x & 63;
  if (lane == 0) sm.red[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NWB; i++) t += sm.red[i];
  __syncthreads();
  return t;
}

// RMSNorm of xs[0:N] in place: bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w).
template <int N>
__device__ void rms_lds(const bf16_t* __restrict__ w, Smem& sm) {
  float ss = 0.f;
  for (int i = threadIdx.x; i < N; i += NT) ss += sm.xs[i] * sm.xs[i];
  float r = 1.0f / sqrtf(block_sum(ss, sm) / (float)N + 1e-5f);
  for (int i = threadIdx.x; i < N; i += NT) sm.xs[i] = rbf(rbf(sm.xs[i] * r) * bf2f(w[i]));
  __syncthreads();
}

template <int N>
__device__ void load_rms(const float* x, const bf16_t* __restrict__ w, Smem& sm) {
  for (int i = threadIdx.x; i < N; i += NT) sm.xs[i] = x[i];
  __syncthreads();
  rms_lds<N>(w, sm);
}

// Residual after a fused MLP: x = bf16(xb + bf16(sum_c dacc[c])) (the MLP's down output);
// block 0 stores x to xout when given. Then xs = rms(x, w).
template <int N>
__device__ void load_rms_resid(const float* xb, const float* dacc, float* xout, const bf16_t* __restrict__ w,
                               Smem& sm) {
  for (int i = threadIdx.x; i < N; i += NT) {
    float d = 0.f;
#pragma unroll
    for (int c = 0; c < NCP; c++) d += dacc[c * H + i];
    float x = rbf(xb[i] + rbf(d));
    sm.xs[i] = x;
    if (xout && blockIdx.x == 0) xout[i] = x;
  }
  __syncthreads();
  rms_lds<N>(w, sm);
}

// Greedy pick over n values (rounded to bf16 if round); first index wins ties.
__device__ int block_argmax(const float* vals, int n, bool round, Smem& sm) {
  float best = -INFINITY;
  int bi = 0x7fffffff;
  for (int i = threadIdx.x; i < n; i += NT) {
    float v = round ? rbf(vals[i]) : vals[i];
    if (v > best) { best = v; bi = i; }
  }
#pragma unroll
  for (int o = 32; o > 0; o >>= 1) {
    float ov = __shfl_xor(best, o);
    int oi = __shfl_xor(bi, o);
    if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
  }
  int w = threadIdx.x >> 6, lane = threadIdx.x & 63;
  if (lane == 0) { sm.red[w] = best; sm.redi[w] = bi; }
  __syncthreads();
  best = sm.red[0]; bi = sm.redi[0];
  for (int i = 1; i < NWB; i++)
    if (sm.red[i] > best || (sm.red[i] == best && sm.redi[i] < bi)) { best = sm.red[i]; bi = sm.redi[i]; }
  __syncthreads();
  return bi;
}

// ---------------------------------------------------------------- grid barrier
// Flag barrier: every block publishes the barrier's epoch in its own 64 B flag; wave 0 of
// block 0 waits for all flags and publishes the epoch on the go line; thread 0 of every
// block waits on the go line. Epochs grow across launches (host passes epoch_base), so no
// reset is needed. Uses no same-address atomic read-modify-write. Polls are relaxed loads
// with one acquire fence after them: an acquire load in the poll loop invalidates caches on
// every iteration (measured 26 us/barrier vs 8 us/barrier relaxed on MI350X, 256 blocks).
constexpr int BAR_STRIDE = 16;           // unsigned per flag (64 B)
constexpr int BAR_GO = 1024 * BAR_STRIDE; // go line offset
__device__ __forceinline__ void grid_barrier(unsigned* bar, unsigned epoch) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __hip_atomic_store(&bar[blockIdx.x * BAR_STRIDE], epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }
  if (blockIdx.x == 0 && threadIdx.x < 64) {
    for (unsigned b = threadIdx.x; b < gridDim.x; b += 64)
      while ((int)(__hip_atomic_load(&bar[b * BAR_STRIDE], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - epoch) < 0)
        __builtin_amdgcn_s_sleep(1);
    __builtin_amdgcn_wave_barrier();
    if (threadIdx.x == 0) {
      __atomic_thread_fence(__ATOMIC_ACQ_REL);
      __hip_atomic_store(&bar[BAR_GO], epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
  if (threadIdx.x == 0) {
    while ((int)(__hip_atomic_load(&bar[BAR_GO], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - epoch) < 0)
      __builtin_amdgcn_s_sleep(1);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
  }
  __syncthreads();
}

// Hierarchical XCD barrier. gfx950 has 8 XCDs, each with its own L2; the L2s are not
// coherent with each other, so agent-scope release/acquire costs an L2 writeback
// (buffer_wbl2 sc1) and an L2 invalidate (buffer_inv sc1). The flat barrier above does both
// in every block (32 per L2 per barrier). Here:
//   1. every thread waits for its own stores and atomics (s_waitcnt vmcnt(0)): L1 is
//      write-through, so they are now in the block's XCD L2;
//   2. thread 0 of each non-leader block publishes the epoch in its own flag (agent-scope
//      relaxed store, coherent across XCDs);
//   3. the XCD leader (lowest block id on the XCD, from the XCC_ID hardware register) waits
//      for all its XCD's flags, then writes back its L2 once (buffer_wbl2 sc1: this pushes
//      every block's data of step 1, which sits in that same L2) and publishes the epoch on
//      its XCD flag;
//   4. wave 0 of every block waits for the XCD flags of every XCD in use (one lane each) and invalidates its
//      L2 and L1 (buffer_inv sc1, which keeps dirty lines), then __syncthreads.
// Every write before the barrier reaches memory (step 3) before its XCD flag is set, and
// every read after the barrier misses the reader's caches (step 4) after the flag is seen.
// No block waits on a block that waits on it; the launch is cooperative (all resident).
// Membership is found each launch (xbar_setup), so no block->XCD mapping is assumed.
constexpr int BAR_X = 1025 * BAR_STRIDE;    // 16 XCD flags (64 B each)
constexpr int BAR_TAB = 1041 * BAR_STRIDE;  // per-block XCC id table (1024 packed)
constexpr int BAR_WORDS = 1105 * BAR_STRIDE;
// The extension is also compiled for other archs (torch's arch list); they get the generic
// agent-scope fences and one XCD, which is sound but not tuned.
#if defined(__gfx942__) || defined(__gfx950__)
#define MK_XCD_ASM 1
#endif
__device__ __forceinline__ unsigned xcc_id() {
#ifdef MK_XCD_ASM
  unsigned x;
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(x));
  return x & 0xf;
#else
  return 0;
#endif
}
__device__ __forceinline__ void l2_writeback() {  // agent-scope release of this XCD's L2
#ifdef MK_XCD_ASM
  asm volatile("buffer_wbl2 sc1\n\ts_waitcnt vmcnt(0)" ::: "memory");
#else
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
}
__device__ __forceinline__ void l2_invalidate() {  // agent-scope acquire (L2 + L1)
#ifdef MK_XCD_ASM
  asm volatile("buffer_inv sc1" ::: "memory");
#else
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif
}
// Before the first barrier of a launch: publish this block's XCC id.
__device__ __forceinline__ void xbar_publish(unsigned* bar) {
  if (threadIdx.x == 0)
    __hip_atomic_store(&bar[BAR_TAB + blockIdx.x], xcc_id(), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// After the first (flat) barrier: list this XCD's blocks in sm.xmem.
__device__ void xbar_setup(const unsigned* bar, int* xmem, int* xn, unsigned* xmask) {
  if (threadIdx.x == 0) {
    unsigned x = xcc_id(), mask = 0;
    int n = 0;
    for (unsigned b = 0; b < gridDim.x; b++) {
      unsigned xb = __hip_atomic_load(&bar[BAR_TAB + b], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      mask |= 1u << xb;
      if (xb == x) xmem[n++] = (int)b;
    }
    *xn = n; *xmask = mask;
  }
  __syncthreads();
}
__device__ __forceinline__ void xbar(unsigned* bar, unsigned epoch, const int* xmem, const int* xn,
                                     const unsigned* xmask) {
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  if (threadIdx.x < 64) {
    const int lane = threadIdx.x;
    const unsigned x = xcc_id();
    if ((int)blockIdx.x != xmem[0]) {
      if (lane == 0)
        __hip_atomic_store(&bar[blockIdx.x * BAR_STRIDE], epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    } else {
      const int n = *xn;
      for (int m = 1 + lane; m < n; m += 64)
        while ((int)(__hip_atomic_load(&bar[xmem[m] * BAR_STRIDE], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - epoch) < 0) {}
      __builtin_amdgcn_wave_barrier();
      if (lane == 0) {
        l2_writeback();
        __hip_atomic_store(&bar[BAR_X + x * BAR_STRIDE], epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
    __builtin_amdgcn_wave_barrier();
    if (lane < 16 && ((*xmask >> lane) & 1u))
      while ((int)(__hip_atomic_load(&bar[BAR_X + lane * BAR_STRIDE], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - epoch) < 0) {}
    __builtin_amdgcn_wave_barrier();
    if (lane == 0) l2_invalidate();
  }
  __syncthreads();
}

// ---------------------------------------------------------------- KV sources
struct CacheBB {  // backbone: read-only BF16 cache [CTX][KVH][HD], new row to k_write/v_write
  const bf16_t* k; const bf16_t* v; bf16_t* kw; bf16_t* vw;
  __device__ float key(int j, int g, int d) const { return bf2f(k[(j * KVH + g) * HD + d]); }
  __device__ float val(int j, int g, int d) const { return bf2f(v[(j * KVH + g) * HD + d]); }
  __device__ void put(int, int g, int d, float kk, float vv) const {
    kw[g * HD + d] = f2bf(kk); vw[g * HD + d] = f2bf(vv);
  }
};
struct CacheD {  // depth: frame-local FP32 cache [NB][DKVH][DD]
  float* k; float* v;
  __device__ float key(int j, int g, int d) const { return k[(j * DKVH + g) * DD + d]; }
  __device__ float val(int j, int g, int d) const { return v[(j * DKVH + g) * DD + d]; }
  __device__ void put(int j, int g, int d, float kk, float vv) const {
    k[(j * DKVH + g) * DD + d] = kk; v[(j * DKVH + g) * DD + d] = vv;
  }
};

// ---------------------------------------------------------------- phases
// EMBED: xa = bf16(sum_k embed[prev_codes[k] + k*V]); zero the head accumulators.
__device__ void phase_embed(const Params& P) {
  float* xa = P.scratch + S_XA;
  float* hacc = P.scratch + S_HACC;
  int gt = blockIdx.x * NT + threadIdx.x, nt = gridDim.x * NT;
  for (int i = gt; i < H; i += nt) {
    float acc = 0.f;
    for (int k = 0; k < NB; k++) acc += bf2f(P.embed[(size_t)(P.prev_codes[k] + k * V) * H + i]);
    xa[i] = rbf(acc);
  }
  for (int i = gt; i < (NB - 1) * V; i += nt) hacc[i] = 0.f;
}

// QKV: xs = rms(x, ln); q,k,v = bf16(xs @ W^T) (raw, RoPE applied by attn_o). Zeroes oacc
// and dzero (the dacc parity this layer's MLP accumulates into). With dprev (the previous
// layer's dacc), x = bf16(xb + bf16(sum dprev)) is the layer input and block 0 stores it to x.
template <int HID, int NQH, int NKVH, int D>
__device__ void phase_qkv(float* x, const float* xb, const float* dprev, float* dzero, const bf16_t* ln,
                          const bf16_t* wq, const bf16_t* wk, const bf16_t* wv, float* q, float* k,
                          float* v, float* oacc, Smem& sm) {
  if (dprev) load_rms_resid<HID>(xb, dprev, x, ln, sm);
  else load_rms<HID>(x, ln, sm);
  int gt = blockIdx.x * NT + threadIdx.x, nt = gridDim.x * NT;
  for (int i = gt; i < HID; i += nt) oacc[i] = 0.f;
  for (int i = gt; i < NCP * H; i += nt) dzero[i] = 0.f;
  constexpr int NQ = NQH * D, NK = NKVH * D, TOT = NQ + 2 * NK;
  int lane = threadIdx.x & 63;
  int gw = blockIdx.x * NWB + (threadIdx.x >> 6), nw = gridDim.x * NWB;
  for (int row = gw; row < TOT; row += nw) {
    const bf16_t* W; float* out; int r;
    if (row < NQ) { W = wq; out = q; r = row; }
    else if (row < NQ + NK) { W = wk; out = k; r = row - NQ; }
    else { W = wv; out = v; r = row - NQ - NK; }
    float acc = wave_dot<HID>(W + (size_t)r * HID, sm.xs, lane);
    if (lane == 0) out[r] = rbf(acc);
  }
}

// Depth QKV (DH=1024, 8 q heads, 2 kv heads, D=128): same result as phase_qkv<DH,DQH,DKVH,DD>,
// bit for bit. The first weight row of each wave, the x values and the ln weights of each
// thread are loaded at entry, so their round trips overlap; the RMSNorm reads x from
// registers (same per-thread summation order as rms_lds), saving the x->LDS sync. Blocks
// with no row only zero oacc.
// With dprev (the previous depth layer's dacc, plan 5's fused MLP), the layer input is
// x = bf16(xb + bf16(sum_c dprev[c])) (as load_rms_resid) and block 0 stores it to x. Every
// block also zeroes dzero (this layer's dacc parity).
__device__ __noinline__ void phase_d_qkv(float* x, const float* xb, const float* dprev, float* dzero,
                                         const bf16_t* ln, const bf16_t* wq,
                                         const bf16_t* wk, const bf16_t* wv, float* q, float* k,
                                         float* v, float* oacc, Smem& sm) {
  constexpr int HID = DH, NQ = DQH * DD, NK = DKVH * DD, TOT = NQ + 2 * NK;
  static_assert(HID == 2 * NT && HID == 1024, "phase_d_qkv assumes two x values per thread");
  const int lane = threadIdx.x & 63;
  const int gw = blockIdx.x * NWB + (threadIdx.x >> 6), nw = gridDim.x * NWB;
  const bool has_rows = blockIdx.x * NWB < TOT;   // block-uniform
  uint4 r0 = make_uint4(0, 0, 0, 0), r1 = r0;
  float* out0 = nullptr; int ro0 = 0;
  if (gw < TOT) {
    const bf16_t* W;
    if (gw < NQ) { W = wq; out0 = q; ro0 = gw; }
    else if (gw < NQ + NK) { W = wk; out0 = k; ro0 = gw - NQ; }
    else { W = wv; out0 = v; ro0 = gw - NQ - NK; }
    const bf16_t* wr = W + (size_t)ro0 * HID + lane * 8;
    r0 = *reinterpret_cast<const uint4*>(wr);
    r1 = *reinterpret_cast<const uint4*>(wr + 512);
  }
  const int gt = blockIdx.x * NT + threadIdx.x, nt = gridDim.x * NT;
  if (!has_rows) {
    for (int i = gt; i < HID; i += nt) oacc[i] = 0.f;
    for (int i = gt; i < NCP * H; i += nt) dzero[i] = 0.f;
    return;
  }
  const int t = threadIdx.x;
  float x0, x1;
  if (dprev) {
    float d0 = 0.f, d1 = 0.f;
#pragma unroll
    for (int c = 0; c < NCP; c++) { d0 += dprev[c * H + t]; d1 += dprev[c * H + t + NT]; }
    x0 = rbf(xb[t] + rbf(d0));
    x1 = rbf(xb[t + NT] + rbf(d1));
    if (blockIdx.x == 0) { x[t] = x0; x[t + NT] = x1; }
  } else {
    x0 = x[t]; x1 = x[t + NT];
  }
  float w0 = bf2f(ln[t]), w1 = bf2f(ln[t + NT]);
  for (int i = gt; i < HID; i += nt) oacc[i] = 0.f;
  for (int i = gt; i < NCP * H; i += nt) dzero[i] = 0.f;
  float ss = 0.f;
  ss += x0 * x0;
  ss += x1 * x1;
  float rs = 1.0f / sqrtf(block_sum(ss, sm) / (float)HID + 1e-5f);
  sm.xs[t] = rbf(rbf(x0 * rs) * w0);
  sm.xs[t + NT] = rbf(rbf(x1 * rs) * w1);
  __syncthreads();
  if (gw < TOT) {
    float acc = 0.f;
    acc += dot8(r0, sm.xs + lane * 8);
    acc += dot8(r1, sm.xs + 512 + lane * 8);
    acc = wave_sum(acc);
    if (lane == 0) out0[ro0] = rbf(acc);
  }
  for (int row = gw + nw; row < TOT; row += nw) {
    const bf16_t* W; float* out; int r;
    if (row < NQ) { W = wq; out = q; r = row; }
    else if (row < NQ + NK) { W = wk; out = k; r = row - NQ; }
    else { W = wv; out = v; r = row - NQ - NK; }
    float acc = wave_dot<HID>(W + (size_t)r * HID, sm.xs, lane);
    if (lane == 0) out[r] = rbf(acc);
  }
}

// ATTN_O: per unit (head, row chunk): RoPE q/k, attention over npos cached rows + the new
// row, then oacc[rows of chunk] += attn_head @ Wo[rows, head cols]^T. The (head % group == 0,
// chunk 0) unit stores the new roped K row and V row through the cache.
template <int HID, int NQH, int NKVH, int D, int RC, class Cache>
__device__ void phase_attn_o(const float* q, const float* k, const float* v, const float* cs,
                             Cache cache, int npos, float scale, const bf16_t* wo, float* oacc,
                             Smem& sm) {
  constexpr int GRP = NQH / NKVH, HALF = D / 2;
  constexpr int LPR = D / 8, RPW = 64 / LPR, RS = HID / RC, PARTS = NT / D;
  const int tid = threadIdx.x, lane = tid & 63, w = tid >> 6;
  const int T = npos + 1;
  for (int u = blockIdx.x; u < NQH * RC; u += gridDim.x) {
    const int h = u / RC, c = u % RC, g = h / GRP;
    for (int d = tid; d < D; d += NT) {
      float cv = cs[d], sv = cs[D + d];
      const float* qh = q + h * D; const float* kh = k + g * D;
      float qrot = d < HALF ? -qh[d + HALF] : qh[d - HALF];
      float krot = d < HALF ? -kh[d + HALF] : kh[d - HALF];
      sm.qr[d] = rbf(rbf(qh[d] * cv) + rbf(qrot * sv));
      sm.kr[d] = rbf(rbf(kh[d] * cv) + rbf(krot * sv));
      sm.vr[d] = v[g * D + d];
    }
    __syncthreads();
    if (c == 0 && h % GRP == 0)
      for (int d = tid; d < D; d += NT) cache.put(npos, g, d, sm.kr[d], sm.vr[d]);
    for (int j = w; j < T; j += NWB) {
      float acc = 0.f;
      for (int e = lane; e < D; e += 64) acc += sm.qr[e] * (j < npos ? cache.key(j, g, e) : sm.kr[e]);
      acc = wave_sum(acc);
      if (lane == 0) sm.s[j] = rbf(rbf(acc) * scale);
    }
    __syncthreads();
    if (w == 0) {
      float m = -INFINITY;
      for (int j = lane; j < T; j += 64) m = fmaxf(m, sm.s[j]);
#pragma unroll
      for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
      float sum = 0.f;
      for (int j = lane; j < T; j += 64) { float e = expf(sm.s[j] - m); sm.s[j] = e; sum += e; }
      sum = wave_sum(sum);
      for (int j = lane; j < T; j += 64) sm.s[j] = rbf(sm.s[j] / sum);
    }
    __syncthreads();
    {
      const int d = tid % D, pt = tid / D;
      float acc = 0.f;
      for (int j = pt; j < T; j += PARTS) acc += sm.s[j] * (j < npos ? cache.val(j, g, d) : sm.vr[d]);
      sm.part[pt * D + d] = acc;
    }
    __syncthreads();
    if (tid < D) {
      float acc = 0.f;
      for (int pt = 0; pt < PARTS; pt++) acc += sm.part[pt * D + tid];
      sm.att_out[tid] = rbf(acc);
    }
    __syncthreads();
    const int sub = lane / LPR, seg = lane % LPR;
    for (int r0 = c * RS + w * RPW; r0 < (c + 1) * RS; r0 += NWB * RPW) {
      const int r = r0 + sub;
      uint4 wv = *reinterpret_cast<const uint4*>(wo + (size_t)r * (NQH * D) + h * D + seg * 8);
      float acc = dot8(wv, sm.att_out + seg * 8);
#pragma unroll
      for (int o = LPR / 2; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
      if (seg == 0) atomicAdd(&oacc[r], acc);
    }
    __syncthreads();
  }
}

// D_ATTN_O (depth decoder only; the backbone keeps phase_attn_o). Same unit split, outputs,
// layouts and rounding points as phase_attn_o<DH, DQH, DKVH, DD, D_RC, CacheD>, but every
// global load of a unit (its Wo slice: one uint4 per thread, the group's cached K/V rows
// j < npos into sm.xs, q/k/v and the RoPE row) is issued at unit entry, before the first
// __syncthreads, so the unit waits on one overlapped load round trip instead of a chain.
// Softmax is computed redundantly by every wave in registers (bitwise the same as the
// one-wave version), which drops one __syncthreads. noinline: inlined, the kernel-wide
// register allocation grows to 62 VGPR spills (parent 44); as a call it is 29.
__device__ __attribute__((noinline)) void phase_d_attn_o(const float* __restrict__ q, const float* __restrict__ k,
                               const float* __restrict__ v, const float* __restrict__ cs,
                               CacheD cache, int npos, float scale, const bf16_t* __restrict__ wo,
                               float* oacc, Smem& sm) {
  constexpr int D = DD, GRP = DQH / DKVH, HALF = D / 2, RC = D_RC;
  constexpr int LPR = D / 8, RS = DH / RC, PARTS = NT / D;
  static_assert(RS * LPR == NT, "one Wo uint4 per thread");
  static_assert(NB * D * 2 <= 8192, "K/V cache rows fit sm.xs");
  float* ks = sm.xs;               // [npos][D] cached roped K of group g
  float* vs = sm.xs + NB * D;      // [npos][D] cached V of group g
  const int tid = threadIdx.x, lane = tid & 63, w = tid >> 6;
  const int T = npos + 1;
  for (int u = blockIdx.x; u < DQH * RC; u += gridDim.x) {
    const int h = u / RC, c = u % RC, g = h / GRP;
    // ---- entry: issue every global load of the unit
    const int orow = c * RS + tid / LPR, seg = tid % LPR;
    const uint4 wreg = *reinterpret_cast<const uint4*>(wo + (size_t)orow * (DQH * D) + h * D + seg * 8);
    const float* kc = cache.k + g * D;   // row j at kc + j * DKVH * D
    const float* vc = cache.v + g * D;
    const int nf4 = npos * (D / 4);      // float4s per matrix
    float4 kt[2], vt[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int f = tid + i * NT;
      if (f < nf4) {
        const int j = f / (D / 4), e = (f % (D / 4)) * 4;
        kt[i] = *reinterpret_cast<const float4*>(kc + (size_t)j * DKVH * D + e);
        vt[i] = *reinterpret_cast<const float4*>(vc + (size_t)j * DKVH * D + e);
      }
    }
    float qd = 0.f, qo = 0.f, kd = 0.f, ko = 0.f, vd = 0.f, cv = 0.f, sv = 0.f;
    if (tid < D) {
      const int d = tid, od = d < HALF ? d + HALF : d - HALF;
      qd = q[h * D + d]; qo = q[h * D + od];
      kd = k[g * D + d]; ko = k[g * D + od];
      vd = v[g * D + d]; cv = cs[d]; sv = cs[D + d];
    }
    // ---- RoPE + stage the cache rows
    if (tid < D) {
      const int d = tid;
      const float qrot = d < HALF ? -qo : qo, krot = d < HALF ? -ko : ko;
      const float qr = rbf(rbf(qd * cv) + rbf(qrot * sv));
      const float kr = rbf(rbf(kd * cv) + rbf(krot * sv));
      sm.qr[d] = qr; sm.kr[d] = kr; sm.vr[d] = vd;
      if (c == 0 && h % GRP == 0) cache.put(npos, g, d, kr, vd);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int f = tid + i * NT;
      if (f < nf4) {
        *reinterpret_cast<float4*>(ks + f * 4) = kt[i];
        *reinterpret_cast<float4*>(vs + f * 4) = vt[i];
      }
    }
    __syncthreads();
    // ---- scores (same per-lane order and butterfly as phase_attn_o)
    for (int j = w; j < T; j += NWB) {
      const float* kj = j < npos ? ks + j * D : sm.kr;
      float acc = 0.f;
      for (int e = lane; e < D; e += 64) acc += sm.qr[e] * kj[e];
      acc = wave_sum(acc);
      if (lane == 0) sm.s[j] = rbf(rbf(acc) * scale);
    }
    __syncthreads();
    // ---- softmax, every wave redundantly; lane j holds prob j (T <= NB <= 64)
    float pr;
    {
      const float sj = lane < T ? sm.s[lane] : -INFINITY;
      float m = sj;
#pragma unroll
      for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
      const float ex = lane < T ? expf(sj - m) : 0.f;
      const float sum = wave_sum(ex);
      pr = rbf(ex / sum);
    }
    // ---- PV: thread (d, pt), rows j = pt (mod PARTS)
    {
      const int d = tid % D, pt = tid / D;
      float acc = 0.f;
      for (int j = pt; j < T; j += PARTS) {
        const float pj = __shfl(pr, j);
        acc += pj * (j < npos ? vs[j * D + d] : sm.vr[d]);
      }
      sm.part[pt * D + d] = acc;
    }
    __syncthreads();
    if (tid < D) {
      float acc = 0.f;
#pragma unroll
      for (int pt = 0; pt < PARTS; pt++) acc += sm.part[pt * D + tid];
      sm.att_out[tid] = rbf(acc);
    }
    __syncthreads();
    // ---- O-proj from the preloaded Wo slice
    {
      float acc = dot8(wreg, sm.att_out + seg * 8);
#pragma unroll
      for (int o = LPR / 2; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
      if (seg == 0) atomicAdd(&oacc[orow], acc);
    }
    if (u + (int)gridDim.x < DQH * RC) __syncthreads();
  }
}

// GATEUP: xm = bf16(xa + bf16(oacc)) (block 0 stores it to xb); xs = rms(xm, ln2);
// hbuf = bf16(bf16(silu(bf16(xs @ Wg^T))) * bf16(xs @ Wu^T)).
template <int HID, int I>
__device__ void phase_gateup(const float* xa, const float* oacc, float* xb, const bf16_t* ln2,
                             const bf16_t* wg, const bf16_t* wu, float* hbuf, Smem& sm) {
  for (int i = threadIdx.x; i < HID; i += NT) {
    float xm = rbf(xa[i] + rbf(oacc[i]));
    sm.xs[i] = xm;
    if (blockIdx.x == 0) xb[i] = xm;
  }
  __syncthreads();
  rms_lds<HID>(ln2, sm);
  int lane = threadIdx.x & 63;
  int gw = blockIdx.x * NWB + (threadIdx.x >> 6), nw = gridDim.x * NWB;
  for (int i = gw; i < I; i += nw) {
    float gv = rbf(wave_dot<HID>(wg + (size_t)i * HID, sm.xs, lane));
    float uv = rbf(wave_dot<HID>(wu + (size_t)i * HID, sm.xs, lane));
    if (lane == 0) hbuf[i] = rbf(rbf(gv / (1.0f + expf(-gv))) * uv);
  }
}

// DOWN: xa = bf16(xb + bf16(hbuf @ Wd^T)).
template <int HID, int I>
__device__ void phase_down(const float* xb, const float* hbuf, const bf16_t* wd, float* xa, Smem& sm) {
  for (int i = threadIdx.x; i < I; i += NT) sm.xs[i] = hbuf[i];
  __syncthreads();
  int lane = threadIdx.x & 63;
  int gw = blockIdx.x * NWB + (threadIdx.x >> 6), nw = gridDim.x * NWB;
  for (int r = gw; r < HID; r += nw) {
    float acc = wave_dot<I>(wd + (size_t)r * I, sm.xs, lane);
    if (lane == 0) xa[r] = rbf(xb[r] + rbf(acc));
  }
}

// MLP (GATEUP + DOWN fused, split-K over I): xm = bf16(xa + bf16(oacc)) (block 0 stores it
// to xb); xs = rms(xm, ln2). Per unit of MLP_SL intermediate columns [i0, i0+SL):
// h = bf16(bf16(silu(bf16(xs @ Wg^T))) * bf16(xs @ Wu^T)) into LDS, then
// dacc[copy][r] += h . Wd[r, i0:i0+SL] for every r. The reader rounds (load_rms_resid).
template <int HID, int I>
__device__ void phase_mlp(const float* xa, const float* oacc, float* xb, const bf16_t* ln2,
                          const bf16_t* wg, const bf16_t* wu, const bf16_t* wd, float* dacc, Smem& sm) {
  static_assert(HID <= 4096 && HID % (NWB * 16) == 0 && I % (MLP_SL * 8) == 0 && MLP_SL == 32,
                "fused MLP geometry");
  for (int i = threadIdx.x; i < HID; i += NT) {
    float xm = rbf(xa[i] + rbf(oacc[i]));
    sm.xs[i] = xm;
    if (blockIdx.x == 0) xb[i] = xm;
  }
  __syncthreads();
  rms_lds<HID>(ln2, sm);
  float* hs = sm.xs + 4096;
  float* dst = dacc + (blockIdx.x % NCP) * H;
  constexpr int NU = I / MLP_SL;
  const int lane = threadIdx.x & 63, w = threadIdx.x >> 6;
  const int sub = lane >> 2, seg = lane & 3;   // 4 lanes x 8 columns per Wd row, 16 rows per wave
  for (int u = blockIdx.x; u < NU; u += gridDim.x) {
    // unit -> slice permutation: units u and u + 8 (same XCD under round-robin placement) take
    // adjacent slices, so each 128 B line of Wd is read within one L2. Any bijection is correct.
    const int i0 = ((u % 8) * (NU / 8) + u / 8) * MLP_SL;
    // Wd slice loads go out before the gate/up dots (they depend only on i0).
    constexpr int NR = HID / (NWB * 16);
    uint4 wdr[NR];
#pragma unroll
    for (int k = 0; k < NR; k++)
      wdr[k] = *reinterpret_cast<const uint4*>(wd + (size_t)(k * NWB * 16 + w * 16 + sub) * I + i0 + seg * 8);
    for (int j = w; j < MLP_SL; j += NWB) {
      float gv = rbf(wave_dot<HID>(wg + (size_t)(i0 + j) * HID, sm.xs, lane));
      float uv = rbf(wave_dot<HID>(wu + (size_t)(i0 + j) * HID, sm.xs, lane));
      if (lane == 0) hs[j] = rbf(rbf(gv / (1.0f + expf(-gv))) * uv);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NR; k++) {
      const int r = k * NWB * 16 + w * 16 + sub;
      float acc = dot8(wdr[k], hs + seg * 8);
      acc += __shfl_xor(acc, 1);
      acc += __shfl_xor(acc, 2);
      if (seg == 0) atomicAdd(&dst[r], acc);
    }
    __syncthreads();
  }
}

// LMHEAD_PROJ0: hidden = rms(xa, fnorm); logits[0] = bf16(hidden @ lm_head^T);
// ya = bf16(hidden @ depth_proj^T) (depth position 0).
__device__ void phase_lmhead_proj0(const Params& P, Smem& sm) {
  load_rms_resid<H>(P.scratch + S_XB, P.scratch + S_DACC + (size_t)((L - 1) & 1) * NCP * H, nullptr,
                    P.fnorm, sm);
  float* ya = P.scratch + S_YA;
  int lane = threadIdx.x & 63;
  int gw = blockIdx.x * NWB + (threadIdx.x >> 6), nw = gridDim.x * NWB;
  for (int row = gw; row < V + DH; row += nw) {
    if (row < V) {
      float acc = wave_dot<H>(P.lm_head + (size_t)row * H, sm.xs, lane);
      if (lane == 0) P.logits[row] = rbf(acc);
    } else {
      float acc = wave_dot<H>(P.depth_proj + (size_t)(row - V) * H, sm.xs, lane);
      if (lane == 0) ya[row - V] = rbf(acc);
    }
  }
}

// D_PROJ(p), p >= 1: code[p-1] = argmax(logits[p-1]) (block 0 publishes logits row p-1 for
// p >= 2 and the code); ya = bf16(embed[code + (p-1)*V] @ depth_proj^T).
__device__ void phase_d_proj(const Params& P, int p, Smem& sm) {
  const float* hacc = P.scratch + S_HACC;
  int code = p == 1 ? block_argmax(P.logits, V, false, sm)
                    : block_argmax(hacc + (size_t)(p - 2) * V, V, true, sm);
  if (blockIdx.x == 0) {
    if (p >= 2)
      for (int j = threadIdx.x; j < V; j += NT)
        P.logits[(size_t)(p - 1) * V + j] = rbf(hacc[(size_t)(p - 2) * V + j]);
    if (threadIdx.x == 0) P.codes[p - 1] = code;
  }
  const bf16_t* e = P.embed + (size_t)(code + (p - 1) * V) * H;
  for (int i = threadIdx.x; i < H; i += NT) sm.xs[i] = bf2f(e[i]);
  __syncthreads();
  float* ya = P.scratch + S_YA;
  int lane = threadIdx.x & 63;
  int gw = blockIdx.x * NWB + (threadIdx.x >> 6), nw = gridDim.x * NWB;
  for (int r = gw; r < DH; r += nw) {
    float acc = wave_dot<H>(P.depth_proj + (size_t)r * H, sm.xs, lane);
    if (lane == 0) ya[r] = rbf(acc);
  }
}

// D_HEAD(p), p >= 1: y = rms(ya, depth_fnorm); hacc[p-1] += y @ heads[p-1] (partial sums
// over HEAD_RS row slices of the [DH, V] matrix; rounded to bf16 by the reader).
__device__ void phase_d_head(const Params& P, int p, Smem& sm) {
  load_rms_resid<DH>(P.scratch + S_YB, P.scratch + S_DACC + (size_t)((DL - 1) & 1) * NCP * H, nullptr,
                     P.depth_fnorm, sm);
  const bf16_t* Hm = P.heads + (size_t)(p - 1) * DH * V;
  float* hacc = P.scratch + S_HACC + (size_t)(p - 1) * V;
  const int lane = threadIdx.x & 63, w = threadIdx.x >> 6;
  constexpr int RPS = DH / HEAD_RS, RPWV = RPS / NWB;
  for (int u = blockIdx.x; u < HEAD_CG * HEAD_RS; u += gridDim.x) {
    const int cg = u / HEAD_RS, rs = u % HEAD_RS;
    const int j = cg * 64 + lane;
    float acc = 0.f;
    if (j < V) {
      const int i0 = rs * RPS + w * RPWV;
#pragma unroll 4
      for (int i = i0; i < i0 + RPWV; i++) acc += sm.xs[i] * bf2f(Hm[(size_t)i * V + j]);
    }
    sm.part[w * 64 + lane] = acc;
    __syncthreads();
    if (w == 0 && j < V) {
      float t = 0.f;
      for (int k = 0; k < NWB; k++) t += sm.part[k * 64 + lane];
      atomicAdd(&hacc[j], t);
    }
    __syncthreads();
  }
}

// FINAL: logits[31] = bf16(hacc[30]); code[31] = argmax.
__device__ void phase_final(const Params& P, Smem& sm) {
  if (blockIdx.x != 0) return;
  const float* hacc = P.scratch + S_HACC + (size_t)(NB - 2) * V;
  int code = block_argmax(hacc, V, true, sm);
  for (int j = threadIdx.x; j < V; j += NT) P.logits[(size_t)(NB - 1) * V + j] = rbf(hacc[j]);
  if (threadIdx.x == 0) P.codes[NB - 1] = code;
}

// ---------------------------------------------------------------- kernel
#ifdef MK_TIMELINE
#define PHASE(id, ...)                                                              \
  do {                                                                              \
    unsigned long long _t0 = (unsigned long long)wall_clock64();                    \
    __VA_ARGS__;                                                                    \
    __syncthreads();                                                                \
    if (threadIdx.x == 0 && P.tl && _ev < MK_MAXEV) {                               \
      size_t _o = ((size_t)blockIdx.x * MK_MAXEV + _ev) * 3;                        \
      P.tl[_o] = _t0; P.tl[_o + 1] = (unsigned long long)wall_clock64(); P.tl[_o + 2] = (id); \
    }                                                                               \
    _ev++;                                                                          \
  } while (0)
#else
#define PHASE(id, ...) do { __VA_ARGS__; } while (0)
#endif

__global__ void __launch_bounds__(NT) csm_step_kernel(Params P) {
  __shared__ Smem sm;
#ifdef MK_TIMELINE
  int _ev = 0;
#endif
  float* S = P.scratch;
  unsigned epoch = P.epoch_base;
  xbar_publish(P.bar);
  PHASE(PH_EMBED, phase_embed(P));
  grid_barrier(P.bar, ++epoch);
  xbar_setup(P.bar, sm.xmem, &sm.xn, &sm.xmask);

  for (int l = 0; l < L; l++) {
    const size_t wqo = (size_t)l * QH * HD * H, wko = (size_t)l * KVH * HD * H;
    float* dcur = S + S_DACC + (size_t)(l & 1) * NCP * H;
    const float* dprev = l > 0 ? S + S_DACC + (size_t)((l - 1) & 1) * NCP * H : nullptr;
    PHASE(PH_BB_QKV, phase_qkv<H, QH, KVH, HD>(S + S_XA, S + S_XB, dprev, dcur, P.ln1 + l * H, P.wq + wqo,
                                                P.wk + wko, P.wv + wko, S + S_Q, S + S_K, S + S_V,
                                                S + S_OACC, sm));
    xbar(P.bar, ++epoch, sm.xmem, &sm.xn, &sm.xmask);
    CacheBB cb{P.kcache + (size_t)l * CTX * KVH * HD, P.vcache + (size_t)l * CTX * KVH * HD,
               P.k_write + l * KVH * HD, P.v_write + l * KVH * HD};
    PHASE(PH_BB_ATTN_O, phase_attn_o<H, QH, KVH, HD, BB_RC>(S + S_Q, S + S_K, S + S_V, P.rope_b, cb, CTX,
                                                             0.125f, P.wo + (size_t)l * H * QH * HD,
                                                             S + S_OACC, sm));
    xbar(P.bar, ++epoch, sm.xmem, &sm.xn, &sm.xmask);
    PHASE(PH_BB_GATEUP, phase_mlp<H, INTER>(S + S_XA, S + S_OACC, S + S_XB, P.ln2 + l * H,
                                             P.wg + (size_t)l * INTER * H, P.wu + (size_t)l * INTER * H,
                                             P.wd + (size_t)l * H * INTER, dcur, sm));
    xbar(P.bar, ++epoch, sm.xmem, &sm.xn, &sm.xmask);
  }

  PHASE(PH_LMHEAD_PROJ0, phase_lmhead_proj0(P, sm));
  xbar(P.bar, ++epoch, sm.xmem, &sm.xn, &sm.xmask);

  const float dscale = 0.08838834764831845f;  // 128 ** -0.5
  for (int p = 0; p < NB; p++) {
    if (p > 0) {
      PHASE(PH_D_PROJ, phase_d_proj(P, p, sm));
      xbar(P.bar, ++epoch, sm.xmem, &sm.xn, &sm.xmask);
    }
    for (int l = 0; l < DL; l++) {
      const size_t wqo = (size_t)l * DQH * DD * DH, wko = (size_t)l * DKVH * DD * DH;
      float* dcur = S + S_DACC + (size_t)(l & 1) * NCP * H;
      const float* dprev = l > 0 ? S + S_DACC + (size_t)((l - 1) & 1) * NCP * H : nullptr;
      PHASE(PH_D_QKV, phase_d_qkv(S + S_YA, S + S_YB, dprev, dcur, P.dln1 + l * DH, P.dwq + wqo,
                                  P.dwk + wko, P.dwv + wko, S + S_DQ, S + S_DK, S + S_DV, S + S_OACC, sm));
      xbar(P.bar, ++epoch, sm.xmem, &sm.xn, &sm.xmask);
      CacheD cd{S + S_KC + (size_t)l * NB * DKVH * DD, S + S_VC + (size_t)l * NB * DKVH * DD};
      PHASE(PH_D_ATTN_O, phase_d_attn_o(S + S_DQ, S + S_DK, S + S_DV, P.rope_d + p * 2 * DD, cd, p,
                                        dscale, P.dwo + (size_t)l * DH * DQH * DD, S + S_OACC, sm));
      xbar(P.bar, ++epoch, sm.xmem, &sm.xn, &sm.xmask);
      PHASE(PH_D_GATEUP, phase_mlp<DH, DINTER>(S + S_YA, S + S_OACC, S + S_YB, P.dln2 + l * DH,
                                                P.dwg + (size_t)l * DINTER * DH,
                                                P.dwu + (size_t)l * DINTER * DH,
                                                P.dwd + (size_t)l * DH * DINTER, dcur, sm));
      xbar(P.bar, ++epoch, sm.xmem, &sm.xn, &sm.xmask);
    }
    if (p > 0) {
      PHASE(PH_D_HEAD, phase_d_head(P, p, sm));
      xbar(P.bar, ++epoch, sm.xmem, &sm.xn, &sm.xmask);
    }
  }
  PHASE(PH_FINAL, phase_final(P, sm));
}

// ---------------------------------------------------------------- host
#include <torch/extension.h>
#include <vector>

static int g_grid = 0;

int64_t wall_clock_khz() {
  int dev = 0, khz = 0;
  hipGetDevice(&dev);
  hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev);
  return khz;
}

int64_t scratch_floats() { return (int64_t)S_TOTAL; }

int64_t grid_size() {
  if (g_grid) return g_grid;
  int dev = 0, cus = 0, per = 0;
  hipGetDevice(&dev);
  hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev);
  hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, csm_step_kernel, NT, 0);
  TORCH_CHECK(per >= 1, "csm_step_kernel cannot be resident");
  TORCH_CHECK(cus <= 1024, "too many CUs for the barrier");
  g_grid = cus;  // one block per CU
  return g_grid;
}

void launch(std::vector<int64_t> a, int64_t stream) {
  TORCH_CHECK(a.size() == 37, "expected 37 pointers, got ", a.size());
  Params P;
  int i = 0;
#define NEXT(T) reinterpret_cast<T>(a[i++])
  P.prev_codes = NEXT(const int64_t*);
  P.embed = NEXT(const bf16_t*); P.fnorm = NEXT(const bf16_t*); P.lm_head = NEXT(const bf16_t*);
  P.depth_proj = NEXT(const bf16_t*); P.depth_fnorm = NEXT(const bf16_t*); P.heads = NEXT(const bf16_t*);
  P.ln1 = NEXT(const bf16_t*); P.ln2 = NEXT(const bf16_t*); P.wq = NEXT(const bf16_t*);
  P.wk = NEXT(const bf16_t*); P.wv = NEXT(const bf16_t*); P.wo = NEXT(const bf16_t*);
  P.wg = NEXT(const bf16_t*); P.wu = NEXT(const bf16_t*); P.wd = NEXT(const bf16_t*);
  P.dln1 = NEXT(const bf16_t*); P.dln2 = NEXT(const bf16_t*); P.dwq = NEXT(const bf16_t*);
  P.dwk = NEXT(const bf16_t*); P.dwv = NEXT(const bf16_t*); P.dwo = NEXT(const bf16_t*);
  P.dwg = NEXT(const bf16_t*); P.dwu = NEXT(const bf16_t*); P.dwd = NEXT(const bf16_t*);
  P.kcache = NEXT(const bf16_t*); P.vcache = NEXT(const bf16_t*);
  P.rope_b = NEXT(const float*); P.rope_d = NEXT(const float*);
  P.codes = NEXT(int64_t*); P.logits = NEXT(float*); P.k_write = NEXT(bf16_t*); P.v_write = NEXT(bf16_t*);
  P.scratch = NEXT(float*); P.bar = NEXT(unsigned*); P.tl = NEXT(unsigned long long*);
  P.epoch_base = (unsigned)a[i++];
#undef NEXT
  int grid = (int)grid_size();
  void* args[] = {&P};
  hipError_t e = hipLaunchCooperativeKernel(reinterpret_cast<const void*>(csm_step_kernel), dim3(grid),
                                            dim3(NT), args, 0, reinterpret_cast<hipStream_t>(stream));
  TORCH_CHECK(e == hipSuccess, "cooperative launch failed: ", hipGetErrorString(e));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &launch);
  m.def("scratch_floats", &scratch_floats);
  m.def("grid_size", &grid_size);
  m.def("wall_clock_khz", &wall_clock_khz);
  m.def("bar_words", []() { return (int64_t)BAR_WORDS; });
}
