// Waypoint-1.5-1B latent_frame step as ONE persistent kernel launch.
//
// Geometry (case world-frame-step-waypoint15-1b-f128) is hardcoded:
//   D=2048, T=512 tokens, 32 q heads / 16 kv heads, head_dim 64, 24 layers,
//   MLP 8192, latent 32x32x64, patch 2, 16 cache slots, 15 visible slots.
//
// Structure: setup phases (conditioning) then 4 denoise passes and one
// sigma-0 K/V pass; every phase is its own __device__ function and phases
// are separated by a software grid barrier (grid_sync).  All workgroups are
// co-resident (grid = #CUs x min(2, occupancy), 256 threads).  GEMMs use MFMA 16x16x16 bf16
// (fp32 accumulate) with 64x64 tiles spread over all workgroups.
//
// Timeline hook: PHASE_BEGIN(id, inst)/PHASE_END(id, inst) compile to nothing
// unless -DVIBESYS_TIMELINE, in which case thread 0 of every workgroup writes
// wall_clock64() into p.timeline[(inst * gridDim.x + block) * 2 + {0,1}].
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <string.h>

#define D_ 2048
#define T_ 512
#define HQ 32
#define HKV 16
#define HD 64
#define NL 24
#define FF 8192
#define NSIG 5
#define NSLOT 16
#define NVIS 15
#define KVD (HKV * HD)
#define QKVN (D_ + 2 * KVD)
#define PK 128  // C * patch * patch
#define NTHREADS 256
#define RMS_EPS 1.1920928955078125e-07f

typedef uint16_t bf16_t;
typedef short short4v __attribute__((ext_vector_type(4)));
typedef float float4v __attribute__((ext_vector_type(4)));

struct Params {
  // ---- inputs (order must match submission.py PTR_NAMES) ----
  const bf16_t* noise;
  const bf16_t* mouse;
  const bf16_t* button;
  const bf16_t* scroll;
  const bf16_t* k_cache;
  const bf16_t* v_cache;
  const bf16_t* patch_w;
  const float* noise_fc1;
  const float* noise_fc2;
  const bf16_t* ctrl_fc1;
  const bf16_t* ctrl_fc2;
  const bf16_t* attn_cond_bias;
  const bf16_t* attn_cond_w;
  const bf16_t* mlp_cond_bias;
  const bf16_t* mlp_cond_w;
  const bf16_t* wq;
  const bf16_t* wk;
  const bf16_t* wv;
  const bf16_t* wo;
  const bf16_t* v_lamb;
  const bf16_t* fuse_x;
  const bf16_t* fuse_c;
  const bf16_t* fuse_out;
  const bf16_t* fc1;
  const bf16_t* fc2;
  const bf16_t* out_norm_w;
  const bf16_t* unpatch_w;
  const bf16_t* unpatch_b;
  // ---- outputs ----
  bf16_t* latent;   // [32, 32, 64]
  bf16_t* k_write;  // [L, T, HKV, HD]
  bf16_t* v_write;
  // ---- constant tables (geometry only, built in build()) ----
  const float* emb;       // [5, 512] fourier features of 1000*sigma
  const float* rope_cos;  // [T, 32]
  const float* rope_sin;
  // ---- scratch (allocated in build()) ----
  bf16_t* x;      // [T, D] residual stream
  bf16_t* h;      // [T, D]
  bf16_t* qkv;    // [T, 4096]
  bf16_t* q;      // [T, D] post rms/rope
  bf16_t* attn;   // [T, D] attention out / fusion hidden
  bf16_t* mid;    // [T, FF]
  bf16_t* ap;     // [T, 128] patchified latent
  bf16_t* unT;    // [128, D] transposed unpatch weight
  float* nh;      // [5, 8192] noise MLP hidden
  bf16_t* cond;   // [5, D]
  bf16_t* ctrlh;  // [8192]
  bf16_t* ctrl;   // [D]
  bf16_t* ctrln;  // [D]
  bf16_t* ah;     // [L, 5, D]
  bf16_t* mh;     // [L, 5, D]
  bf16_t* sc;     // [5, D]
  bf16_t* amod;   // [L, 3, 5, D]
  bf16_t* mmod;   // [L, 3, 5, D]
  bf16_t* outmod; // [5, 2D]
  bf16_t* cvec;   // [8, D]
  float* ws;      // [4, T, D] split-K fp32 partials
  unsigned* skcnt; // [256] split-K arrival counters (zeroed in build(), self-resetting)
  float* rssp;     // [T, 32] per-(row, 64-col tile) sum of squares of the new x (plan 8)
  unsigned* rbcnt; // [2][8][16] row-block completion counters, set = use & 1 (plan 8)
  unsigned* bar;  // grid barrier: [0]=generation, [64*(g+1)]=group g count
  long long* timeline;
  // ---- per-layer visible slots and sigma steps ----
  int vis[NL][NVIS];
  float dsig[4];
};

#ifdef VIBESYS_TIMELINE
#define PHASE_BEGIN(id, inst) \
  do { if (threadIdx.x == 0) p.timeline[((long long)(inst) * gridDim.x + blockIdx.x) * 2] = wall_clock64(); } while (0)
#define PHASE_END(id, inst) \
  do { __syncthreads(); if (threadIdx.x == 0) p.timeline[((long long)(inst) * gridDim.x + blockIdx.x) * 2 + 1] = wall_clock64(); } while (0)
#else
#define PHASE_BEGIN(id, inst) do {} while (0)
#define PHASE_END(id, inst) do {} while (0)
#endif

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ float bf2f(bf16_t v) { return __uint_as_float(((uint32_t)v) << 16); }
__device__ __forceinline__ bf16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (bf16_t)((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (bf16_t)(u >> 16);
}
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }  // round to bf16
__device__ __forceinline__ float silu_f(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o);
  return v;
}
__device__ __forceinline__ void unpack8(uint4 u, float* f) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
__device__ __forceinline__ int gwave() { return blockIdx.x * (NTHREADS / 64) + threadIdx.x / 64; }
__device__ __forceinline__ int nwave() { return gridDim.x * (NTHREADS / 64); }
__device__ __forceinline__ int gthread() { return blockIdx.x * NTHREADS + threadIdx.x; }
__device__ __forceinline__ int nthread() { return gridDim.x * NTHREADS; }

// ------------------------------------------------------------ grid barrier
// Hierarchical, reset-free barrier (MI350X: 8 XCDs, each with its own L2;
// workgroups are dealt to XCDs round-robin, blockIdx % 8 -- the grouping
// only affects speed, never correctness).
//   bar[0]             generation, +ngroups per barrier (monotonic, wraps)
//   bar[64 * (g + 1)]  arrival count of group g = blockIdx % 8 (256 B apart)
// Only thread 0 of a workgroup touches the barrier words.  Ordering:
//  * __syncthreads() orders every wave's prior stores before thread 0
//    (workgroup scope; all waves of a WG share one CU and its L2).
//  * thread 0's group arrival is an agent-scope RELEASE RMW (one L2
//    writeback per WG); the group's last arriver does an agent ACQUIRE fence
//    (its RMW read the group counter's release sequence), resets the count,
//    and does a RELEASE add on the generation word.
//  * waiters spin with relaxed agent-scope loads (sc1, no L2 invalidate per
//    poll) and then do one agent ACQUIRE fence, which synchronizes with every
//    group leader's release, hence (transitively) with every WG's stores.
// `target` (thread 0 only) is the generation value that ends the next
// barrier.  The generation advances by exactly GB_NGRP (one per group
// leader) per completed barrier, starts at 0, and every launch completes all
// its barriers, so at a launch boundary it is a multiple of GB_NGRP (and
// 2^32 % GB_NGRP == 0, so wraparound keeps that).  grid_init() may run while
// other groups' leaders have already bumped barrier 0's generation (a slowly
// dispatched WG can see G0 + m, m in 1..GB_NGRP-1), but never G0 + GB_NGRP:
// that needs this WG's own arrival, which the release RMW orders after the
// read.  Rounding the read down to a multiple of GB_NGRP therefore gives G0.
#define GB_NGRP 8u
static_assert((GB_NGRP & (GB_NGRP - 1u)) == 0u, "GB_NGRP must be a power of two");
struct GridBar {
  unsigned* bar;
  unsigned target;
};
// Requires gridDim.x >= GB_NGRP so that every group has a member (grid = #CUs).
__device__ GridBar grid_init(unsigned* bar) {
  if (gridDim.x < GB_NGRP) __builtin_trap();
  GridBar gb{bar, 0u};
  if (threadIdx.x == 0) {
    const unsigned g0 = __hip_atomic_load(bar, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    gb.target = g0 & ~(GB_NGRP - 1u);
  }
  return gb;
}
__device__ void grid_sync(GridBar& gb) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned ngrp = GB_NGRP;
    const unsigned g = blockIdx.x % ngrp;
    const unsigned ng = (gridDim.x - g + ngrp - 1u) / ngrp;  // members of group g
    unsigned* cnt = gb.bar + 64 * (g + 1);
    unsigned* gen = gb.bar;
    gb.target += ngrp;
    const unsigned t = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    if (t == ng - 1) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_fetch_add(gen, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    while ((int)(__hip_atomic_load(gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - gb.target) < 0)
      __builtin_amdgcn_s_sleep(1);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  }
  __syncthreads();
}

// Tile epilogues: an epilogue type with `static constexpr bool tile_epi = true`
// gets the whole bf16-rounded BM x BN output tile staged in LDS
// (row stride BN + 8) and a method tile(m0, n0, ts) run by all threads.
// Post-tile hook: an epilogue type with `static constexpr bool has_post = true`
// gets post(m0, n0) called by all threads after its per-element calls of a
// tile (for split-K: by the last arriver, which ran the epilogue).
template <class E, class = void> struct has_post_hook { static constexpr bool value = false; };
template <class E> struct has_post_hook<E, decltype((void)E::has_post)> { static constexpr bool value = E::has_post; };
// Two-pass epilogue: an epilogue type with `static constexpr bool has_pre =
// true` and a context type `Ctx` gets ctx = pre(m, n) called for all of a
// lane's elements of a tile first (its loads, all issued before any store),
// then fin(m, n, v, ctx) for each element in the same order as operator().
template <class E, class = void> struct has_pre_hook { static constexpr bool value = false; };
template <class E> struct has_pre_hook<E, decltype((void)E::has_pre)> { static constexpr bool value = E::has_pre; };
template <class E, class = void> struct is_tile_epi { static constexpr bool value = false; };
template <class E> struct is_tile_epi<E, decltype((void)E::tile_epi)> { static constexpr bool value = E::tile_epi; };

// ------------------------------------------------------------------- GEMM
// C[M,N] = A[M,K] * W[N,K]^T, bf16 in, fp32 accumulate, epilogue per element.
// 64x64 tiles, BK=32, 4 waves in 2x2, each wave 32x32 = 2x2 MFMA 16x16x16.
#define GT 64
#define GBK 32
#define GLD (GBK + 8)
template <class AF, class WF, class EF>
__device__ void gemm_tiles(int M, int N, int K, AF arow, WF wrow, EF epi, bf16_t* smem) {
  bf16_t* As = smem;
  bf16_t* Bs = smem + GT * GLD;
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int wm = wave >> 1, wn = wave & 1;
  const int tm_n = M / GT, tn_n = N / GT;
  const int lr = tid >> 2, lc = (tid & 3) * 8;
  for (int tile = blockIdx.x; tile < tm_n * tn_n; tile += gridDim.x) {
    const int tm = tile % tm_n, tn = tile / tm_n;
    const int m0 = tm * GT, n0 = tn * GT;
    float4v acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) acc[i][j] = (float4v){0.f, 0.f, 0.f, 0.f};
    const bf16_t* ap = arow(m0 + lr) + lc;
    const bf16_t* wp = wrow(n0 + lr) + lc;
    for (int k0 = 0; k0 < K; k0 += GBK) {
      uint4 av = *(const uint4*)(ap + k0);
      uint4 wv = *(const uint4*)(wp + k0);
      __syncthreads();
      *(uint4*)(As + lr * GLD + lc) = av;
      *(uint4*)(Bs + lr * GLD + lc) = wv;
      __syncthreads();
#pragma unroll
      for (int ks = 0; ks < GBK / 16; ++ks) {
        short4v a[2], b[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          a[i] = *(const short4v*)(As + (wm * 32 + i * 16 + (lane & 15)) * GLD + ks * 16 + (lane >> 4) * 4);
          b[i] = *(const short4v*)(Bs + (wn * 32 + i * 16 + (lane & 15)) * GLD + ks * 16 + (lane >> 4) * 4);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int j = 0; j < 2; ++j)
            acc[i][j] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a[i], b[j], acc[i][j], 0, 0, 0);
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int m = m0 + wm * 32 + i * 16 + (lane >> 4) * 4 + r;
          const int n = n0 + wn * 32 + j * 16 + (lane & 15);
          epi(m, n, acc[i][j][r]);
        }
  }
  __syncthreads();
}

// ------------------------------------------------- GEMM (big phases)
// C[M,N] = A[M,K] * W[N,K]^T, bf16 in, fp32 accumulate, same epilogue contract
// as gemm_tiles.  BM x BN tile per workgroup, 4 waves side by side along N
// (each wave BM x BN/4).  A goes through a double-buffered, XOR-swizzled LDS
// slab of BK; W goes straight from global memory into MFMA operand registers
// (each wave owns its own columns, so nothing is duplicated).  Both are
// prefetched in registers (W PD slabs ahead, A one slab ahead); one barrier
// per slab.
// MFMA: v_mfma_f32_16x16x32_bf16.
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ float4v mfma1632(uint4 a, uint4 b, float4v c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, a),
                                                 __builtin_bit_cast(bf16x8, b), c, 0, 0, 0);
}
// physical 16B chunk of logical chunk c in row r of an A slab (CH chunks/row)
template <int CH>
__device__ __forceinline__ int aswz(int r, int c) {
  if constexpr (CH == 4) return c ^ ((r >> 2) & 3);
  else return c ^ ((r ^ (r >> 3)) & 7);
}
// Split-K (SK > 1): work item = (tile, K split).  Every split stores its fp32
// partial tile to ws[split][M][N], then bumps cnt[tile]; the last of the SK
// splits to arrive sums the partials in split order 0..SK-1 (fixed order, so
// the result does not depend on arrival order), runs the epilogue and resets
// cnt[tile] to 0 for the next use.  No grid barrier inside the phase.
#define GEMM_LDS_BYTES 18432  // the kernel's static smem array (2 * 64 * KLD bf16)
template <int BM, int BN, int BK, int PD, int SK = 1, class AF, class WF, class EF>
__device__ void gemm_big(int M, int N, int K, AF arow, WF wrow, EF epi, bf16_t* smem,
                         float* ws = nullptr, unsigned* cnt = nullptr) {
  constexpr int WN = BN / 4, FM = BM / 16, FN = WN / 16, KS = BK / 32, CH = BK / 8;
  constexpr int AV = BM * CH / NTHREADS;
  static_assert(AV >= 1 && (BM * CH) % NTHREADS == 0, "A slab split");
  static_assert(2 * BM * BK * 2 <= GEMM_LDS_BYTES, "LDS budget");
  static_assert(!is_tile_epi<EF>::value || (SK == 1 && BM * (BN + 8) * 2 <= GEMM_LDS_BYTES),
                "tile epilogue: no split-K, tile fits the LDS buffer");
  static_assert(PD % 2 == 0, "PD even (static LDS buffer parity)");
  // Opaque copy of the thread id: keeps the lane-derived offsets below from
  // being hoisted to kernel entry, where they would stay live (and cost
  // registers) through every other phase.
  int tid_ = threadIdx.x;
  asm volatile("" : "+v"(tid_));
  const int tid = tid_, lane = tid & 63, wave = tid >> 6;
  const int tm_n = M / BM, tn_n = N / BN, nt = tm_n * tn_n, ni = nt * SK;
  const int KSPL = K / SK, NS = KSPL / BK;
  __shared__ unsigned sk_last;
  for (int t = blockIdx.x; t < ni; t += gridDim.x) {
    // workgroups of one XCD (blockIdx % 8) take consecutive items, so the
    // tiles sharing one W column block (and the splits of one tile) sit
    // behind the same L2.
    const int tt = (ni % 8 == 0) ? (t % 8) * (ni / 8) + t / 8 : t;
    const int tile = tt / SK, split = tt % SK, kb = split * KSPL;
    const int tm = tile % tm_n, tn = tile / tm_n;
    const int m0 = tm * BM, n0 = tn * BN;
    static_assert(AV <= 2, "A slab: at most 2 chunks per thread");
    const int r0 = tid / CH, c0 = tid % CH, r1 = (tid + NTHREADS) / CH, c1 = (tid + NTHREADS) % CH;
    const bf16_t* ag0 = arow(m0 + r0) + c0 * 8 + kb;
    const bf16_t* ag1 = arow(m0 + (AV > 1 ? r1 : r0)) + c1 * 8 + kb;
    const int aoff0 = r0 * BK + aswz<CH>(r0, c0) * 8, aoff1 = r1 * BK + aswz<CH>(r1, c1) * 8;
    uint4 ra0, ra1;
    auto aload = [&](int slab) {
      ra0 = *(const uint4*)(ag0 + slab * BK);
      if constexpr (AV > 1) ra1 = *(const uint4*)(ag1 + slab * BK);
    };
    auto astore = [&](bf16_t* buf) {
      *(uint4*)(buf + aoff0) = ra0;
      if constexpr (AV > 1) *(uint4*)(buf + aoff1) = ra1;
    };
    const bf16_t* bg[FN];
#pragma unroll
    for (int j = 0; j < FN; ++j) bg[j] = wrow(n0 + wave * WN + j * 16 + (lane & 15)) + (lane >> 4) * 8 + kb;
    uint4 rb[PD][FN][KS];
    float4v acc[FM][FN];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int j = 0; j < FN; ++j) acc[i][j] = (float4v){0.f, 0.f, 0.f, 0.f};
    aload(0);
#pragma unroll
    for (int q = 0; q < PD; ++q)
#pragma unroll
      for (int j = 0; j < FN; ++j)
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) rb[q][j][ks] = *(const uint4*)(bg[j] + q * BK + ks * 32);
    astore(smem);
    if (1 < NS) aload(1);
    __syncthreads();
    for (int s0 = 0; s0 < NS; s0 += PD) {
#pragma unroll
      for (int j = 0; j < PD; ++j) {
        const int s = s0 + j;
        // A: slab s+1 (in registers) -> the other LDS buffer, then fetch s+2.
        if (s + 1 < NS) {
          bf16_t* nb = smem + ((j + 1) & 1) * BM * BK;
          astore(nb);
          if (s + 2 < NS) aload(j + 2);
        }
        const bf16_t* cb = smem + (j & 1) * BM * BK;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
          for (int i = 0; i < FM; ++i) {
            const int r = i * 16 + (lane & 15);
            const uint4 a = *(const uint4*)(cb + r * BK + aswz<CH>(r, ks * 4 + (lane >> 4)) * 8);
#pragma unroll
            for (int jn = 0; jn < FN; ++jn) acc[i][jn] = mfma1632(a, rb[j][jn][ks], acc[i][jn]);
          }
        }
        // W: slab s+PD into the ring slot just consumed.
        if (s + PD < NS) {
#pragma unroll
          for (int jn = 0; jn < FN; ++jn)
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) rb[j][jn][ks] = *(const uint4*)(bg[jn] + (j + PD) * BK + ks * 32);
        }
        __syncthreads();
      }
      // advance the global pointers by PD slabs (loads above use constant offsets)
      ag0 += PD * BK;
      if constexpr (AV > 1) ag1 += PD * BK;
#pragma unroll
      for (int jn = 0; jn < FN; ++jn) bg[jn] += PD * BK;
    }
    if constexpr (SK > 1) {
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int jn = 0; jn < FN; ++jn)
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int m = m0 + i * 16 + (lane >> 4) * 4 + r;
            const int n = n0 + wave * WN + jn * 16 + (lane & 15);
            __hip_atomic_store(&ws[((size_t)split * M + m) * N + n], acc[i][jn][r],
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          }
      // The partials are agent-scope (cache-coherent, write-through) stores, so
      // once they have completed (vmcnt 0) they are visible device-wide; this
      // avoids a full L2 writeback (__threadfence) per work item.
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __syncthreads();
      if (tid == 0)
        sk_last = __hip_atomic_fetch_add(&cnt[tile], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == SK - 1;
      __syncthreads();
      if (!sk_last) continue;
    }
    if constexpr (is_tile_epi<EF>::value) {
      // The K loop ended with a __syncthreads, so the A slabs are dead.
      constexpr int TLD = BN + 8;
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int jn = 0; jn < FN; ++jn)
#pragma unroll
          for (int r = 0; r < 4; ++r)
            smem[(i * 16 + (lane >> 4) * 4 + r) * TLD + wave * WN + jn * 16 + (lane & 15)] = f2bf(acc[i][jn][r]);
      __syncthreads();
      epi.tile(m0, n0, smem);
      __syncthreads();  // smem is the next item's A slab
      continue;
    } else {
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int jn = 0; jn < FN; ++jn)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int m = m0 + i * 16 + (lane >> 4) * 4 + r;
          const int n = n0 + wave * WN + jn * 16 + (lane & 15);
          float v = acc[i][jn][r];
          if constexpr (SK > 1) {
            v = 0.f;
#pragma unroll
            for (int q = 0; q < SK; ++q)
              v += q == split ? acc[i][jn][r]
                              : __hip_atomic_load(&ws[((size_t)q * M + m) * N + n], __ATOMIC_RELAXED,
                                                  __HIP_MEMORY_SCOPE_AGENT);
          }
          epi(m, n, v);
          // one element at a time: keeps the partial loads from being hoisted
          // (64 x (SK-1) live registers otherwise)
          if constexpr (SK > 1) __builtin_amdgcn_sched_barrier(0);
        }
      if constexpr (has_post_hook<EF>::value) epi.post(m0, n0);
    }
    if constexpr (SK > 1) {
      if (tid == 0) __hip_atomic_store(&cnt[tile], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
  __syncthreads();
}

// ------------------------------------------------- GEMM through LDS (plan 11)
// C[M,N] = A[M,K] * W[N,K]^T with the same epilogue / split-K contract as
// gemm_big.  BK = 64 (128 B rows, 8 x 16 B chunks, chunk c of row r stored at
// c ^ (r & 7): every 8-row group of 16 B reads hits all banks).  2 x 2 waves,
// each wave (BM/2) x (BN/2).  W goes global -> LDS with gfx950 direct-to-LDS
// 16 B loads (no VGPR staging) through a WST-stage ring, issued 2 slabs
// ahead; A goes global -> registers -> LDS (double buffer, one slab ahead) so
// the A element path stays one "load A -> store to LDS" seam.  One barrier
// per slab.
#define L64 64
#define GEMM_LDS_MAX_BYTES 49152  // largest gemm_lds ring (static smem array is the max with attention)
// global (not flat) 16 B load: a flat load also counts in lgkmcnt, so every
// LDS wait would wait for it too
__device__ __forceinline__ uint4 gload16(const bf16_t* g) {
#if defined(__HIP_DEVICE_COMPILE__)
  typedef __attribute__((address_space(1))) const uint4 guint4;
  const guint4* q = (const guint4*)g;
  uint4 r;
  r.x = q->x; r.y = q->y; r.z = q->z; r.w = q->w;
  return r;
#else
  return *(const uint4*)g;
#endif
}
// physical 16 B chunk of logical chunk c in row r of a slab with BK/8 chunks per row:
// any 8 consecutive rows of one logical chunk cover all 32 banks.
template <int BK>
__device__ __forceinline__ int lswz(int r, int c) {
  if constexpr (BK == 64) return c ^ (r & 7);
  else return c ^ ((r >> 1) & 3);
}
// Inline asm, not __builtin_amdgcn_global_load_lds: the compiler treats an LDS
// DMA in flight as aliasing every LDS access and puts vmcnt(0) before each
// ds_read/ds_write, which would wait out the prefetch.  The kernel orders
// these loads itself (explicit vmcnt + barrier).  The compiler's own vmcnt
// waits stay correct (they only become more conservative).
__device__ __forceinline__ void w_dma16(const bf16_t* g, bf16_t* lds_wave_base) {
  // LDS destination = M0 (wave-uniform) + lane * 16
  const unsigned la = __builtin_amdgcn_readfirstlane(
      (unsigned)(size_t)(__attribute__((address_space(3))) bf16_t*)lds_wave_base);
  asm volatile("s_mov_b32 m0, %1\n\ts_nop 0\n\tglobal_load_lds_dwordx4 %0, off"
               :: "v"(g), "s"(la) : "memory", "m0");
}
// split-K workspace access: 16 B per lane with sc1, the cache policy of the
// agent-scope atomics (cross-XCD coherent).  ws_load16 results must be waited
// for with an explicit s_waitcnt vmcnt(0) tied to the value.
// base: wave-uniform (SGPR pair); voff: per-lane byte offset (VGPR).  The
// s_nop 4 covers the VALU-writes-SGPR -> VMEM-reads-SGPR hazard (5 wait
// states) of the readfirstlane: the hazard recognizer does not see inside asm.
__device__ __forceinline__ const float* ws_uniform(const float* p) {
  const unsigned long long a = (unsigned long long)p;
  return (const float*)(((unsigned long long)__builtin_amdgcn_readfirstlane((unsigned)(a >> 32)) << 32) |
                        (unsigned)__builtin_amdgcn_readfirstlane((unsigned)a));
}
__device__ __forceinline__ void ws_store16(float* base, unsigned voff, float4v v) {
  asm volatile("s_nop 4\n\tglobal_store_dwordx4 %0, %1, %2 sc1" :: "v"(voff), "v"(v), "s"(ws_uniform(base)) : "memory");
}
__device__ __forceinline__ float4v ws_load16(const float* base, unsigned voff) {
  float4v v;
  asm volatile("s_nop 4\n\tglobal_load_dwordx4 %0, %1, %2 sc1" : "=v"(v) : "v"(voff), "s"(ws_uniform(base)) : "memory");
  return v;
}
template <int BM, int BN, int BK, int ST>
constexpr int gemm_lds_bytes() { return ST * (BM + BN) * BK * 2; }
// ADMA: A also goes global -> LDS by DMA (phases whose A operand is a plain
// bf16 matrix).  !ADMA: A goes through the register seam aload -> astore (one
// slab ahead), the place for an element transform of A.
// Slabs are issued ST-1 ahead into an ST-stage ring.
template <int BM, int BN, int BK, int ST, int SK = 1, bool ADMA = true, class AF, class WF, class EF>
__device__ void gemm_lds(int M, int N, int K, AF arow, WF wrow, EF epi, bf16_t* smem,
                         float* ws = nullptr, unsigned* cnt = nullptr) {
  static_assert(BK == 32 || BK == 64, "BK");
  static_assert(gemm_lds_bytes<BM, BN, BK, ST>() <= GEMM_LDS_MAX_BYTES, "LDS budget");
  constexpr int CH = BK / 8, RPI = 64 / CH;  // chunks per row, rows per DMA instruction
  constexpr int WM = BM / 2, WN = BN / 2, FM = WM / 16, FN = WN / 16;
  constexpr int ARS = NTHREADS / CH;         // register seam: rows per pass
  constexpr int AV = BM / ARS;               // A 16 B chunks per thread per slab
  constexpr int ADV = BM / (4 * RPI);        // A DMA instructions per wave per slab
  constexpr int WV = BN / (4 * RPI);         // W DMA instructions per wave per slab
  // vector-memory instructions per wave per slab (W DMA + A DMA or A loads);
  // vmcnt counts both, in issue order
  constexpr int NV = WV + (ADMA ? ADV : AV);
  static_assert(AV >= 1 && AV <= 4 && BM % ARS == 0, "A slab split");
  static_assert(WV >= 1 && BN % (4 * RPI) == 0 && BM % (4 * RPI) == 0, "slab split");
  static_assert(ST >= 2 && NV * (ST - 2) < 64, "ring");
  static_assert(ADMA || ST <= 4, "prologue issues 2 A slabs: vmcnt bound holds for ST <= 4");
  static_assert(!is_tile_epi<EF>::value || (SK == 1 && BM * (BN + 8) * 2 <= GEMM_LDS_MAX_BYTES),
                "tile epilogue: no split-K, tile fits the LDS buffer");
  int tid_ = threadIdx.x;
  asm volatile("" : "+v"(tid_));
  const int tid = tid_, lane = tid & 63, wave = tid >> 6;
  const int wm = wave >> 1, wn = wave & 1;
  const int tm_n = M / BM, tn_n = N / BN, nt = tm_n * tn_n, ni = nt * SK;
  const int KSPL = K / SK, NS = KSPL / BK;
  bf16_t* As = smem;                    // [ST][BM][64]
  bf16_t* Wsm = smem + ST * BM * BK;    // [ST][BN][64]
  __shared__ unsigned sk_last;
  for (int t = blockIdx.x; t < ni; t += gridDim.x) {
    const int tt = (ni % 8 == 0) ? (t % 8) * (ni / 8) + t / 8 : t;
    const int tile = tt / SK, split = tt % SK, kb = split * KSPL;
    const int tm = tile % tm_n, tn = tile / tm_n;
    const int m0 = tm * BM, n0 = tn * BN;
    // DMA lane mapping: lane L of a wave's q-th instruction writes physical
    // (row RPI*(wave*V + q) + L/CH, chunk L%CH); RPI is a multiple of the
    // swizzle period, so the logical chunk is lswz(L/CH, L%CH).
    const int dr = lane / CH, dc = lswz<BK>(dr, lane % CH) * 8;
    const bf16_t* wg = wrow(n0 + wave * WV * RPI + dr) + kb + dc;
    const size_t wstride = (size_t)(wrow(n0 + wave * WV * RPI + dr + RPI) - wrow(n0 + wave * WV * RPI + dr));
    const bf16_t* agd = arow(m0 + wave * ADV * RPI + dr) + kb + dc;
    const size_t astrided = (size_t)(arow(m0 + wave * ADV * RPI + dr + RPI) - arow(m0 + wave * ADV * RPI + dr));
    auto issue = [&](int slab) {
      bf16_t* st = Wsm + (slab % ST) * BN * BK + wave * WV * RPI * BK;
#pragma unroll
      for (int q = 0; q < WV; ++q) w_dma16(wg + q * wstride + slab * BK, st + q * RPI * BK);
      if constexpr (ADMA) {
        bf16_t* sa = As + (slab % ST) * BM * BK + wave * ADV * RPI * BK;
#pragma unroll
        for (int q = 0; q < ADV; ++q) w_dma16(agd + q * astrided + slab * BK, sa + q * RPI * BK);
      }
    };
    // ---- A seam (!ADMA): load A element(s) -> store to LDS
    // thread chunk v: row tid/CH + ARS*v, chunk tid%CH
    const int ar = tid / CH, ac = tid % CH;
    const bf16_t* ag = arow(m0 + ar) + kb + ac * 8;
    const size_t astride = (size_t)(arow(m0 + ar + ARS) - arow(m0 + ar));  // ARS rows
    const int aoff = ar * BK + lswz<BK>(ar, ac) * 8;  // ARS is a multiple of the swizzle period
    uint4 ra0, ra1, ra2, ra3;
    auto aload = [&](int slab) {
      const bf16_t* g = ag + slab * BK;
      ra0 = gload16(g);
      if constexpr (AV > 1) ra1 = gload16(g + astride);
      if constexpr (AV > 2) ra2 = gload16(g + 2 * astride);
      if constexpr (AV > 3) ra3 = gload16(g + 3 * astride);
    };
    auto astore = [&](int slab) {
      bf16_t* buf = As + (slab % ST) * BM * BK;
      *(uint4*)(buf + aoff) = ra0;
      if constexpr (AV > 1) *(uint4*)(buf + aoff + ARS * BK) = ra1;
      if constexpr (AV > 2) *(uint4*)(buf + aoff + 2 * ARS * BK) = ra2;
      if constexpr (AV > 3) *(uint4*)(buf + aoff + 3 * ARS * BK) = ra3;
    };
    float4v acc[FM][FN];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int j = 0; j < FN; ++j) acc[i][j] = (float4v){0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int q = 0; q < ST - 1; ++q)
      if (q < NS) issue(q);
    if constexpr (!ADMA) {
      aload(0);
      astore(0);
      if (1 < NS) aload(1);
    }
    for (int s = 0; s < NS; ++s) {
      // own DMAs of slab s landed (slabs s+1..s+ST-2 may still be in flight),
      // then the barrier makes every wave's DMAs and stores visible.
      if (s + ST - 2 < NS) asm volatile("s_waitcnt vmcnt(%0)" :: "n"(NV * (ST - 2)) : "memory");
      else asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __syncthreads();
      // stage (s+ST-1)%ST was last read in slab s-1: free after the barrier
      // A seam first: the compiler's vmcnt wait for ra counts only its own
      // loads, so storing after the W issue would also wait out that issue.
      if constexpr (!ADMA) {
        if (s + 1 < NS) astore(s + 1);
      }
      if (s + ST - 1 < NS) issue(s + ST - 1);
      if constexpr (!ADMA) {
        if (s + 2 < NS) aload(s + 2);
      }
      const bf16_t* ca = As + (s % ST) * BM * BK;
      const bf16_t* cw = Wsm + (s % ST) * BN * BK;
#pragma unroll
      for (int ks = 0; ks < BK / 32; ++ks) {
        uint4 a[FM], b[FN];
        const int ch = ks * 4 + (lane >> 4);
#pragma unroll
        for (int i = 0; i < FM; ++i) {
          const int r = wm * WM + i * 16 + (lane & 15);
          a[i] = *(const uint4*)(ca + r * BK + lswz<BK>(r, ch) * 8);
        }
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          const int r = wn * WN + j * 16 + (lane & 15);
          b[j] = *(const uint4*)(cw + r * BK + lswz<BK>(r, ch) * 8);
        }
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
          for (int j = 0; j < FN; ++j) acc[i][j] = mfma1632(a[i], b[j], acc[i][j]);
      }
    }
    // the next item's prologue overwrites the slabs other waves may still read
    if constexpr (SK == 1) __syncthreads();
    // split-K partials in MFMA-fragment order: fragment f of split q of a
    // tile is 256 lanes x 16 B at ws[((tile*SK+q)*FM*FN + f)*256 + tid] (float4),
    // one coalesced dwordx4 per fragment.  sc1 (the cache policy the
    // agent-scope atomics use): cross-XCD coherent stores and loads.
    if constexpr (SK > 1) {
      const unsigned wso = (unsigned)(tile * SK + split) * (FM * FN * NTHREADS * 16) + tid * 16;
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int jn = 0; jn < FN; ++jn)
          ws_store16(ws, wso + (i * FN + jn) * NTHREADS * 16, acc[i][jn]);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __syncthreads();
      if (tid == 0)
        sk_last = __hip_atomic_fetch_add(&cnt[tile], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == SK - 1;
      __syncthreads();
      if (!sk_last) continue;
    }
    if constexpr (is_tile_epi<EF>::value) {
      // SK == 1: the K loop ended with a __syncthreads, so the slabs are dead.
      constexpr int TLD = BN + 8;
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int jn = 0; jn < FN; ++jn)
#pragma unroll
          for (int r = 0; r < 4; ++r)
            smem[(wm * WM + i * 16 + (lane >> 4) * 4 + r) * TLD + wn * WN + jn * 16 + (lane & 15)] =
                f2bf(acc[i][jn][r]);
      __syncthreads();
      epi.tile(m0, n0, smem);
      __syncthreads();  // smem is the next item's ring
      continue;
    } else {
    if constexpr (SK > 1) {
      // last arriver: all partner fragments in flight at once, then the sum
      // in fixed split order 0..SK-1 (own acc at q == split)
      float4v pv[SK][FM][FN];  // pv[split] unused
#pragma unroll
      for (int q = 0; q < SK; ++q) {
        if (q == split) continue;
        const unsigned wso = (unsigned)(tile * SK + q) * (FM * FN * NTHREADS * 16) + tid * 16;
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
          for (int jn = 0; jn < FN; ++jn) pv[q][i][jn] = ws_load16(ws, wso + (i * FN + jn) * NTHREADS * 16);
      }
      // the asm loads are invisible to the compiler's vmcnt tracking: wait
      // here, tied to each value so no use is scheduled above the wait
#pragma unroll
      for (int q = 0; q < SK; ++q) {
        if (q == split) continue;
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
          for (int jn = 0; jn < FN; ++jn) asm volatile("s_waitcnt vmcnt(0)" : "+v"(pv[q][i][jn]));
      }
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int jn = 0; jn < FN; ++jn) {
          float4v v = (float4v){0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int q = 0; q < SK; ++q) v += q == split ? acc[i][jn] : pv[q][i][jn];
          acc[i][jn] = v;
        }
    }
    if constexpr (has_pre_hook<EF>::value) {
      typename EF::Ctx ctx[FM][FN][4];
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int jn = 0; jn < FN; ++jn)
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int m = m0 + wm * WM + i * 16 + (lane >> 4) * 4 + r;
            const int n = n0 + wn * WN + jn * 16 + (lane & 15);
            ctx[i][jn][r] = epi.pre(m, n);
          }
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int jn = 0; jn < FN; ++jn)
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int m = m0 + wm * WM + i * 16 + (lane >> 4) * 4 + r;
            const int n = n0 + wn * WN + jn * 16 + (lane & 15);
            epi.fin(m, n, acc[i][jn][r], ctx[i][jn][r]);
          }
    } else {
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int jn = 0; jn < FN; ++jn)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int m = m0 + wm * WM + i * 16 + (lane >> 4) * 4 + r;
          const int n = n0 + wn * WN + jn * 16 + (lane & 15);
          epi(m, n, acc[i][jn][r]);
        }
    }
      if constexpr (has_post_hook<EF>::value) epi.post(m0, n0);
    }
    if constexpr (SK > 1) {
      if (tid == 0) __hip_atomic_store(&cnt[tile], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
  __syncthreads();
}

// -------------------------------------------------------- setup phases
// S1: noise_fc1 (fp32, 5 sigmas) and ctrl_fc1; latent/patch init; unpatch^T.
__device__ void phase_cond_fc1(const Params& p) {
  const int lane = threadIdx.x & 63;
  // plan 8: both row-block counter sets start each launch at 0 (the grid
  // barrier after this phase publishes it; the first use is much later).
  if (blockIdx.x == 0 && threadIdx.x < 16)
    __hip_atomic_store(&p.rbcnt[threadIdx.x * 16], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  for (int item = gwave(); item < 2 * FF; item += nwave()) {
    if (item < FF) {
      const float* w = p.noise_fc1 + (size_t)item * 512;
      float acc[NSIG] = {0, 0, 0, 0, 0};
      for (int k = lane * 4; k < 512; k += 256) {
        float4 wv = *(const float4*)(w + k);
#pragma unroll
        for (int s = 0; s < NSIG; ++s) {
          float4 e = *(const float4*)(p.emb + s * 512 + k);
          acc[s] += wv.x * e.x + wv.y * e.y + wv.z * e.z + wv.w * e.w;
        }
      }
#pragma unroll
      for (int s = 0; s < NSIG; ++s) {
        float v = wave_sum(acc[s]);
        if (lane == 0) p.nh[s * FF + item] = silu_f(v);
      }
    } else {
      const int r = item - FF;
      const bf16_t* w = p.ctrl_fc1 + (size_t)r * 259;
      float acc = 0.f;
      for (int k = lane; k < 259; k += 64) {
        float xv = k < 2 ? bf2f(p.mouse[k]) : (k < 258 ? bf2f(p.button[k - 2]) : bf2f(p.scroll[0]));
        acc += bf2f(w[k]) * xv;
      }
      acc = wave_sum(acc);
      if (lane == 0) p.ctrlh[r] = f2bf(silu_f(rbf(acc)));
    }
  }
  for (int e = gthread(); e < T_ * PK; e += nthread()) {
    const int n = e / PK, k = e % PK;
    const int c = k >> 2, i = (k >> 1) & 1, j = k & 1, y = n / 32, xx = n % 32;
    const int pos = c * 2048 + (2 * y + i) * 64 + 2 * xx + j;
    bf16_t v = p.noise[pos];
    p.ap[e] = v;
    p.latent[pos] = v;
    // unT[k][o] = unpatch_w[o][k]
    const int o = e / PK;
    for (int oo = o; oo < D_; oo += T_) p.unT[(size_t)k * D_ + oo] = p.unpatch_w[(size_t)oo * PK + k];
  }
}

// S2: noise_fc2 -> cond (bf16), ctrl_fc2 -> ctrl.
__device__ void phase_cond_fc2(const Params& p) {
  const int lane = threadIdx.x & 63;
  for (int item = gwave(); item < 2 * D_; item += nwave()) {
    if (item < D_) {
      const float* w = p.noise_fc2 + (size_t)item * FF;
      float acc[NSIG] = {0, 0, 0, 0, 0};
      for (int k = lane * 4; k < FF; k += 256) {
        float4 wv = *(const float4*)(w + k);
#pragma unroll
        for (int s = 0; s < NSIG; ++s) {
          float4 e = *(const float4*)(p.nh + s * FF + k);
          acc[s] += wv.x * e.x + wv.y * e.y + wv.z * e.z + wv.w * e.w;
        }
      }
#pragma unroll
      for (int s = 0; s < NSIG; ++s) {
        float v = wave_sum(acc[s]);
        if (lane == 0) p.cond[s * D_ + item] = f2bf(v);
      }
    } else {
      const int r = item - D_;
      const bf16_t* w = p.ctrl_fc2 + (size_t)r * FF;
      float acc = 0.f;
      for (int k = lane * 8; k < FF; k += 512) {
        float wf[8], xf[8];
        unpack8(*(const uint4*)(w + k), wf);
        unpack8(*(const uint4*)(p.ctrlh + k), xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc += wf[j] * xf[j];
      }
      acc = wave_sum(acc);
      if (lane == 0) p.ctrl[r] = f2bf(acc);
    }
  }
}

// S3: silu(cond + bias) per layer, silu(cond), rms(ctrl).
__device__ void phase_cond_act(const Params& p) {
  if (gwave() == 0) {
    const int lane = threadIdx.x & 63;
    float ss = 0.f;
    for (int k = lane; k < D_; k += 64) { float v = bf2f(p.ctrl[k]); ss += v * v; }
    ss = wave_sum(ss);
    const float inv = 1.0f / sqrtf(ss / D_ + RMS_EPS);
    for (int k = lane; k < D_; k += 64) p.ctrln[k] = f2bf(bf2f(p.ctrl[k]) * inv);
  }
  for (int e = gthread(); e < NL * NSIG * D_; e += nthread()) {
    const int l = e / (NSIG * D_), s = (e / D_) % NSIG, o = e % D_;
    const float c = bf2f(p.cond[s * D_ + o]);
    p.ah[e] = f2bf(silu_f(rbf(c + bf2f(p.attn_cond_bias[l * D_ + o]))));
    p.mh[e] = f2bf(silu_f(rbf(c + bf2f(p.mlp_cond_bias[l * D_ + o]))));
    if (l == 0) p.sc[s * D_ + o] = f2bf(silu_f(c));
  }
}

// S4: all one-token conditioning GEMVs (5 sigmas batched), streamed.
// Rows form slabs that share one activation set: 48 (layer, attn|mlp) slabs
// of 3*D rows (5 vecs), out_norm (2*D rows, 5 vecs), fuse_c (8*D rows, 1 vec).
// Each WG owns a contiguous range of 16-row chunks (4 waves x CM_R rows; no
// chunk straddles a slab), stages the slab's vecs in LDS when the slab
// changes, and each wave issues all CM_R x 4 weight loads before any FMA.
// Per-lane summation order and the wave reduction are unchanged.
#define CM_R 4
#define CM_CHUNK (4 * CM_R)
template <int NV>
__device__ __forceinline__ void cond_mod_rows(const bf16_t* __restrict__ w, const bf16_t* sv,
                                              bf16_t* out, int ostride, int lane) {
  uint4 wr[CM_R][4];
#pragma unroll
  for (int r = 0; r < CM_R; ++r)
#pragma unroll
    for (int c = 0; c < 4; ++c)
      wr[r][c] = *(const uint4*)(w + (size_t)r * D_ + c * 512 + lane * 8);
  float acc[CM_R][NV];
#pragma unroll
  for (int r = 0; r < CM_R; ++r)
#pragma unroll
    for (int s = 0; s < NV; ++s) acc[r][s] = 0.f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    float wf[CM_R][8];
#pragma unroll
    for (int r = 0; r < CM_R; ++r) unpack8(wr[r][c], wf[r]);
#pragma unroll
    for (int s = 0; s < NV; ++s) {
      float xf[8];
      unpack8(*(const uint4*)(sv + s * D_ + c * 512 + lane * 8), xf);
#pragma unroll
      for (int r = 0; r < CM_R; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r][s] += wf[r][j] * xf[j];
    }
  }
#pragma unroll
  for (int o = 32; o > 0; o >>= 1)
#pragma unroll
    for (int r = 0; r < CM_R; ++r)
#pragma unroll
      for (int s = 0; s < NV; ++s) acc[r][s] += __shfl_xor(acc[r][s], o);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < CM_R; ++r)
#pragma unroll
      for (int s = 0; s < NV; ++s) out[r + s * ostride] = f2bf(acc[r][s]);
  }
}

__device__ void phase_cond_mod(const Params& p, bf16_t* smem) {
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  const int n_attn = NL * 3 * D_;
  const int n_out = 2 * D_;
  const int n_fuse = 8 * D_;
  const int total = 2 * n_attn + n_out + n_fuse;
  static_assert((3 * D_) % CM_CHUNK == 0 && (2 * D_) % CM_CHUNK == 0 && (8 * D_) % CM_CHUNK == 0,
                "chunks must not straddle slabs");
  static_assert(NSIG * D_ * 2 <= GEMM_LDS_MAX_BYTES, "vec staging fits LDS");
  const int nchunk = total / CM_CHUNK;
  const int c0 = (int)(((long long)blockIdx.x * nchunk) / gridDim.x);
  const int c1 = (int)(((long long)(blockIdx.x + 1) * nchunk) / gridDim.x);
  int cur = -1;
  for (int ch = c0; ch < c1; ++ch) {
    const int row = ch * CM_CHUNK;
    const int slab = row < 2 * n_attn ? row / (3 * D_) : (row < 2 * n_attn + n_out ? 48 : 49);
    if (slab != cur) {
      const bf16_t* vsrc;
      int nv;
      if (slab < 48) {
        const bool mlp = slab >= NL;
        vsrc = (mlp ? p.mh : p.ah) + (size_t)(mlp ? slab - NL : slab) * NSIG * D_;
        nv = NSIG;
      } else if (slab == 48) {
        vsrc = p.sc; nv = NSIG;
      } else {
        vsrc = p.ctrln; nv = 1;
      }
      __syncthreads();
      for (int e = threadIdx.x * 8; e < nv * D_; e += NTHREADS * 8)
        *(uint4*)(smem + e) = *(const uint4*)(vsrc + e);
      __syncthreads();
      cur = slab;
    }
    const int r0 = row + wave * CM_R;
    if (slab < 48) {
      const bool mlp = slab >= NL;
      const int r = mlp ? r0 - n_attn : r0;
      const int l = r / (3 * D_), which = (r / D_) % 3, o = r % D_;
      const bf16_t* w = (mlp ? p.mlp_cond_w : p.attn_cond_w) + (size_t)r * D_;
      bf16_t* out = (mlp ? p.mmod : p.amod) + ((size_t)(l * 3 + which) * NSIG) * D_ + o;
      cond_mod_rows<NSIG>(w, smem, out, D_, lane);
    } else if (slab == 48) {
      const int r = r0 - 2 * n_attn;
      cond_mod_rows<NSIG>(p.out_norm_w + (size_t)r * D_, smem, p.outmod + r, 2 * D_, lane);
    } else {
      const int r = r0 - 2 * n_attn - n_out;
      cond_mod_rows<1>(p.fuse_c + (size_t)r * D_, smem, p.cvec + r, 0, lane);
    }
  }
  __syncthreads();  // LDS reuse by the next phase
}

// ---------------------------------------------------------- pass phases
// patchify: x = ap @ patch_w^T  (conv2d stride 2 == GEMM with K=128)
__device__ void phase_patchify(const Params& p, bf16_t* smem) {
  gemm_tiles(T_, D_, PK,
             [&](int m) { return p.ap + (size_t)m * PK; },
             [&](int n) { return p.patch_w + (size_t)n * PK; },
             [&](int m, int n, float v) { p.x[(size_t)m * D_ + n] = f2bf(v); }, smem);
}

// out = rms(x) [* (1 + s) + b] [-> silu], one wave per row.
__device__ void phase_rms_mod(const Params& p, const bf16_t* s, const bf16_t* b, bool silu_out) {
  const int lane = threadIdx.x & 63;
  for (int row = gwave(); row < T_; row += nwave()) {
    const bf16_t* xr = p.x + (size_t)row * D_;
    float v[4][8];
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      unpack8(*(const uint4*)(xr + c * 512 + lane * 8), v[c]);
#pragma unroll
      for (int j = 0; j < 8; ++j) ss += v[c][j] * v[c][j];
    }
    ss = wave_sum(ss);
    const float inv = 1.0f / sqrtf(ss / D_ + RMS_EPS);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int k0 = c * 512 + lane * 8;
      uint32_t packed[4];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float y = rbf(v[c][j] * inv);
        if (s) {
          y = rbf(y * rbf(1.0f + bf2f(s[k0 + j])));
          y = rbf(y + bf2f(b[k0 + j]));
        }
        if (silu_out) y = silu_f(y);
        const uint32_t bits = f2bf(y);
        if (j & 1) packed[j >> 1] |= bits << 16; else packed[j >> 1] = bits;
      }
      *(uint4*)(p.h + (size_t)row * D_ + k0) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    }
  }
}

// qk_norm_rope_v as the qkv GEMM's tile epilogue (plan 8: replaces phase 7
// and the barrier between qkv and it).  A 64x64 qkv tile is exactly one head
// (q/k/v and head boundaries are multiples of 64) for 64 complete rows (no
// split-K), so the per-head rms and the RoPE pairing need only this tile.
// Same math as phase_qk_norm_rope_v: x = bf16(qkv), r = bf16(x * inv_rms),
// out[j] = j < 32 ? r[2j] c - r[2j+1] s : r[2i+1] c + r[2i] s (i = j - 32).
// Thread = (row tid / 4, 16 output columns (tid % 4) * 16).
struct QkvEpi {
  static constexpr bool tile_epi = true;
  const Params* pp;
  int l;
  float lamb;
  __device__ void tile(int m0, int n0, const bf16_t* ts) const {
    const Params& p = *pp;
    constexpr int TLD = 64 + 8;
    const int tid = threadIdx.x, row = tid >> 2, qq = tid & 3, t = m0 + row;
    const int hh = n0 / HD;
    const bf16_t* tr = ts + row * TLD;
    uint32_t packed[8];
    if (hh < HQ + HKV) {
      // plan 30: vector reads.  i = (qq & 1) * 16 + j, so the RoPE window is
      // tr[(qq & 1) * 32 .. +31] and cos/sin are 16 contiguous floats.
      const int ib = (qq & 1) * 16;
      float cs[16], sv[16];
      {
        const float4* cp = (const float4*)(p.rope_cos + t * 32 + ib);
        const float4* sp = (const float4*)(p.rope_sin + t * 32 + ib);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float4 a = cp[k], b = sp[k];
          cs[4 * k] = a.x; cs[4 * k + 1] = a.y; cs[4 * k + 2] = a.z; cs[4 * k + 3] = a.w;
          sv[4 * k] = b.x; sv[4 * k + 1] = b.y; sv[4 * k + 2] = b.z; sv[4 * k + 3] = b.w;
        }
      }
      float own[16], win[32];
      unpack8(*(const uint4*)(tr + qq * 16), own);
      unpack8(*(const uint4*)(tr + qq * 16 + 8), own + 8);
#pragma unroll
      for (int k = 0; k < 4; ++k) unpack8(*(const uint4*)(tr + 2 * ib + 8 * k), win + 8 * k);
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j) { const float f = own[j]; ss += f * f; }
      ss += __shfl_xor(ss, 1);
      ss += __shfl_xor(ss, 2);
      const float inv = 1.0f / sqrtf(ss / HD + RMS_EPS);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int col = qq * 16 + j;
        const float e = rbf(win[2 * j] * inv), o = rbf(win[2 * j + 1] * inv);
        const float c = cs[j], sn = sv[j];
        const float out = col < 32 ? e * c - o * sn : o * c + e * sn;
        const uint32_t bits = f2bf(out);
        if (j & 1) packed[j >> 1] |= bits << 16; else packed[j >> 1] = bits;
      }
      bf16_t* dst = hh < HQ ? p.q + (size_t)t * D_ + hh * HD
                            : p.k_write + ((size_t)l * T_ + t) * KVD + (hh - HQ) * HD;
      *(uint4*)(dst + qq * 16) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
      *(uint4*)(dst + qq * 16 + 8) = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    } else {
      const int kh = hh - HQ - HKV;
      const size_t off = (size_t)t * KVD + kh * HD + qq * 16;
      float vf[16];
      if (l > 0) {  // layer 0's v of this pass (written one layer earlier, behind a barrier)
        unpack8(*(const uint4*)(p.v_write + off), vf);
        unpack8(*(const uint4*)(p.v_write + off + 8), vf + 8);
      }
      float xf[16];
      unpack8(*(const uint4*)(tr + qq * 16), xf);
      unpack8(*(const uint4*)(tr + qq * 16 + 8), xf + 8);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float xv = xf[j];
        float out = xv;
        if (l > 0) out = fabsf(lamb) < 0.5f ? xv + lamb * (vf[j] - xv) : vf[j] - (vf[j] - xv) * (1.0f - lamb);
        const uint32_t bits = f2bf(out);
        if (j & 1) packed[j >> 1] |= bits << 16; else packed[j >> 1] = bits;
      }
      bf16_t* dst = p.v_write + (size_t)l * T_ * KVD + off;
      *(uint4*)(dst) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
      *(uint4*)(dst + 8) = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    }
  }
};

// qkv = h @ [wq; wk; wv]^T, epilogue QkvEpi (qk norm, RoPE, v residual).
__device__ void phase_qkv(const Params& p, int l, bf16_t* smem) {
  const bf16_t* wq = p.wq + (size_t)l * D_ * D_;
  const bf16_t* wk = p.wk + (size_t)l * KVD * D_;
  const bf16_t* wv = p.wv + (size_t)l * KVD * D_;
  gemm_lds<64, 64, 64, 3, 1>(T_, QKVN, D_,
             [&](int m) { return p.h + (size_t)m * D_; },
             [&](int n) {
               // q/k/v boundaries (2048, 3072) are multiples of the 64-wide
               // tile, so the source matrix is uniform across the wave.
               const int nu = __builtin_amdgcn_readfirstlane(n);
               const bf16_t* base = nu < D_ ? wq : (nu < D_ + KVD ? wk : wv);
               const int n0 = nu < D_ ? 0 : (nu < D_ + KVD ? D_ : D_ + KVD);
               return base + (size_t)(n - n0) * D_;
             },
             QkvEpi{&p, l, bf2f(p.v_lamb[l])}, smem);
}

// per-head rms + rope for q and k (k -> k_write[l]); v value residual (-> v_write[l]).
// Unused since plan 8 (QkvEpi does this in the qkv epilogue); kept as the
// reference implementation of the same math.
__device__ void phase_qk_norm_rope_v(const Params& p, int l) {
  const int lane = threadIdx.x & 63;
  const float lamb = bf2f(p.v_lamb[l]);
  for (int item = gwave(); item < T_ * (HQ + 2 * HKV); item += nwave()) {
    const int t = item / (HQ + 2 * HKV), hh = item % (HQ + 2 * HKV);
    const float xv = bf2f(p.qkv[(size_t)t * QKVN + hh * HD + lane]);
    if (hh < HQ + HKV) {
      const float ss = wave_sum(xv * xv);
      const float r = rbf(xv * (1.0f / sqrtf(ss / HD + RMS_EPS)));
      const int i = lane & 31;
      const float e = __shfl(r, 2 * i), o = __shfl(r, 2 * i + 1);
      const float c = p.rope_cos[t * 32 + i], s = p.rope_sin[t * 32 + i];
      const float out = lane < 32 ? e * c - o * s : o * c + e * s;
      if (hh < HQ) p.q[(size_t)t * D_ + hh * HD + lane] = f2bf(out);
      else p.k_write[((size_t)l * T_ + t) * KVD + (hh - HQ) * HD + lane] = f2bf(out);
    } else {
      const int kh = hh - HQ - HKV;
      const size_t off = (size_t)t * KVD + kh * HD + lane;
      float out = xv;
      if (l > 0) {
        const float vf = bf2f(p.v_write[off]);  // layer 0's v of this pass
        out = fabsf(lamb) < 0.5f ? xv + lamb * (vf - xv) : vf - (vf - xv) * (1.0f - lamb);
      }
      p.v_write[(size_t)l * T_ * KVD + off] = f2bf(out);
    }
  }
}

// attention over 15 visible cache frames + current frame (8192 keys),
// flash-style, FP32 online softmax, full-rate MFMA 16x16x32 bf16 for
// S^T = K Q^T and O^T = V^T P^T.
// Work item: (kv head, 32-query block, key half), 512 items over a
// grid-stride loop.  Both GQA q heads of the kv head (2kvh, 2kvh+1) are
// served by every wave: 64 score rows (2 heads x 2 groups of 16 queries) per
// 32-key K/V tile, so each K/V tile is loaded, transposed and staged once
// for both heads.  The 16 key frames are split over the two items of a pair
// (frames 8*half..+7) and inside the workgroup over the 4 waves (2 frames
// each), so the loop needs no barrier.  K goes from global straight into MFMA
// operand registers; V is transposed in registers and staged in a
// wave-private LDS slice (Vt[d][key]) for its 16-byte operand reads.  The
// next 32-key step's K/V loads are in flight while a step computes.  At the
// end the four waves' (m, l, O) partials are merged through LDS (wave w
// finalizes row group w), then the two halves of the pair merge through
// p.ws: both write their partial, the last to arrive (p.skcnt[pair]) combines
// them (a commutative 2-term sum, so the result does not depend on arrival
// order), writes p.attn and resets the counter.
// Items are mapped so the 32 workgroups sharing a kv head sit on one XCD.
#define KLD (HD + 8)
#define ATTN_RESCALE_LOG2 8.0f                         // lazy-rescale threshold (P <= 256)
#define ATTN_VLD 40
// Vt row: 32 keys + 8 pad (80 B)
#define ATTN_VT_ELEMS (64 * ATTN_VLD)                 // per wave, bf16
#define ATTN_QG 4                                     // (head, 16-query group) row groups per wave
#define ATTN_NQ 32                                    // queries per item
#define ATTN_NR (16 * ATTN_QG)                        // 64 score rows
#define ATTN_SLICE_F (16 * 64)                        // floats in one row group of one wave's O
#define ATTN_SMEM_BYTES (12 * ATTN_SLICE_F * 4 + 2 * 4 * ATTN_NR * 4)  // 12 slices + m,l of 4 waves
#define ATTN_WS_HALF (ATTN_QG * ATTN_SLICE_F + 2 * ATTN_NR)            // floats per (pair, half) in p.ws
typedef __bf16 bf16x8v __attribute__((ext_vector_type(8)));

__device__ __forceinline__ bf16x8v as_bf16x8(uint4 u) { return __builtin_bit_cast(bf16x8v, u); }
typedef float float8v __attribute__((ext_vector_type(8)));
typedef float float2v __attribute__((ext_vector_type(2)));

// max over the 4 lane groups of 16 (xor 16 and xor 32) with VALU permlane
// swaps instead of LDS bpermute round trips.
// Raw v_max3_f32 / v_max_f32: the scores are MFMA results (never NaN here),
// so the IEEE-mode canonicalizes fmaxf adds around every operand are waste.
__device__ __forceinline__ float attn_max3(float a, float b, float c) {
  float r;
  asm("v_max3_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
}
__device__ __forceinline__ float attn_max2(float a, float b) {
  float r;
  asm("v_max_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
}
__device__ __forceinline__ float attn_max_xor16_32(float v) {
  const int x = __float_as_int(v);
  auto r32 = __builtin_amdgcn_permlane32_swap(x, x, false, false);
  v = attn_max2(__int_as_float(r32[0]), __int_as_float(r32[1]));
  const int y = __float_as_int(v);
  auto r16 = __builtin_amdgcn_permlane16_swap(y, y, false, false);
  return attn_max2(__int_as_float(r16[0]), __int_as_float(r16[1]));
}

// Base pointers of key frame fi (the slot index is made wave-uniform).
__device__ __forceinline__ void attn_frame_ptrs(const Params& P, int l, int kvh, int fi, const bf16_t*& kbase,
                                                const bf16_t*& vbase) {
  const Params* kp = &P;
  if (fi < NVIS) {
    const int slot = __builtin_amdgcn_readfirstlane(kp->vis[l][fi]);
    const size_t off = (size_t)(l * NSLOT + slot) * T_ * KVD + kvh * HD;
    kbase = kp->k_cache + off;
    vbase = kp->v_cache + off;
  } else {
    const size_t off = (size_t)l * T_ * KVD + kvh * HD;
    kbase = kp->k_write + off;
    vbase = kp->v_write + off;
  }
}

__device__ __forceinline__ __amdgpu_buffer_rsrc_t attn_rsrc(const bf16_t* base) {
  // The base is wave-uniform; say so, or the compiler wraps every load in a
  // waterfall loop.
  const uint64_t a = (uint64_t)base;
  const uint64_t u = (uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)a) |
                     ((uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(a >> 32)) << 32);
  return __builtin_amdgcn_make_buffer_rsrc((void*)u, (short)0, 0x7fffffff, 0x00020000);
}

__device__ __forceinline__ const bf16_t* attn_sel2(const bf16_t* const (&b)[2], int f) {
  return f == 0 ? b[0] : b[1];
}

// One 32-key step's loads (step st of this wave's 32): K operand rows for the
// two 16-key tiles x 2 d halves (ATTN_LOAD_K), and two 4-key x 4-d V chunks
// (ATTN_LOAD_V).
#define ATTN_LOAD_K(st)                                                                                  \
  do {                                                                                                   \
    const int tb_ = ((st) & 15) * 32 * KVD * 2;                                                          \
    const __amdgpu_buffer_rsrc_t kres_ = attn_rsrc(attn_sel2(kfb, (st) >> 4));                           \
    ka0 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(kres_, koff0, tb_, 0));        \
    ka1 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(kres_, koff0 + 64, tb_, 0));   \
    kb0 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(kres_, koff1, tb_, 0));        \
    kb1 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(kres_, koff1 + 64, tb_, 0));   \
  } while (0)
#define ATTN_LOAD_V(st)                                                                                  \
  do {                                                                                                   \
    const int tb_ = ((st) & 15) * 32 * KVD * 2;                                                          \
    const __amdgpu_buffer_rsrc_t vres_ = attn_rsrc(attn_sel2(vfb, (st) >> 4));                           \
    _Pragma("unroll") for (int c_ = 0; c_ < 2; ++c_)                                                     \
    _Pragma("unroll") for (int j_ = 0; j_ < 4; ++j_)                                                     \
      vr[c_][j_] = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(                       \
          vres_, voff + (c_ * 16 + j_) * KVD * 2, tb_, 0));                                              \
  } while (0)
// S^T tiles of the K step in ka..kb against all four row groups.
#define ATTN_QK(sdst)                                                                                    \
  do {                                                                                                   \
    const bf16x8v a00_ = as_bf16x8(ka0), a01_ = as_bf16x8(ka1), a10_ = as_bf16x8(kb0),                   \
                  a11_ = as_bf16x8(kb1);                                                                 \
    _Pragma("unroll") for (int qg_ = 0; qg_ < ATTN_QG; ++qg_) {                                          \
      float4v s0_ = (float4v){0.f, 0.f, 0.f, 0.f}, s1_ = s0_;                                            \
      s0_ = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a00_, qf[qg_][0], s0_, 0, 0, 0);                     \
      s1_ = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a10_, qf[qg_][0], s1_, 0, 0, 0);                     \
      s0_ = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a01_, qf[qg_][1], s0_, 0, 0, 0);                     \
      s1_ = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a11_, qf[qg_][1], s1_, 0, 0, 0);                     \
      sdst[qg_][0] = s0_;                                                                                \
      sdst[qg_][1] = s1_;                                                                                \
    }                                                                                                    \
  } while (0)

__device__ void phase_attention(const Params& p, int l, bf16_t* smem) {
  // Opaque copy of the thread id: keeps this phase's address math from being
  // hoisted out of the layer/pass loops, where it would stay live (and cost
  // VGPRs) through every other phase.
  int tid = threadIdx.x;
  asm volatile("" : "+v"(tid));
  const int lane = tid & 63, wave = tid >> 6;
  const int g = lane >> 4, r16 = lane & 15;
  const float sl2 = 0.125f * 1.4426950408889634f;
  __shared__ unsigned attn_last;
  bf16_t* Vt = smem + wave * ATTN_VT_ELEMS;  // this wave's [64 d][ATTN_VLD]
  float* opart = (float*)smem;               // merge: [4 src waves][3 row groups] O slices
  float* mlm = opart + 12 * ATTN_SLICE_F;    // [4 waves][64 rows] m
  float* mll = mlm + 4 * ATTN_NR;            // [4 waves][64 rows] l
  // K operand rows: tile t row r16 holds key (r16>>2)*8 + 4t + (r16&3); a
  // lane reads d = g*8..g*8+7 (+32 for the second half: +64 B).
  const int kr = (r16 >> 2) * 8 + (r16 & 3);
  const uint32_t koff0 = (kr * KVD + g * 8) * 2, koff1 = ((kr + 4) * KVD + g * 8) * 2;
  // V chunk c: keys (lane>>4)*4 + c*16 + j, d (lane&15)*4..+3.
  const int vdc = r16 * 4, vk0 = g * 4;
  const uint32_t voff = (vk0 * KVD + vdc) * 2;
  constexpr int NST = 2 * (T_ / 32);  // 32 steps of 32 keys per wave (2 frames)
  for (int item = blockIdx.x; item < 2 * HKV * (T_ / ATTN_NQ); item += gridDim.x) {
    const int xcd = item & 7, idx = item >> 3;  // idx 0..63 within the XCD
    const int kvh = 2 * xcd + (idx >> 5);
    const int qb = (idx >> 1) & 15, half = idx & 1;
    const int pair = kvh * (T_ / ATTN_NQ) + qb;
    const int q0 = qb * ATTN_NQ;
    // Q operand fragments live in registers for the whole item (32 VGPRs):
    // row group qg = head (qg>>1) x query group (qg&1); lane holds query
    // q0 + (qg&1)*16 + r16 of head 2kvh + (qg>>1), d = g*8..+7 and 32 + g*8..+7.
    bf16x8v qf[ATTN_QG][2];
#pragma unroll
    for (int qg = 0; qg < ATTN_QG; ++qg) {
      const bf16_t* qp = p.q + (size_t)(q0 + (qg & 1) * 16 + r16) * D_ + (2 * kvh + (qg >> 1)) * HD + g * 8;
      qf[qg][0] = as_bf16x8(*(const uint4*)qp);
      qf[qg][1] = as_bf16x8(*(const uint4*)(qp + 32));
    }
    float4v o[ATTN_QG][4];
#pragma unroll
    for (int qg = 0; qg < ATTN_QG; ++qg)
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) o[qg][dt] = (float4v){0.f, 0.f, 0.f, 0.f};
    float mrun[ATTN_QG], lrun[ATTN_QG];
#pragma unroll
    for (int qg = 0; qg < ATTN_QG; ++qg) { mrun[qg] = -INFINITY; lrun[qg] = 0.f; }

    // This item's two frame bases (frames 8*half + 2*wave, +1), resolved once
    // per item so the step loop reads no Params (which live in scratch: a load
    // there would wait for every K/V load in flight).
    const bf16_t* kfb[2];
    const bf16_t* vfb[2];
#pragma unroll
    for (int f = 0; f < 2; ++f) attn_frame_ptrs(p, l, kvh, 8 * half + 2 * wave + f, kfb[f], vfb[f]);
    uint4 ka0, ka1, kb0, kb1;
    uint2 vr[2][4];
    // K and V are loaded one step ahead (the tail re-reads the last step;
    // unused).  The four row groups give the S MFMAs and the softmax VALU
    // work of one step enough independent chains to overlap (no two-step
    // S pipeline: it does not fit the register budget with 64 rows).
    ATTN_LOAD_K(0);
    ATTN_LOAD_V(0);
#pragma unroll 1
    for (int st = 0; st < NST; ++st) {
      // stage V^T of this step (wave-private; LDS ops of a wave are in order)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        // v_perm_b32: lo halves (0x05040100) / hi halves (0x07060302) of (b:a)
        uint2 t0, t1, t2, t3;
        t0.x = __builtin_amdgcn_perm(vr[c][1].x, vr[c][0].x, 0x05040100u);
        t0.y = __builtin_amdgcn_perm(vr[c][3].x, vr[c][2].x, 0x05040100u);
        t1.x = __builtin_amdgcn_perm(vr[c][1].x, vr[c][0].x, 0x07060302u);
        t1.y = __builtin_amdgcn_perm(vr[c][3].x, vr[c][2].x, 0x07060302u);
        t2.x = __builtin_amdgcn_perm(vr[c][1].y, vr[c][0].y, 0x05040100u);
        t2.y = __builtin_amdgcn_perm(vr[c][3].y, vr[c][2].y, 0x05040100u);
        t3.x = __builtin_amdgcn_perm(vr[c][1].y, vr[c][0].y, 0x07060302u);
        t3.y = __builtin_amdgcn_perm(vr[c][3].y, vr[c][2].y, 0x07060302u);
        bf16_t* vt = Vt + vdc * ATTN_VLD + vk0 + c * 16;
        *(uint2*)(vt + 0 * ATTN_VLD) = t0;
        *(uint2*)(vt + 1 * ATTN_VLD) = t1;
        *(uint2*)(vt + 2 * ATTN_VLD) = t2;
        *(uint2*)(vt + 3 * ATTN_VLD) = t3;
      }
      ATTN_LOAD_V(st + 1 < NST ? st + 1 : st);
      float4v sc[ATTN_QG][2];
      ATTN_QK(sc);  // this step (K loaded last step)
      ATTN_LOAD_K(st + 1 < NST ? st + 1 : st);
      bf16x8v pf[ATTN_QG];
      // Row maxima of all four row groups first (independent chains overlap),
      // then one wave-uniform rescale test for all of them.
      float mcand[ATTN_QG];
      bool need[ATTN_QG];
#pragma unroll
      for (int qg = 0; qg < ATTN_QG; ++qg) {
        const float4v s0 = sc[qg][0], s1 = sc[qg][1];
        float mloc = attn_max3(attn_max3(s0[0], s0[1], s0[2]), attn_max3(s0[3], s1[0], s1[1]),
                               attn_max2(s1[2], s1[3]));
        mloc = attn_max_xor16_32(mloc);
        mcand[qg] = mloc * sl2;
        need[qg] = mcand[qg] > mrun[qg] + ATTN_RESCALE_LOG2;
      }
      // Lazy rescale: the reference max mrun only moves when a score beats it
      // by more than ATTN_RESCALE_LOG2 (so P <= 2^ATTN_RESCALE_LOG2, exact in
      // fp32 l / O and bf16 P alike); O and l always share the same mrun.
      if (__builtin_amdgcn_ballot_w64(need[0] | need[1] | need[2] | need[3]) != 0) {  // rare after the first steps
#pragma unroll
        for (int qg = 0; qg < ATTN_QG; ++qg) {
          if (__builtin_amdgcn_ballot_w64(need[qg]) != 0) {  // wave-uniform
            const float mnew = fmaxf(mrun[qg], mcand[qg]);
            const float alpha = __builtin_amdgcn_exp2f(mrun[qg] - mnew);
            lrun[qg] *= alpha;
#pragma unroll
            for (int dt = 0; dt < 4; ++dt)
#pragma unroll
              for (int i = 0; i < 4; ++i) o[qg][dt][i] *= alpha;
            mrun[qg] = mnew;
          }
        }
      }
#pragma unroll
      for (int qg = 0; qg < ATTN_QG; ++qg) {
        const float4v s0 = sc[qg][0], s1 = sc[qg][1];
        const float mref = mrun[qg];
        // packed score scale (v_pk_fma_f32; the same fma per element)
        const float2v sl2v = (float2v){sl2, sl2}, nmv = (float2v){-mref, -mref};
        float2v x[4];
        x[0] = __builtin_elementwise_fma((float2v){s0[0], s0[1]}, sl2v, nmv);
        x[1] = __builtin_elementwise_fma((float2v){s0[2], s0[3]}, sl2v, nmv);
        x[2] = __builtin_elementwise_fma((float2v){s1[0], s1[1]}, sl2v, nmv);
        x[3] = __builtin_elementwise_fma((float2v){s1[2], s1[3]}, sl2v, nmv);
        float8v pe;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          pe[2 * i] = __builtin_amdgcn_exp2f(x[i][0]);
          pe[2 * i + 1] = __builtin_amdgcn_exp2f(x[i][1]);
        }
        // per-lane partial of l (reduced over the lane groups at the end),
        // summed as packed pairs (v_pk_add_f32)
        const float2v ls = ((float2v){pe[0], pe[1]} + (float2v){pe[2], pe[3]}) +
                           ((float2v){pe[4], pe[5]} + (float2v){pe[6], pe[7]});
        lrun[qg] += ls[0] + ls[1];
        // hardware RNE pack (v_cvt_pk_bf16_f32); P is finite and >= 0
        pf[qg] = __builtin_convertvector(pe, bf16x8v);
      }
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const bf16x8v a = as_bf16x8(*(const uint4*)(Vt + (dt * 16 + r16) * ATTN_VLD + g * 8));
#pragma unroll
        for (int qg = 0; qg < ATTN_QG; ++qg)
          o[qg][dt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, pf[qg], o[qg][dt], 0, 0, 0);
      }
    }
    // ---- merge the four waves' partials: wave w finalizes row group w
    {
    // Fresh opaque lane ids: keep the merge's address math from being hoisted
    // above the step loop, where it would hold registers through it.
    int mtid = threadIdx.x;
    asm volatile("" : "+v"(mtid));
    const int lane = mtid & 63, g = (mtid >> 4) & 3, r16 = mtid & 15, tid = mtid;
#pragma unroll
    for (int qg = 0; qg < ATTN_QG; ++qg) {
      lrun[qg] += __shfl_xor(lrun[qg], 16);
      lrun[qg] += __shfl_xor(lrun[qg], 32);
    }
    __syncthreads();  // all waves are done with their Vt slices
    if (g == 0) {
#pragma unroll
      for (int qg = 0; qg < ATTN_QG; ++qg) {
        mlm[wave * ATTN_NR + qg * 16 + r16] = mrun[qg];
        mll[wave * ATTN_NR + qg * 16 + r16] = lrun[qg];
      }
    }
#pragma unroll
    for (int qg = 0; qg < ATTN_QG; ++qg) {
      if (qg != wave) {  // wave-uniform
        float* dstp = opart + (wave * 3 + (qg > wave ? qg - 1 : qg)) * ATTN_SLICE_F;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) *(float4v*)(dstp + (dt * 64 + lane) * 4) = o[qg][dt];
      }
    }
    __syncthreads();
    float4v acc[4];
    float Mw = 0.f, Lw = 0.f;
#pragma unroll
    for (int qg = 0; qg < ATTN_QG; ++qg) {
      if (qg == wave) {  // wave-uniform; every index below is a compile-time constant
        const int row = qg * 16 + r16;
        float ms[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) ms[s] = mlm[s * ATTN_NR + row];
        const float M = fmaxf(fmaxf(ms[0], ms[1]), fmaxf(ms[2], ms[3]));
        float L = 0.f;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) acc[dt] = (float4v){0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; ++s) {  // fixed source order 0..3
          const float f = __builtin_amdgcn_exp2f(ms[s] - M);
          L += mll[s * ATTN_NR + row] * f;
          if (s == qg) {
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) acc[dt] += o[qg][dt] * f;
          } else {
            const float* srcp = opart + (s * 3 + (qg > s ? qg - 1 : qg)) * ATTN_SLICE_F;
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) acc[dt] += *(const float4v*)(srcp + (dt * 64 + lane) * 4) * f;
          }
        }
        Mw = M;
        Lw = L;
      }
    }
    // ---- merge the pair's two key halves through p.ws
    {
      float* wsb = p.ws + (size_t)(pair * 2 + half) * ATTN_WS_HALF;
#pragma unroll
      for (int dt = 0; dt < 4; ++dt)
#pragma unroll
        for (int i = 0; i < 4; ++i)
          __hip_atomic_store(&wsb[((wave * 4 + dt) * 64 + lane) * 4 + i], acc[dt][i], __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
      if (g == 0) {
        __hip_atomic_store(&wsb[ATTN_QG * ATTN_SLICE_F + wave * 16 + r16], Mw, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&wsb[ATTN_QG * ATTN_SLICE_F + ATTN_NR + wave * 16 + r16], Lw, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
      }
      // agent-scope stores complete (vmcnt 0) -> visible device-wide (as in gemm_big)
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __syncthreads();
      if (tid == 0)
        attn_last = __hip_atomic_fetch_add(&p.skcnt[pair], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 1u;
      __syncthreads();
      if (attn_last) {
        const float* wso = p.ws + (size_t)(pair * 2 + (half ^ 1)) * ATTN_WS_HALF;
        const float Mo = __hip_atomic_load(&wso[ATTN_QG * ATTN_SLICE_F + wave * 16 + r16], __ATOMIC_RELAXED,
                                           __HIP_MEMORY_SCOPE_AGENT);
        const float Lo = __hip_atomic_load(&wso[ATTN_QG * ATTN_SLICE_F + ATTN_NR + wave * 16 + r16],
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float Mn = fmaxf(Mw, Mo);
        const float fa = __builtin_amdgcn_exp2f(Mw - Mn), fb = __builtin_amdgcn_exp2f(Mo - Mn);
        const float inv = 1.0f / (Lw * fa + Lo * fb);
        // O^T: lane holds query q0 + (wave&1)*16 + r16 of head 2kvh + (wave>>1), d = dt*16 + g*4 + i
        bf16_t* dst = p.attn + (size_t)(q0 + (wave & 1) * 16 + r16) * D_ + (2 * kvh + (wave >> 1)) * HD + g * 4;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
          float v[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float ov = __hip_atomic_load(&wso[((wave * 4 + dt) * 64 + lane) * 4 + i], __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_AGENT);
            v[i] = (acc[dt][i] * fa + ov * fb) * inv;
          }
          uint2 wv;
          wv.x = (uint32_t)f2bf(v[0]) | ((uint32_t)f2bf(v[1]) << 16);
          wv.y = (uint32_t)f2bf(v[2]) | ((uint32_t)f2bf(v[3]) << 16);
          *(uint2*)(dst + dt * 16) = wv;
        }
        if (tid == 0) __hip_atomic_store(&p.skcnt[pair], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
    }
    __syncthreads();  // the merge buffers / attn_last are reused by the next item / phase
  }
}
#undef ATTN_LOAD_K
#undef ATTN_LOAD_V
#undef ATTN_QK

// ---------------------------------------------- fused rms (plan 8, stage 2)
// The x-writing split-K GEMMs (wo, fuse_out, fc2; 64x64 tiles, 32 column
// tiles per 64-row block) also produce the NEXT phase's h = rms(x) [* (1 + s)
// + b], which replaces phases rms_mod_attn (l > 0), fuse_rms and rms_mod_mlp
// and their grid barriers:
//  1. epilogue: x = f(acc, x) as before; per row the sum of squares of the
//     16 bf16 values a lane group stored (xor shuffles), into red[group][row]
//     (group = 16-column group of the tile).
//  2. post(m0, n0) (tile done): red summed over the 4 waves in fixed order ->
//     rssp[m][n0 / 64] by agent-scope (write-through) atomic stores; then
//     s_waitcnt vmcnt(0) + __syncthreads, and thread 0 bumps rbcnt[set][rb]
//     (same publication scheme as gemm_big's split-K partials); the tile is
//     recorded in this WG's list.
//  3. after gemm_lds (this WG has produced every tile it ever will, so the
//     wait cannot deadlock): for each recorded tile, thread 0 spins until
//     rbcnt[set][rb] == 32 (all 32 tiles of the row block published), then
//     inv_rms of each row = 1/sqrt(sum of its 32 partials in fixed order / D
//     + eps), and h for this tile's own 64x64 elements is computed from the
//     x this WG itself stored (same WG: visible after __syncthreads) with
//     the exact rounding chain of phase_rms_mod.
// Counter reuse: use u counts with set u & 1 and resets set (u+1) & 1 (block
// 0, agent-scope store).  That set was last waited on in use u-1, which every
// WG left before the grid barrier preceding use u; its next increments come
// in use u+1, after the grid barrier following use u, which publishes the
// reset.  Both sets are zeroed in phase_cond_fc1 (before the first barrier).
// rssp reuse: written and read within one use; the next writer is a later
// phase, behind a grid barrier.  h: written here, read only after this
// phase's trailing grid barrier; h's previous readers (qkv, fuse_x, fc1)
// are behind earlier barriers.  x: each element still has one writer; the
// h pass reads only this WG's own tile of x.
#define RB_TILES (D_ / 64)  // column tiles per row block
#define RB_MAXREC 8
struct HMod {
  const bf16_t* s;  // nullptr: plain rms (fuse_rms)
  const bf16_t* b;
  bool on;          // false: no h
  unsigned set;
  bool silu;        // plan 23: h = silu(...) (out_rms_mod, last layer's fc2)
};
struct HState {
  float red[4][64];
  int rec[RB_MAXREC];
  int nrec;
};
__device__ __forceinline__ void h_epi_row(HState* hs, int m, int n, bf16_t xb) {
  const float f = bf2f(xb);
  float sq = f * f;
  sq += __shfl_xor(sq, 1);
  sq += __shfl_xor(sq, 2);
  sq += __shfl_xor(sq, 4);
  sq += __shfl_xor(sq, 8);
  // slot = 16-column group of the tile, (n & 63) >> 4: each (row, group) is
  // written once per tile under gemm_big (one group per wave) and gemm_lds
  // (2x2 waves, two groups per wave), and the groups are summed in h_post
  // in the same fixed order 0..3 either way.
  if ((threadIdx.x & 15) == 0) hs->red[(n & 63) >> 4][m & 63] = sq;
}
__device__ __forceinline__ void h_post(const Params& p, HState* hs, const HMod& hm, int m0, int n0) {
  __syncthreads();
  const int tid = threadIdx.x;
  if (tid < 64) {
    const float v = ((hs->red[0][tid] + hs->red[1][tid]) + hs->red[2][tid]) + hs->red[3][tid];
    __hip_atomic_store(&p.rssp[(size_t)(m0 + tid) * RB_TILES + n0 / 64], v, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    __hip_atomic_fetch_add(&p.rbcnt[(hm.set * 8 + m0 / 64) * 16], 1u, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
    if (hs->nrec >= RB_MAXREC) __builtin_trap();
    hs->rec[hs->nrec++] = (m0 / 64) * RB_TILES + n0 / 64;
  }
}
__device__ void h_finish(const Params& p, HState* hs, const HMod& hm) {
  __syncthreads();
  const int nrec = hs->nrec;
  const int tid = threadIdx.x, row = tid >> 2, qq = tid & 3;
  for (int r = 0; r < nrec; ++r) {
    const int rb = hs->rec[r] / RB_TILES, tn = hs->rec[r] % RB_TILES;
    const int m = rb * 64 + row;
    const int k0 = tn * 64 + qq * 16;
    // This WG's own x and the modulation vectors do not depend on the other
    // tiles: issue their loads before waiting for the row block.
    const bf16_t* xr = p.x + (size_t)m * D_ + k0;
    const uint4 x0 = *(const uint4*)xr, x1 = *(const uint4*)(xr + 8);
    uint4 s0 = {}, s1 = {}, b0 = {}, b1 = {};
    if (hm.s) {
      s0 = *(const uint4*)(hm.s + k0); s1 = *(const uint4*)(hm.s + k0 + 8);
      b0 = *(const uint4*)(hm.b + k0); b1 = *(const uint4*)(hm.b + k0 + 8);
    }
    if (tid == 0) {
      unsigned* c = &p.rbcnt[(hm.set * 8 + rb) * 16];
      while (__hip_atomic_load(c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < RB_TILES)
        __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      ss += __hip_atomic_load(&p.rssp[(size_t)m * RB_TILES + qq * 8 + i], __ATOMIC_RELAXED,
                              __HIP_MEMORY_SCOPE_AGENT);
    ss += __shfl_xor(ss, 1);
    ss += __shfl_xor(ss, 2);
    const float inv = 1.0f / sqrtf(ss / D_ + RMS_EPS);
    float xv[16], sv[16], bv[16];
    unpack8(x0, xv);
    unpack8(x1, xv + 8);
    if (hm.s) {
      unpack8(s0, sv); unpack8(s1, sv + 8);
      unpack8(b0, bv); unpack8(b1, bv + 8);
    }
    uint32_t packed[8];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float y = rbf(xv[j] * inv);
      if (hm.s) {
        y = rbf(y * rbf(1.0f + sv[j]));
        y = rbf(y + bv[j]);
      }
      if (hm.silu) y = silu_f(y);
      const uint32_t bits = f2bf(y);
      if (j & 1) packed[j >> 1] |= bits << 16; else packed[j >> 1] = bits;
    }
    bf16_t* hp = p.h + (size_t)m * D_ + k0;
    *(uint4*)hp = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    *(uint4*)(hp + 8) = make_uint4(packed[4], packed[5], packed[6], packed[7]);
  }
}
__device__ __forceinline__ void h_begin(const Params& p, HState* hs, const HMod& hm) {
  if (threadIdx.x == 0) {
    hs->nrec = 0;
    if (hm.on && blockIdx.x == 0)
      for (int g = 0; g < 8; ++g)
        __hip_atomic_store(&p.rbcnt[((hm.set ^ 1u) * 8 + g) * 16], 0u, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
}
// x-residual epilogue with the h side job: x = bf16(bf16(v) [* g]) + x.
struct XResEpi {
  static constexpr bool has_post = true;
  const Params* pp;
  const bf16_t* g;  // nullptr: no gain (fuse_out)
  HState* hs;
  HMod hm;
  // two-pass (plan 21): x and g loads of the whole lane tile first
  static constexpr bool has_pre = true;
  struct Ctx { float x, g; };
  __device__ Ctx pre(int m, int n) const {
    // branchless g load (a branch per element serializes it): without a
    // gain read a valid dummy (x row 0, n < D_) whose value fin ignores
    const bf16_t* gp = g ? g : pp->x;
    return Ctx{bf2f(pp->x[(size_t)m * D_ + n]), bf2f(gp[n])};
  }
  __device__ void fin(int m, int n, float v, Ctx c) const {
    const float t = g ? rbf(rbf(v) * c.g) : rbf(v);
    const bf16_t xb = f2bf(t + c.x);
    pp->x[(size_t)m * D_ + n] = xb;
    if (hm.on) h_epi_row(hs, m, n, xb);
  }
  __device__ void operator()(int m, int n, float v) const { fin(m, n, v, pre(m, n)); }
  __device__ void post(int m0, int n0) const {
    if (hm.on) h_post(*pp, hs, hm, m0, n0);
  }
};

// x = bf16(bf16(attn @ wo^T) * g0) + x
__device__ void phase_wo(const Params& p, int l, const bf16_t* g0, HMod hm, bf16_t* smem) {
  __shared__ HState hs;
  h_begin(p, &hs, hm);
  const bf16_t* w = p.wo + (size_t)l * D_ * D_;
  gemm_lds<64, 64, 64, 3, 2>(T_, D_, D_,
             [&](int m) { return p.attn + (size_t)m * D_; },
             [&](int n) { return w + (size_t)n * D_; },
             XResEpi{&p, g0, &hs, hm}, smem, p.ws, p.skcnt);
  if (hm.on) h_finish(p, &hs, hm);
}

// fuse_x epilogue, two-pass (plan 21): cv loads first, then the attn stores
struct FuseXEpi {
  static constexpr bool has_pre = true;
  struct Ctx { float c; };
  bf16_t* attn;
  const bf16_t* cv;
  __device__ Ctx pre(int, int n) const { return Ctx{bf2f(cv[n])}; }
  __device__ void fin(int m, int n, float v, Ctx c) const {
    attn[(size_t)m * D_ + n] = f2bf(silu_f(rbf(rbf(v) + c.c)));
  }
  __device__ void operator()(int m, int n, float v) const { fin(m, n, v, pre(m, n)); }
};

// fusion part 1: attn = silu(bf16(rms(x) @ fuse_x^T) + cvec)   (h holds rms(x))
__device__ void phase_fuse_x(const Params& p, int fi, bf16_t* smem) {
  const bf16_t* w = p.fuse_x + (size_t)fi * D_ * D_;
  const bf16_t* cv = p.cvec + (size_t)fi * D_;
  gemm_lds<64, 64, 64, 3, 2>(T_, D_, D_,
             [&](int m) { return p.h + (size_t)m * D_; },
             [&](int n) { return w + (size_t)n * D_; },
             FuseXEpi{p.attn, cv}, smem, p.ws, p.skcnt);
}

// fusion part 2: x = bf16(attn @ fuse_out^T) + x
__device__ void phase_fuse_out(const Params& p, int fi, HMod hm, bf16_t* smem) {
  __shared__ HState hs;
  h_begin(p, &hs, hm);
  const bf16_t* w = p.fuse_out + (size_t)fi * D_ * D_;
  gemm_lds<64, 64, 64, 3, 2>(T_, D_, D_,
             [&](int m) { return p.attn + (size_t)m * D_; },
             [&](int n) { return w + (size_t)n * D_; },
             XResEpi{&p, nullptr, &hs, hm}, smem, p.ws, p.skcnt);
  if (hm.on) h_finish(p, &hs, hm);
}

// mid = silu(bf16(h @ fc1^T))
__device__ void phase_fc1(const Params& p, int l, bf16_t* smem) {
  const bf16_t* w = p.fc1 + (size_t)l * FF * D_;
  gemm_lds<128, 64, 64, 2, 1>(T_, FF, D_,
             [&](int m) { return p.h + (size_t)m * D_; },
             [&](int n) { return w + (size_t)n * D_; },
             [&](int m, int n, float v) { p.mid[(size_t)m * FF + n] = f2bf(silu_f(rbf(v))); }, smem);
}

// x = bf16(bf16(mid @ fc2^T) * g1) + x
__device__ void phase_fc2(const Params& p, int l, const bf16_t* g1, HMod hm, bf16_t* smem) {
  __shared__ HState hs;
  h_begin(p, &hs, hm);
  const bf16_t* w = p.fc2 + (size_t)l * D_ * FF;
  gemm_lds<64, 64, 64, 3, 2>(T_, D_, FF,
             [&](int m) { return p.mid + (size_t)m * FF; },
             [&](int n) { return w + (size_t)n * FF; },
             XResEpi{&p, g1, &hs, hm}, smem, p.ws, p.skcnt);
  if (hm.on) h_finish(p, &hs, hm);
}

// velocity = conv_transpose(h) + b; latent = bf16(latent + bf16(dsig * velocity));
// also writes the patchified latent for the next pass.
// plan 23: split-K gemm_lds, 64 32x32 tiles x 8 K splits (KSPL = 256) = 512 work
// items instead of 16 64x64 tiles on 16 WGs (64x64 with SK = 8/16 spills:
// the last arriver holds (SK-1) x 16 partial VGPRs); the last arriver sums the
// partials in fixed split order and runs the per-element epilogue.
__device__ void phase_unpatch_update(const Params& p, float dsig, bf16_t* smem) {
  gemm_lds<32, 32, 64, 3, 8>(T_, PK, D_,
             [&](int m) { return p.h + (size_t)m * D_; },
             [&](int n) { return p.unT + (size_t)n * D_; },
             [&](int m, int n, float v) {
               const int c = n >> 2, i = (n >> 1) & 1, j = n & 1, y = m / 32, xx = m % 32;
               const int pos = c * 2048 + (2 * y + i) * 64 + 2 * xx + j;
               const float vel = rbf(v + bf2f(p.unpatch_b[c]));
               const bf16_t nx = f2bf(bf2f(p.latent[pos]) + rbf(dsig * vel));
               p.latent[pos] = nx;
               p.ap[(size_t)m * PK + n] = nx;
             }, smem, p.ws, p.skcnt);
}

// ------------------------------------------------------------------ kernel
// 2 waves per EU = 2 co-resident 256-thread WGs per CU (build() still queries
// the real occupancy and falls back to 1 WG/CU if resources grow).
#define SMEM_MAX2(a, b) ((a) > (b) ? (a) : (b))
#define SMEM_BYTES SMEM_MAX2(SMEM_MAX2(ATTN_SMEM_BYTES, 2 * 64 * KLD * 2), GEMM_LDS_MAX_BYTES)
extern "C" __global__ void __launch_bounds__(NTHREADS) __attribute__((amdgpu_waves_per_eu(2)))
waypoint_step(Params p) {
  // GEMM phases use 2 * 64 * KLD bf16; attention's split-K merge needs ATTN_SMEM_BYTES.
  __shared__ __attribute__((aligned(16))) bf16_t
      smem[SMEM_BYTES / 2];
  int inst = 0;
  unsigned hu = 0;  // plan 8: index of the current h-producing use (counter set hu & 1)
  GridBar gb = grid_init(p.bar);
  PHASE_BEGIN(0, inst); phase_cond_fc1(p); PHASE_END(0, inst); ++inst; grid_sync(gb);
  PHASE_BEGIN(1, inst); phase_cond_fc2(p); PHASE_END(1, inst); ++inst; grid_sync(gb);
  PHASE_BEGIN(2, inst); phase_cond_act(p); PHASE_END(2, inst); ++inst; grid_sync(gb);
  PHASE_BEGIN(3, inst); phase_cond_mod(p, smem); PHASE_END(3, inst); ++inst; grid_sync(gb);
  for (int pass = 0; pass < NSIG; ++pass) {
    const bool kv_only = pass == NSIG - 1;
    PHASE_BEGIN(4, inst); phase_patchify(p, smem); PHASE_END(4, inst); ++inst; grid_sync(gb);
    for (int l = 0; l < NL; ++l) {
      const bf16_t* am = p.amod + (size_t)l * 3 * NSIG * D_ + pass * D_;
      const bf16_t* mm = p.mmod + (size_t)l * 3 * NSIG * D_ + pass * D_;
      // rms_mod_attn: only for layer 0 (after patchify); for l > 0 the
      // previous layer's fc2 produced h (see "fused rms" above).
      if (l == 0) { PHASE_BEGIN(5, inst); phase_rms_mod(p, am, am + NSIG * D_, false); PHASE_END(5, inst); ++inst; grid_sync(gb); }
      // qk_norm_rope_v (phase 7) is qkv's tile epilogue (QkvEpi).  Edges the
      // removed qkv -> qk_norm barrier covered: the qkv values now go
      // through the producing WG's own LDS (__syncthreads), not global
      // memory; q / k_write[l] / v_write[l] are written inside qkv and reach
      // attention through the barrier after qkv; v_write[0] (residual source
      // for l > 0) was written by layer 0's qkv, behind earlier barriers; q's
      // previous reader (attention of layer l-1) is behind earlier barriers.
      PHASE_BEGIN(6, inst); phase_qkv(p, l, smem); PHASE_END(6, inst); ++inst; grid_sync(gb);
      if (kv_only && l == NL - 1) break;
      PHASE_BEGIN(8, inst); phase_attention(p, l, smem); PHASE_END(8, inst); ++inst; grid_sync(gb);
      // wo produces h for fuse_x (plain rms, fusion layers) or for fc1
      // (rms * (1 + s1) + b1): phases fuse_rms and rms_mod_mlp are gone.
      {
        const bool fus = l % 3 == 0;
        const HMod hm{fus ? nullptr : mm, fus ? nullptr : mm + NSIG * D_, true, hu & 1u};
        PHASE_BEGIN(9, inst); phase_wo(p, l, am + 2 * NSIG * D_, hm, smem); PHASE_END(9, inst); ++inst; grid_sync(gb);
        ++hu;
      }
      if (l % 3 == 0) {
        PHASE_BEGIN(11, inst); phase_fuse_x(p, l / 3, smem); PHASE_END(11, inst); ++inst; grid_sync(gb);
        const HMod hm{mm, mm + NSIG * D_, true, hu & 1u};  // h for fc1
        PHASE_BEGIN(12, inst); phase_fuse_out(p, l / 3, hm, smem); PHASE_END(12, inst); ++inst; grid_sync(gb);
        ++hu;
      }
      PHASE_BEGIN(14, inst); phase_fc1(p, l, smem); PHASE_END(14, inst); ++inst; grid_sync(gb);
      {
        // h for the next layer's qkv (rms_mod_attn of layer l + 1); after the
        // last layer (plan 23) h = silu(rms(x) * (1 + s) + b) with the out-norm
        // modulation, which replaces phase out_rms_mod and its barrier.  (The
        // last layer's fc2 never runs in the kv_only pass: it breaks after qkv.)
        const bool last = l + 1 == NL;
        const bf16_t* an = last ? p.outmod + (size_t)pass * 2 * D_
                                : p.amod + (size_t)(l + 1) * 3 * NSIG * D_ + pass * D_;
        const HMod hm{an, an + (last ? D_ : NSIG * D_), true, hu & 1u, last};
        PHASE_BEGIN(15, inst); phase_fc2(p, l, mm + 2 * NSIG * D_, hm, smem); PHASE_END(15, inst); ++inst; grid_sync(gb);
        ++hu;
      }
    }
    if (!kv_only) {
      // out_rms_mod (phase 16) is the last layer's fc2 h side job (plan 23).
      PHASE_BEGIN(17, inst); phase_unpatch_update(p, p.dsig[pass], smem); PHASE_END(17, inst); ++inst; grid_sync(gb);
    }
  }
}

extern "C" int waypoint_launch(const void* params, int nblocks, void* stream) {
  Params p;
  p = *(const Params*)params;
  hipLaunchKernelGGL(waypoint_step, dim3(nblocks), dim3(NTHREADS), 0, (hipStream_t)stream, p);
  return (int)hipGetLastError();
}

// Co-resident workgroups per CU for waypoint_step at NTHREADS threads (static
// LDS only).  The grid barrier needs every workgroup resident at once, so the
// grid must never exceed this times the CU count.  Returns -hip error on failure.
extern "C" int waypoint_occupancy() {
  int nb = 0;
  hipError_t e = hipOccupancyMaxActiveBlocksPerMultiprocessor(&nb, waypoint_step, NTHREADS, 0);
  return e == hipSuccess ? nb : -(int)e;
}

extern "C" int waypoint_params_size() { return (int)sizeof(Params); }
