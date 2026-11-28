// One persistent megakernel for a full Qwen3-30B-A3B decode step (batch 1,
// context 128, write position 128) on MI350X (gfx950).
//
// One launch, grid = one workgroup per CU (all co-resident), 512 threads
// (8 wave64s) per workgroup. The step runs as phases separated by a software
// grid barrier (grid_sync). Per layer:
//   A phase_qkv     RMSNorm(ln1) (redundant per WG) + QKV GEMV (5120 rows)
//   B phase_attn    q/k RMSNorm + RoPE + KV write + GQA attention (8 WGs/q head, 16 dims each)
//   C phase_oproj   O-proj GEMV (2048 rows) + residual
//   D phase_router  RMSNorm(ln2) (redundant per WG, kept in LDS) + FP32 router;
//                   each group of 32 WGs computes all 128 logits (ln2 and rows
//                   DMA'd at C's split barrier), handed to E through the
//                   group's tagged router_ll slot (256-WG launch) or a group barrier
//   E phase_gateup  top-8 + softmax (redundant per WG) + gate/up GEMV + SiLU*up
//   F phase_down    down GEMV, fp32 prob-weighted accumulation + residual
// then phase_lmhead: final RMSNorm + lm_head GEMV + argmax (last-arriving WG
// reduces the per-WG partial argmax).
#include <hip/hip_runtime.h>
#include <stdint.h>

#define H 2048
#define QH 32
#define KVH 4
#define HD 128
#define NE 128
#define TOPK 8
#define INTER 768
#define VOCAB 151936
#define CTX 128
#define NT (CTX + 1)
#define QD (QH * HD)
#define KD (KVH * HD)
#define QKV_ROWS (QD + 2 * KD)
#define NTHREADS 512
#define NWAVES (NTHREADS / 64)
#define EPS 1e-6f
#define ATTN_SCALE 0.08838834764831845f

typedef uint16_t bf16;

struct Params {
  const int64_t* token;
  const bf16* ln1;
  const bf16* ln2;
  const bf16* fnorm;
  const bf16* wq;
  const bf16* wk;
  const bf16* wv;
  const bf16* wo;
  const bf16* qn;
  const bf16* kn;
  const bf16* wrt;
  const bf16* wg;
  const bf16* wu;
  const bf16* wd;
  const bf16* embed;
  const bf16* lm_head;
  const bf16* kcache;
  const bf16* vcache;
  float* logits;
  int64_t* next_token;
  bf16* k_write;
  bf16* v_write;
  bf16* x;          // [H] residual stream (bf16)
  bf16* qkv;        // [QKV_ROWS] raw q|k|v
  bf16* attn;       // [QD] attention output
  float* router;    // [NE] router logits (fp32)
  bf16* hbuf;       // [TOPK*INTER] silu(gate)*up
  float* part_val;  // [grid] argmax partials
  int* part_idx;    // [grid]
  unsigned* bar;    // [2]=final done count; grid_sync counters at BAR_GLOBAL/BAR_XCD/BAR_FLAG
  const bf16* rope; // cos[128] | sin[128] at position CTX (bf16)
  unsigned long long* attn_ll;  // [NXCD][ATTN_LLQ] tagged B -> C handoff (see "tagged handoff")
  unsigned long long* hbuf_ll;  // [NXCD][HBUF_LLQ] tagged E -> F handoff
  unsigned long long* qkv_ll;   // [NXCD][QKV_LLQ] tagged A -> B handoff
  unsigned long long* xc_ll;    // [NXCD][X_LLQ] tagged C -> D handoff (x)
  unsigned long long* xf_ll;    // [NXCD][X_LLQ] tagged F -> A handoff (x)
  unsigned long long* router_ll;  // [NXCD groups][NE] tagged D -> E handoff (router logits)
  long long nlayers;
#ifdef MK_TIMELINE
  unsigned long long* stamps;  // timeline buffer, layout below
  long long seq;               // per-step sequence number set by the host
#endif
};

// ---------------------------------------------------------------- timeline
// Built only with -DMK_TIMELINE (submission.build() with MK_TIMELINE=1 in the
// environment; see tools/phase_timeline.py). Without the flag every macro
// below expands to nothing and the kernel is the plain one.
// Stamps are s_memrealtime (constant-rate wall clock, 100 MHz on gfx9),
// written by thread 0 of each workgroup, never read in the kernel.
// Layout of p.stamps (u64): [0] seq (WG 0), [1] grid, [2] phases,
//   [8 + wg] K = WG entry, [8 + G + wg] XCC id of the WG,
//   [8 + 2G + (ph * G + wg) * 2 + {0,1}] S/E of phase ph:
//   S = this WG released by the barrier that opens ph (ph 0: entry),
//   E = all waves of this WG done with ph (stores waited), before it arrives
//   at the closing barrier. Phase ph = 6 * layer + kind (kind 0..5 = A..F),
//   ph = 6 * nlayers is lm_head.
// Spin deadline: every poll loop gives up after MK_SPIN_TICKS of the 100 MHz
// wall clock (50 ms) and then ends its wave (s_endpgm), so the kernel always
// terminates and no wave touches memory with stale data. The clock is read
// only on the slow path, after s_sleep; normal runs never reach it.
#define MK_SPIN_TICKS 5000000ull
struct MkSpin {
  unsigned long long t0 = 0;
  __device__ __forceinline__ bool expired() {
    const unsigned long long n = __builtin_amdgcn_s_memrealtime();
    if (t0 == 0) { t0 = n | 1ull; return false; }
    return n - t0 > MK_SPIN_TICKS;
  }
};
#ifdef MK_TIMELINE
#define MK_TL_HDR 8
#define MK_NOW() __builtin_amdgcn_s_memrealtime()
#define MK_TL_SLOT(p, ph) \
  ((p).stamps + MK_TL_HDR + 2 * (size_t)gridDim.x + ((size_t)(ph) * gridDim.x + blockIdx.x) * 2)
#define MK_TL_PARAMS , unsigned long long* tl_e, unsigned long long* tl_s
#define MK_TL_ARGS(p, ph) , MK_TL_SLOT(p, ph) + 1, MK_TL_SLOT(p, (ph) + 1)
#define MK_TL_ENTRY(p)                                                              \
  do {                                                                              \
    if (threadIdx.x == 0) {                                                         \
      const unsigned long long t0 = MK_NOW();                                       \
      (p).stamps[MK_TL_HDR + blockIdx.x] = t0;                                      \
      (p).stamps[MK_TL_HDR + gridDim.x + blockIdx.x] =                              \
          (unsigned long long)__builtin_amdgcn_s_getreg((3 << 11) | 20); /* XCC_ID */ \
      MK_TL_SLOT(p, 0)[0] = t0;                                                     \
      if (blockIdx.x == 0) {                                                        \
        (p).stamps[0] = (unsigned long long)(p).seq;                                \
        (p).stamps[1] = gridDim.x;                                                  \
        (p).stamps[2] = 6 * (unsigned long long)(p).nlayers + 1;                    \
      }                                                                             \
    }                                                                               \
  } while (0)
#define MK_TL_E_IN_SYNC() do { *tl_e = MK_NOW(); } while (0)
#define MK_TL_S_IN_SYNC() do { *tl_s = MK_NOW(); } while (0)
#define MK_TL_MARK(p, ph, which)                                          \
  do {                                                                    \
    if (threadIdx.x == 0) MK_TL_SLOT(p, ph)[which] = MK_NOW();            \
  } while (0)
#define MK_TL_EXIT(p, ph)                                       \
  do {                                                          \
    __syncthreads();                                            \
    if (threadIdx.x == 0) MK_TL_SLOT(p, ph)[1] = MK_NOW();      \
  } while (0)
#else
#define MK_TL_PARAMS
#define MK_TL_ARGS(p, ph)
#define MK_TL_ENTRY(p) do { } while (0)
#define MK_TL_E_IN_SYNC() do { } while (0)
#define MK_TL_S_IN_SYNC() do { } while (0)
#define MK_TL_EXIT(p, ph) do { } while (0)
#define MK_TL_MARK(p, ph, which) do { } while (0)
#endif

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ float bf2f(uint32_t b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
  return v;
}
__device__ __forceinline__ float wave_max(float v) {
#pragma unroll
  for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
  return v;
}

// Sum over the whole workgroup; result broadcast to all threads.
__device__ __forceinline__ float block_sum(float v, float* s_red) {
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  v = wave_sum(v);
  __syncthreads();
  if (lane == 0) s_red[wave] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NWAVES; ++i) t += s_red[i];
  return t;
}

// acc += dot(8 bf16 weights, 8 fp32 activations)
__device__ __forceinline__ float dot8(uint4 w, const float* a, float acc) {
  const float4 a0 = *reinterpret_cast<const float4*>(a);
  const float4 a1 = *reinterpret_cast<const float4*>(a + 4);
  acc += __uint_as_float(w.x << 16) * a0.x;
  acc += __uint_as_float(w.x & 0xffff0000u) * a0.y;
  acc += __uint_as_float(w.y << 16) * a0.z;
  acc += __uint_as_float(w.y & 0xffff0000u) * a0.w;
  acc += __uint_as_float(w.z << 16) * a1.x;
  acc += __uint_as_float(w.z & 0xffff0000u) * a1.y;
  acc += __uint_as_float(w.w << 16) * a1.z;
  acc += __uint_as_float(w.w & 0xffff0000u) * a1.w;
  return acc;
}

// Per-lane partial dot of one bf16 row of length K with an fp32 LDS vector.
// 16-byte loads, all issued before the FMAs. Caller does the wave reduction.
template <int K>
__device__ __forceinline__ float row_dot(const bf16* __restrict__ w, const float* act, int lane) {
  constexpr int CH = K / 8;
  constexpr int PER = (CH + 63) / 64;
  const uint4* wp = reinterpret_cast<const uint4*>(w);
  uint4 v[PER];
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int c = lane + 64 * j;
    if (CH % 64 == 0 || c < CH) v[j] = wp[c];
    else v[j] = make_uint4(0, 0, 0, 0);
  }
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int c = lane + 64 * j;
    if (CH % 64 == 0 || c < CH) acc = dot8(v[j], act + c * 8, acc);
  }
  return acc;
}

// Software grid barrier, hierarchical over the 8 XCDs (WG w runs on XCD
// w % 8, checked by the timeline tool). Monotonic counters, no reset:
//   bar[BAR_XCD + 32*x]  arrivals of XCD x's WGs (own 128 B line each)
//   bar[BAR_GLOBAL]      arrivals of XCD leaders (own 128 B line)
//   bar[BAR_FLAG + 32*x] release flag of XCD x (own 128 B line each)
// A WG adds 1 to its XCD counter; the last of the XCD's G/8 WGs (old+1 a
// multiple of G/8) adds 1 to the global counter. Both counters start at 0,
// so after n barriers XCD counters hold n*G/8 and the global one n*8 (mod
// 2^32; G/8 and 8 are powers of two). The ticket old of an arrival therefore
// names the barrier, and every WG polls the global counter until, scaled to
// XCD units, it reaches the next multiple of G/8 above old.
// Memory order (gfx942/gfx950 model, LLVM AMDGPUUsage): vL1D is write-through
// and one L2 serves all CUs of an XCD, so a store counted by vmcnt is held by
// the XCD's L2. Every thread waits vmcnt(0) before the workgroup barrier,
// then thread 0 arrives (relaxed RMW, issued after those stores completed).
// The XCD's last arriver sees all G/8 arrivals in its RMW result and then
// does the one agent-scope release of the XCD (buffer_wbl2 sc1 and a wait
// for it: writes back every dirty line of that L2, whichever CU wrote it)
// before its relaxed global add.
// Placement assumption, and how it is enforced: grid G is a power of two and
// a multiple of 64 (G/8 members per XCD counter, a power of two >= 8; scale
// G/64 >= 1), all G WGs co-resident, and WG w runs on XCD w % 8 (8 XCDs).
// If a WG ran on another XCD and were its counter's leader, its wbl2 would
// write back the wrong L2 and the other members' stores would stay unreleased.
// submission.build() asserts the grid and buffer sizes, raises unless the
// device has exactly 8 XCDs, and probes the placement with xcc_probe (same
// block size, LDS footprint and grid); on any mismatch it compiles this file
// with -DMK_PLACEMENT_SAFE, where every WG does its own agent release before
// arriving (correct under any placement, slower). The fast build checks the
// placement once at kernel entry (mk_entry_check) and traps on a mismatch.
// Release: only the 8 leaders poll the global counter; each then stores
// the barrier's target into its XCD's own flag line, which the XCD's other
// G/8-1 WGs poll (32 pollers per line instead of 256 on one). Pollers read
// relaxed (no per-poll invalidate) and do one agent acquire after the wait. Cross-XCD coherence of this recipe: bench/barrier_wb (1e6
// trials, 0 mismatches; without the leader's wbl2 every remote word
// mismatches).
#define BAR_GLOBAL 32
#define BAR_XCD 64
#define BAR_FLAG 512
#define NXCD 8
// Thread 0 only, after every thread's vmcnt(0) and a workgroup barrier.
// Returns the poll target in XCD-counter units (a multiple of G/8 >= 2), with
// bit 0 set when this WG is its XCD's leader.
__device__ __forceinline__ unsigned bar_arrive_t0(unsigned* bar) {
  const unsigned xcd = blockIdx.x % NXCD;
  const unsigned members = gridDim.x / NXCD;  // 32 on the 256-WG launch
#ifdef MK_PLACEMENT_SAFE
  // Placement-independent: this WG writes back its own XCD's L2 (whichever
  // XCD it runs on) before its arrival can be seen.
  asm volatile("buffer_wbl2 sc1\n\ts_waitcnt vmcnt(0)" ::: "memory");
#endif
  const unsigned old = __hip_atomic_fetch_add(&bar[BAR_XCD + 32 * xcd], 1u, __ATOMIC_RELAXED,
                                              __HIP_MEMORY_SCOPE_AGENT);
  const bool leader = ((old + 1) & (members - 1)) == 0;
  if (leader) {
    // The XCD's one agent release. Explicit: after the builtin fence's
    // buffer_wbl2 the compiler drops the s_waitcnt when no other vector
    // memory op is outstanding, and the global add must not overtake it.
    asm volatile("buffer_wbl2 sc1\n\ts_waitcnt vmcnt(0)" ::: "memory");
    __hip_atomic_fetch_add(&bar[BAR_GLOBAL], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  return ((old & ~(members - 1)) + members) | (leader ? 1u : 0u);
}
// Thread 0 only: wait for the barrier named by target, then one acquire.
__device__ __forceinline__ void bar_wait_t0(unsigned* bar, unsigned tagged) {
  const unsigned target = tagged & ~1u;
  unsigned* flag = &bar[BAR_FLAG + 32 * (blockIdx.x % NXCD)];
  if (tagged & 1u) {
    const unsigned scale = gridDim.x / NXCD / NXCD;  // XCD units per global unit
    MkSpin dl;
    while ((int)(__hip_atomic_load(&bar[BAR_GLOBAL], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) * scale -
                 target) < 0) {
      __builtin_amdgcn_s_sleep(1);
      if (dl.expired()) __builtin_amdgcn_endpgm();
    }
    __hip_atomic_store(flag, target, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  } else {
    MkSpin dl;
    while ((int)(__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
      __builtin_amdgcn_s_sleep(1);
      if (dl.expired()) __builtin_amdgcn_endpgm();
    }
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");  // one acquire: invalidates this CU's caches
}
__device__ __forceinline__ void grid_sync(unsigned* bar MK_TL_PARAMS) {
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // this thread's stores held by the XCD's L2
  __syncthreads();
  if (threadIdx.x == 0) {
    MK_TL_E_IN_SYNC();
    const unsigned target = bar_arrive_t0(bar);
    bar_wait_t0(bar, target);
    MK_TL_S_IN_SYNC();
  }
  __syncthreads();
}

// grid_sync split in two (same counters, same memory order as grid_sync):
// grid_arrive does the stores' wait, the workgroup barrier and the arrival;
// grid_wait polls, does the acquire fence and releases the workgroup. Between
// the two, waves 1..7 may issue LDS-DMA prefetches of weights (data that does
// not depend on this barrier); wave 0 issues none, so the s_waitcnt in its
// release and poll loop never waits on them. The prefetch waves start
// only after thread 0's arrival atomics have completed (vmcnt(0) + workgroup
// barrier at the end of grid_arrive): issued earlier, the arrival queues
// behind 80 KiB of DMA in the CU's memory pipeline and the whole grid waits
// for it. grid_wait ends with every
// wave's vmcnt(0) and a workgroup barrier, so the DMA'd LDS is visible after.
// Returns the poll target (meaningful in thread 0 only).
__device__ __forceinline__ unsigned grid_arrive(unsigned* bar MK_TL_PARAMS) {
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // this thread's stores held by the XCD's L2
  __syncthreads();
  unsigned target = 0;
  if (threadIdx.x == 0) {
    MK_TL_E_IN_SYNC();
    target = bar_arrive_t0(bar);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // arrival performed
  }
  __syncthreads();
  return target;
}
__device__ __forceinline__ void grid_wait(unsigned* bar, unsigned target MK_TL_PARAMS) {
  if (threadIdx.x == 0) {
    bar_wait_t0(bar, target);
    MK_TL_S_IN_SYNC();
  }
  __syncthreads();
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // this wave's LDS-DMA prefetch landed
  __syncthreads();
}

// Group-local barrier (D -> E): the grid's WGs form NXCD groups of G/8
// consecutive WGs (group b / (G/8): 32 WGs spread over all 8 XCDs under SPX
// round-robin). Same ticket scheme as bar_arrive_t0 on the group's own counter
// line bar[BAR_XL + 32*group] (monotonic, target the next multiple of G/8
// above the ticket); relaxed agent arrival and relaxed poll, no L2 writeback
// and no invalidate. It orders only the data the group exchanges, which is
// stored and loaded with relaxed agent-scope atomics (global_store/load sc1,
// coherent across XCDs): each thread's stores are complete (vmcnt(0)) before
// the workgroup barrier and thread 0's arrival. bench/xcd_router (j68): 0
// mismatches in 1e6 trials (28.7e9 cross-XCD words); plain loads with a warm
// L1, or no wait, mismatch. Measured 1.07 us vs 1.92 us for groups of one XCD
// (32 arrivals on one line from one XCD serialize) and 2.36 us for grid_sync.
// Placement: nothing here depends on which XCD a WG runs on (no L2 writeback
// tied to blockIdx % 8; the counter RMW and the exchanged logits are agent-scope
// atomics, coherent across XCDs), so the fast and MK_PLACEMENT_SAFE builds
// share it unchanged. Its input x comes from C through the tagged C -> D
// handoff (polled into LDS) on the 256-WG launch, else C's grid barrier.
#define BAR_XL 768
__device__ __forceinline__ unsigned group_members() { return gridDim.x / NXCD; }
// Group exchange possible: G/8 a power of two (ticket arithmetic) dividing NE,
// with at most ROUTER_PF_ROWS rows per WG (s_pf layout). The same decision in
// every WG; otherwise D is phase_router between two grid_syncs.
#define ROUTER_PF_ROWS 8
__device__ __forceinline__ bool group_router() {
  const unsigned m = gridDim.x / NXCD;
  return gridDim.x % NXCD == 0 && m > 0 && (m & (m - 1)) == 0 && NE % m == 0 && NE / m <= ROUTER_PF_ROWS;
}
__device__ __forceinline__ void group_sync(unsigned* bar MK_TL_PARAMS) {
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // this thread's sc1 stores performed
  __syncthreads();
  if (threadIdx.x == 0) {
    MK_TL_E_IN_SYNC();
    const unsigned members = group_members();
    unsigned* cnt = &bar[BAR_XL + 32 * (blockIdx.x / members)];
    const unsigned old = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const unsigned target = (old & ~(members - 1)) + members;
    MkSpin dl;
    while ((int)(__hip_atomic_load(cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
      __builtin_amdgcn_s_sleep(1);
      if (dl.expired()) __builtin_amdgcn_endpgm();
    }
    MK_TL_S_IN_SYNC();
  }
  __syncthreads();
}

// Tagged handoff (every boundary on the 256-WG launch: A -> B, B -> C,
// C -> D, E -> F, F -> A, F -> lm_head (x, plans 16, 25); D -> E is the
// group-local variant with fp32 logits, router_pair). Instead
// of a grid barrier, the producer publishes each activation as aligned 8-byte
// words {3 x bf16 | 16-bit tag} with one relaxed agent-scope store (global_store
// _dwordx2 sc1, single-copy atomic: value and tag become visible together),
// into NXCD replicas (one per XCD, replica b % 8 read by WG b: 32 pollers per
// line instead of 256). Each consumer polls its replica with 16-byte agent-
// scope loads (global_load_dwordx4 sc1, coherent across XCDs without an L2
// writeback or invalidate) until every word carries the current tag, and
// takes the values from the same load. Nothing depends on which XCD a WG runs
// on (the replica index only spreads the load), so the fast and
// MK_PLACEMENT_SAFE builds share it.
// Tag: tag(l) = ((ep + l) % 65535) + 1, never 0 (the buffers are zeroed at
// build). ep is a per-launch epoch in bar[BAR_EP]: read by every WG at entry,
// advanced to (ep + nlayers) % 65535 by the launch's last WG in phase_lmhead
// (after every WG has read it), so consecutive layers and launches use
// consecutive tags (mod 65535) and the stale content of a slot (the previous
// layer's, or the previous launch's last layer's) never carries the current
// tag (needs nlayers < 65535). One buffer per boundary suffices (C -> D and
// F -> A use separate x buffers since both carry tag(l)): the next writer of
// a slot is the same phase one layer later, and it starts only after it has
// polled an all-to-all handoff that every WG produces after its own read of
// layer l (attn_ll, qkv_ll: F(l) -> A(l+1); hbuf_ll: C(l+1) -> D(l+1);
// xc_ll: B(l+1) -> C(l+1); xf_ll: E(l+1) -> F(l+1)). The router group slots
// (D -> E) likewise: D(l+1) follows the C(l+1) -> D(l+1) handoff, after
// every WG's E(l).
// Stage A (bench/ll_feasibility, j89): 0 mismatches in 7.4e7 WG handoffs per
// variant; vs grid_sync + read 5.88 -> 4.83 us/phase (4096 values) and
// 6.16 -> 5.45 (6144); plain-load polls time out, no poll reads stale tags.
#define BAR_EP 16
#define ATTN_LLQ (QH * (HD / 16) * 6)    // 256 slices x 6 words (16 dims: 5 x 3 + 1)
#define HBUF_LLQ (TOPK * INTER / 3)      // 2048 words: wave gw holds hbuf[gw + 2048 j], j < 3
#define QKV_LLQ (256 * NWAVES)          // 2048 words: wave gw holds its 3 (waves 0..3) or 2 QKV rows
#define X_LLQ (256 * 3)                 // 768 words: WG b's x rows 8b..8b+7 as 3 + 3 + 2
typedef unsigned v4u __attribute__((ext_vector_type(4)));
__device__ __forceinline__ bool ll_on() { return gridDim.x == 256; }
__device__ __forceinline__ unsigned ll_tag(unsigned ep, int l) { return ((ep + (unsigned)l) % 65535u) + 1u; }
__device__ __forceinline__ void ll_store(unsigned long long* p, unsigned long long v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// One or two 16-byte agent-scope loads (two words each), issued together, one wait.
__device__ __forceinline__ void ll_load1(v4u& a, const unsigned* p0) {
  asm volatile("global_load_dwordx4 %0, %1, off sc1\n\ts_waitcnt vmcnt(0)" : "=v"(a) : "v"(p0) : "memory");
}
__device__ __forceinline__ void ll_load2(v4u& a, v4u& b, const unsigned* p0, const unsigned* p1) {
  asm volatile("global_load_dwordx4 %0, %2, off sc1\n\tglobal_load_dwordx4 %1, %3, off sc1\n\ts_waitcnt vmcnt(0)"
               : "=&v"(a), "=&v"(b) : "v"(p0), "v"(p1) : "memory");
}
__device__ __forceinline__ bool ll_cur(const v4u& a, unsigned tag) {
  return (a.y >> 16) == tag && (a.w >> 16) == tag;
}
// x handoff (256-WG launch, one x row per wave: row 8b + wave). Publish: this
// WG's 8 rows (bf16 bits in s_xw[0..8), after a workgroup barrier) as words
// 3b + k, k < 3 (rows 8b + 3k ..), into the 8 replicas (threads 0..23).
__device__ __forceinline__ void ll_x_publish(unsigned long long* buf, const unsigned* s_xw, unsigned tag) {
  const int t = threadIdx.x;
  if (t < 3 * NXCD) {
    const int x = t / 3, k = t - 3 * x;
    unsigned long long q = (unsigned long long)tag << 48 | s_xw[3 * k] | (unsigned long long)s_xw[3 * k + 1] << 16;
    if (k < 2) q |= (unsigned long long)s_xw[3 * k + 2] << 32;
    ll_store(buf + x * X_LLQ + blockIdx.x * 3 + k, q);
  }
}
// Poll: threads 0..383 (waves 0..5) take words 2t, 2t+1 of this XCD's replica
// and write all H rows of x (fp32) to s_x. Caller: workgroup barrier after.
__device__ __forceinline__ void ll_x_poll(const unsigned long long* buf, float* s_x, unsigned tag) {
  static_assert(X_LLQ == 2 * 384, "x poll layout");
  int t = threadIdx.x;
  asm volatile("" : "+v"(t));
  if (__builtin_amdgcn_readfirstlane(t >> 6) < 6) {
    const unsigned* src = reinterpret_cast<const unsigned*>(buf + (blockIdx.x % NXCD) * X_LLQ) + 4 * t;
    v4u a;
    MkSpin dl;
    for (;;) {
      ll_load1(a, src);
      if (ll_cur(a, tag)) break;
      __builtin_amdgcn_s_sleep(1);
      if (dl.expired()) __builtin_amdgcn_endpgm();
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int q = 2 * t + h, b = q / 3, k = q - 3 * b, row = 8 * b + 3 * k;
      const unsigned lo = h ? a.z : a.x, hi = h ? a.w : a.y;
      s_x[row] = bf2f(lo & 0xffffu);
      s_x[row + 1] = bf2f(lo >> 16);
      if (k < 2) s_x[row + 2] = bf2f(hi & 0xffffu);
    }
  }
}

// block_rms with x already in LDS as fp32 (exact bf16 values): same arithmetic.
__device__ __forceinline__ void block_rms_lds(const float* xs, const bf16* w, float* out, float* s_red) {
  constexpr int PER = H / NTHREADS;
  float v[PER];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    v[k] = xs[threadIdx.x + k * NTHREADS];
    ss += v[k] * v[k];
  }
  ss = block_sum(ss, s_red);
  const float r = 1.0f / sqrtf(ss / (float)H + EPS);
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    const int i = threadIdx.x + k * NTHREADS;
    out[i] = rbf(rbf(v[k] * r) * bf2f(w[i]));
  }
  __syncthreads();
}

// out[i] = bf16(bf16(x*rsqrt(mean(x^2)+eps)) * w)  (as fp32), whole WG, H elems.
__device__ __forceinline__ void block_rms(const bf16* x, const bf16* w, float* out, float* s_red) {
  constexpr int PER = H / NTHREADS;
  float v[PER];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    v[k] = bf2f(x[threadIdx.x + k * NTHREADS]);
    ss += v[k] * v[k];
  }
  ss = block_sum(ss, s_red);
  const float r = 1.0f / sqrtf(ss / (float)H + EPS);
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    const int i = threadIdx.x + k * NTHREADS;
    out[i] = rbf(rbf(v[k] * r) * bf2f(w[i]));
  }
  __syncthreads();
}

// ---------------------------------------------------------------- phases
// A: RMSNorm(ln1) + QKV GEMV. WG w owns rows [20w, 20w+20) (256-WG launch),
// prefetched into s_pf by prefetch_qkv (LDS DMA) before this phase starts;
// waves 0..3 take 3 rows, waves 4..7 take 2. Each row is still one wave's
// row_dot with the same per-lane chunk order (only the load source is LDS).
#define QKV_PER_WG 20
#define QKV_PF_CHUNKS (QKV_PER_WG * H / 512)  // 1 KiB chunks: 80
#define PF_LDS_ELEMS (QKV_PER_WG * H)          // 80 KiB of bf16
typedef __attribute__((address_space(1))) const void* gptr_t;
typedef __attribute__((address_space(3))) void* lptr_t;
__device__ __forceinline__ const bf16* qkv_row(const Params& p, int l, int r) {
  if (r < QD) return p.wq + ((size_t)l * QD + r) * H;
  if (r < QD + KD) return p.wk + ((size_t)l * KD + (r - QD)) * H;
  return p.wv + ((size_t)l * KD + (r - QD - KD)) * H;
}
// Issue (do not wait for) the DMA of this WG's QKV rows of layer l into s_pf,
// by waves first_wave..7: chunk k = row k/4, quarter k%4, at s_pf + 512 k.
__device__ __forceinline__ void prefetch_qkv(const Params& p, int l, bf16* s_pf, int first_wave) {
  const int lane = threadIdx.x & 63;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  const int r0 = blockIdx.x * QKV_PER_WG;
  for (int k = wave - first_wave; k < QKV_PF_CHUNKS; k += NWAVES - first_wave) {
    if (r0 + (k >> 2) >= QKV_ROWS) break;  // grid > 256: tail WGs own fewer rows
    const bf16* src = qkv_row(p, l, r0 + (k >> 2)) + (k & 3) * 512 + lane * 8;
    __builtin_amdgcn_global_load_lds((gptr_t)src, (lptr_t)(s_pf + k * 512), 16, 0, 0);
  }
}
// phase_qkv-local helpers (plan 27). attn_wave_sum / attn_block_sum are
// defined below with phase_attn (plan 19: same pairs and order as wave_sum /
// block_sum, bitwise; unit-tested lane by lane).
__device__ __forceinline__ float attn_wave_sum(float v);
__device__ __forceinline__ float attn_block_sum(float v, float* s_red);
// block_rms_lds (XLDS) / block_rms with attn_block_sum in place of
// block_sum. XLDS (the tagged, hot path): the thread's PER ln1 values are
// loaded first, as one batch (raw registers, before any LDS store: no alias
// wait between them). The untagged path keeps block_rms's load order (batching
// it too costs SGPR spills elsewhere in the kernel). Same arithmetic per
// element, same k order, same barriers.
template <bool XLDS>
__device__ __forceinline__ void block_rms_A(const float* xs, const bf16* xr, const bf16* __restrict__ w,
                                            float* out, float* s_red) {
  constexpr int PER = H / NTHREADS;
  uint32_t wv[PER];
  if constexpr (XLDS) {
#pragma unroll
    for (int k = 0; k < PER; ++k) wv[k] = w[threadIdx.x + k * NTHREADS];
  }
  float v[PER];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    v[k] = XLDS ? xs[threadIdx.x + k * NTHREADS] : bf2f(xr[threadIdx.x + k * NTHREADS]);
    ss += v[k] * v[k];
  }
  ss = attn_block_sum(ss, s_red);
  const float r = 1.0f / sqrtf(ss / (float)H + EPS);
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    const int i = threadIdx.x + k * NTHREADS;
    out[i] = rbf(rbf(v[k] * r) * bf2f(XLDS ? wv[k] : (uint32_t)w[i]));
  }
  __syncthreads();
}
// N rows of one wave (rows i0 .. i0+N-1 of s_pf), interleaved: all rows'
// LDS weight chunks issued first, then per row the same dot8 chain as
// row_dot<H> (chunks c = lane + 64 j, j = 0..3 in order), then the N
// attn_wave_sums. acc[i] is bitwise row_dot<H> + wave_sum of row i0+i.
template <int N>
__device__ __forceinline__ void qkv_rows(const bf16* s_pf, int i0, const float* act, int lane, float (&acc)[3]) {
  constexpr int PER = H / 8 / 64;
  uint4 v[N][PER];
#pragma unroll
  for (int i = 0; i < N; ++i)
#pragma unroll
    for (int j = 0; j < PER; ++j) v[i][j] = reinterpret_cast<const uint4*>(s_pf + (i0 + i) * H)[lane + 64 * j];
  float a[N];
#pragma unroll
  for (int i = 0; i < N; ++i) a[i] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j)
#pragma unroll
    for (int i = 0; i < N; ++i) a[i] = dot8(v[i][j], act + (lane + 64 * j) * 8, a[i]);
#pragma unroll
  for (int i = 0; i < N; ++i) acc[i] = attn_wave_sum(a[i]);
}
__device__ void phase_qkv(const Params& p, int l, const bf16* xr, float* s_act, float* s_red,
                          const bf16* s_pf, unsigned tag, bool x_lds) {
  // x_lds: x was polled into s_act[0, H) by the tagged F -> A handoff
  // (block_rms_A reads each element into registers before its first
  // workgroup barrier and writes the same indices after it: in place is safe)
  if (x_lds) block_rms_A<true>(s_act, nullptr, p.ln1 + (size_t)l * H, s_act, s_red);
  else block_rms_A<false>(nullptr, xr, p.ln1 + (size_t)l * H, s_act, s_red);
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // entry prefetch (layer 0) landed
  __syncthreads();
  const int lane = threadIdx.x & 63;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  const int i0 = wave < 4 ? 3 * wave : 12 + 2 * (wave - 4);
  const int n = wave < 4 ? 3 : 2;
  const int r0 = blockIdx.x * QKV_PER_WG;
  // All n rows are computed (s_pf rows i0..i0+n-1 lie inside the 20-row
  // buffer); rows past QKV_ROWS (tail WGs of a grid > 256) are not stored.
  float acc[3];
  if (n == 3) qkv_rows<3>(s_pf, i0, s_act, lane, acc);
  else qkv_rows<2>(s_pf, i0, s_act, lane, acc);
  if (tag) {
    // Tagged A -> B (256-WG launch: every WG owns 20 rows): row i0 + j at
    // bits 16 j of lane 0's word, sent to replica `lane`, word gw = 8 b + wave.
    unsigned long long q = (unsigned long long)tag << 48;
#pragma unroll
    for (int j = 0; j < 3; ++j)
      if (j < n && r0 + i0 + j < QKV_ROWS) q |= (unsigned long long)f2bf(acc[j]) << (16 * j);
    if (lane < NXCD) ll_store(p.qkv_ll + lane * QKV_LLQ + blockIdx.x * NWAVES + wave, q);
  } else if (lane == 0) {
#pragma unroll
    for (int j = 0; j < 3; ++j)
      if (j < n && r0 + i0 + j < QKV_ROWS) p.qkv[r0 + i0 + j] = f2bf(acc[j]);
  }
}

// phase_attn-local wave reductions without LDS: the same xor butterfly as
// wave_sum / wave_max (partners lane^32, ^16, ^8, ^4, ^2, ^1, each step
// v = v + partner), with the partner brought by v_permlane32_swap /
// v_permlane16_swap (gfx950) and DPP instead of ds_bpermute. The swaps return
// the pair {v[lane], v[lane^o]} in lane-dependent order; IEEE add and max are
// commutative, so every lane gets the identical bits (unit-tested against
// __shfl_xor lane by lane). Whole wave active at every call site.
#define ATTN_DPP(v, c) \
  __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), c, 0xf, 0xf, false))
__device__ __forceinline__ float attn_x8(float v) { return ATTN_DPP(v, 0x128); }  // row_ror:8
__device__ __forceinline__ float attn_x4(float v) {  // row_half_mirror then quad_perm [3,2,1,0]
  return ATTN_DPP(ATTN_DPP(v, 0x141), 0x1B);
}
__device__ __forceinline__ float attn_x2(float v) { return ATTN_DPP(v, 0x4E); }  // quad_perm [2,3,0,1]
__device__ __forceinline__ float attn_x1(float v) { return ATTN_DPP(v, 0xB1); }  // quad_perm [1,0,3,2]
__device__ __forceinline__ float attn_wave_sum(float v) {
  auto r = __builtin_amdgcn_permlane32_swap(__float_as_uint(v), __float_as_uint(v), false, false);
  v = __uint_as_float(r[0]) + __uint_as_float(r[1]);
  r = __builtin_amdgcn_permlane16_swap(__float_as_uint(v), __float_as_uint(v), false, false);
  v = __uint_as_float(r[0]) + __uint_as_float(r[1]);
  v += attn_x8(v);
  v += attn_x4(v);
  v += attn_x2(v);
  v += attn_x1(v);
  return v;
}
__device__ __forceinline__ float attn_wave_max(float v) {
  auto r = __builtin_amdgcn_permlane32_swap(__float_as_uint(v), __float_as_uint(v), false, false);
  v = fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
  r = __builtin_amdgcn_permlane16_swap(__float_as_uint(v), __float_as_uint(v), false, false);
  v = fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
  v = fmaxf(v, attn_x8(v));
  v = fmaxf(v, attn_x4(v));
  v = fmaxf(v, attn_x2(v));
  v = fmaxf(v, attn_x1(v));
  return v;
}
typedef float attn_f4 __attribute__((ext_vector_type(4)));
typedef uint32_t attn_u4 __attribute__((ext_vector_type(4)));
// dot8 on register operands (same expression order as dot8)
__device__ __forceinline__ float attn_dot8r(attn_u4 w, attn_f4 a0, attn_f4 a1, float acc) {
  acc += __uint_as_float(w.x << 16) * a0.x;
  acc += __uint_as_float(w.x & 0xffff0000u) * a0.y;
  acc += __uint_as_float(w.y << 16) * a0.z;
  acc += __uint_as_float(w.y & 0xffff0000u) * a0.w;
  acc += __uint_as_float(w.z << 16) * a1.x;
  acc += __uint_as_float(w.z & 0xffff0000u) * a1.y;
  acc += __uint_as_float(w.w << 16) * a1.z;
  acc += __uint_as_float(w.w & 0xffff0000u) * a1.w;
  return acc;
}
#ifndef ATTN_KB
#define ATTN_KB 4    // K-tile chunks per read batch (4 batches)
#endif
#ifndef ATTN_NB
#define ATTN_NB 32   // new-token dims per read batch (4 batches)
#endif
// block_sum with attn_wave_sum (same order)
__device__ __forceinline__ float attn_block_sum(float v, float* s_red) {
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  v = attn_wave_sum(v);
  __syncthreads();
  if (lane == 0) s_red[wave] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NWAVES; ++i) t += s_red[i];
  return t;
}

// B: per q head (one WG each): q/k RMSNorm, RoPE, KV write, attention over
// the 128 cached positions plus the new one.
// K and V tiles of one kv head staged in LDS by direct global->LDS 16-byte
// loads (gfx950 global_load_lds_dwordx4: no VGPRs, each wave's 64 lanes fill
// 1 KiB of LDS contiguously). K is chunk-major, slot c * CTX + pos (uint4 c of
// position pos), so the score loop's per-position reads are bank-conflict
// free; V is row-major [CTX][HD] bf16.
#define KV_LDS_ELEMS (2 * CTX * HD)
// Output dims [16 js, 16 js + 16) of q head h (8 slices per head). q/k norm,
// RoPE, scores and softmax are recomputed by each slice's WG (same code and
// order as the former 1 WG/head phase); only the V tile load and the PV loop
// are restricted to the slice, with the same per-dim accumulation order
// (positions gi, gi+4, ... then ((o0+o1)+o2)+o3), so p.attn is bitwise the
// same. V slice in LDS: s_vt[pos][16] (4 KiB; waves 0..3 DMA 1 KiB each).
__device__ __forceinline__ void attn_slice(const Params& p, int l, int h, int js, bool writer,
                                          int t, float* smem, float* s_red, bf16* s_kv, unsigned tag) {
  bf16* s_kt = s_kv;             // [HD/8][CTX] uint4
  bf16* s_vt = s_kv + CTX * HD;  // [CTX][16]: the V slice
  float* s_q = smem;          // 128
  float* s_k = smem + 128;    // 128
  float* s_v = smem + 256;    // 128
  float* s_tmp = smem + 384;  // 256
  float* s_p = smem + 640;    // NT (pad 160)
  float* s_o = smem + 800;    // 4*16
  // 16 output bf16 (tagged handoff). Past s_act[QD]: wave 0 reads them after
  // the phase's last workgroup barrier, while this WG's other waves may
  // already be in phase_oproj writing s_act[0, QD) (no barrier between B and
  // C on the tagged path); the next writer above QD is phase_down (s_h),
  // behind this WG's workgroup barrier closing C (tagged C -> D) or the
  // C -> D grid barrier.
  unsigned* s_ob = reinterpret_cast<unsigned*>(smem + QD);
  const int lane = t & 63, wave = t >> 6;
  {
    const int g = h / (QH / KVH);
    // Every global load of the phase is issued here, before any wait: this
    // thread's qkv element, its q/k-norm weight and its rope cos/sin, then
    // the K tile of kv head g (128 pos x 256 B, rows 1 KiB apart; 4 x 16 B
    // per thread) and the V slice (128 pos x 32 B; 16 B per lane of waves
    // 0..3), straight to LDS; waited for just before the score loop). One
    // memory round instead of ~37.
    // Branch-free (every thread loads a valid address, unused lanes discard
    // the value) so no exec-masked block forces an early s_waitcnt.
    const int qi = t < 128 ? h * HD + t
                 : t < 256 ? QD + g * HD + (t - 128)
                 : QD + KD + g * HD + ((t - 256) & 127);
    uint32_t qkvraw = tag ? 0u : (uint32_t)p.qkv[qi];
    const uint32_t nwb = ((t < 128) ? p.qn : p.kn)[(size_t)l * HD + (t & 127)];
    const uint32_t rcb = p.rope[t & 127];
    const uint32_t rsb = p.rope[128 + (t & 127)];
    {
      const bf16* kb = p.kcache + ((size_t)l * CTX * KVH + g) * HD;
      const bf16* vb = p.vcache + ((size_t)l * CTX * KVH + g) * HD;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ch = wave * 4 + j;  // 1 KiB chunk of the tile, 0..31
        const int ks = ch * 64 + lane, kc = ks >> 7, kpos = ks & 127;
        __builtin_amdgcn_global_load_lds((gptr_t)(kb + (size_t)kpos * KVH * HD + kc * 8),
                                         (lptr_t)(s_kt + ch * 512), 16, 0, 0);
      }
      if (__builtin_amdgcn_readfirstlane(wave) < 4) {
        // 16 B of position vpos, half vh of the slice: lane idx = 64 wave + lane
        const int idx = wave * 64 + lane, vpos = idx >> 1, vh = idx & 1;
        __builtin_amdgcn_global_load_lds(
            (gptr_t)(vb + (size_t)vpos * KVH * HD + js * 16 + vh * 8),
            (lptr_t)(s_vt + wave * 512), 16, 0, 0);
      }
    }
    if (tag) {
      // Tagged A -> B: row qi is in word 8 (qi / 20) + wave' (rows 3 wave'..
      // of waves 0..3, 12 + 2 (wave' - 4).. of waves 4..7) of this XCD's
      // replica, at bits 16 j. Polled after the K/V DMA is issued (overlap).
      const int w = qi / QKV_PER_WG, i = qi - QKV_PER_WG * w;
      const int wv = i < 12 ? i / 3 : 4 + ((i - 12) >> 1);
      const int j = i < 12 ? i - 3 * (i / 3) : (i - 12) & 1;
      unsigned long long* src = p.qkv_ll + (blockIdx.x % NXCD) * QKV_LLQ + w * NWAVES + wv;
      unsigned long long wq;
      MkSpin dl;
      for (;;) {
        wq = __hip_atomic_load(src, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if ((unsigned)(wq >> 48) == tag) break;
        __builtin_amdgcn_s_sleep(1);
        if (dl.expired()) __builtin_amdgcn_endpgm();
      }
      qkvraw = (uint32_t)(wq >> (16 * j)) & 0xffffu;
    }
    const float val = t < 384 ? bf2f(qkvraw) : 0.f;
    const float sq = attn_wave_sum(val * val);
    __syncthreads();
    if (lane == 0) s_red[wave] = sq;
    __syncthreads();
    if (tag) MK_TL_MARK(p, 6 * l + 1, 0);  // every thread of the WG has its A value
    if (t < 256) {
      const int base = (t < 128) ? 0 : 2;
      const float ss = s_red[base] + s_red[base + 1];
      const float r = 1.0f / sqrtf(ss / (float)HD + EPS);
      s_tmp[t] = rbf(rbf(val * r) * bf2f(nwb));
    }
    __syncthreads();
    if (t < 256) {
      const int d = t & 127, base = t & ~127;
      const float xv = s_tmp[t];
      const float rot = d < 64 ? -s_tmp[base + d + 64] : s_tmp[base + d - 64];
      const float c = bf2f(rcb), s = bf2f(rsb);
      const float o = rbf(rbf(xv * c) + rbf(rot * s));
      if (t < 128) {
        s_q[d] = o;
      } else {
        s_k[d] = o;
        if (writer) p.k_write[((size_t)l * KVH + g) * HD + d] = f2bf(o);
      }
    } else if (t < 384) {
      const int d = t - 256;
      s_v[d] = val;
      if (writer) p.v_write[((size_t)l * KVH + g) * HD + d] = f2bf(val);
    }
    __syncthreads();
    // scores: one thread per position (K, V tiles landed and visible)
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // this wave's LDS-DMA loads done
    __syncthreads();
    float sc = -INFINITY;
    if (t < NT) {
      float acc = 0.f;
      if (t < CTX) {
        // K-tile dot in batches of ATTN_KB chunks: every LDS read of a batch
        // issues before the batch's FMAs (one wait per batch, not per chunk);
        // same dot8 order over c = 0..15.
        const attn_u4* kp = reinterpret_cast<const attn_u4*>(s_kt) + t;
#pragma unroll
        for (int cb = 0; cb < HD / 8; cb += ATTN_KB) {
          attn_u4 kk[ATTN_KB];
          attn_f4 qa[ATTN_KB], qb[ATTN_KB];
#pragma unroll
          for (int j = 0; j < ATTN_KB; ++j) {
            kk[j] = kp[(cb + j) * CTX];
            qa[j] = *reinterpret_cast<const attn_f4*>(s_q + (cb + j) * 8);
            qb[j] = *reinterpret_cast<const attn_f4*>(s_q + (cb + j) * 8 + 4);
          }
#pragma unroll
          for (int j = 0; j < ATTN_KB; ++j) asm volatile("" : "+v"(kk[j]), "+v"(qa[j]), "+v"(qb[j]));
#pragma unroll
          for (int j = 0; j < ATTN_KB; ++j) acc = attn_dot8r(kk[j], qa[j], qb[j], acc);
        }
      } else {
        // new-token q.k in batches of ATTN_NB dims, reads issued ahead of the
        // (still serial, same-order) FMA chain
#pragma unroll
        for (int db = 0; db < HD; db += ATTN_NB) {
          attn_f4 qv[ATTN_NB / 4], kv[ATTN_NB / 4];
#pragma unroll
          for (int j = 0; j < ATTN_NB / 4; ++j) {
            qv[j] = *reinterpret_cast<const attn_f4*>(s_q + db + 4 * j);
            kv[j] = *reinterpret_cast<const attn_f4*>(s_k + db + 4 * j);
          }
#pragma unroll
          for (int j = 0; j < ATTN_NB / 4; ++j) asm volatile("" : "+v"(qv[j]), "+v"(kv[j]));
#pragma unroll
          for (int j = 0; j < ATTN_NB / 4; ++j) {
            acc += qv[j].x * kv[j].x;
            acc += qv[j].y * kv[j].y;
            acc += qv[j].z * kv[j].z;
            acc += qv[j].w * kv[j].w;
          }
        }
      }
      sc = rbf(rbf(acc) * ATTN_SCALE);
    }
    // softmax over NT (fp32), probabilities rounded to bf16
    float m = attn_wave_max(sc);
    __syncthreads();
    if (lane == 0) s_red[wave] = m;
    __syncthreads();
    m = s_red[0];
    for (int i = 1; i < NWAVES; ++i) m = fmaxf(m, s_red[i]);
    const float e = (t < NT) ? expf(sc - m) : 0.f;
    const float sum = attn_block_sum(e, s_red);
    if (t < NT) s_p[t] = rbf(e / sum);
    __syncthreads();
    // out[d] = sum_t p_t v_t[d] for the 16 dims of the slice: wave 0,
    // thread (dl, gi) = (t & 15, t >> 4) takes positions gi, gi+4, ...
    {
      if (t < 64) {
        const int dl = t & 15, gi = t >> 4;
        float acc = 0.f;
        // positions tt = gi + 4k (k < 32) from the V slice, then the new
        // token (tt = 128, gi == 0 only): the same serial order as a loop
        // over tt, unrolled so every LDS load issues ahead of the FMA chain
        float pk[CTX / 4];
        uint32_t vk[CTX / 4];
        const float* pp = s_p + gi;
        const bf16* vp = s_vt + gi * 16 + dl;
#pragma unroll
        for (int k = 0; k < CTX / 4; ++k) {
          pk[k] = pp[4 * k];
          vk[k] = vp[k * 64];
        }
#pragma unroll
        for (int k = 0; k < CTX / 4; ++k) asm volatile("" : "+v"(pk[k]), "+v"(vk[k]));
#pragma unroll
        for (int k = 0; k < CTX / 4; ++k) acc += pk[k] * bf2f(vk[k]);
        if (gi == 0) acc += s_p[CTX] * s_v[js * 16 + dl];
        s_o[gi * 16 + dl] = acc;
      }
      __syncthreads();
      if (t < 16) {
        const float o = ((s_o[t] + s_o[16 + t]) + s_o[32 + t]) + s_o[48 + t];
        if (tag) s_ob[t] = f2bf(o);
        else p.attn[h * HD + js * 16 + t] = f2bf(o);
      }
    }
    __syncthreads();
    if (tag && t < 6 * NXCD) {
      // word k (dims 3k..3k+2 of the slice, k = 5: dim 15 only) into replica x
      const int x = t / 6, k = t - 6 * x;
      unsigned long long q = (unsigned long long)tag << 48 | s_ob[3 * k];
      if (k < 5) q |= (unsigned long long)s_ob[3 * k + 1] << 16 | (unsigned long long)s_ob[3 * k + 2] << 32;
      ll_store(p.attn_ll + x * ATTN_LLQ + (h * (HD / 16) + js) * 6 + k, q);
    }
  }
}

// B: q/k RMSNorm, RoPE, KV write, attention over the 128 cached positions
// plus the new one, as 256 (q head, 16-dim slice) work items.
// K tile and V slice of one kv head staged in LDS by direct global->LDS
// 16-byte loads (gfx950 global_load_lds_dwordx4: no VGPRs, each wave's 64
// lanes fill 1 KiB of LDS contiguously). K is chunk-major, slot c * CTX + pos
// (uint4 c of position pos), so the score loop's per-position reads are bank-
// conflict free; the V slice is row-major [CTX][16] bf16.
// Item u (WG u on the 256-WG launch) on XCD x = u % 8, slot s = u / 8: kv
// group g = x / 2 (one group per XCD pair, so each group's K/V is missed by 2
// XCD L2s instead of 8), q head h = 8 g + (x % 2) * 4 + s / 8, output dims
// [16 js, 16 js + 16) with js = s % 8. Other grids loop over the items.
__device__ void phase_attn(const Params& p, int l, float* smem, float* s_red, bf16* s_kv, unsigned tag) {
  // t is laundered through an empty asm so the address arithmetic derived
  // from it is not hoisted out of the layer loop (it would stay live across
  // every other phase and push the kernel into VGPR spills); so is the WG
  // index, for the item mapping (SGPRs).
  int t = threadIdx.x;
  asm volatile("" : "+v"(t));
  int w = blockIdx.x;
  asm volatile("" : "+s"(w));
  for (int u = w; u < QH * (HD / 16); u += gridDim.x) {
    const int x = u % NXCD, s = u / NXCD;
    const int g = x >> 1, i = (x & 1) * 4 + (s >> 3), js = s & 7;
    attn_slice(p, l, g * (QH / KVH) + i, js, i == 0 && js == 0, t, smem, s_red, s_kv, tag);
  }
}

// C-local split of row_dot<QD> (plan 28): the wave's wo row chunks
// c = lane + 64 j (CH = 512, no tail) are loaded into registers before the
// tagged attn poll, then dotted in the same j order as row_dot<QD>.
constexpr int C_PER = QD / 8 / 64;
static_assert((QD / 8) % 64 == 0, "wo row: whole chunks per lane");
__device__ __forceinline__ void row_load_wo(const Params& p, int l, int r, int lane, uint4 (&v)[C_PER]) {
  const uint4* wp = reinterpret_cast<const uint4*>(p.wo + ((size_t)l * H + r) * QD);
#pragma unroll
  for (int j = 0; j < C_PER; ++j) v[j] = wp[lane + 64 * j];
}
__device__ __forceinline__ float row_dot_wo(const uint4 (&v)[C_PER], const float* act, int lane) {
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < C_PER; ++j) acc = dot8(v[j], act + (lane + 64 * j) * 8, acc);
  return acc;
}
// C: O-proj GEMV + residual. Each wave owns its output rows of x.
__device__ void phase_oproj(const Params& p, int l, const bf16* xr, float* s_act, unsigned tag,
                            unsigned* s_xw) {
  const int lane = threadIdx.x & 63;
  const int gw = __builtin_amdgcn_readfirstlane(blockIdx.x * NWAVES + (threadIdx.x >> 6));  // wave-uniform (SGPR: no VGPR spill)
  const int tw = gridDim.x * NWAVES;
  uint4 wv[C_PER];
  if (tag) {
    static_assert(256 * NWAVES == H, "tagged C: exactly one output row per wave");
    // wo row of the wave's output row, issued before the poll (its
    // vmcnt waits cover these loads too; they are needed before the dot).
    const int r0 = __builtin_amdgcn_readfirstlane(gw);  // wave-uniform
    row_load_wo(p, l, r0 < H ? r0 : H - 1, lane, wv);
    // Tagged handoff from B: thread t polls words 2t, 2t+1 (and 1024 + 2t,
    // 1024 + 2t + 1 for t < 256) of its XCD's replica; word q = 6 slice + k
    // holds dims 16 slice + 3k .. + 2 (k = 5: one dim).
    static_assert(ATTN_LLQ == 2 * NTHREADS + 2 * 256, "attn_ll poll layout");
    int t = threadIdx.x;
    asm volatile("" : "+v"(t));
    const unsigned* src = reinterpret_cast<const unsigned*>(p.attn_ll + (blockIdx.x % NXCD) * ATTN_LLQ) + 4 * t;
    const bool two = __builtin_amdgcn_readfirstlane(t >> 6) < 4;  // waves 0..3
    v4u a, b;
    MkSpin dl;
    for (;;) {
      if (two) ll_load2(a, b, src, src + 4 * NTHREADS);
      else ll_load1(a, src);
      if (ll_cur(a, tag) && (!two || ll_cur(b, tag))) break;
      __builtin_amdgcn_s_sleep(1);
      if (dl.expired()) __builtin_amdgcn_endpgm();
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (w >= 2 && !two) break;
      const v4u& r = w < 2 ? a : b;
      const unsigned lo = (w & 1) ? r.z : r.x, hi = (w & 1) ? r.w : r.y;
      const int q = (w < 2 ? 0 : 2 * NTHREADS) + 2 * t + (w & 1);
      const int sl = q / 6, k = q - 6 * sl, d = 16 * sl + 3 * k;
      s_act[d] = bf2f(lo & 0xffffu);
      if (k < 5) {
        s_act[d + 1] = bf2f(lo >> 16);
        s_act[d + 2] = bf2f(hi & 0xffffu);
      }
    }
    __syncthreads();
    MK_TL_MARK(p, 6 * l + 2, 0);
  } else {
    for (int i = threadIdx.x; i < QD; i += NTHREADS) s_act[i] = bf2f(p.attn[i]);
    __syncthreads();
    row_load_wo(p, l, gw < H ? gw : H - 1, lane, wv);
  }
  for (int r = gw; r < H; r += tw) {
    if (r != gw) row_load_wo(p, l, r, lane, wv);
    const float acc = attn_wave_sum(row_dot_wo(wv, s_act, lane));
    if (lane == 0) {
      const bf16 xb = f2bf(bf2f(xr[r]) + rbf(acc));
      p.x[r] = xb;
      if (tag) s_xw[threadIdx.x >> 6] = xb;  // tagged C -> D: one row per wave
    }
  }
}

// D: RMSNorm(ln2) into LDS (kept for phase E) + FP32 router GEMV (128 rows).
__device__ void phase_router(const Params& p, int l, float* s_xn2, float* s_red) {
  block_rms(p.x, p.ln2 + (size_t)l * H, s_xn2, s_red);
  const int lane = threadIdx.x & 63;
  const int gw = blockIdx.x * NWAVES + (threadIdx.x >> 6);
  const int tw = gridDim.x * NWAVES;
  for (int r = gw; r < NE; r += tw) {
    const float acc = wave_sum(row_dot<H>(p.wrt + ((size_t)l * NE + r) * H, s_xn2, lane));
    if (lane == 0) p.router[r] = acc;
  }
}

// D, group form (group_router()): every group of G/8 WGs computes all 128
// logits, NE/(G/8) rows per WG (4 on the 256-WG launch): member j = b % (G/8)
// owns rows [j*rpw, (j+1)*rpw). Its rows and ln2[l] were DMA'd into s_pf by
// prefetch_router during C's split barrier: s_pf[0, H) = ln2, then row i at
// s_pf + H + i*H. Same row_dot lane order and wave_sum as phase_router, so
// every group gets the same bits. Lane 0 publishes into the group's slot of
// p.router (group*NE + r) with a relaxed agent store (sc1); group_sync closes.
// Thread and WG indices are laundered through empty asm (as in phase_attn) so
// the address arithmetic is not hoisted out of the layer loop.
__device__ __forceinline__ void prefetch_router(const Params& p, int l, bf16* s_pf, int first_wave) {
  int t = threadIdx.x, b = blockIdx.x;
  asm volatile("" : "+v"(t));
  asm volatile("" : "+s"(b));
  const int lane = t & 63;
  const int wave = __builtin_amdgcn_readfirstlane(t >> 6);
  const int members = group_members();
  const int rpw = NE / members;
  const int r0 = (b % members) * rpw;
  static_assert((1 + ROUTER_PF_ROWS) * H <= PF_LDS_ELEMS, "router prefetch fits s_pf");
  const int nch = (1 + rpw) * (H / 512);  // 1 KiB chunks: ln2, then the rows
  for (int k = wave - first_wave; k < nch; k += NWAVES - first_wave) {
    const int row = (k >> 2) - 1, q = k & 3;
    const bf16* src = (row < 0 ? p.ln2 + (size_t)l * H : p.wrt + ((size_t)l * NE + r0 + row) * H) + q * 512 + lane * 8;
    __builtin_amdgcn_global_load_lds((gptr_t)src, (lptr_t)(s_pf + k * 512), 16, 0, 0);
  }
}
__device__ void phase_router_group(const Params& p, float* s_xn2, float* s_red, const bf16* s_pf,
                                   const float* s_x, unsigned tag) {
  if (s_x) block_rms_lds(s_x, s_pf, s_xn2, s_red);  // tagged C -> D: x polled into LDS
  else block_rms(p.x, s_pf, s_xn2, s_red);
  int t = threadIdx.x, b = blockIdx.x;
  asm volatile("" : "+v"(t));
  asm volatile("" : "+s"(b));
  const int lane = t & 63, wave = t >> 6;
  const int members = group_members();
  const int rpw = NE / members;
  const int r0 = (b % members) * rpw;
  float* slot = p.router + (b / members) * NE;
  for (int i = wave; i < rpw; i += NWAVES) {
    const float acc = wave_sum(row_dot<H>(s_pf + H + i * H, s_xn2, lane));
    if (lane == 0) {
      const int r = r0 + i;
      if (tag)  // tagged D -> E: {fp32 logit | tag << 48}, word 2 (r & 63) + (r >> 6) of the group's slot
        ll_store(p.router_ll + (b / members) * NE + 2 * (r & 63) + (r >> 6),
                 (unsigned long long)tag << 48 | __float_as_uint(acc));
      else
        __hip_atomic_store(slot + r, acc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}
// Router logit i as phase E reads it: this WG's group slot (sc1 load) in the
// group form, else the single slot written before the D -> E grid barrier.
__device__ __forceinline__ float router_logit(const Params& p, int i) {
  const int slot = group_router() ? (int)(blockIdx.x / group_members()) * NE : 0;
  return __hip_atomic_load(p.router + slot + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// The pair E's top-8 reads per wave: a = logit lane, b = logit lane + 64.
// The only interface between D's logits and E (plan 24 keeps it).
// tag != 0 (tagged D -> E, group form on the 256-WG launch): wave 0 polls its
// group's slot of p.router_ll, one 16-byte agent-scope load per lane = words
// 2 lane, 2 lane + 1 = logits lane, lane + 64, until both carry the tag, and
// stages them in s_rl[0, NE); a workgroup barrier hands them to every wave
// (one poller per WG on each line, as the x replicas). Else router_logit.
__device__ __forceinline__ void router_pair(const Params& p, unsigned tag, float* s_rl, float& a, float& b) {
  const int lane = threadIdx.x & 63;
  if (tag) {
    static_assert(NE == 128, "router_ll layout: 2 logits per lane");
    if (__builtin_amdgcn_readfirstlane(threadIdx.x >> 6) == 0) {
      const unsigned* src =
          reinterpret_cast<const unsigned*>(p.router_ll + (blockIdx.x / group_members()) * NE) + 4 * lane;
      v4u v;
      MkSpin dl;
      for (;;) {
        ll_load1(v, src);
        if (ll_cur(v, tag)) break;
        __builtin_amdgcn_s_sleep(1);
        if (dl.expired()) __builtin_amdgcn_endpgm();
      }
      s_rl[lane] = __uint_as_float(v.x);
      s_rl[lane + 64] = __uint_as_float(v.z);
    }
    __syncthreads();
    a = s_rl[lane];
    b = s_rl[lane + 64];
  } else {
    a = router_logit(p, lane);
    b = router_logit(p, lane + 64);
  }
}

// E-local wave reductions without LDS (copies of plan 19's attn_wave_sum:
// the same xor butterfly as wave_sum, partners lane^32, ^16, ^8, ^4, ^2, ^1,
// each step v = v + partner, the partner brought by v_permlane32_swap /
// v_permlane16_swap and DPP instead of ds_bpermute; IEEE add is commutative,
// so every lane gets wave_sum's bits). Whole wave active at every call site.
#define E_DPP(v, c) \
  __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), c, 0xf, 0xf, false))
__device__ __forceinline__ float e_wave_sum(float v) {
  auto r = __builtin_amdgcn_permlane32_swap(__float_as_uint(v), __float_as_uint(v), false, false);
  v = __uint_as_float(r[0]) + __uint_as_float(r[1]);
  r = __builtin_amdgcn_permlane16_swap(__float_as_uint(v), __float_as_uint(v), false, false);
  v = __uint_as_float(r[0]) + __uint_as_float(r[1]);
  v += E_DPP(v, 0x128);               // row_ror:8 (lane ^ 8 within a row)
  v += E_DPP(E_DPP(v, 0x141), 0x1B);  // row_half_mirror, quad_perm [3,2,1,0] (lane ^ 4)
  v += E_DPP(v, 0x4E);                // quad_perm [2,3,0,1] (lane ^ 2)
  v += E_DPP(v, 0xB1);                // quad_perm [1,0,3,2] (lane ^ 1)
  return v;
}
// E-local wave max (copy of e_wave_sum with v_max_f32 in place of the add):
// every lane gets the maximum.
__device__ __forceinline__ float e_wave_max(float v) {
  auto r = __builtin_amdgcn_permlane32_swap(__float_as_uint(v), __float_as_uint(v), false, false);
  v = fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
  r = __builtin_amdgcn_permlane16_swap(__float_as_uint(v), __float_as_uint(v), false, false);
  v = fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
  v = fmaxf(v, E_DPP(v, 0x128));
  v = fmaxf(v, E_DPP(E_DPP(v, 0x141), 0x1B));
  v = fmaxf(v, E_DPP(v, 0x4E));
  v = fmaxf(v, E_DPP(v, 0xB1));
  return v;
}
// One argmax pick of the top-8, in registers (no LDS): logit lane is a, logit
// lane + 64 is b; ta / tb mark logits already picked. Picks the highest value,
// then the lowest index (the former rank order; +-0 compare equal), returns its
// index (wave-uniform) and its own bits in val, and marks it taken. Taken
// logits only compare as -inf, so a real -inf still ranks by index.
__device__ __forceinline__ int pick_E(float a, float b, bool& ta, bool& tb, float& val, int lane) {
  const float m = e_wave_max(fmaxf(ta ? -INFINITY : a, tb ? -INFINITY : b));
  const unsigned long long A = __builtin_amdgcn_ballot_w64(!ta && a == m);
  const unsigned long long B = __builtin_amdgcn_ballot_w64(!tb && b == m);
  const int ia = (int)__builtin_ctzll(A | (1ull << 63)), ib = (int)__builtin_ctzll(B | (1ull << 63));
  const int idx = A ? ia : 64 + ib;
  const float va = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(a), ia));
  const float vb = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(b), ib));
  val = A ? va : vb;
  ta = ta || (lane == idx);
  tb = tb || (lane + 64 == idx);
  return idx;
}
// Lane s < 8 holds pick s (til, tvl). Every wave stores s_topi and the final
// softmax s_topp (identical bits in every wave): m = v[0]; e[s] = expf(v[s] - m);
// sum in s order; e[s] / sum -- the same ops in the same order as before.
__device__ __forceinline__ void topk_store_E(float tvl, int til, int* s_topi, float* s_topp, int lane) {
  float tv[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) tv[s] = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(tvl), s));
  const float m = tv[0];
  float sum = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; ++s) sum += expf(tv[s] - m);
  if (lane < TOPK) {
    // Opaque copy of the lane: keeps the compiler from hoisting the two LDS
    // addresses to kernel entry (they spilled to scratch on the head).
    int ls = lane;
    asm volatile("" : "+v"(ls));
    s_topi[ls] = til;
    s_topp[ls] = expf(tvl - m) / sum;
  }
}
// Gate and up rows of one unit, chunks lane + 64 j (j < 4): row_dot<H>'s loads.
struct GateUpE {
  uint4 g[H / 512], u[H / 512];
};
__device__ __forceinline__ void unit_load_E(const Params& p, int l, int e, int i, int lane, GateUpE& w) {
  const size_t off = (((size_t)l * NE + e) * INTER + i) * H;
  const uint4* gp = reinterpret_cast<const uint4*>(p.wg + off);
  const uint4* up = reinterpret_cast<const uint4*>(p.wu + off);
#pragma unroll
  for (int j = 0; j < H / 512; ++j) w.g[j] = gp[lane + 64 * j];
#pragma unroll
  for (int j = 0; j < H / 512; ++j) w.u[j] = up[lane + 64 * j];
}
// row_dot<H>'s FMAs on loaded chunks: dot8 in j order.
__device__ __forceinline__ float unit_dot_E(const uint4* v, const float* act, int lane) {
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < H / 512; ++j) acc = dot8(v[j], act + (lane + 64 * j) * 8, acc);
  return acc;
}
__device__ __forceinline__ void unit_out_E(const Params& p, float gp, float up, int u, int j, int lane,
                                           unsigned tag, unsigned long long& q) {
  const float gs = e_wave_sum(gp), us = e_wave_sum(up);
  if (lane == 0) {
    const float gb = rbf(gs), ub = rbf(us);
    const float act = rbf(gb / (1.0f + expf(-gb)));
    if (tag) q |= (unsigned long long)f2bf(act * ub) << (16 * j);
    else p.hbuf[u] = f2bf(act * ub);
  }
}

// E: top-8 + softmax (redundant per WG and per wave, kept in LDS for F), then
// gate/up GEMV for the 8 experts: unit (s, i) computes gate and up row i of
// expert s.
//
// Top-8 in registers, in every wave (no LDS, no workgroup barrier before the
// weight loads): 8 argmax picks (pick_E), order "higher value, then lower
// index" as before, on the logits router_pair hands every wave. Wave gw owns
// units u_k = gw + tw k; on the 256-WG launch
// (tw = 2048, 3 units, slots s_0 <= s_1 <= s_2) unit k's gate+up loads are
// issued as soon as pick s_k is known and overlap the remaining picks. Every
// wave writes the same s_topi / final s_topp bits; F reads them in the same
// wave after these stores (in-wave LDS order), the previous layer's F readers
// are ordered by the F -> A barrier.
__device__ void phase_gateup(const Params& p, int l, const float* s_xn2, int* s_topi, float* s_topp,
                             unsigned tag, unsigned rtag, float* s_rl) {
  const int lane = threadIdx.x & 63;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  const int gw = blockIdx.x * NWAVES + wave;
  const int tw = gridDim.x * NWAVES;
  float a, b;
  router_pair(p, rtag, s_rl, a, b);  // plan 25: tagged router_ll via s_rl (every wave, after its barrier)
  if (rtag) MK_TL_MARK(p, 6 * l + 4, 0);
  bool ta = false, tb = false;
  float tvl = 0.f;
  int til = 0;
  int s = 0, e = 0;
  unsigned long long q = (unsigned long long)tag << 48;  // tagged: hbuf[gw + 2048 j] at bits 16 j
  if (3 * tw == TOPK * INTER) {
    GateUpE w[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int u = gw + tw * k;
      const int sk = u / INTER;
      while (s <= sk) {
        float v;
        e = pick_E(a, b, ta, tb, v, lane);
        if (lane == s) { tvl = v; til = e; }
        ++s;
      }
      unit_load_E(p, l, e, u - sk * INTER, lane, w[k]);
    }
    while (s < TOPK) {
      float v;
      e = pick_E(a, b, ta, tb, v, lane);
      if (lane == s) { tvl = v; til = e; }
      ++s;
    }
    topk_store_E(tvl, til, s_topi, s_topp, lane);
#pragma unroll
    for (int k = 0; k < 3; ++k)
      unit_out_E(p, unit_dot_E(w[k].g, s_xn2, lane), unit_dot_E(w[k].u, s_xn2, lane), gw + tw * k, k, lane,
                 tag, q);
  } else {
    for (; s < TOPK; ++s) {
      float v;
      e = pick_E(a, b, ta, tb, v, lane);
      if (lane == s) { tvl = v; til = e; }
    }
    topk_store_E(tvl, til, s_topi, s_topp, lane);
    int j = 0;
    for (int u = gw; u < TOPK * INTER; u += tw, ++j) {
      const int su = u / INTER;
      const int eu = __builtin_amdgcn_readlane(til, su);
      GateUpE w;
      unit_load_E(p, l, eu, u - su * INTER, lane, w);
      unit_out_E(p, unit_dot_E(w.g, s_xn2, lane), unit_dot_E(w.u, s_xn2, lane), u, j, lane, tag, q);
    }
  }
  if (tag) {
    // tw == 2048 on the 256-WG launch: j = 0..2. Lane 0's word to replica `lane`.
    q = __shfl(q, 0, 64);
    if (lane < NXCD) ll_store(p.hbuf_ll + lane * HBUF_LLQ + gw, q);
  }
}

// F: down GEMV for the 8 experts, fp32 prob-weighted accumulation in top-k
// order, then x = bf16(x + bf16(acc)). Each wave owns its output rows.
// One memory round: the hbuf staging loads, all 8 experts' weight chunks for
// the wave's first row and x[r] are issued before any wait. The second weight
// chunk (CH = 96 is not a multiple of 64) is loaded unconditionally from a
// clamped in-row address and discarded by a select, so no exec branch keeps
// the loads apart. Same arithmetic as row_dot<INTER> + wave_sum: bitwise equal.
constexpr int F_CH = INTER / 8;  // 96 16-byte chunks per row
struct DownRowF {
  uint4 w0[TOPK], w1[TOPK];
  uint32_t xo;
};
__device__ __forceinline__ void row_load_F(const Params& p, int l, int r, int lane, const int* s_topi,
                                           DownRowF& d) {
  const int c1 = lane < F_CH - 64 ? lane + 64 : lane + 32;  // lanes >= 32: valid dummy chunk
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    // expert id and row are wave-uniform: scalar base address, per-lane offset only
    const int e = __builtin_amdgcn_readfirstlane(s_topi[s]);
    const uint4* wp = reinterpret_cast<const uint4*>(p.wd + (((size_t)l * NE + e) * H + r) * INTER);
    d.w0[s] = wp[lane];
    d.w1[s] = wp[c1];
  }
  d.xo = p.x[r];
}
// Per-lane partial of row_dot<INTER>: dot8(chunk lane), then dot8(chunk lane+64) for lane < 32.
__device__ __forceinline__ float row_dot_F(const DownRowF& d, int s, const float* act, int lane) {
  const int c1 = lane < F_CH - 64 ? lane + 64 : lane + 32;
  const float a = dot8(d.w0[s], act + lane * 8, 0.f);
  const float b = dot8(d.w1[s], act + c1 * 8, a);
  return lane < F_CH - 64 ? b : a;
}
// phase_down-local reduce-scatter of the 8 per-expert wave sums without LDS:
// the same xor butterfly as wave_sum (partners lane^32, ^16, ^8, ^4, ^2, ^1,
// each step v = v + partner; IEEE add is commutative, so the bits match
// __shfl_xor lane by lane), but the 8 values are folded while they shrink:
// permlane32_swap pairs experts (0,1) (2,3) (4,5) (6,7) into 4 registers,
// permlane16_swap pairs those into 2, a lane-bit-3 select + DPP row_ror:8 into
// 1, then attn_x4/x2/x1. Expert s ends in every lane of the 8-lane group
// down_lane(s) (bit5 = s&1, bit4 = s>>1&1, bit3 = s>>2). Whole wave active.
__device__ __forceinline__ float down_swap32_add(float a, float b) {
  const auto r = __builtin_amdgcn_permlane32_swap(__float_as_uint(a), __float_as_uint(b), false, false);
  return __uint_as_float(r[0]) + __uint_as_float(r[1]);
}
__device__ __forceinline__ float down_swap16_add(float a, float b) {
  const auto r = __builtin_amdgcn_permlane16_swap(__float_as_uint(a), __float_as_uint(b), false, false);
  return __uint_as_float(r[0]) + __uint_as_float(r[1]);
}
__host__ __device__ constexpr int down_lane(int s) { return ((s & 1) << 5) | (((s >> 1) & 1) << 4) | ((s >> 2) << 3); }
__device__ __forceinline__ void down_wave_sum8(float (&part)[TOPK], int lane) {
  static_assert(TOPK == 8, "down_wave_sum8 folds exactly 8 experts");
  const float v01 = down_swap32_add(part[0], part[1]);
  const float v23 = down_swap32_add(part[2], part[3]);
  const float v45 = down_swap32_add(part[4], part[5]);
  const float v67 = down_swap32_add(part[6], part[7]);
  const float x = down_swap16_add(v01, v23);  // rows: e0 e2 e1 e3
  const float y = down_swap16_add(v45, v67);  // rows: e4 e6 e5 e7
  const bool hi = (lane & 8) != 0;
  const float t = hi ? y : x, u = hi ? x : y;
  float v = t + attn_x8(u);
  v += attn_x4(v);
  v += attn_x2(v);
  v += attn_x1(v);
#pragma unroll
  for (int s = 0; s < TOPK; ++s) part[s] = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), down_lane(s)));
}
__device__ void phase_down(const Params& p, int l, float* s_h, const int* s_topi, const float* s_topp,
                           unsigned tag, unsigned* s_xw) {
  constexpr int HV = TOPK * INTER / 4;  // hbuf as uint2 (4 bf16)
  constexpr int HPER = HV / NTHREADS;
  static_assert(HV % NTHREADS == 0, "hbuf staging");
  const int lane = threadIdx.x & 63;
  const int gw = blockIdx.x * NWAVES + (threadIdx.x >> 6);
  const int tw = gridDim.x * NWAVES;
  DownRowF d;
  const int r0 = __builtin_amdgcn_readfirstlane(gw);  // wave-uniform
  if (tag) {
    // Tagged handoff from E: the weight loads first (they overlap the wait),
    // then poll words 2t, 2t+1, 1024 + 2t, 1024 + 2t + 1 of this XCD's
    // replica; word q holds hbuf[q + 2048 j], j < 3.
    static_assert(HBUF_LLQ == 4 * NTHREADS, "hbuf_ll poll layout");
    row_load_F(p, l, r0 < H ? r0 : H - 1, lane, s_topi, d);
    int t = threadIdx.x;
    asm volatile("" : "+v"(t));
    const unsigned* src = reinterpret_cast<const unsigned*>(p.hbuf_ll + (blockIdx.x % NXCD) * HBUF_LLQ) + 4 * t;
    v4u a, b;
    MkSpin dl;
    for (;;) {
      ll_load2(a, b, src, src + 4 * NTHREADS);
      if (ll_cur(a, tag) && ll_cur(b, tag)) break;
      __builtin_amdgcn_s_sleep(1);
      if (dl.expired()) __builtin_amdgcn_endpgm();
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const v4u& r = w < 2 ? a : b;
      const unsigned lo = (w & 1) ? r.z : r.x, hi = (w & 1) ? r.w : r.y;
      const int q = (w < 2 ? 0 : 2 * NTHREADS) + 2 * t + (w & 1);
      s_h[q] = bf2f(lo & 0xffffu);
      s_h[q + HBUF_LLQ] = bf2f(lo >> 16);
      s_h[q + 2 * HBUF_LLQ] = bf2f(hi & 0xffffu);
    }
    __syncthreads();
    MK_TL_MARK(p, 6 * l + 5, 0);
  } else {
    const uint2* hp = reinterpret_cast<const uint2*>(p.hbuf);
    uint2 hv[HPER];
#pragma unroll
    for (int k = 0; k < HPER; ++k) hv[k] = hp[threadIdx.x + k * NTHREADS];
    row_load_F(p, l, r0 < H ? r0 : H - 1, lane, s_topi, d);  // clamped: no branch between loads and waits
#pragma unroll
    for (int k = 0; k < HPER; ++k) {
      const uint2 h = hv[k];
      *reinterpret_cast<float4*>(s_h + 4 * (threadIdx.x + k * NTHREADS)) =
          make_float4(bf2f(h.x & 0xffffu), bf2f(h.x >> 16), bf2f(h.y & 0xffffu), bf2f(h.y >> 16));
    }
    __syncthreads();
  }
  if (r0 < H) {
    float part[TOPK];
#pragma unroll
    for (int s = 0; s < TOPK; ++s) part[s] = row_dot_F(d, s, s_h + s * INTER, lane);
    // 8 wave sums (same pairs and order as wave_sum), register-only
    down_wave_sum8(part, lane);
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
      const float y = rbf(part[s]);
      acc = __fadd_rn(acc, __fmul_rn(y, s_topp[s]));
    }
    if (lane == 0) {
      const bf16 xb = f2bf(bf2f(d.xo) + rbf(acc));
      p.x[r0] = xb;
      if (tag) s_xw[threadIdx.x >> 6] = xb;  // tagged F -> A: one row per wave
    }
  }
  // Rows beyond the first wave pass: only when the grid has fewer than H waves
  // (never on the 256-WG launch). Same arithmetic, row at a time.
  for (int r = r0 + tw; r < H; r += tw) {
    float part[TOPK];
#pragma unroll
    for (int s = 0; s < TOPK; ++s)
      part[s] = row_dot<INTER>(p.wd + (((size_t)l * NE + s_topi[s]) * H + r) * INTER, s_h + s * INTER, lane);
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
      const float y = rbf(wave_sum(part[s]));
      acc = __fadd_rn(acc, __fmul_rn(y, s_topp[s]));
    }
    if (lane == 0) p.x[r] = f2bf(bf2f(p.x[r]) + rbf(acc));
  }
}

// Final: RMSNorm(fnorm) + lm_head GEMV + argmax.
// Wave gw owns rows gw + tw k, k < nr (74 or 75 on the 256-WG launch). The
// row loads run LMH_DEPTH rows ahead of the reduction (register ring, one
// 4 KiB row = 4 x uint4 per lane per slot): row k + LMH_DEPTH is issued as
// soon as row k's dot is done, before its wave sum, logit store and compare.
// The first LMH_DEPTH rows are issued before x is known (they overlap the
// tagged F -> lm_head poll, or block_rms). Same arithmetic as
// wave_sum(row_dot<H>(row, s_act)): dot8 over chunks lane + 64 j, j = 0..3 in
// order (activations held in registers), then attn_wave_sum (wave_sum's xor
// pairs, bitwise equal; plan 19).
// xtag != 0: tagged F -> lm_head; x is polled from p.xf_ll into s_act (the
// last layer's F published it with this tag) instead of read from p.x after
// a grid barrier.
#ifndef LMH_DEPTH
#define LMH_DEPTH 2
#endif
__device__ __forceinline__ void lmh_load(uint4 (&w)[4], const uint4* rp) {
#pragma unroll
  for (int j = 0; j < 4; ++j) w[j] = rp[64 * j];
}
__device__ void phase_lmhead(const Params& p, float* s_act, float* s_red, int* s_redi, int* s_flag,
                             unsigned ep_next, unsigned xtag) {
  static_assert(H == 2048, "lm_head row = 4 x uint4 per lane");
  constexpr int D = LMH_DEPTH;
  // Indices laundered (as in phase_attn) so the row addresses are not
  // hoisted to kernel entry and kept live across the layer loop.
  int t = threadIdx.x, b = blockIdx.x;
  asm volatile("" : "+v"(t));
  asm volatile("" : "+s"(b));
  const int lane = t & 63, wave = t >> 6;
  const int gw = __builtin_amdgcn_readfirstlane(b * NWAVES + wave);
  const int tw = gridDim.x * NWAVES;
  const int nr = gw < VOCAB ? (VOCAB - gw + tw - 1) / tw : 0;  // wave-uniform
  const uint4* base = reinterpret_cast<const uint4*>(p.lm_head) + (size_t)gw * (H / 8) + lane;
  const size_t step = (size_t)tw * (H / 8);
  uint4 w[D][4];
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nr) lmh_load(w[d], base + d * step);
  if (xtag) {
    ll_x_poll(p.xf_ll, s_act, xtag);
    __syncthreads();
    MK_TL_MARK(p, 6 * (int)p.nlayers, 0);
    block_rms_lds(s_act, p.fnorm, s_act, s_red);  // in place: each thread reads and writes its own elements
  } else {
    block_rms(p.x, p.fnorm, s_act, s_red);
  }
  attn_f4 a0[4], a1[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a0[j] = *reinterpret_cast<const attn_f4*>(s_act + (lane + 64 * j) * 8);
    a1[j] = *reinterpret_cast<const attn_f4*>(s_act + (lane + 64 * j) * 8 + 4);
  }
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int k0 = 0; k0 < nr; k0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int k = k0 + d;
      if (k < nr) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const attn_u4 wu = {w[d][j].x, w[d][j].y, w[d][j].z, w[d][j].w};
          acc = attn_dot8r(wu, a0[j], a1[j], acc);
        }
        if (k + D < nr) lmh_load(w[d], base + (size_t)(k + D) * step);
        const int r = gw + k * tw;
        const float v = rbf(attn_wave_sum(acc));
        if (lane == 0) p.logits[r] = v;
        if (v > bv) { bv = v; bi = r; }  // rows ascend, so ties keep the lower index
      }
    }
  }
  __syncthreads();
  if (lane == 0) { s_red[wave] = bv; s_redi[wave] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float v = s_red[0]; int i = s_redi[0];
    for (int w = 1; w < NWAVES; ++w)
      if (s_red[w] > v || (s_red[w] == v && s_redi[w] < i)) { v = s_red[w]; i = s_redi[w]; }
    // Fence-free publish (group_sync's recipe, plan 13): the partial with
    // relaxed agent-scope stores (sc1), performed (vmcnt(0)) before the
    // relaxed counter RMW; the last WG reads them with agent-scope loads.
    // logits and next_token are consumed only after the kernel ends.
    __hip_atomic_store(&p.part_val[blockIdx.x], v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&p.part_idx[blockIdx.x], i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    const unsigned old = __hip_atomic_fetch_add(&p.bar[2], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    *s_flag = (old == gridDim.x - 1);
  }
  __syncthreads();
  if (*s_flag && wave == 0) {
    float v = -INFINITY; int i = 0x7fffffff;
    for (int b = lane; b < (int)gridDim.x; b += 64) {
      const float ov = __hip_atomic_load(&p.part_val[b], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      const int oi = __hip_atomic_load(&p.part_idx[b], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
      const float ov = __shfl_xor(v, o, 64);
      const int oi = __shfl_xor(i, o, 64);
      if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
    if (lane == 0) {
      *p.next_token = (int64_t)i;
      __hip_atomic_store(&p.bar[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      // tagged-handoff epoch of the next launch (every WG read this one at entry)
      __hip_atomic_store(&p.bar[BAR_EP], ep_next, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

// ---------------------------------------------------------------- placement
#define HW_REG_XCC_ID_GETREG ((3 << 11) | 20)  // HW_REG_XCC_ID, bits [3:0] = XCC
#ifdef MK_TEST_FORCE_MISMATCH
#define MK_EXPECT_XCD(b) (((b) + 1) % NXCD)  // negative control of the entry trap
#else
#define MK_EXPECT_XCD(b) ((b) % NXCD)
#endif
// Kernel entry, thread 0 of each WG, once per launch: trap (queue abort, a
// loud HIP error) when the grid breaks the barrier's arithmetic or, in the
// fast build, when this WG is not on XCD blockIdx % 8.
__device__ __forceinline__ void mk_entry_check() {
  if (threadIdx.x == 0) {
    const unsigned g = gridDim.x;
    bool bad = (g & (g - 1)) != 0 || (g & 63) != 0;
#ifndef MK_PLACEMENT_SAFE
    bad |= (__builtin_amdgcn_s_getreg(HW_REG_XCC_ID_GETREG) & 0xF) != MK_EXPECT_XCD(blockIdx.x);
#endif
    if (bad) __builtin_trap();
  }
}
#define MK_LDS_BYTES                                                              \
  ((TOPK * INTER + H + 2 * NWAVES + 2 * TOPK + 1) * 4 +                          \
   (PF_LDS_ELEMS > KV_LDS_ELEMS ? PF_LDS_ELEMS : KV_LDS_ELEMS) * 2)

// Build-time placement probe (submission.build() only, never in run()): same
// block size, launch bounds and the same LDS footprint as moe_step and
// moe_step_grid (build() compares them and raises on a difference), so
// the dispatcher places it the same way; writes each WG's XCC id.
extern "C" __global__ void __launch_bounds__(NTHREADS, 1) xcc_probe(int* out) {
  __shared__ int s_pad[MK_LDS_BYTES / 4];
  s_pad[threadIdx.x] = (int)threadIdx.x;
  __syncthreads();
  if (threadIdx.x == 0)
    out[blockIdx.x] = (int)(__builtin_amdgcn_s_getreg(HW_REG_XCC_ID_GETREG) & 0xF) + (s_pad[1] - 1);
}

// ---------------------------------------------------------------- kernel
// Two entry points of the same body: moe_step (D in group form) and
// moe_step_grid (D between two grid_syncs, for grids where group_router() is
// false). The host picks one by the same rule; one kernel per path keeps the
// unused path's registers out of the other's allocation.
template <bool GROUPED>
__device__ __forceinline__ void moe_step_body(const Params& p) {
  __shared__ __attribute__((aligned(16))) float s_act[TOPK * INTER];  // 24 KiB, reused per phase
  __shared__ __attribute__((aligned(16))) float s_xn2[H];             // 8 KiB, D -> E
  __shared__ float s_red[NWAVES];
  __shared__ int s_redi[NWAVES];
  __shared__ int s_topi[TOPK];
  __shared__ float s_topp[TOPK];
  __shared__ int s_flag;
  // 80 KiB: B's K/V tiles (s_kv, 64 KiB), the QKV weight prefetch (live
  // from F's arrival, or kernel entry, to the end of A) and the ln2 + router
  // rows prefetch (36 KiB at most; C's arrival to the end of D) share it; the
  // lifetimes are disjoint (separated by barriers).
  __shared__ __attribute__((aligned(16))) bf16 s_pf[PF_LDS_ELEMS > KV_LDS_ELEMS ? PF_LDS_ELEMS : KV_LDS_ELEMS];
  bf16* s_kv = s_pf;

  mk_entry_check();
  MK_TL_ENTRY(p);
  const int64_t token = *p.token;
  const bf16* emb = p.embed + (size_t)token * H;
  const int nl = (int)p.nlayers;
  // Tagged handoffs replace the A -> B, B -> C, C -> D, E -> F and F -> A
  // grid barriers on the 256-WG launch (every WG produces at each); else
  // grid_sync.
  const unsigned ep = __hip_atomic_load(&p.bar[BAR_EP], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  const bool ll = ll_on();
  constexpr bool grouped = GROUPED;
  if (nl > 0) prefetch_qkv(p, 0, s_pf, 0);
  bool x_lds = false;  // x of this layer already in s_act (tagged F -> A)
  unsigned lm_tag = 0;  // tagged F -> lm_head (x polled in phase_lmhead)
  for (int l = 0; l < nl; ++l) {
    const bf16* xr = (l == 0) ? emb : p.x;
    const unsigned tag = ll ? ll_tag(ep, l) : 0u;
    unsigned rtag = 0;  // tagged D -> E (router logits polled in E)
    phase_qkv(p, l, xr, s_act, s_red, s_pf, tag, x_lds);
    if (tag) {
      // A -> B tagged: B's DMA into s_pf (K/V) and its writes to s_act must
      // wait for this WG's A waves (the grid barrier's workgroup barrier).
      MK_TL_MARK(p, 6 * l + 0, 1);
      __syncthreads();
    } else {
      grid_sync(p.bar MK_TL_ARGS(p, 6 * l + 0));
    }
    phase_attn(p, l, s_act, s_red, s_kv, tag);
    if (tag) MK_TL_MARK(p, 6 * l + 1, 1);
    else grid_sync(p.bar MK_TL_ARGS(p, 6 * l + 1));
    phase_oproj(p, l, xr, s_act, tag, reinterpret_cast<unsigned*>(s_xn2));
    if constexpr (grouped) {
      if (tag) {
        // C -> D tagged: x rows (s_xw = s_xn2[0..8), free until D's
        // block_rms) published after this WG's C waves; waves 1..7 issue the
        // router prefetch into s_pf (unused since B), then every WG polls all
        // of x into s_act[0, H) (C's activation, dead after the barrier).
        __syncthreads();
        MK_TL_MARK(p, 6 * l + 2, 1);
        ll_x_publish(p.xc_ll, reinterpret_cast<const unsigned*>(s_xn2), tag);
        if (__builtin_amdgcn_readfirstlane(threadIdx.x >> 6) != 0) prefetch_router(p, l, s_pf, 1);
        ll_x_poll(p.xc_ll, s_act, tag);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // this wave's router DMA landed
        __syncthreads();
        MK_TL_MARK(p, 6 * l + 3, 0);
        phase_router_group(p, s_xn2, s_red, s_pf, s_act, tag);
        // D -> E tagged: the logits go through p.router_ll (polled in E's
        // router_pair). The workgroup barrier keeps D's LDS uses (s_act read
        // by block_rms_lds, s_pf rows) ahead of E's s_rl = s_pf[0, 2 NE) writes.
        MK_TL_MARK(p, 6 * l + 3, 1);
        __syncthreads();
        rtag = tag;
      } else {
      // C -> D: prefetch ln2[l] and this WG's router rows while waiting; D's
      // logits are exchanged inside the WG's group, closed by group_sync.
      const unsigned tgt = grid_arrive(p.bar MK_TL_ARGS(p, 6 * l + 2));
      if (__builtin_amdgcn_readfirstlane(threadIdx.x >> 6) != 0) prefetch_router(p, l, s_pf, 1);
      grid_wait(p.bar, tgt MK_TL_ARGS(p, 6 * l + 2));
      phase_router_group(p, s_xn2, s_red, s_pf, nullptr, 0u);
      group_sync(p.bar MK_TL_ARGS(p, 6 * l + 3));
      }
    } else {
      grid_sync(p.bar MK_TL_ARGS(p, 6 * l + 2));
      phase_router(p, l, s_xn2, s_red);
      grid_sync(p.bar MK_TL_ARGS(p, 6 * l + 3));
    }
    // s_rl in s_pf (free from D's closing barrier until the next prefetch,
    // which follows F's workgroup barrier): F's s_h = s_act writes may start
    // before a sibling wave has read the logits (no E-internal barrier).
    phase_gateup(p, l, s_xn2, s_topi, s_topp, tag, rtag, reinterpret_cast<float*>(s_pf));
    if (tag) MK_TL_MARK(p, 6 * l + 4, 1);
    else grid_sync(p.bar MK_TL_ARGS(p, 6 * l + 4));
    phase_down(p, l, s_act, s_topi, s_topp, tag, reinterpret_cast<unsigned*>(s_xn2));
    x_lds = false;
    if (tag && l + 1 < nl) {
      // F -> A tagged: x rows staged in s_xn2[0..8) (free after E) published
      // after this WG's F waves; waves 1..7 issue the next layer's QKV
      // prefetch into s_pf (unused since D), then every WG polls all of x
      // into s_act[0, H) (F's s_h, dead after the workgroup barrier).
      __syncthreads();
      MK_TL_MARK(p, 6 * l + 5, 1);
      ll_x_publish(p.xf_ll, reinterpret_cast<const unsigned*>(s_xn2), tag);
      if (__builtin_amdgcn_readfirstlane(threadIdx.x >> 6) != 0) prefetch_qkv(p, l + 1, s_pf, 1);
      ll_x_poll(p.xf_ll, s_act, tag);
      __syncthreads();
      MK_TL_MARK(p, 6 * l + 6, 0);
      x_lds = true;
    } else if (tag) {
      // F -> lm_head tagged (last layer): the same x publish as F -> A; the
      // poll is in phase_lmhead, after its first lm_head row loads. The
      // workgroup barrier orders this WG's F (s_h = s_act reads, s_xw
      // writes) before the publish and the poll's s_act writes.
      __syncthreads();
      MK_TL_MARK(p, 6 * l + 5, 1);
      ll_x_publish(p.xf_ll, reinterpret_cast<const unsigned*>(s_xn2), tag);
      lm_tag = tag;
    } else if (l + 1 < nl) {
      // F -> A of layer l+1: prefetch the next layer's QKV rows while waiting.
      const unsigned tgt = grid_arrive(p.bar MK_TL_ARGS(p, 6 * l + 5));
      if (__builtin_amdgcn_readfirstlane(threadIdx.x >> 6) != 0) prefetch_qkv(p, l + 1, s_pf, 1);
      grid_wait(p.bar, tgt MK_TL_ARGS(p, 6 * l + 5));
    } else {
      grid_sync(p.bar MK_TL_ARGS(p, 6 * l + 5));
    }
  }
  phase_lmhead(p, s_act, s_red, s_redi, &s_flag, (ep + (unsigned)nl) % 65535u, lm_tag);
  MK_TL_EXIT(p, 6 * nl);
}
extern "C" __global__ void __launch_bounds__(NTHREADS, 1) moe_step(Params p) { moe_step_body<true>(p); }
extern "C" __global__ void __launch_bounds__(NTHREADS, 1) moe_step_grid(Params p) { moe_step_body<false>(p); }
