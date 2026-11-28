// Blackwell tcgen05 GEMM engine for the megakernel (sm_100a / sm_103a).
//
// C[M, N] = A[M, K] (row-major) x W[N, K]^T, bf16 in, fp32 accumulate in
// tensor memory (TMEM). One CTA = 256 threads (8 warps) computes one
// 128 x BN tile (or split-K item) at a time (gemm_tma):
//   - warp 0 lane 0 loads 128x64 (A) and BNx64 (W) k-slices with TMA
//     (cp.async.bulk.tensor, 128B swizzle, UMMA K-major layout) into a
//     STAGES-deep ring of full/empty mbarriers;
//   - warp 1 lane 0 issues tcgen05.mma (M=128, N=BN, K=16) on each full stage
//     and tcgen05.commit's it to the stage's empty barrier (and, after the
//     last k-step, to the tile's done barrier);
//   - all warps then read the accumulator with tcgen05.ld (warp w: TMEM lanes
//     32*(w%4).., column half w/4) into shared memory and run the caller's
//     epilogue epi(row, col, v[8]) over it with coalesced accesses.
// TMEM (256 columns) is allocated once per CTA by tc_init() and freed by
// tc_finish(). Barrier parities persist across calls in shared memory.
#pragma once
#include <cuda.h>
#include <stdint.h>

namespace tc {

constexpr int BM = 128, BK = 64;
// Thread-block cluster size along M (TMA multicast of the W tile to the CL
// CTAs that share it; 1 = no clusters). The launch must use the same size.
#ifndef TC_CLUSTER
#define TC_CLUSTER 1
#endif
constexpr int CL = TC_CLUSTER;
constexpr int TMEM_COLS = 512;
constexpr int MAX_STAGES = 8;

__shared__ uint32_t s_tmem;  // TMEM base address from tcgen05.alloc
__shared__ int s_last;      // split-K: this CTA reduces the tile
// gemm_tma state: full / empty rings, the per-tile done barrier
__shared__ __align__(8) uint64_t s_full[MAX_STAGES];
__shared__ __align__(8) uint64_t s_empty[MAX_STAGES];
__shared__ __align__(8) uint64_t s_done;
__shared__ uint32_t s_tcm;   // bit s = parity of fills (== consumes) of stage s
__shared__ uint32_t s_dph;   // completions of s_done so far (parity)
// fc2 split-K exchange: bulk-copy (cp.async.bulk) completion barrier + parity
__shared__ __align__(8) uint64_t s_bulk;
__shared__ uint32_t s_bph;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P;\n"
      "TC_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n"
      "@!P bra TC_WAIT_%=;\n}\n" ::"r"(smem_u32(b)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void fence_before_sync() { asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void fence_after_sync() { asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

// Shared-memory matrix descriptor (tcgen05 format), K-major, 128B swizzle:
// rows of 128 bytes (64 bf16 of K), 8-row atoms of 1024 B (SBO), 16-byte chunk
// c of row r stored at chunk c ^ (r % 8). Atoms must be 1024-byte aligned; a
// K step of 16 elements inside the atom advances the start address by 32 B.
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)1 << 16;             // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;   // SBO: 8-row atom stride
  d |= (uint64_t)1 << 46;             // descriptor version (sm_100)
  d |= (uint64_t)2 << 61;             // SWIZZLE_128B
  return d;
}
// Instruction descriptor, kind::f16: D = f32, A = B = bf16, both K-major.
template <int M, int N>
__device__ __forceinline__ constexpr uint32_t make_idesc() {
  return (1u << 4) | (1u << 7) | (1u << 10) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
__device__ __forceinline__ void mma(uint32_t tmem_d, uint64_t da, uint64_t db, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(tmem_d),
      "l"(da), "l"(db), "r"(idesc), "r"(acc));
}
__device__ __forceinline__ void commit(uint64_t* b) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n" ::"r"(smem_u32(b))
               : "memory");
}
// commit to the barrier at the same smem offset in every CTA of the cluster
__device__ __forceinline__ void commit_mc(uint64_t* b) {
  const uint16_t mask = (1u << CL) - 1;
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n" ::"r"(
                   smem_u32(b)),
               "h"(mask)
               : "memory");
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;\n" ::: "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void ld32(uint32_t taddr, float* v) {
  uint32_t* r = reinterpret_cast<uint32_t*>(v);
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
        "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
        "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
        "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
      : "r"(taddr));
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}


// Once per CTA at kernel start (all threads).
__device__ __forceinline__ void tc_init() {
  if (threadIdx.x < 32) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(smem_u32(&s_tmem)),
                 "n"(TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
  }
  if (threadIdx.x == 0) {
    for (int i = 0; i < MAX_STAGES; i++) {
      mbar_init(&s_full[i], 1);
      mbar_init(&s_empty[i], CL);  // one MMA commit from every CTA of the cluster
    }
    mbar_init(&s_done, 1);
    mbar_init(&s_bulk, 1);
    s_tcm = 0;
    s_dph = 0;
    s_bph = 0;
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  fence_before_sync();
  __syncthreads();
  if constexpr (CL > 1) cluster_sync();  // barriers initialised cluster-wide before remote use
  fence_after_sync();
}
// Once per CTA at kernel end (all threads).
__device__ __forceinline__ void tc_finish() {
  fence_before_sync();
  __syncthreads();
  if constexpr (CL > 1) cluster_sync();
  fence_after_sync();
  if (threadIdx.x < 32)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(s_tmem), "n"(TMEM_COLS));
}

template <int BN>
__host__ __device__ constexpr int stages_for() {
  return (192 * 1024) / ((BM + BN) * BK * 2) > MAX_STAGES ? MAX_STAGES : (192 * 1024) / ((BM + BN) * BK * 2);
}
template <int BN>
__host__ __device__ constexpr int smem_for() {
  return stages_for<BN>() * (BM + BN) * BK * 2 + 1024;  // + alignment slack
}

// Split-K (SPLIT > 1): work item = (tile, split); each item writes its fp32
// partial tile to part[SPLIT][M][N] and bumps the per-tile monotonic counter
// cnt[tile]; the partials are summed in split order (fixed, so the result
// does not depend on arrival order) and epi runs on the sum.
// POST (SPLIT == 1 only): post(tm, tn) runs with all threads after every
// epi() of a tile has completed (block barrier in between); epi may stage
// into smem at byte offset >= POST_SMEM_OFFSET of the smem it was given.
constexpr int POST_SMEM_OFFSET = 96 * 1024;

// ------------------------------------------------------------------ TMA variant
// Operand source: a 2D bf16 tensor map ({K, rows}, box {64, rows-per-box},
// 128B swizzle) and the first row.
struct Src {
  const CUtensorMap* map;
  int row0;
};
__device__ __forceinline__ void tma_load(uint32_t dst, const CUtensorMap* map, int k, int row, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
      "l"(map), "r"(k), "r"(row), "r"(smem_u32(bar))
      : "memory");
}
// multicast: the box lands at the same smem offset in every CTA of the cluster
// and completes tx bytes on the barrier at the same offset in each.
__device__ __forceinline__ void tma_load_mc(uint32_t dst, const CUtensorMap* map, int k, int row, uint64_t* bar) {
  const uint16_t mask = (1u << CL) - 1;
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, "
      "%3}], [%4], %5;\n" ::"r"(dst),
      "l"(map), "r"(k), "r"(row), "r"(smem_u32(bar)), "h"(mask)
      : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}

// Same contract as gemm(), operands through TMA: asrc(tm) -> Src of A rows
// (tile tm), bsrc(tn) -> Src of the BN W rows of tile tn. Warp 0 lane 0 is
// the producer, warp 1 lane 0 issues the MMAs; all 8 warps run the epilogue.
// Tensor-map boxes: A {64, 128}, B {64, BN / CL} (BN <= 256).
// CL > 1 (M = CL * 128): the CL CTAs of a cluster compute the CL M-tiles of
// one (N tile, split); each loads its own A tile and BN/CL rows of the W tile,
// multicast to all CL CTAs; stage reuse waits for the MMAs of all CL CTAs.
#ifdef WFS_PROF
// per-call GEMM timeline (pid = phase id): sums over working blocks of
// first-stage-ready, MMAs-done and end times since entry, max end, count.
__device__ unsigned long long g_gp[32][5];
// split-K / stream-K items (pid): sum(arrive - mma done), sum(go - arrive),
// max(go - arrive), sum(end - go), item count, sum of last-arriver reduce time, reducer count
__device__ unsigned long long g_gs[32][7];
__shared__ unsigned long long s_t1;
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#endif
template <int BN, int SPLIT = 1, class ASrc, class BSrc, class Epi, class Post = int>
__device__ __forceinline__ void gemm_tma(ASrc asrc, int M, int K, int N, BSrc bsrc, Epi epi, char* smem,
                                         float* part = nullptr, unsigned* cnt = nullptr, Post post = 0,
                                         int pid = -1) {
#ifdef WFS_PROF
  const unsigned long long t0 = gtime();
  unsigned long long t2 = 0;
  bool first = true;
#endif
  static_assert(BN % 64 == 0 && BN <= TMEM_COLS, "BN");
  static_assert(BM * (BN + 4) * 4 + 1024 <= POST_SMEM_OFFSET || sizeof(Post) == sizeof(int), "post staging overlaps");
  static_assert(SPLIT >= 1 && SPLIT <= 4, "split-K counter ranges: cnt[] holds 4 x 64");
  constexpr int S = stages_for<BN>();
  constexpr int A_BYTES = BM * BK * 2, B_BYTES = BN * BK * 2, ST_BYTES = A_BYTES + B_BYTES;
  constexpr uint32_t IDESC = make_idesc<BM, BN>();
  constexpr int NT = 256;
  const uint32_t sraw = smem_u32(smem), sbase = (sraw + 1023) & ~1023u;
  smem += sbase - sraw;
  const int tilesM = M / BM, tilesN = N / BN, tiles = tilesM * tilesN;
  const int KS = K / SPLIT, KT = KS / BK;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint32_t tmem = s_tmem;
  uint32_t tcm = s_tcm, dph = s_dph;  // producer and MMA thread keep identical copies
  // shared memory last written through the generic proxy (other phases) is
  // about to be overwritten by TMA (async proxy)
  fence_proxy_async();
  __syncthreads();
  if constexpr (CL > 1) cluster_sync();
  const int crank = CL > 1 ? (int)cluster_rank() : 0;
  const int units = CL > 1 ? tilesN * SPLIT : tiles * SPLIT, ustep = NBLK / CL;
  for (int u = blockIdx.x / CL; u < units; u += ustep) {
    int tile, split;
    if constexpr (CL > 1) {
      tile = crank + (u % tilesN) * tilesM;  // tilesM == CL
      split = u / tilesN;
    } else {
      tile = u % tiles;
      split = u / tiles;
    }
    const int tm = tile % tilesM, tn = tile / tilesM;
    if (threadIdx.x == 0) {
      const Src a = asrc(tm), b = bsrc(tn);
      uint32_t m = tcm;
#pragma unroll 1
      for (int kt = 0; kt < KT; kt++) {
        const int s = kt % S;
        mbar_wait(&s_empty[s], ((m >> s) & 1) ^ 1);
        mbar_expect_tx(&s_full[s], ST_BYTES);
        const uint32_t sa = sbase + s * ST_BYTES, sb = sa + A_BYTES;
        const int k = split * KS + kt * BK;
        tma_load(sa, a.map, k, a.row0, &s_full[s]);
        if constexpr (CL > 1)
          tma_load_mc(sb + crank * (BN / CL) * 128, b.map, k, b.row0 + crank * (BN / CL), &s_full[s]);
        else
          tma_load(sb, b.map, k, b.row0, &s_full[s]);
        m ^= 1u << s;
      }
    } else if (threadIdx.x == 32) {
      uint32_t m = tcm;
#pragma unroll 1
      for (int kt = 0; kt < KT; kt++) {
        const int s = kt % S;
        mbar_wait(&s_full[s], (m >> s) & 1);
#ifdef WFS_PROF
        if (first) { s_t1 = gtime(); first = false; }
#endif
        fence_after_sync();
        const uint32_t sa = sbase + s * ST_BYTES, sb = sa + A_BYTES;
#pragma unroll
        for (int j = 0; j < BK / 16; j++) mma(tmem, make_desc(sa + j * 32), make_desc(sb + j * 32), IDESC, (kt | j) != 0);
        if constexpr (CL > 1)
          commit_mc(&s_empty[s]);
        else
          commit(&s_empty[s]);
        m ^= 1u << s;
      }
      commit(&s_done);
    }
    // both roles advanced every stage bit the same way
#pragma unroll 1
    for (int kt = 0; kt < KT; kt++) tcm ^= 1u << (kt % S);
    mbar_wait(&s_done, dph & 1);
    dph ^= 1;
#ifdef WFS_PROF
    t2 = gtime();
#endif
    __syncwarp();
    fence_after_sync();
    constexpr int HALF = BN / 2, CS = BN + 4;
    float* cst = reinterpret_cast<float*>(smem);
    {
      const int r = (warp % 4) * 32 + lane;
      const uint32_t tl = tmem + ((uint32_t)((warp % 4) * 32) << 16);
#pragma unroll 1
      for (int c0 = (warp / 4) * HALF; c0 < (warp / 4) * HALF + HALF; c0 += 32) {
        float v[32];
        ld32(tl + c0, v);
        float4* dst = reinterpret_cast<float4*>(cst + r * CS + c0);
#pragma unroll
        for (int j = 0; j < 8; j++) dst[j] = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
      }
    }
    fence_before_sync();
    __syncthreads();
    // epi(row, col, v[8]): 8 consecutive fp32 columns; a warp covers 256
    // contiguous columns (coalesced 16-byte accesses).
    constexpr int C8 = BN / 8;
    if constexpr (SPLIT == 1) {
#pragma unroll 4
      for (int idx = threadIdx.x; idx < BM * C8; idx += NT) {
        const int r = idx / C8, c = (idx % C8) * 8;
        const float4 a = *reinterpret_cast<const float4*>(cst + r * CS + c);
        const float4 b = *reinterpret_cast<const float4*>(cst + r * CS + c + 4);
        const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        epi(tm * BM + r, tn * BN + c, v);
      }
      if constexpr (!__is_same(Post, int)) {
        __syncthreads();
        post(tm, tn);
      }
    } else {
      float* pt = part + (size_t)tm * BM * N + tn * BN;
      const size_t pstride = (size_t)M * N;
      // counters are monotonic and count in steps of SPLIT: each SPLIT value
      // owns its own range of cnt[] (64 tiles each), so calls with different
      // SPLIT never share a counter
      unsigned* tcnt = cnt + (SPLIT - 1) * 64;
#pragma unroll 4
      for (int idx = threadIdx.x; idx < BM * C8; idx += NT) {
        const int r = idx / C8, c = (idx % C8) * 8;
        float4* d = reinterpret_cast<float4*>(pt + split * pstride + (size_t)r * N + c);
        __stcg(d, *reinterpret_cast<const float4*>(cst + r * CS + c));
        __stcg(d + 1, *reinterpret_cast<const float4*>(cst + r * CS + c + 4));
      }
      // release: the block's partial stores (ordered by the barrier) before
      // thread 0's gpu-scope fence and counter update
      __syncthreads();
      // When the grid covers every item, all SPLIT items of a tile are resident
      // at once: each waits for the others and reduces its own BM/SPLIT rows.
      // Otherwise the last item to arrive reduces the whole tile.
      const bool together = tiles * SPLIT <= NBLK;
#ifdef WFS_PROF
      const unsigned long long ta = gtime();
#endif
      if (threadIdx.x == 0) {
        __threadfence();
        const unsigned old = atomicAdd(tcnt + tile, 1u);
        s_last = (old % SPLIT) == SPLIT - 1;
        if (together) {
          const unsigned target = (old / SPLIT + 1) * SPLIT;
          unsigned v;
          while (true) {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(tcnt + tile) : "memory");
            if ((int)(v - target) >= 0) break;
            __nanosleep(32);
          }
        }
      }
      __syncthreads();
#ifdef WFS_PROF
      const unsigned long long tg = gtime();
#endif
      if (together || s_last) {
        if (!together) {  // last arriver: acquire the other partials
          if (threadIdx.x == 0) __threadfence();
          __syncthreads();
        }
        const int r0 = together ? split * (BM / SPLIT) : 0, nr = together ? BM / SPLIT : BM;
#pragma unroll 2
        for (int idx = threadIdx.x; idx < nr * C8; idx += NT) {
          const int r = r0 + idx / C8, c = (idx % C8) * 8;
          float4 pa[SPLIT], pb[SPLIT];
#pragma unroll
          for (int sp = 0; sp < SPLIT; sp++) {
            if (sp == split) {
              pa[sp] = *reinterpret_cast<const float4*>(cst + r * CS + c);
              pb[sp] = *reinterpret_cast<const float4*>(cst + r * CS + c + 4);
            } else {
              const float4* q = reinterpret_cast<const float4*>(pt + sp * pstride + (size_t)r * N + c);
              pa[sp] = __ldcg(q);
              pb[sp] = __ldcg(q + 1);
            }
          }
          float v[8] = {pa[0].x, pa[0].y, pa[0].z, pa[0].w, pb[0].x, pb[0].y, pb[0].z, pb[0].w};
#pragma unroll
          for (int sp = 1; sp < SPLIT; sp++) {  // fixed order: ((p0 + p1) + p2) + p3
            v[0] += pa[sp].x; v[1] += pa[sp].y; v[2] += pa[sp].z; v[3] += pa[sp].w;
            v[4] += pb[sp].x; v[5] += pb[sp].y; v[6] += pb[sp].z; v[7] += pb[sp].w;
          }
          epi(tm * BM + r, tn * BN + c, v);
        }
      }
#ifdef WFS_PROF
      __syncthreads();
      if (threadIdx.x == 0 && pid >= 0) {
        const unsigned long long te = gtime();
        atomicAdd(&g_gs[pid][0], ta - t2);
        atomicAdd(&g_gs[pid][1], tg - ta);
        atomicMax(&g_gs[pid][2], tg - ta);
        atomicAdd(&g_gs[pid][3], te - tg);
        atomicAdd(&g_gs[pid][4], 1ull);
      }
#endif
    }
    // the next tile's TMA writes the staging area (in cluster mode also from
    // the other CTAs of the cluster): everyone must be done with it
    fence_before_sync();
    __syncthreads();
    if constexpr (CL > 1) cluster_sync();
  }
  if (threadIdx.x == 0) {
    s_tcm = tcm;
    s_dph = dph;
#ifdef WFS_PROF
    if (pid >= 0 && t2) {
      const unsigned long long t3 = gtime();
      atomicAdd(&g_gp[pid][0], s_t1 - t0);
      atomicAdd(&g_gp[pid][1], t2 - t0);
      atomicAdd(&g_gp[pid][2], t3 - t0);
      atomicMax(&g_gp[pid][3], t3 - t0);
      atomicAdd(&g_gp[pid][4], 1ull);
    }
#endif
  }
  __syncthreads();
}

// ------------------------------------------------------------------ fc1 / fc2 schedules
// 1D bulk copy global -> shared, completing `bytes` tx on bar
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}
__device__ __forceinline__ void mbar_add_tx(uint64_t* b, uint32_t bytes) {  // expect tx, no arrive
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
__device__ __forceinline__ void ld16(uint32_t taddr, float* v) {
  uint32_t* r = reinterpret_cast<uint32_t*>(v);
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
        "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
      : "r"(taddr));
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

// One 128 x n accumulator over KT k-steps from k0 (all threads call it):
// thread 0 streams A {64,128} and B {64,BROWS} boxes through the S-stage
// ring, thread 32 issues the MMAs (instruction descriptor idesc), everyone
// waits for the done barrier. tcm / dph are the caller's copies of the ring
// and done parities.
template <int S, int BROWS>
__device__ __forceinline__ void mainloop(uint32_t sbase, const Src a, const Src b, int k0, int KT, uint32_t idesc,
                                         uint32_t tmem, uint32_t& tcm, uint32_t& dph) {
  constexpr int A_BYTES = BM * BK * 2, ST_BYTES = A_BYTES + BROWS * BK * 2;
  if (threadIdx.x == 0) {
    uint32_t m = tcm;
#pragma unroll 1
    for (int kt = 0; kt < KT; kt++) {
      const int s = kt % S;
      mbar_wait(&s_empty[s], ((m >> s) & 1) ^ 1);
      mbar_expect_tx(&s_full[s], ST_BYTES);
      const uint32_t sa = sbase + s * ST_BYTES, sb = sa + A_BYTES;
      const int k = k0 + kt * BK;
      tma_load(sa, a.map, k, a.row0, &s_full[s]);
      tma_load(sb, b.map, k, b.row0, &s_full[s]);
      m ^= 1u << s;
    }
  } else if (threadIdx.x == 32) {
    uint32_t m = tcm;
#pragma unroll 1
    for (int kt = 0; kt < KT; kt++) {
      const int s = kt % S;
      mbar_wait(&s_full[s], (m >> s) & 1);
      fence_after_sync();
      const uint32_t sa = sbase + s * ST_BYTES, sb = sa + A_BYTES;
#pragma unroll
      for (int j = 0; j < BK / 16; j++) mma(tmem, make_desc(sa + j * 32), make_desc(sb + j * 32), idesc, (kt | j) != 0);
      commit(&s_empty[s]);
      m ^= 1u << s;
    }
    commit(&s_done);
  }
#pragma unroll 1
  for (int kt = 0; kt < KT; kt++) tcm ^= 1u << (kt % S);
  mbar_wait(&s_done, dph & 1);
  dph ^= 1;
  __syncwarp();
  fence_after_sync();
}

// fc1 schedule: C[M=512][N] = A W^T with N split into NCT column tiles of
// BNMAX (the first NBIG) or BNMAX - 16 columns, x 4 row tiles = one tile per
// CTA on 148 SMs (4 x 37: 31 x 224 + 6 x 208 = 8192). No split-K. The W box
// has BNMAX rows; a narrow tile loads 16 rows it does not use (MMA N = 208).
// epi(row, col, v[8]) as in gemm_tma.
template <int BNMAX, int NCT, int NBIG, class ASrc, class BSrc, class Epi>
__device__ __forceinline__ void gemm_cols(ASrc asrc, int M, int K, BSrc bsrc, Epi epi, char* smem, int pid = -1) {
  static_assert(BNMAX % 16 == 0 && BNMAX <= TMEM_COLS && CL == 1, "gemm_cols");
#ifdef WFS_PROF
  const unsigned long long t0 = gtime();
  unsigned long long t2 = 0;
#endif
  constexpr int S = stages_for<BNMAX>();
  constexpr int NT = 256, CS = BNMAX + 4;
  const uint32_t sraw = smem_u32(smem), sbase = (sraw + 1023) & ~1023u;
  smem += sbase - sraw;
  const int tilesM = M / BM, tiles = tilesM * NCT, KT = K / BK;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint32_t tmem = s_tmem;
  uint32_t tcm = s_tcm, dph = s_dph;
  fence_proxy_async();
  __syncthreads();
  for (int t = blockIdx.x; t < tiles; t += NBLK) {
    const int tm = t % tilesM, ct = t / tilesM;
    const int bn = ct < NBIG ? BNMAX : BNMAX - 16;
    const int n0 = BNMAX * ct - 16 * (ct > NBIG ? ct - NBIG : 0);
    const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | ((uint32_t)(bn >> 3) << 17) | ((uint32_t)(BM >> 4) << 24);
    mainloop<S, BNMAX>(sbase, asrc(tm), bsrc(n0), 0, KT, idesc, tmem, tcm, dph);
#ifdef WFS_PROF
    t2 = gtime();
#endif
    // epilogue straight from TMEM: thread = one row, warp half = half of the
    // 16-column units; epi gets 8 consecutive columns of one row
    {
      const int r = (warp % 4) * 32 + lane;
      const uint32_t tl = tmem + ((uint32_t)((warp % 4) * 32) << 16);
      const int u16 = bn / 16, uh = (u16 + 1) / 2;
      const int ub = (warp / 4) * uh, ue = (warp / 4) ? u16 : uh;
#pragma unroll 1
      for (int u = ub; u < ue; u++) {
        float v[16];
        ld16(tl + u * 16, v);
        epi(tm * BM + r, n0 + u * 16, v);
        epi(tm * BM + r, n0 + u * 16 + 8, v + 8);
      }
    }
    fence_proxy_async();  // staging (generic proxy) before the next segment's TMA
    fence_before_sync();
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_tcm = tcm;
    s_dph = dph;
#ifdef WFS_PROF
    if (pid >= 0 && t2) {
      const unsigned long long t3 = gtime();
      atomicAdd(&g_gp[pid][0], t2 - t0);  // (no first-data stamp here)
      atomicAdd(&g_gp[pid][1], t2 - t0);
      atomicAdd(&g_gp[pid][2], t3 - t0);
      atomicMax(&g_gp[pid][3], t3 - t0);
      atomicAdd(&g_gp[pid][4], 1ull);
    }
#endif
  }
  __syncthreads();
}

// Row schedule (qkv): 128 x BN tiles, one tile per CTA per loop step, no
// split-K and no staging: after the mainloop every thread owns one row of
// the accumulator and one column half; rowfn(tm, tn, tl) reads it straight
// from TMEM (tl = TMEM address of the thread's row and column half; ld16 is
// warp-collective, so every lane of a warp calls rowfn).
template <int BN, class ASrc, class BSrc, class RowFn>
__device__ __forceinline__ void gemm_rows(ASrc asrc, int M, int K, int N, BSrc bsrc, RowFn rowfn, char* smem,
                                          int pid = -1) {
  static_assert(BN % 64 == 0 && BN <= TMEM_COLS && CL == 1, "gemm_rows");
#ifdef WFS_PROF
  const unsigned long long t0 = gtime();
  unsigned long long t2 = 0;
#endif
  constexpr int S = stages_for<BN>();
  constexpr uint32_t IDESC = make_idesc<BM, BN>();
  const uint32_t sraw = smem_u32(smem), sbase = (sraw + 1023) & ~1023u;
  const int tilesM = M / BM, tiles = tilesM * (N / BN), KT = K / BK;
  const int warp = threadIdx.x / 32;
  const uint32_t tmem = s_tmem;
  uint32_t tcm = s_tcm, dph = s_dph;
  fence_proxy_async();
  __syncthreads();
  for (int t = blockIdx.x; t < tiles; t += NBLK) {
    const int tm = t % tilesM, tn = t / tilesM;
    mainloop<S, BN>(sbase, asrc(tm), bsrc(tn), 0, KT, IDESC, tmem, tcm, dph);
#ifdef WFS_PROF
    t2 = gtime();
#endif
    rowfn(tm, tn, tmem + ((uint32_t)((warp % 4) * 32) << 16) + (uint32_t)((warp / 4) * (BN / 2)));
    fence_proxy_async();
    fence_before_sync();
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_tcm = tcm;
    s_dph = dph;
#ifdef WFS_PROF
    if (pid >= 0 && t2) {
      const unsigned long long t3 = gtime();
      atomicAdd(&g_gp[pid][0], t2 - t0);  // (no first-data stamp here)
      atomicAdd(&g_gp[pid][1], t2 - t0);
      atomicAdd(&g_gp[pid][2], t3 - t0);
      atomicMax(&g_gp[pid][3], t3 - t0);
      atomicAdd(&g_gp[pid][4], 1ull);
    }
#endif
  }
  __syncthreads();
}

// fc2 schedule, split-K "together" (every item resident: tiles * SPLIT <= grid),
// partials written straight from TMEM: each item stores the BM - BM/SPLIT rows
// that other items reduce to part[split][M][N] (a thread writes 128 contiguous
// bytes of its row) and keeps its own BM/SPLIT rows in shared memory; after
// all SPLIT items of the tile have arrived, item s reduces rows
// [s*BM/SPLIT, (s+1)*BM/SPLIT) in split order ((p0 + p1) + p2) + p3 and runs epi.
template <int BN, int SPLIT, class ASrc, class BSrc, class Epi>
__device__ __forceinline__ void gemm_split_direct(ASrc asrc, int M, int K, int N, BSrc bsrc, Epi epi, char* smem,
                                                  float* part, unsigned* cnt, const uint16_t* xg, const uint16_t* gg,
                                                  int pid = -1) {
  static_assert(BN % 64 == 0 && BN <= TMEM_COLS && CL == 1 && SPLIT == 4, "gemm_split_direct");
#ifdef WFS_PROF
  const unsigned long long t0 = gtime();
  unsigned long long t2 = 0;
#endif
  constexpr int S = stages_for<BN>();
  constexpr int NT = 256, CS = BN + 4, C8 = BN / 8, HALF = BN / 2, RR = BM / SPLIT;
  constexpr uint32_t IDESC = make_idesc<BM, BN>();
  const uint32_t sraw = smem_u32(smem), sbase = (sraw + 1023) & ~1023u;
  smem += sbase - sraw;
  const int tilesM = M / BM, tiles = tilesM * (N / BN), KS = K / SPLIT, KT = KS / BK;
  if (tiles * SPLIT > NBLK) __trap();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint32_t tmem = s_tmem;
  uint32_t tcm = s_tcm, dph = s_dph;
  unsigned* tcnt = cnt + (SPLIT - 1) * 64;  // same counter range as gemm_tma<BN, SPLIT>
  constexpr int SL4 = RR * BN / 4;  // float4 per 32-row slab
  static_assert(RR == 32, "slab rows = TMEM lane quarter");
  static_assert(S * (BM + BN) * BK * 2 >= SPLIT * SL4 * 16 + RR * CS * 4 + (RR + 1) * BN * 2, "exchange fits the ring");
  uint32_t bph = s_bph;
  fence_proxy_async();
  __syncthreads();
  const int u = blockIdx.x;
  if (u < tiles * SPLIT) {
    const int tile = u % tiles, split = u / tiles;
    const int tm = tile % tilesM, tn = tile / tilesM;
    mainloop<S, BN>(sbase, asrc(tm), bsrc(tn), split * KS, KT, IDESC, tmem, tcm, dph);
#ifdef WFS_PROF
    t2 = gtime();
#endif
    // epilogue operands of this item's rows (x tile rows [r0, r0 + RR), BN
    // columns, and the gate slice; bf16, row pitch N) -> smem by bulk copy,
    // in flight during the partial exchange
    float4* const sm4 = reinterpret_cast<float4*>(smem);  // [SPLIT] slabs in the free ring
    char* const xs = smem + SPLIT * SL4 * 16 + RR * CS * 4;  // [RR][BN] bf16, then gate [BN]
    if (warp == 0) {
      if (lane == 0) {
        fence_proxy_async_global();
        mbar_add_tx(&s_bulk, (RR + 1) * BN * 2);
      }
      __syncwarp();
      fence_proxy_async_global();
      bulk_g2s(smem_u32(xs + lane * BN * 2), xg + (size_t)(tm * BM + split * RR + lane) * N + tn * BN, BN * 2, &s_bulk);
      if (lane == 0) bulk_g2s(smem_u32(xs + RR * BN * 2), gg + tn * BN, BN * 2, &s_bulk);
    }
    // slab-contiguous partials: slab (split, tile, q) = rows [32q, 32q+32) of
    // the item's partial as [BN/4][32] float4 (col quad, row), 32 KB contiguous
    float4* const pslab = reinterpret_cast<float4*>(part) + (size_t)tile * SPLIT * SL4;
    {
      const int wq = warp % 4;
      const uint32_t tl = tmem + ((uint32_t)(wq * 32) << 16);
      float4* const dst0 = (wq == split ? sm4 + split * SL4 : pslab + ((size_t)split * tiles * SPLIT + wq) * SL4) + lane;
#pragma unroll 1
      for (int c0 = (warp / 4) * HALF; c0 < (warp / 4) * HALF + HALF; c0 += 32) {
        float v[32];
        ld32(tl + c0, v);
        float4* dst = dst0 + (c0 / 4) * 32;
        if (wq == split) {
#pragma unroll
          for (int j = 0; j < 8; j++) dst[j * 32] = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
        } else {
#pragma unroll
          for (int j = 0; j < 8; j++) __stcg(dst + j * 32, make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]));
        }
      }
    }
    fence_before_sync();
    __syncthreads();
#ifdef WFS_PROF
    const unsigned long long ta = gtime();
#endif
    if (threadIdx.x == 0) {
      __threadfence();
      const unsigned old = atomicAdd(tcnt + tile, 1u);
      const unsigned target = (old / SPLIT + 1) * SPLIT;
      unsigned v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(tcnt + tile) : "memory");
        if ((int)(v - target) >= 0) break;
        __nanosleep(32);
      }
      // siblings' slabs of this item's rows -> smem by bulk copy (async proxy)
      fence_proxy_async_global();
      mbar_expect_tx(&s_bulk, (SPLIT - 1) * SL4 * 16);
#pragma unroll
      for (int sp = 0; sp < SPLIT; sp++)
        if (sp != split)
          bulk_g2s(smem_u32(sm4 + sp * SL4), pslab + ((size_t)sp * tiles * SPLIT + split) * SL4, SL4 * 16, &s_bulk);
    }
#ifdef WFS_PROF
    __syncthreads();
    const unsigned long long tg = gtime();
#endif
    mbar_wait(&s_bulk, bph & 1);
    bph ^= 1;
    // pass A: thread = row (lane), warp = col quads; fixed order ((p0 + p1) + p2) + p3
    float* const rowb = reinterpret_cast<float*>(sm4 + SPLIT * SL4);  // [RR][CS]
#pragma unroll 4
    for (int c4 = warp; c4 < BN / 4; c4 += 8) {
      float4 a = sm4[c4 * 32 + lane];
#pragma unroll
      for (int sp = 1; sp < SPLIT; sp++) {
        const float4 b = sm4[sp * SL4 + c4 * 32 + lane];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
      }
      *reinterpret_cast<float4*>(rowb + lane * CS + c4 * 4) = a;
    }
    __syncthreads();
    // pass B: warp = row, lane = 8-column chunk (coalesced x / gate)
    const int r0 = split * RR;
#pragma unroll 4
    for (int idx = threadIdx.x; idx < RR * C8; idx += NT) {
      const int rl = idx / C8, c = (idx % C8) * 8;
      const float4 pa = *reinterpret_cast<const float4*>(rowb + rl * CS + c);
      const float4 pb = *reinterpret_cast<const float4*>(rowb + rl * CS + c + 4);
      float v[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
      epi(tm * BM + r0 + rl, tn * BN + c, v, xs + (rl * BN + c) * 2, xs + (RR * BN + c) * 2);
    }
#ifdef WFS_PROF
    __syncthreads();
    if (threadIdx.x == 0 && pid >= 0) {
      const unsigned long long te = gtime();
      atomicAdd(&g_gs[pid][0], ta - t2);
      atomicAdd(&g_gs[pid][1], tg - ta);
      atomicMax(&g_gs[pid][2], tg - ta);
      atomicAdd(&g_gs[pid][3], te - tg);
      atomicAdd(&g_gs[pid][4], 1ull);
    }
#endif
    fence_proxy_async();
    fence_before_sync();
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_tcm = tcm;
    s_dph = dph;
    s_bph = bph;
#ifdef WFS_PROF
    if (pid >= 0 && t2) {
      const unsigned long long t3 = gtime();
      atomicAdd(&g_gp[pid][0], t2 - t0);
      atomicAdd(&g_gp[pid][1], t2 - t0);
      atomicAdd(&g_gp[pid][2], t3 - t0);
      atomicMax(&g_gp[pid][3], t3 - t0);
      atomicAdd(&g_gp[pid][4], 1ull);
    }
#endif
  }
  __syncthreads();
}

// Split-K 2 "together" with partials straight from TMEM (wo / fuse_in /
// fuse_out; separate from fc2's gemm_split_direct<256, 4>). Item = (tile,
// split); item s keeps rows [64s, 64s+64) of its partial in shared memory,
// stores the other 64 rows to part[s][M][N] (a thread writes 128 contiguous
// bytes of its row per ld32), waits for its sibling and reduces its own rows
// in fixed order p0 + p1, then runs epi(row, col, v[8]). Counters
// cnt[64..127] (gemm_tma<BN, 2>'s range, unused by any other call).
template <int BN, class ASrc, class BSrc, class Epi>
__device__ __forceinline__ void gemm_split2_direct(ASrc asrc, int M, int K, int N, BSrc bsrc, Epi epi, char* smem,
                                                   float* part, unsigned* cnt, const uint16_t* xg, const uint16_t* gg,
                                                   int pid = -1) {
  constexpr int SPLIT = 2;
  static_assert(BN % 64 == 0 && BN <= TMEM_COLS && CL == 1, "gemm_split2_direct");
#ifdef WFS_PROF
  const unsigned long long t0 = gtime();
  unsigned long long t2 = 0;
#endif
  constexpr int S = stages_for<BN>();
  constexpr int NT = 256, CS = BN + 4, C8 = BN / 8, HALF = BN / 2, RR = BM / SPLIT;
  constexpr uint32_t IDESC = make_idesc<BM, BN>();
  const uint32_t sraw = smem_u32(smem), sbase = (sraw + 1023) & ~1023u;
  smem += sbase - sraw;
  const int tilesM = M / BM, tiles = tilesM * (N / BN), KS = K / SPLIT, KT = KS / BK;
  if (tiles * SPLIT > NBLK || tiles > 64) __trap();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint32_t tmem = s_tmem;
  uint32_t tcm = s_tcm, dph = s_dph;
  unsigned* tcnt = cnt + (SPLIT - 1) * 64;
  const size_t pstride = (size_t)M * N;
  fence_proxy_async();
  __syncthreads();
  const int u = blockIdx.x;
  if (u < tiles * SPLIT) {
    const int tile = u % tiles, split = u / tiles;
    const int tm = tile % tilesM, tn = tile / tilesM;
    mainloop<S, BN>(sbase, asrc(tm), bsrc(tn), split * KS, KT, IDESC, tmem, tcm, dph);
#ifdef WFS_PROF
    t2 = gtime();
#endif
    // epilogue operands, in flight during the partial stores and the sibling
    // wait: thread's column c = (tid % C8) * 8 is the same in all its RI
    // iterations (rows tid / C8 + k * NT / C8); xg rows of this item are
    // written only by this item's epilogue, gg is read-only here
    constexpr int RI = RR * C8 / NT;
    static_assert(RR * C8 % NT == 0 && NT % C8 == 0, "fixed reduce iterations");
    const int r0 = split * RR, other = split ^ 1;
    const int rt = threadIdx.x / C8, ct = (threadIdx.x % C8) * 8;
    uint4 xr[RI], gc = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int k = 0; k < RI; k++) xr[k] = make_uint4(0, 0, 0, 0);
    if (xg) {
#pragma unroll
      for (int k = 0; k < RI; k++)
        xr[k] = *reinterpret_cast<const uint4*>(xg + (size_t)(tm * BM + r0 + rt + k * (NT / C8)) * N + tn * BN + ct);
    }
    if (gg) gc = *reinterpret_cast<const uint4*>(gg + tn * BN + ct);
    float* own = reinterpret_cast<float*>(smem);  // [RR][CS]
    float* pt = part + (size_t)tm * BM * N + tn * BN;
    {
      const int wq = warp % 4, r = wq * 32 + lane;
      const bool mine = (wq >> 1) == split;
      const uint32_t tl = tmem + ((uint32_t)(wq * 32) << 16);
#pragma unroll 1
      for (int c0 = (warp / 4) * HALF; c0 < (warp / 4) * HALF + HALF; c0 += 32) {
        float v[32];
        ld32(tl + c0, v);
        if (mine) {
          float4* dst = reinterpret_cast<float4*>(own + (r - split * RR) * CS + c0);
#pragma unroll
          for (int j = 0; j < 8; j++) dst[j] = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
        } else {
          float4* dst = reinterpret_cast<float4*>(pt + split * pstride + (size_t)r * N + c0);
#pragma unroll
          for (int j = 0; j < 8; j++) __stcg(dst + j, make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]));
        }
      }
    }
    fence_before_sync();
    __syncthreads();
#ifdef WFS_PROF
    const unsigned long long ta = gtime();
#endif
    if (threadIdx.x == 0) {
      __threadfence();
      const unsigned old = atomicAdd(tcnt + tile, 1u);
      const unsigned target = (old / SPLIT + 1) * SPLIT;
      unsigned v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(tcnt + tile) : "memory");
        if ((int)(v - target) >= 0) break;
        __nanosleep(32);
      }
    }
    __syncthreads();
#ifdef WFS_PROF
    const unsigned long long tg = gtime();
#endif
    // all sibling partials of the thread's RI rows in one batch, then compute
    float4 oa[RI], ob[RI], ma[RI], mb[RI];
#pragma unroll
    for (int k = 0; k < RI; k++) {
      const int rl = rt + k * (NT / C8), r = r0 + rl;
      ma[k] = *reinterpret_cast<const float4*>(own + rl * CS + ct);
      mb[k] = *reinterpret_cast<const float4*>(own + rl * CS + ct + 4);
      const float4* q = reinterpret_cast<const float4*>(pt + other * pstride + (size_t)r * N + ct);
      oa[k] = __ldcg(q);
      ob[k] = __ldcg(q + 1);
    }
#pragma unroll
    for (int k = 0; k < RI; k++) {
      const int r = r0 + rt + k * (NT / C8);
      // fixed order p0 + p1
      const float4 a0 = split == 0 ? ma[k] : oa[k], b0 = split == 0 ? mb[k] : ob[k];
      const float4 a1 = split == 0 ? oa[k] : ma[k], b1 = split == 0 ? ob[k] : mb[k];
      float v[8] = {a0.x + a1.x, a0.y + a1.y, a0.z + a1.z, a0.w + a1.w,
                    b0.x + b1.x, b0.y + b1.y, b0.z + b1.z, b0.w + b1.w};
      epi(tm * BM + r, tn * BN + ct, v, xr[k], gc);
    }
#ifdef WFS_PROF
    __syncthreads();
    if (threadIdx.x == 0 && pid >= 0) {
      const unsigned long long te = gtime();
      atomicAdd(&g_gs[pid][0], ta - t2);
      atomicAdd(&g_gs[pid][1], tg - ta);
      atomicMax(&g_gs[pid][2], tg - ta);
      atomicAdd(&g_gs[pid][3], te - tg);
      atomicAdd(&g_gs[pid][4], 1ull);
    }
#endif
    fence_proxy_async();
    fence_before_sync();
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_tcm = tcm;
    s_dph = dph;
#ifdef WFS_PROF
    if (pid >= 0 && t2) {
      const unsigned long long t3 = gtime();
      atomicAdd(&g_gp[pid][0], t2 - t0);
      atomicAdd(&g_gp[pid][1], t2 - t0);
      atomicAdd(&g_gp[pid][2], t3 - t0);
      atomicMax(&g_gp[pid][3], t3 - t0);
      atomicAdd(&g_gp[pid][4], 1ull);
    }
#endif
  }
  __syncthreads();
}

}  // namespace tc
