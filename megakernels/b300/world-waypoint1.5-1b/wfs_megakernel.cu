// Waypoint-1.5-1B latent-frame step as one persistent megakernel.
//
// One block per SM (cooperative launch, so all blocks are co-resident). All
// blocks walk the same sequence of phases; phases are separated by a
// grid-wide barrier (monotonic 64-bit atomic counter, never reset).
// Every phase is one __device__ function named phase_*; see megakernel().
//
// Geometry is specialised to case.json: hidden 2048, 32 q heads, 16 kv heads,
// head_dim 64, 512 tokens, 24 layers, mlp 8192, latent 32x32x64, patch 2.
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stddef.h>

typedef __nv_bfloat16 bf16;

namespace {

constexpr int T = 512, D = 2048, NH = 32, NKV = 16, HD = 64, INNER = 8192, NL = 24;
constexpr int NSIG = 5, PK = 128, NOISE_F = 512, NOISE_H = 8192, CTRL_IN = 259;
constexpr int SLOTS = 16, NFUSE = 8;
constexpr int QKV_N = D + 2 * NKV * HD;  // 4096
constexpr int NTHREADS = 256, NWARPS = 8;
constexpr float RMS_EPS = 1.1920928955078125e-07f;

// GEMM tiling (mma.sync m16n8k16 bf16, fp32 accumulate).
constexpr int BM = 128, BK = 32, SK = BK + 8, STAGES = 3;
constexpr int GEMM_SMEM = STAGES * (BM + 128) * SK * 2;
// Attention tiling.
// Split-KV attention partials
// per (kv head, q tile) are merged by the last-arriving block of the item.
constexpr int AQ = 128, AKV = 64, SA = HD + 8, ASTAGES = 4;
// Stream-K split: the flattened (item, 64-key chunk) work of a layer is cut
// into NBLK equal contiguous ranges, one per block; a range covers <= 2
// items, an item is covered by <= APARTS blocks (3 for a 148-block grid).
constexpr int AITEMS = NKV * (T / 64), APARTS = 4, AUNITS = AITEMS * APARTS;
constexpr int ATTN_SMEM = (AQ + 2 * ASTAGES * AKV) * SA * 2;
constexpr int MATVEC_SMEM = NSIG * D * 4;
constexpr int cmax(int a, int b) { return a > b ? a : b; }
constexpr int SMEM_BYTES_OLD = cmax(GEMM_SMEM, cmax(ATTN_SMEM, MATVEC_SMEM));


struct Params {
  // ---- inputs (read only) ----
  const bf16 *noise, *mouse, *button, *scroll, *k_cache, *v_cache;
  const bf16* patch_w;
  const float *noise_fc1, *noise_fc2;
  const bf16 *ctrl_fc1, *ctrl_fc2;
  const bf16 *attn_cond_bias, *attn_cond_w, *mlp_cond_bias, *mlp_cond_w;
  const bf16 *wq, *wk, *wv, *wo, *v_lamb;
  const bf16 *fuse_x, *fuse_c, *fuse_out, *fc1, *fc2;
  const bf16 *out_norm_w, *unpatch_w, *unpatch_b;
  // ---- outputs ----
  bf16 *latent_out, *k_write, *v_write;
  // ---- case constants (geometry / schedule only, computed in build) ----
  const float* fourier;   // [5][512] fourier features of 1000*sigma
  const float* rope_cos;  // [512][32]
  const float* rope_sin;  // [512][32]
  const int* vis;         // [24][16] visible slot ids
  const int* nvis;        // [24]
  const int* fuse_idx;    // [24] fusion index or -1
  // ---- scratch ----
  bf16 *xp;      // [512][128] latent in patch layout
  bf16 *x;       // [512][2048] residual stream
  bf16 *h;       // [512][2048] normalised / modulated activations
  bf16 *qkv;     // [512][4096]
  bf16 *qn;      // [512][32][64] rms+rope q
  bf16 *kn;      // [512][16][64] rms+rope k
  bf16 *vn;      // [512][16][64] value-residual v
  bf16 *vfirst;  // [512][16][64] layer-0 v of the current pass
  bf16 *attn;    // [512][2048]
  bf16 *f;       // [512][2048] fusion hidden
  bf16 *u;       // [512][8192] mlp hidden
  bf16 *wuT;     // [128][2048] transposed unpatch weight (per call)
  float *nh;     // [5][8192] noise-mlp hidden (fp32)
  bf16 *ch;      // [8192] control-mlp hidden
  bf16 *cond;    // [5][2048]
  bf16 *ctrl;    // [2048]
  bf16 *attn_h;  // [24][5][2048]
  bf16 *mlp_h;   // [24][5][2048]
  bf16 *out_h;   // [5][2048]
  bf16 *ctrl_n;  // [2048]
  bf16 *mods;    // [24][5][6][2048]  s0 b0 g0 s1 b1 g1
  bf16 *ac;      // [5][4096]
  bf16 *cvec;    // [8][2048]
  float *opart;  // [AUNITS][128][64] unnormalised partial O (fp32)
  float *ml;     // [AUNITS][128][2] partial row max (raw score units), row sum
  unsigned *acnt;  // [AITEMS] attention partial arrival counters (0 between phases)
  float *part;   // split-K fp32 partials: [4][512][2048] (gemm_tma) or [148][2][128][256] (fc2 stream-K)
  unsigned *tcnt;  // [256] split-K per-tile arrival counters (monotonic)
  unsigned long long* bar;
  float dsig[4];
  // ---- TMA tensor maps (encoded per call in wfs_launch; 2D {K, rows}, 128B swizzle) ----
  CUtensorMap tm_h, tm_attn, tm_f, tm_u;                  // A operands, box {64, 128}
  CUtensorMap tm_wq, tm_wk, tm_wv;                        // box {64, 128}
  CUtensorMap tm_wo, tm_fuse_x, tm_fuse_out;              // box {64, SQ_BN}
  CUtensorMap tm_fc1, tm_fc2;                             // box {64, FC1_BN}, {64, 256}
};
constexpr int NPTR = offsetof(Params, dsig) / 8;

// ------------------------------------------------------------------ helpers
__device__ __forceinline__ float b2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 f2b(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ float rb(float v) { return b2f(f2b(v)); }  // round through bf16
__device__ __forceinline__ float silu_f(float v) { return v / (1.0f + expf(-v)); }
// GEMM-epilogue silu (fc1, fuse_in): fast exp / divide, result rounded to bf16
// at the same point; differs from silu_f by a few fp32 ulp.
__device__ __forceinline__ float silu_fast(float v) { return __fdividef(v, 1.0f + __expf(-v)); }
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  __nv_bfloat162 t = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&t);
}
__device__ __forceinline__ void store2(bf16* p, float a, float b) {
  *reinterpret_cast<uint32_t*>(p) = pack2(a, b);
}
__device__ __forceinline__ float2 load2(const bf16* p) {
  __nv_bfloat162 t = *reinterpret_cast<const __nv_bfloat162*>(p);
  return __bfloat1622float2(t);
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ void unpack8(uint4 u, float* f) {
  const bf16* b = reinterpret_cast<const bf16*>(&u);
#pragma unroll
  for (int i = 0; i < 8; i++) f[i] = b2f(b[i]);
}

__device__ __forceinline__ void load8(const bf16* p, float* f) { unpack8(*reinterpret_cast<const uint4*>(p), f); }
__device__ __forceinline__ void store8(bf16* p, const float* f) {
  uint4 u;
  u.x = pack2(f[0], f[1]); u.y = pack2(f[2], f[3]); u.z = pack2(f[4], f[5]); u.w = pack2(f[6], f[7]);
  *reinterpret_cast<uint4*>(p) = u;
}

// bf16x2-native epilogue math. Bit-identical to the fp32 forms: a bf16*bf16
// product is exact in fp32 and a bf16+bf16 sum rounded to fp32 then to bf16
// is one RN rounding (24 >= 2*8+2); explicit .rn stops mul+add contraction.
__device__ __forceinline__ __nv_bfloat162 w2b(uint32_t w) { return *reinterpret_cast<__nv_bfloat162*>(&w); }
__device__ __forceinline__ uint32_t b2w(__nv_bfloat162 b) { return *reinterpret_cast<uint32_t*>(&b); }
// rb(rb(rb(v) * g) + x) for 8 columns, packed
__device__ __forceinline__ uint4 gate_res8(const float* v, uint4 gu, uint4 xu) {
  const uint32_t* g = reinterpret_cast<const uint32_t*>(&gu);
  const uint32_t* x = reinterpret_cast<const uint32_t*>(&xu);
  uint4 o;
  uint32_t* w = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int j = 0; j < 4; j++)
    w[j] = b2w(__hadd2_rn(__hmul2_rn(__floats2bfloat162_rn(v[2 * j], v[2 * j + 1]), w2b(g[j])), w2b(x[j])));
  return o;
}
// rb(rb(v) + x) for 8 columns, packed
__device__ __forceinline__ uint4 add8(const float* v, uint4 xu) {
  const uint32_t* x = reinterpret_cast<const uint32_t*>(&xu);
  uint4 o;
  uint32_t* w = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int j = 0; j < 4; j++) w[j] = b2w(__hadd2_rn(__floats2bfloat162_rn(v[2 * j], v[2 * j + 1]), w2b(x[j])));
  return o;
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// Compile-time grid size (one CTA per SM on B300: 148 SMs). The host refuses to
// launch (wfs_init / wfs_launch return an error) when the computed grid differs.
#ifndef WFS_NBLK
#define WFS_NBLK 148
#endif
constexpr int NBLK = WFS_NBLK;

#include "tc_gemm.cuh"
#include "attn_tc.cuh"
constexpr int SMEM_BYTES = cmax(cmax(SMEM_BYTES_OLD, atc::SMEM), cmax(tc::smem_for<256>(), tc::smem_for<64>()));

__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, const void* p) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

#ifndef WFS_GS_SLEEP
#define WFS_GS_SLEEP 20  // V2: keep a short backoff in the acquire spin
#endif
// Grid-wide barrier: monotonic counter; each barrier adds NBLK arrivals.
#ifdef WFS_PROF
// Phase timeline: block 0 / thread 0 stamps %globaltimer as it leaves each
// barrier, so a phase's time (with its barrier) is the gap to the stamp before.
__device__ unsigned long long g_prof_ns[32];
__device__ unsigned long long g_prof_cnt[32];
__device__ unsigned long long g_prof_last;
#endif
// Generic -> async proxy fence (PTX memory model): activations are written with
// generic st.global and read in a later phase by TMA (cp.async.bulk.tensor,
// async proxy). Cross-proxy order needs a fence.proxy.async in the causality
// chain; thread 0 issues it after the acquire spin, before the trailing
// __syncthreads, so X -> bar.sync -> release -> acquire -> fence -> bar.sync ->
// TMA issue is proxy-preserved for every TMA issuer of the CTA.
//   WFS_PROXY_FENCE 0: none, 1: at every barrier,
//   2: only at barriers whose next phase TMA-loads activations
//      (5 qkv, 8 wo, 10 fuse_in, 11 fuse_out, 13 fc1, 14 fc2).
// In-phase generic -> async reads exist only in fc2's split-K exchange
// (bulk_g2s of x/partials), which already fences (tc_gemm.cuh).
#ifndef WFS_PROXY_FENCE
#define WFS_PROXY_FENCE 2
#endif
__device__ __forceinline__ constexpr bool next_phase_tma(int phase_id) {
  return phase_id == 5 || phase_id == 8 || phase_id == 10 || phase_id == 11 || phase_id == 13 || phase_id == 14;
}
__device__ __forceinline__ void grid_sync(unsigned long long* bar, int phase_id) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned long long n = NBLK;
    // release-arrive: cumulative over the CTA's writes ordered before it by
    // the __syncthreads above (replaces the leading __threadfence)
    unsigned long long old;
    asm volatile("atom.add.release.gpu.global.u64 %0, [%1], 1;\n" : "=l"(old) : "l"(bar) : "memory");
    const unsigned long long target = (old / n + 1) * n;
    unsigned long long v;
    // acquire spin: synchronizes-with every block's release-arrive; the
    // __syncthreads below publishes to the block (no trailing fence needed)
    while (true) {
      asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(bar) : "memory");
      if (v >= target) break;
#ifdef WFS_GS_SLEEP
      __nanosleep(WFS_GS_SLEEP);
#endif
    }
    if (WFS_PROXY_FENCE == 1 || (WFS_PROXY_FENCE == 2 && next_phase_tma(phase_id)))
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
#ifdef WFS_PROF
    if (blockIdx.x == 0) {
      unsigned long long now;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
      g_prof_ns[phase_id] += now - g_prof_last;
      g_prof_cnt[phase_id] += 1;
      g_prof_last = now;
    }
#endif
  }
  __syncthreads();
}

__device__ __forceinline__ int gwarp() { return blockIdx.x * NWARPS + threadIdx.x / 32; }
__device__ __forceinline__ int nwarps_total() { return NBLK * NWARPS; }

// ------------------------------------------------------------------ GEMM
// C[512, N] = A[512, K] (row-major, lda = K) x W[N, K]^T; W row n at wrow(n),
// rows of a BN tile contiguous with stride K. epi(row, col, v0, v1) receives
// fp32 accumulators for columns col, col+1.
// STAGED: instead of epi, the BF16-rounded tile is staged in shared memory
// ([BM][BN + 8]) and tile_fn(tm, tn, stage) runs over it with all 256 threads.
template <int BN, bool STAGED = false, class WRow, class Epi, class TileFn = int>
__device__ __forceinline__ void gemm_tiles(const bf16* __restrict__ A, int K, int N, WRow wrow, Epi epi,
                                           char* smem, TileFn tile_fn = 0) {
  constexpr int WN = BN == 128 ? 4 : 2;
  constexpr int WM = NWARPS / WN;
  constexpr int WTM = BM / WM, WTN = BN / WN;
  constexpr int MI = WTM / 16, NI = WTN / 8;
  static_assert(NI % 2 == 0, "NI must be even");
  bf16* sA = reinterpret_cast<bf16*>(smem);
  bf16* sB = sA + STAGES * BM * SK;
  const int tilesM = T / BM, tilesN = N / BN, tiles = tilesM * tilesN;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int wm = warp / WN, wn = warp % WN;
  const int KT = K / BK;
  for (int tile = blockIdx.x; tile < tiles; tile += NBLK) {
    const int tm = tile % tilesM, tn = tile / tilesM;  // neighbours share the W tile
    const bf16* Ab = A + (size_t)tm * BM * K;
    const bf16* Wb = wrow(tn * BN);
    auto load = [&](int stage, int kt) {
      bf16* a = sA + stage * BM * SK;
      bf16* b = sB + stage * BN * SK;
#pragma unroll
      for (int i = threadIdx.x; i < BM * BK / 8; i += NTHREADS) {
        int r = i / (BK / 8), c = (i % (BK / 8)) * 8;
        cp_async16(a + r * SK + c, Ab + (size_t)r * K + kt * BK + c);
      }
#pragma unroll
      for (int i = threadIdx.x; i < BN * BK / 8; i += NTHREADS) {
        int r = i / (BK / 8), c = (i % (BK / 8)) * 8;
        cp_async16(b + r * SK + c, Wb + (size_t)r * K + kt * BK + c);
      }
    };
    float acc[MI][NI][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
      for (int j = 0; j < NI; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
      if (s < KT) load(s, s);
      cp_async_commit();
    }
    for (int kt = 0; kt < KT; kt++) {
      cp_async_wait<STAGES - 2>();
      __syncthreads();
      const int nk = kt + STAGES - 1;
      if (nk < KT) load(nk % STAGES, nk);
      cp_async_commit();
      const bf16* a = sA + (kt % STAGES) * BM * SK;
      const bf16* b = sB + (kt % STAGES) * BN * SK;
#pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {
        uint32_t af[MI][4], bfr[NI][2];
#pragma unroll
        for (int mi = 0; mi < MI; mi++)
          ldsm_x4(af[mi], a + (wm * WTM + mi * 16 + (lane % 16)) * SK + kk + (lane / 16) * 8);
#pragma unroll
        for (int ni = 0; ni < NI; ni += 2) {
          uint32_t r[4];
          ldsm_x4(r, b + (wn * WTN + ni * 8 + (lane % 8) + (lane / 16) * 8) * SK + kk + ((lane / 8) % 2) * 8);
          bfr[ni][0] = r[0]; bfr[ni][1] = r[1]; bfr[ni + 1][0] = r[2]; bfr[ni + 1][1] = r[3];
        }
#pragma unroll
        for (int mi = 0; mi < MI; mi++)
#pragma unroll
          for (int ni = 0; ni < NI; ni++) mma16816(acc[mi][ni], af[mi], bfr[ni]);
      }
    }
    cp_async_wait<0>();
    __syncthreads();
    if constexpr (STAGED) {
      bf16* st = reinterpret_cast<bf16*>(smem);
#pragma unroll
      for (int mi = 0; mi < MI; mi++)
#pragma unroll
        for (int ni = 0; ni < NI; ni++) {
          const int row = wm * WTM + mi * 16 + lane / 4;
          const int col = wn * WTN + ni * 8 + (lane % 4) * 2;
          store2(st + row * (BN + 8) + col, acc[mi][ni][0], acc[mi][ni][1]);
          store2(st + (row + 8) * (BN + 8) + col, acc[mi][ni][2], acc[mi][ni][3]);
        }
      __syncthreads();
      tile_fn(tm, tn, (const bf16*)st);
      __syncthreads();
    } else {
#pragma unroll
      for (int mi = 0; mi < MI; mi++)
#pragma unroll
        for (int ni = 0; ni < NI; ni++) {
          const int row = tm * BM + wm * WTM + mi * 16 + lane / 4;
          const int col = tn * BN + wn * WTN + ni * 8 + (lane % 4) * 2;
          epi(row, col, acc[mi][ni][0], acc[mi][ni][1]);
          epi(row + 8, col, acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
  }
}

// ------------------------------------------------------------------ conditioning phases
// C0: noise-MLP fc1 (fp32) for all 5 sigmas, control-MLP fc1, noise -> patch
// layout, unpatch weight transpose.
__device__ void phase_cond_fc1(const Params& p) {
  const int lane = threadIdx.x % 32;
  for (int r = gwarp(); r < NOISE_H + INNER; r += nwarps_total()) {
    if (r < NOISE_H) {
      const float4* w = reinterpret_cast<const float4*>(p.noise_fc1 + (size_t)r * NOISE_F);
      float acc[NSIG] = {0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int i = 0; i < NOISE_F / 4 / 32; i++) {
        const int c = i * 32 + lane;
        float4 wv = __ldg(w + c);
#pragma unroll
        for (int s = 0; s < NSIG; s++) {
          float4 e = reinterpret_cast<const float4*>(p.fourier + s * NOISE_F)[c];
          acc[s] += wv.x * e.x + wv.y * e.y + wv.z * e.z + wv.w * e.w;
        }
      }
#pragma unroll
      for (int s = 0; s < NSIG; s++) {
        float v = warp_sum(acc[s]);
        if (lane == 0) p.nh[s * NOISE_H + r] = silu_f(v);
      }
    } else {
      const int rr = r - NOISE_H;
      const bf16* w = p.ctrl_fc1 + (size_t)rr * CTRL_IN;
      float acc = 0.f;
      for (int k = lane; k < CTRL_IN; k += 32) {
        float xin = k < 2 ? b2f(p.mouse[k]) : (k < 258 ? b2f(p.button[k - 2]) : b2f(p.scroll[0]));
        acc += b2f(w[k]) * xin;
      }
      acc = warp_sum(acc);
      if (lane == 0) p.ch[rr] = f2b(silu_f(rb(acc)));
    }
  }
  const int tid = blockIdx.x * NTHREADS + threadIdx.x, nt = NBLK * NTHREADS;
  // noise [32][32][64] -> xp[n][c*4+py*2+px]
  for (int i = tid; i < T * PK; i += nt) {
    const int n = i / PK, j = i % PK;
    const int c = j / 4, py = (j / 2) % 2, px = j % 2;
    const int y = n / 32, xx = n % 32;
    p.xp[i] = p.noise[(c * 32 + 2 * y + py) * 64 + 2 * xx + px];
  }
  // unpatch_w [2048][128] -> wuT [128][2048]
  for (int i = tid; i < PK * D; i += nt) {
    const int j = i / D, k = i % D;
    p.wuT[i] = p.unpatch_w[(size_t)k * PK + j];
  }
}

// C1: noise-MLP fc2 -> cond[5][2048] (bf16), control-MLP fc2 -> ctrl[2048].
__device__ void phase_cond_fc2(const Params& p) {
  const int lane = threadIdx.x % 32;
  for (int r = gwarp(); r < 2 * D; r += nwarps_total()) {
    if (r < D) {
      const float4* w = reinterpret_cast<const float4*>(p.noise_fc2 + (size_t)r * NOISE_H);
      float acc[NSIG] = {0.f, 0.f, 0.f, 0.f, 0.f};
      for (int i = 0; i < NOISE_H / 4 / 32; i++) {
        const int c = i * 32 + lane;
        float4 wv = __ldg(w + c);
#pragma unroll
        for (int s = 0; s < NSIG; s++) {
          float4 e = reinterpret_cast<const float4*>(p.nh + s * NOISE_H)[c];
          acc[s] += wv.x * e.x + wv.y * e.y + wv.z * e.z + wv.w * e.w;
        }
      }
#pragma unroll
      for (int s = 0; s < NSIG; s++) {
        float v = warp_sum(acc[s]);
        if (lane == 0) p.cond[s * D + r] = f2b(v);
      }
    } else {
      const int rr = r - D;
      const uint4* w = reinterpret_cast<const uint4*>(p.ctrl_fc2 + (size_t)rr * INNER);
      const uint4* xv = reinterpret_cast<const uint4*>(p.ch);
      float acc = 0.f;
      for (int i = 0; i < INNER / 8 / 32; i++) {
        const int c = i * 32 + lane;
        float wf[8], xf[8];
        unpack8(__ldg(w + c), wf);
        unpack8(xv[c], xf);
#pragma unroll
        for (int e = 0; e < 8; e++) acc += wf[e] * xf[e];
      }
      acc = warp_sum(acc);
      if (lane == 0) p.ctrl[rr] = f2b(acc);
    }
  }
}

// C2: per-layer conditioning activations silu(cond + bias), silu(cond), rms(ctrl).
__device__ void phase_cond_act(const Params& p) {
  const int tid = blockIdx.x * NTHREADS + threadIdx.x, nt = NBLK * NTHREADS;
  for (int i = tid; i < NL * NSIG * D; i += nt) {
    const int k = i % D, s = (i / D) % NSIG, l = i / (D * NSIG);
    const float c = b2f(p.cond[s * D + k]);
    p.attn_h[i] = f2b(silu_f(rb(c + b2f(p.attn_cond_bias[l * D + k]))));
    p.mlp_h[i] = f2b(silu_f(rb(c + b2f(p.mlp_cond_bias[l * D + k]))));
  }
  for (int i = tid; i < NSIG * D; i += nt) p.out_h[i] = f2b(silu_f(b2f(p.cond[i])));
  if (blockIdx.x == NBLK - 1 && threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float ss = 0.f;
    for (int k = lane; k < D; k += 32) { float v = b2f(p.ctrl[k]); ss += v * v; }
    ss = warp_sum(ss);
    const float r = rsqrtf(ss / D + RMS_EPS);
    for (int k = lane; k < D; k += 32) p.ctrl_n[k] = f2b(b2f(p.ctrl[k]) * r);
  }
}

// C3: all one-token conditioning matvecs: s0 b0 g0 s1 b1 g1 for every layer and
// sigma, the output-head [a; c] for the 4 denoise sigmas, ctrl_n @ fuse_c.
// Each block walks a contiguous range of 64-row items, so consecutive items
// mostly share their input vectors and the fp32 copy in smem is reloaded only
// when the vector changes. Each warp runs R = 4 rows at once: 4 independent
// weight streams in flight per lane, and every hv chunk read from smem serves
// all 4 rows. The per-row lane/column mapping and fp32 order are unchanged.
template <int NV>
__device__ __forceinline__ void cond_matvec_rows(const bf16* W, const float* hv, bf16* out, int ostride, int warp,
                                                 int lane) {
  constexpr int RC = 64, R = 4;
#pragma unroll 1
  for (int r0 = warp * R; r0 < RC; r0 += NWARPS * R) {
    float acc[R][NV];
#pragma unroll
    for (int q = 0; q < R; q++)
#pragma unroll
      for (int s = 0; s < NV; s++) acc[q][s] = 0.f;
    const uint4* w = reinterpret_cast<const uint4*>(W + (size_t)r0 * D);
#pragma unroll
    for (int i = 0; i < D / 8 / 32; i++) {
      const int c = i * 32 + lane;
      uint4 wu[R];
#pragma unroll
      for (int q = 0; q < R; q++) wu[q] = __ldg(w + (size_t)q * (D / 8) + c);
#pragma unroll
      for (int s = 0; s < NV; s++) {
        const float4* hs = reinterpret_cast<const float4*>(hv + s * D + c * 8);
        const float4 h0 = hs[0], h1 = hs[1];
#pragma unroll
        for (int q = 0; q < R; q++) {
          float wf[8];
          unpack8(wu[q], wf);
          float a = acc[q][s];
          a += wf[0] * h0.x; a += wf[1] * h0.y; a += wf[2] * h0.z; a += wf[3] * h0.w;
          a += wf[4] * h1.x; a += wf[5] * h1.y; a += wf[6] * h1.z; a += wf[7] * h1.w;
          acc[q][s] = a;
        }
      }
    }
#pragma unroll
    for (int q = 0; q < R; q++)
#pragma unroll
      for (int s = 0; s < NV; s++) {
        float v = warp_sum(acc[q][s]);
        if (lane == 0) out[(size_t)s * ostride + r0 + q] = f2b(v);
      }
  }
}

__device__ void phase_cond_matvec(const Params& p, char* smem) {
  float* hv = reinterpret_cast<float*>(smem);  // [nvec][2048]
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  constexpr int RC = 64;  // rows per item
  constexpr int NA = NL * 6 * (D / RC), NB = 2 * D / RC, NC = NFUSE * (D / RC);
  constexpr int NI = NA + NB + NC;
  const int i0 = (int)(((long long)blockIdx.x * NI) / NBLK);
  const int i1 = (int)(((long long)(blockIdx.x + 1) * NI) / NBLK);
  const bf16* loaded = nullptr;
  for (int item = i0; item < i1; item++) {
    const bf16* W;
    const bf16* vec;
    int nvec;
    bf16* out;
    int ostride;
    if (item < NA) {
      const int l = item / (6 * (D / RC)), j = (item / (D / RC)) % 6, c = item % (D / RC);
      const bf16* base = j < 3 ? p.attn_cond_w : p.mlp_cond_w;
      W = base + ((size_t)(l * 3 + j % 3) * D + c * RC) * D;
      vec = (j < 3 ? p.attn_h : p.mlp_h) + (size_t)l * NSIG * D;
      nvec = NSIG;
      out = p.mods + ((size_t)l * NSIG * 6 + j) * D + c * RC;
      ostride = 6 * D;
    } else if (item < NA + NB) {
      const int c = item - NA;
      W = p.out_norm_w + (size_t)c * RC * D;
      vec = p.out_h;
      nvec = 4;
      out = p.ac + c * RC;
      ostride = 2 * D;
    } else {
      const int i = (item - NA - NB) / (D / RC), c = (item - NA - NB) % (D / RC);
      W = p.fuse_c + ((size_t)i * D + c * RC) * D;
      vec = p.ctrl_n;
      nvec = 1;
      out = p.cvec + i * D + c * RC;
      ostride = 0;
    }
    if (vec != loaded) {  // vectors produced earlier in this launch; reloaded per call
      __syncthreads();
      const uint4* v4 = reinterpret_cast<const uint4*>(vec);
      for (int i = threadIdx.x; i < nvec * D / 8; i += NTHREADS) {
        float f[8];
        unpack8(v4[i], f);
        reinterpret_cast<float4*>(hv)[2 * i] = make_float4(f[0], f[1], f[2], f[3]);
        reinterpret_cast<float4*>(hv)[2 * i + 1] = make_float4(f[4], f[5], f[6], f[7]);
      }
      __syncthreads();
      loaded = vec;
    }
    if (nvec == NSIG) cond_matvec_rows<NSIG>(W, hv, out, ostride, warp, lane);
    else if (nvec == 4) cond_matvec_rows<4>(W, hv, out, ostride, warp, lane);
    else cond_matvec_rows<1>(W, hv, out, ostride, warp, lane);
  }
}

// ------------------------------------------------------------------ token phases
// Row-wise rms (+ optional modulation (1+scale), shift, silu): out = f(rms(x)).
// Two warps per row (each owns 1024 columns, 4 uint4 per lane), so 4 rows per
// block cover the 512 rows in one pass over 128 of the blocks. scale/shift are
// the same for every row: each lane loads its chunks of both up front with its
// x chunks, so no L2 round trip sits between the reduction and the stores.
template <bool HAS_SCALE, bool SILU>
__device__ __forceinline__ void phase_modulate(const bf16* __restrict__ x, bf16* __restrict__ out, const bf16* __restrict__ scale,
                                               const bf16* __restrict__ shift) {
  __shared__ float s_red[2][NWARPS];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  constexpr int RPB = NWARPS / 2;  // rows per block per pass
  const int half = warp & 1;
  const int cb = half * (D / 16) + lane;  // uint4 index of chunk i: cb + i * 32
  if ((int)blockIdx.x * RPB >= T) return;
  uint4 scu[4], shu[4];
  if constexpr (HAS_SCALE) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      scu[i] = reinterpret_cast<const uint4*>(scale)[cb + i * 32];
      shu[i] = reinterpret_cast<const uint4*>(shift)[cb + i * 32];
    }
  }
  int it = 0;
  for (int rb0 = blockIdx.x * RPB; rb0 < T; rb0 += NBLK * RPB, it ^= 1) {
    const int row = rb0 + warp / 2;  // T % RPB == 0: always in range
    const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    uint4 xu[4];
#pragma unroll
    for (int i = 0; i < 4; i++) xu[i] = xr[cb + i * 32];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float v[8];
      unpack8(xu[i], v);
#pragma unroll
      for (int e = 0; e < 8; e++) ss += v[e] * v[e];
    }
    ss = warp_sum(ss);
    if (lane == 0) s_red[it][warp] = ss;
    __syncthreads();
    ss = s_red[it][warp & ~1] + s_red[it][warp | 1];
    const float r = rsqrtf(ss / D + RMS_EPS);
    if constexpr (!SILU) {
      // bf16x2-native modulate, bit-identical to rb(rb(rb(v*r) * rb(1+sc)) + sh):
      // a product of two bf16 is exact in fp32 (one rounding = mul.rn.bf16x2);
      // a sum of two bf16 rounded to fp32 then bf16 equals one RN rounding
      // (24 >= 2*8+2), i.e. add.rn.bf16x2.
      const __nv_bfloat162 one2 = __floats2bfloat162_rn(1.0f, 1.0f);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float v[8];
        unpack8(xu[i], v);
        const uint32_t* scw = reinterpret_cast<const uint32_t*>(&scu[i]);
        const uint32_t* shw = reinterpret_cast<const uint32_t*>(&shu[i]);
        uint4 pk;
        uint32_t* pw = reinterpret_cast<uint32_t*>(&pk);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const __nv_bfloat162 n2 = __floats2bfloat162_rn(v[2 * j] * r, v[2 * j + 1] * r);
          if constexpr (!HAS_SCALE) {  // fuse norm: rb(v * r)
            pw[j] = b2w(n2);
            continue;
          }
          uint32_t a = scw[j], b = shw[j];
          const __nv_bfloat162 t2 = __hadd2_rn(one2, *reinterpret_cast<const __nv_bfloat162*>(&a));
          __nv_bfloat162 o2 = __hadd2_rn(__hmul2_rn(n2, t2), *reinterpret_cast<const __nv_bfloat162*>(&b));
          pw[j] = *reinterpret_cast<uint32_t*>(&o2);
        }
        reinterpret_cast<uint4*>(out + (size_t)row * D)[cb + i * 32] = pk;
      }
    } else {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float v[8], o[8];
      unpack8(xu[i], v);
      float sc[8], sh[8];
      if constexpr (HAS_SCALE) {
        unpack8(scu[i], sc);
        unpack8(shu[i], sh);
      }
#pragma unroll
      for (int e = 0; e < 8; e++) {
        float n = rb(v[e] * r);
        if constexpr (HAS_SCALE) {
          float t = rb(1.0f + sc[e]);
          n = rb(rb(n * t) + sh[e]);
        }
        n = rb(silu_f(n));
        o[e] = n;
      }
      uint4 pk;
      pk.x = pack2(o[0], o[1]); pk.y = pack2(o[2], o[3]); pk.z = pack2(o[4], o[5]); pk.w = pack2(o[6], o[7]);
      reinterpret_cast<uint4*>(out + (size_t)row * D)[cb + i * 32] = pk;
    }
    }
  }
}

// Block owning flattened chunk x when W chunks are cut into nb equal ranges.
__device__ __forceinline__ int sk_start(int b, int W, int nb) { return b * W / nb; }  // W * nb < 2^31 for this geometry
__device__ __forceinline__ int sk_owner(int x, int W, int nb) {
  int b = x * nb / W;
  while (b + 1 < nb && sk_start(b + 1, W, nb) <= x) b++;
  while (b > 0 && sk_start(b, W, nb) > x) b--;
  return b;
}

// Split-KV (stream-K) flash attention over visible cache slots + the frame's
// own keys. A segment = (kv head g, 64 tokens, contiguous chunk range) x both
// q heads of the group, run on the tcgen05 engine of attn_tc.cuh. Writes unnormalised fp32 O, row max
// m (raw score units) and row sum l into slot item*APARTS + (block - first
// block of the item).
__device__ void phase_attention(const Params& p, int l, char* smem) {
  const int nv = p.nvis[l];
  const int nchunks = (nv + 1) * (T / AKV);
  const float sl2 = 0.125f * 1.4426950408889634f;
  const int W = AITEMS * nchunks;
  // Visible slot ids in shared memory, so a chunk's copy issue never waits on
  // a dependent global load (read once per layer; ordered by the first
  // __syncthreads of the chunk loop).
  __shared__ int s_vis[SLOTS];
  if (threadIdx.x < SLOTS) s_vis[threadIdx.x] = p.vis[l * SLOTS + threadIdx.x];
  atc::init();  // includes __syncthreads
  uint32_t aph = 0;
  const int xend = sk_start(blockIdx.x + 1, W, NBLK);
  for (int x = sk_start(blockIdx.x, W, NBLK); x < xend;) {
    const int item = x / nchunks;
    const int g = item / (T / 64), tt = item % (T / 64);
    const int c0 = x - item * nchunks;
    const int c1 = min(xend - item * nchunks, nchunks);
    const int nc = c1 - c0;
    const int part = blockIdx.x - sk_owner(item * nchunks, W, NBLK);
    if (part >= APARTS) __trap();
    const int unit = item * APARTS + part;
    x += nc;
    float ov[32], oM, oL;
    atc::segment_regs(
        [&](int R) { return p.qn + (size_t)(tt * 64 + R % 64) * D + (2 * g + R / 64) * HD; },
        [&](int cl, const bf16*& kb, const bf16*& vb) {
          const int c = c0 + cl;
          if (c < nv * (T / AKV)) {
            const int slot = s_vis[c / (T / AKV)];
            const size_t off = (((size_t)l * SLOTS + slot) * T + (c % (T / AKV)) * AKV) * NKV * HD + g * HD;
            kb = p.k_cache + off;
            vb = p.v_cache + off;
          } else {
            const size_t off = (size_t)(c - nv * (T / AKV)) * AKV * NKV * HD + g * HD;
            kb = p.kn + off;
            vb = p.vn + off;
          }
        },
        NKV * HD, nc, sl2, smem, ov, oM, oL, aph);
    // Last-arriver combine: the block that completes an item's partials merges
    // all of them (fp32 log-sum-exp, fixed part order) and writes the BF16
    // output; no extra grid barrier. The counter is reset by that block, and
    // the next use is behind at least one grid barrier.
    // Thread -> (row R, columns [cb, cb+32)) as in the segment, so the own
    // partial is merged from registers.
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int R = (warp % 4) * 32 + lane, cb = (warp / 4) * 32;
    const int np = sk_owner(item * nchunks + nchunks - 1, W, NBLK) - sk_owner(item * nchunks, W, NBLK) + 1;
    __shared__ int s_last;
    // Known-last fast path, on the block's final segment only: one acquire
    // load of the counter; if every sibling has already arrived (each wrote its
    // partial, fenced and then incremented), this block is certainly last and
    // skips its own partial write, the fence and the atomic.
    if (x >= xend) {
      if (threadIdx.x == 0) {
        unsigned c;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(c) : "l"(p.acnt + item) : "memory");
        const int fast = (int)c == np - 1;
        if (fast) {
          asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p.acnt + item), "r"(0u) : "memory");
          __threadfence();
        }
        s_last = fast ? 2 : 0;
      }
      __syncthreads();
    }
    if (!(x >= xend) || s_last != 2) {
      float4* op = reinterpret_cast<float4*>(p.opart + ((size_t)unit * AQ + R) * HD + cb);
#pragma unroll
      for (int q = 0; q < 8; q++) op[q] = make_float4(ov[4 * q], ov[4 * q + 1], ov[4 * q + 2], ov[4 * q + 3]);
      if (cb == 0) *reinterpret_cast<float2*>(p.ml + ((size_t)unit * AQ + R) * 2) = make_float2(oM, oL);
      __threadfence();
      __syncthreads();
      if (threadIdx.x == 0) {
        const unsigned old = atomicAdd(p.acnt + item, 1u);
        const int last = (int)old + 1 == np;
        if (last) {
          atomicExch(p.acnt + item, 0u);
          __threadfence();
        }
        s_last = last;
      }
      __syncthreads();
    }
    if (s_last) {
      // Every sibling load is issued before the first use (one (m, l) float2
      // per part, then all partial-O float4s); the own part comes from
      // registers (the same fp32 bits it would have written). The fp32 merge
      // math and its j order are unchanged.
      // Sibling k (k < APARTS - 1) is part j = k + (k >= part).
      float2 mls[APARTS - 1];
#pragma unroll
      for (int k = 0; k < APARTS - 1; k++) {
        const int j = k + (k >= part);
        mls[k] = make_float2(-INFINITY, 0.f);
        if (j < np) mls[k] = __ldcg(reinterpret_cast<const float2*>(p.ml + (((size_t)item * APARTS + j) * AQ + R) * 2));
      }
      float4 vs[APARTS - 1][8];
#pragma unroll
      for (int k = 0; k < APARTS - 1; k++) {
        const int j = k + (k >= part);
        const float4* src = reinterpret_cast<const float4*>(p.opart + (((size_t)item * APARTS + j) * AQ + R) * HD + cb);
#pragma unroll
        for (int q = 0; q < 8; q++) {
          vs[k][q] = make_float4(0.f, 0.f, 0.f, 0.f);
          if (j < np) vs[k][q] = __ldcg(src + q);
        }
      }
      float2 mlj[APARTS];
#pragma unroll
      for (int j = 0; j < APARTS; j++)
        mlj[j] = j == part ? make_float2(oM, oL) : j < part ? mls[j] : mls[j > 0 ? j - 1 : 0];
      float wj[APARTS];
      float M = -INFINITY;
#pragma unroll
      for (int j = 0; j < APARTS; j++)
        if (j < np) M = fmaxf(M, mlj[j].x);
      float L = 0.f;
#pragma unroll
      for (int j = 0; j < APARTS; j++) {
        wj[j] = 0.f;
        if (j < np) {
          wj[j] = exp2f((mlj[j].x - M) * sl2);
          L += wj[j] * mlj[j].y;
        }
      }
      const float inv = 1.f / L;
      const int head = 2 * g + R / 64, tok = tt * 64 + R % 64;
      bf16* dst = p.attn + (size_t)tok * D + head * HD + cb;
#pragma unroll
      for (int q2 = 0; q2 < 4; q2++) {
        float o[8];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int q = 2 * q2 + h;
          float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
          for (int j = 0; j < APARTS; j++) {
            if (j < np) {
              const float4 vo = make_float4(ov[4 * q], ov[4 * q + 1], ov[4 * q + 2], ov[4 * q + 3]);
              const float4 vv = j == part ? vo : j < part ? vs[j < APARTS - 1 ? j : 0][q] : vs[j > 0 ? j - 1 : 0][q];
              acc.x += wj[j] * vv.x; acc.y += wj[j] * vv.y; acc.z += wj[j] * vv.z; acc.w += wj[j] * vv.w;
            }
          }
          o[4 * h + 0] = acc.x * inv; o[4 * h + 1] = acc.y * inv;
          o[4 * h + 2] = acc.z * inv; o[4 * h + 3] = acc.w * inv;
        }
        store8(dst + q2 * 8, o);
      }
    }
    __syncthreads();
  }
}

// ------------------------------------------------------------------ GEMM phases
__device__ void phase_patch_embed(const Params& p, char* smem) {
  const bf16* W = p.patch_w;
  bf16* x = p.x;
  gemm_tiles<64>(p.xp, PK, D, [=](int n) { return W + (size_t)n * PK; },
                 [=](int r, int c, float v0, float v1) { store2(x + (size_t)r * D + c, v0, v1); }, smem);
}

// QKV epilogue straight from TMEM for one (token row, head) per thread:
// tl = TMEM address of the row's 64 accumulator columns of head hh. Per-head rms
// (sum order c = 0..63) + rope on q / k, value-residual lerp on v; x = rb(acc).
#ifndef QKV_ROW_NOINLINE
#define QKV_ROW_NOINLINE 0
#endif
#if QKV_ROW_NOINLINE
__device__ __noinline__
#else
__device__ __forceinline__
#endif
void qkv_row_norm_rope(const Params& p, int l, bool kv_pass, int t, int hh, uint32_t tl) {
  if (hh < NH + NKV) {
    float ss = 0.f;
#pragma unroll 1
    for (int c = 0; c < HD; c += 16) {
      float x[16];
      tc::ld16(tl + c, x);
#pragma unroll
      for (int e = 0; e < 16; e++) {
        const float v = rb(x[e]);
        ss += v * v;
      }
    }
    const float r = rsqrtf(ss / HD + RMS_EPS);
    bf16 *dst, *kw = nullptr;
    if (hh < NH) {
      dst = p.qn + (size_t)t * D + hh * HD;
    } else {
      const int g = hh - NH;
      dst = p.kn + (size_t)t * NKV * HD + g * HD;
      if (kv_pass) kw = p.k_write + ((size_t)l * T + t) * NKV * HD + g * HD;
    }
    const float* cs_t = p.rope_cos + t * 32;
    const float* sn_t = p.rope_sin + t * 32;
#pragma unroll 1
    for (int i0 = 0; i0 < 32; i0 += 8) {  // pairs (2i, 2i+1), i = i0 .. i0+7
      float x[16], cs[8], sn[8], ne[8], no[8];
      tc::ld16(tl + 2 * i0, x);
      *reinterpret_cast<float4*>(cs) = *reinterpret_cast<const float4*>(cs_t + i0);
      *reinterpret_cast<float4*>(cs + 4) = *reinterpret_cast<const float4*>(cs_t + i0 + 4);
      *reinterpret_cast<float4*>(sn) = *reinterpret_cast<const float4*>(sn_t + i0);
      *reinterpret_cast<float4*>(sn + 4) = *reinterpret_cast<const float4*>(sn_t + i0 + 4);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const float e = rb(rb(x[2 * i]) * r), o = rb(rb(x[2 * i + 1]) * r);
        ne[i] = __fsub_rn(__fmul_rn(e, cs[i]), __fmul_rn(o, sn[i]));
        no[i] = __fadd_rn(__fmul_rn(o, cs[i]), __fmul_rn(e, sn[i]));
      }
      store8(dst + i0, ne);
      store8(dst + 32 + i0, no);
      if (kw) {
        store8(kw + i0, ne);
        store8(kw + 32 + i0, no);
      }
    }
  } else {
    const int g = hh - NH - NKV;
    const float lam = b2f(p.v_lamb[l]);
    bf16* vf = p.vfirst + (size_t)t * NKV * HD + g * HD;
    bf16* vn = p.vn + (size_t)t * NKV * HD + g * HD;
    bf16* vw = kv_pass ? p.v_write + ((size_t)l * T + t) * NKV * HD + g * HD : nullptr;
#pragma unroll 1
    for (int c = 0; c < HD; c += 16) {
      float x[16];
      tc::ld16(tl + c, x);
#pragma unroll
      for (int h8 = 0; h8 < 16; h8 += 8) {
        float v[8], out[8];
#pragma unroll
        for (int e = 0; e < 8; e++) v[e] = rb(x[h8 + e]);
        if (l == 0) {
          store8(vf + c + h8, v);
#pragma unroll
          for (int e = 0; e < 8; e++) out[e] = v[e];
        } else {
          float f[8];
          load8(vf + c + h8, f);
#pragma unroll
          for (int e = 0; e < 8; e++)
            out[e] = fabsf(lam) < 0.5f ? v[e] + lam * (f[e] - v[e]) : f[e] - (f[e] - v[e]) * (1.0f - lam);
        }
        store8(vn + c + h8, out);
        if (vw) store8(vw + c + h8, out);
      }
    }
  }
}

// QKV projection with the per-head rms / rope / value-residual epilogue.
// tcgen05 engine, 128x128 tiles (two heads), epilogue straight from TMEM:
// thread = one token row x one head (warp w: rows 32*(w%4).., head w/4).
__device__ void phase_qkv_gemm(const Params& p, int l, bool kv_pass, char* smem) {
  tc::gemm_rows<128>(
      [&](int tm) { return tc::Src{&p.tm_h, tm * BM}; }, T, D, QKV_N,
      [&](int tn) {
        const int n = tn * 128;
        return n < D ? tc::Src{&p.tm_wq, l * D + n}
                     : (n < D + NKV * HD ? tc::Src{&p.tm_wk, l * NKV * HD + n - D}
                                         : tc::Src{&p.tm_wv, l * NKV * HD + n - D - NKV * HD});
      },
      [&](int tm, int tn, uint32_t tl) {
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        qkv_row_norm_rope(p, l, kv_pass, tm * BM + (warp % 4) * 32 + lane, tn * 2 + warp / 4, tl);
      },
      smem, 6);
}

// Tiling of the 512x2048x2048 GEMMs (Wo, fuse_in, fuse_out).
// TC_SQ_MODE 0: gemm_tma 128 x TC_SQ_BN (SPLIT by BN), smem-staged epilogue
//            1: 128x128 split-K 2, partials straight from TMEM (gemm_split2_direct)
//            2: 128x64 tiles, no split, TMEM-direct epilogue (gemm_cols<64, 32, 32>)
#ifndef TC_SQ_MODE
#define TC_SQ_MODE 1
#endif
#ifndef TC_SQ_BN
#define TC_SQ_BN 64
#endif
constexpr int SQ_MODE = TC_SQ_MODE;
constexpr int SQ_BN = SQ_MODE == 1 ? 128 : (SQ_MODE == 2 ? 64 : TC_SQ_BN);
constexpr int SQ_SPLIT = SQ_BN == 256 ? 4 : (SQ_BN == 128 ? 2 : 1);
#ifndef TC_FC1_148
#define TC_FC1_148 1
#endif
// fc1 column tiles: 4 x 37 (31 x 224 + 6 x 208) = 148, or 4 x 32 x 256 = 128
constexpr int FC1_BN = TC_FC1_148 ? 224 : 256, FC1_NCT = TC_FC1_148 ? 37 : 32, FC1_NBIG = TC_FC1_148 ? 31 : 32;
static_assert(FC1_NBIG * FC1_BN + (FC1_NCT - FC1_NBIG) * (FC1_BN - 16) == INNER, "fc1 column tiles");

// C[512][2048] = A W^T (K = 2048) with W rows wrow0.., epi(row, col, v[8])
// on the fp32 accumulator (split-K: on the fixed-order sum of the partials).
template <class Epi>
// SQ_MODE 1 prefetches the epilogue's row operand xg[r][c..c+8) and column
// operand gg[c..c+8) (bf16, row pitch D; nullptr = unused) and passes them to
// epi(row, col, v[8], xrow, gcol) as raw uint4; other modes load them in place.
__device__ __forceinline__ void sq_gemm(const Params& p, const CUtensorMap* A, const CUtensorMap* W, int wrow0, Epi epi,
                                        char* smem, int pid, const bf16* xg, const bf16* gg) {
  if constexpr (SQ_MODE == 1) {
    tc::gemm_split2_direct<128>([=](int tm) { return tc::Src{A, tm * BM}; }, T, D, D,
                                [=](int tn) { return tc::Src{W, wrow0 + tn * 128}; }, epi, smem, p.part, p.tcnt,
                                reinterpret_cast<const uint16_t*>(xg), reinterpret_cast<const uint16_t*>(gg), pid);
  } else {
  const auto epi8 = [=](int r, int c, const float* v) {
    const uint4 z = make_uint4(0, 0, 0, 0);
    epi(r, c, v, xg ? *reinterpret_cast<const uint4*>(xg + (size_t)r * D + c) : z,
        gg ? *reinterpret_cast<const uint4*>(gg + c) : z);
  };
  if constexpr (SQ_MODE == 2) {
    tc::gemm_cols<64, D / 64, D / 64>([=](int tm) { return tc::Src{A, tm * BM}; }, T, D,
                                      [=](int n0) { return tc::Src{W, wrow0 + n0}; }, epi8, smem, pid);
  } else {
    tc::gemm_tma<SQ_BN, SQ_SPLIT>([=](int tm) { return tc::Src{A, tm * BM}; }, T, D, D,
                                  [=](int tn) { return tc::Src{W, wrow0 + tn * SQ_BN}; }, epi8, smem, p.part, p.tcnt,
                                  0, pid);
  }
  }
}

// x = x + g * (A W^T), BF16 rounding after the matmul, the gate and the add.
__device__ void phase_wo_gemm(const Params& p, int l, const bf16* g0, char* smem) {
  bf16* x = p.x;
  sq_gemm(p, &p.tm_attn, &p.tm_wo, l * D,
          [=](int r, int c, const float* v, uint4 xu, uint4 gu) {
            *reinterpret_cast<uint4*>(x + (size_t)r * D + c) = gate_res8(v, gu, xu);
          },
          smem, 9, x, g0);
}

__device__ void phase_fuse_in_gemm(const Params& p, int fi, char* smem) {
  const bf16* cv = p.cvec + fi * D;
  bf16* out = p.f;
  sq_gemm(p, &p.tm_h, &p.tm_fuse_x, fi * D,
          [=](int r, int c, const float* v, uint4, uint4 gu) {
            float t[8], o[8];
            unpack8(add8(v, gu), t);  // rb(rb(v) + cc)
#pragma unroll
            for (int e = 0; e < 8; e++) o[e] = silu_fast(t[e]);
            store8(out + (size_t)r * D + c, o);
          },
          smem, 11, nullptr, cv);
}

__device__ void phase_fuse_out_gemm(const Params& p, int fi, char* smem) {
  bf16* x = p.x;
  sq_gemm(p, &p.tm_f, &p.tm_fuse_out, fi * D,
          [=](int r, int c, const float* v, uint4 xu, uint4) {
            *reinterpret_cast<uint4*>(x + (size_t)r * D + c) = add8(v, xu);
          },
          smem, 12, x, nullptr);
}

// fc1 / fc2 on the tcgen05 engine (tc_gemm.cuh).
__device__ void phase_fc1_gemm(const Params& p, int l, char* smem) {
  bf16* out = p.u;
  // 4 row tiles x 37 column tiles (31 x 224 + 6 x 208 = 8192): one tile per SM
  tc::gemm_cols<FC1_BN, FC1_NCT, FC1_NBIG>([&](int tm) { return tc::Src{&p.tm_h, tm * BM}; }, T, D,
                    [&](int n0) { return tc::Src{&p.tm_fc1, l * INNER + n0}; },
                [=](int r, int c, const float* v) {
                  float o[8];
#pragma unroll
                  for (int e = 0; e < 8; e++) o[e] = silu_fast(rb(v[e]));
                  store8(out + (size_t)r * INNER + c, o);
                },
                smem, 14);
}

// fc2: 32 tiles of 128x256 x split-K 4 = 128 items, partials straight from TMEM
// (p.part [4][512][2048], counters tcnt[192..223]), same sum order as before.
__device__ void phase_fc2_gemm(const Params& p, int l, const bf16* g1, char* smem) {
  bf16* x = p.x;
  const CUtensorMap *A = &p.tm_u, *W = &p.tm_fc2;
  tc::gemm_split_direct<256, 4>([=](int tm) { return tc::Src{A, tm * BM}; }, T, INNER, D,
                                [=](int tn) { return tc::Src{W, l * D + tn * 256}; },
                                [=](int r, int c, const float* v, const char* xs, const char* gs) {
                                  // xs / gs: smem copies of x[r][c..c+8) and g1[c..c+8)
                                  *reinterpret_cast<uint4*>(x + (size_t)r * D + c) =
                                      gate_res8(v, *reinterpret_cast<const uint4*>(gs), *reinterpret_cast<const uint4*>(xs));
                                },
                                smem, p.part, p.tcnt, reinterpret_cast<const uint16_t*>(x),
                                reinterpret_cast<const uint16_t*>(g1), 15);
}

// velocity = conv_transpose(head(x)) + bias, then x_latent += dsig * velocity.
// [512 x 128] = h[512 x 2048] x wuT^T is small (134 M MAC): 128 items of 8 rows
// x 64 columns, one per block, on CUDA cores instead of 8 tensor-core tiles.
// The 8 h rows of an item are staged in smem; warp w owns 8 columns, lane owns
// K chunks lane + 32 j; a reduce-scatter over the warp leaves 2 outputs per lane.
__device__ void phase_unpatch_update(const Params& p, float dsig, char* smem) {
  constexpr int UR = 8, UC = 64, NIT = (T / UR) * (PK / UC);
  const bf16* W = p.wuT;
  const bf16* bias = p.unpatch_b;
  bf16* xp = p.xp;
  uint4* sh = reinterpret_cast<uint4*>(smem);  // [UR][D / 8]
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int item = blockIdx.x; item < NIT; item += NBLK) {
    const int rg = item % (T / UR), cg = item / (T / UR);
    __syncthreads();
    const uint4* hs = reinterpret_cast<const uint4*>(p.h + (size_t)rg * UR * D);
    for (int i = threadIdx.x; i < UR * D / 8; i += NTHREADS) sh[i] = hs[i];
    __syncthreads();
    const int col0 = cg * UC + warp * 8;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)col0 * D);
    float acc[UR * 8];
#pragma unroll
    for (int i = 0; i < UR * 8; i++) acc[i] = 0.f;
#pragma unroll 1
    for (int j = 0; j < D / 8 / 32; j++) {
      const int k = j * 32 + lane;
      float wf[8][8];
#pragma unroll
      for (int n = 0; n < 8; n++) unpack8(wr[(size_t)n * (D / 8) + k], wf[n]);
#pragma unroll
      for (int r = 0; r < UR; r++) {
        float hf[8];
        unpack8(sh[r * (D / 8) + k], hf);
#pragma unroll
        for (int n = 0; n < 8; n++) {
          float a = acc[r * 8 + n];
#pragma unroll
          for (int e = 0; e < 8; e++) a += wf[n][e] * hf[e];
          acc[r * 8 + n] = a;
        }
      }
    }
    // reduce-scatter: after the step with offset o, lanes with bit o set keep the upper half
#pragma unroll
    for (int o = 16, m = 32; o; o >>= 1, m >>= 1) {
      const bool up = lane & o;
#pragma unroll
      for (int i = 0; i < m; i++) {
        const float send = up ? acc[i] : acc[i + m];
        const float keep = up ? acc[i + m] : acc[i];
        acc[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
      }
    }
    const int idx = ((lane >> 4) & 1) * 32 + ((lane >> 3) & 1) * 16 + ((lane >> 2) & 1) * 8 +
                    ((lane >> 1) & 1) * 4 + (lane & 1) * 2;
    const int r = rg * UR + idx / 8, c = col0 + idx % 8;
    const float vel0 = rb(acc[0] + b2f(bias[c / 4])), vel1 = rb(acc[1] + b2f(bias[(c + 1) / 4]));
    bf16* px = xp + (size_t)r * PK + c;
    float2 xv = load2(px);
    store2(px, xv.x + rb(dsig * vel0), xv.y + rb(dsig * vel1));
  }
}

__device__ void phase_write_latent(const Params& p) {
  const int tid = blockIdx.x * NTHREADS + threadIdx.x, nt = NBLK * NTHREADS;
  for (int i = tid; i < T * PK; i += nt) {
    const int n = i / PK, j = i % PK;
    const int c = j / 4, py = (j / 2) % 2, px = j % 2;
    const int y = n / 32, xx = n % 32;
    p.latent_out[(c * 32 + 2 * y + py) * 64 + 2 * xx + px] = p.xp[i];
  }
}

// ------------------------------------------------------------------ the megakernel
__global__ void __maxnreg__(234) megakernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(128) char smem[];
  unsigned long long* bar = p.bar;
#ifdef WFS_PROF
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    g_prof_last = now;
  }
#endif
  tc::tc_init();
  phase_cond_fc1(p);
  grid_sync(bar, 0);
  phase_cond_fc2(p);
  grid_sync(bar, 1);
  phase_cond_act(p);
  grid_sync(bar, 2);
  phase_cond_matvec(p, smem);
  grid_sync(bar, 3);
  for (int pass = 0; pass < NSIG; pass++) {
    const bool kv_pass = pass == NSIG - 1;
    phase_patch_embed(p, smem);
    grid_sync(bar, 4);
    for (int l = 0; l < NL; l++) {
      const bf16* m = p.mods + ((size_t)l * NSIG + pass) * 6 * D;
      phase_modulate<true, false>(p.x, p.h, m, m + D);  // attn modulate
      grid_sync(bar, 5);
      phase_qkv_gemm(p, l, kv_pass, smem);
      grid_sync(bar, 6);
      if (kv_pass && l == NL - 1) break;
      phase_attention(p, l, smem);
      grid_sync(bar, 8);
      phase_wo_gemm(p, l, m + 2 * D, smem);
      grid_sync(bar, 9);
      const int fi = p.fuse_idx[l];
      if (fi >= 0) {
        phase_modulate<false, false>(p.x, p.h, nullptr, nullptr);  // fuse norm
        grid_sync(bar, 10);
        phase_fuse_in_gemm(p, fi, smem);
        grid_sync(bar, 11);
        phase_fuse_out_gemm(p, fi, smem);
        grid_sync(bar, 12);
      }
      phase_modulate<true, false>(p.x, p.h, m + 3 * D, m + 4 * D);  // mlp modulate
      grid_sync(bar, 13);
      phase_fc1_gemm(p, l, smem);
      grid_sync(bar, 14);
      phase_fc2_gemm(p, l, m + 5 * D, smem);
      grid_sync(bar, 15);
    }
    if (!kv_pass) {
      const bf16* a = p.ac + (size_t)pass * 2 * D;
      phase_modulate<true, true>(p.x, p.h, a, a + D);  // output head
      grid_sync(bar, 16);
      phase_unpatch_update(p, p.dsig[pass], smem);
      grid_sync(bar, 17);
    }
  }
  phase_write_latent(p);
  tc::tc_finish();
}

}  // namespace

extern "C" int wfs_nptr() { return NPTR; }

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

// 2D bf16 tensor map over a row-major [rows][k] matrix, box {64, box_rows}, 128B swizzle.
static int encode_map(CUtensorMap* m, const void* base, unsigned long long k, unsigned long long rows,
                      unsigned box_rows) {
  cuuint64_t dims[2] = {k, rows};
  cuuint64_t strides[1] = {k * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS ? 0 : 1000 + (int)r;
}

extern "C" int wfs_init(int* grid_out, int* smem_out) {
  cudaError_t e = cudaFuncSetAttribute(megakernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
  if (e != cudaSuccess) return (int)e;
  cudaDriverEntryPointQueryResult q;
  e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&g_encode, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !g_encode) return -2;
  int dev = 0, sms = 0, occ = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, megakernel, NTHREADS, SMEM_BYTES);
  if (e != cudaSuccess) return (int)e;
  if (occ < 1) return -1;
  if constexpr (tc::CL > 1) {
    // grid = as many whole clusters as can be co-resident (at most one CTA per SM)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(sms / tc::CL * tc::CL);
    cfg.blockDim = dim3(NTHREADS);
    cfg.dynamicSmemBytes = SMEM_BYTES;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = tc::CL;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int ncl = 0;
    e = cudaOccupancyMaxActiveClusters(&ncl, (const void*)megakernel, &cfg);
    if (e != cudaSuccess) return (int)e;
    if (ncl < 1) return -4;
    *grid_out = (ncl * tc::CL < sms ? ncl * tc::CL : sms / tc::CL * tc::CL);
  } else {
    *grid_out = sms;
  }
  if (*grid_out != NBLK) return -5;  // kernel compiled for a fixed grid of NBLK CTAs
  *smem_out = SMEM_BYTES;
  return 0;
}

extern "C" int wfs_launch(const unsigned long long* ptrs, const float* dsig, unsigned long long stream, int grid) {
  if (grid != NBLK) return -5;  // kernel compiled for a fixed grid of NBLK CTAs
  Params p;
  memcpy(&p, ptrs, NPTR * 8);
  for (int i = 0; i < 4; i++) p.dsig[i] = dsig[i];
  int rc = 0;
  rc |= encode_map(&p.tm_h, p.h, D, T, 128);
  rc |= encode_map(&p.tm_attn, p.attn, D, T, 128);
  rc |= encode_map(&p.tm_f, p.f, D, T, 128);
  rc |= encode_map(&p.tm_u, p.u, INNER, T, 128);
  // W boxes: BN / CL rows (each CTA of a cluster loads and multicasts a slice)
  rc |= encode_map(&p.tm_wq, p.wq, D, (unsigned long long)NL * D, 128 / tc::CL);
  rc |= encode_map(&p.tm_wk, p.wk, D, (unsigned long long)NL * NKV * HD, 128 / tc::CL);
  rc |= encode_map(&p.tm_wv, p.wv, D, (unsigned long long)NL * NKV * HD, 128 / tc::CL);
  rc |= encode_map(&p.tm_wo, p.wo, D, (unsigned long long)NL * D, SQ_BN / tc::CL);
  rc |= encode_map(&p.tm_fuse_x, p.fuse_x, D, (unsigned long long)NFUSE * D, SQ_BN / tc::CL);
  rc |= encode_map(&p.tm_fuse_out, p.fuse_out, D, (unsigned long long)NFUSE * D, SQ_BN / tc::CL);
  rc |= encode_map(&p.tm_fc1, p.fc1, D, (unsigned long long)NL * INNER, FC1_BN);
  rc |= encode_map(&p.tm_fc2, p.fc2, INNER, (unsigned long long)NL * D, 256);
  if (rc) return -3;
  void* args[] = {&p};
  cudaError_t e;
  if constexpr (tc::CL > 1) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(NTHREADS);
    cfg.dynamicSmemBytes = SMEM_BYTES;
    cfg.stream = (cudaStream_t)stream;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = tc::CL;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeCooperative;
    at[1].val.cooperative = 1;
    cfg.attrs = at;
    cfg.numAttrs = 2;
    e = cudaLaunchKernelExC(&cfg, (const void*)megakernel, args);
  } else {
    e = cudaLaunchCooperativeKernel((const void*)megakernel, dim3(grid), dim3(NTHREADS), args, SMEM_BYTES,
                                    (cudaStream_t)stream);
  }
  return (int)e;
}

#ifdef WFS_PROF
extern "C" int wfs_gemm_prof_read(unsigned long long* out) {
  cudaMemcpyFromSymbol(out, tc::g_gp, sizeof(tc::g_gp));
  unsigned long long z[32 * 5] = {0};
  cudaMemcpyToSymbol(tc::g_gp, z, sizeof(z));
  return 0;
}
extern "C" int wfs_gemm_split_read(unsigned long long* out) {
  cudaMemcpyFromSymbol(out, tc::g_gs, sizeof(tc::g_gs));
  unsigned long long z[32 * 7] = {0};
  cudaMemcpyToSymbol(tc::g_gs, z, sizeof(z));
  return 0;
}
extern "C" int wfs_prof_read(unsigned long long* ns, unsigned long long* cnt) {
  cudaMemcpyFromSymbol(ns, g_prof_ns, sizeof(g_prof_ns));
  cudaMemcpyFromSymbol(cnt, g_prof_cnt, sizeof(g_prof_cnt));
  unsigned long long z[32] = {0};
  cudaMemcpyToSymbol(g_prof_ns, z, sizeof(z));
  cudaMemcpyToSymbol(g_prof_cnt, z, sizeof(z));
  return 0;
}
extern "C" int wfs_atc_read(unsigned long long* v) {  // [2][8] in-loop attention cycles, then cleared
  cudaMemcpyFromSymbol(v, atc::g_atc_prof, sizeof(atc::g_atc_prof));
  unsigned long long z[16] = {0};
  cudaMemcpyToSymbol(atc::g_atc_prof, z, sizeof(z));
  return 0;
}
#endif
