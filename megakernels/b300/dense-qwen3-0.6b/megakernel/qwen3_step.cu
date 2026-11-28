// Qwen3-0.6B single-token decode step (batch 1, context 128) as ONE persistent
// cooperative kernel. Phases are joined by grid-wide barriers (grid_barrier) and, around
// attention, by arrival counters (see "cross-phase sync" below the phases).
//
// Per layer (5 barriers):
//   phase_qkv    : every block recomputes RMSNorm(x, ln1) into smem; all warps
//                  stream Wq|Wk|Wv rows (4096 x 1024)             -> qkv
//   phase_attn   : 16 blocks, one per q head (K/V loads issued before the QKV wait):
//                  q/k norm, RoPE, k/v_write, exact softmax over 129 positions,
//                  P@V -> attn_o (ATT_NS_CFG=9: 144 blocks, position splits,
//                  last-arriving block per head sums the partials)
//   phase_oproj  : all warps stream Wo rows (1024 x 2048), residual -> x
//   phase_gateup : every block recomputes RMSNorm(x, ln2); all warps stream
//                  Wg,Wu rows (3072 x 1024 each), silu*up          -> act
//   phase_down   : all warps stream Wd rows (1024 x 3072), residual -> x
// Final: phase_lmhead (RMSNorm(x, fnorm), embed rows 151936 x 1024 -> logits,
//        per-block packed argmax key -> one 64-bit atomicMax slot; the last block to
//        take an end ticket decodes next_token and zeroes the sync counters).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace cg = cooperative_groups;
// ATTN_DEPS (documented at the cross-phase sync section) is read by phase_lmhead too.
#ifndef ATTN_DEPS
#define ATTN_DEPS 1
#endif
typedef __nv_bfloat16 bf16;

constexpr int H = 1024, QH = 16, KVH = 8, HD = 128, INTER = 3072, VOCAB = 151936;
constexpr int LAYERS = 28, CTX = 128, NPOS = CTX + 1;
constexpr int QD = QH * HD, KD = KVH * HD, QKV = QD + 2 * KD;
constexpr int NTHREADS = 256, NWARPS = NTHREADS / 32;
constexpr float EPS = 1e-6f;

struct Params {
  const int64_t* token;
  const bf16 *ln1, *wq, *wk, *wv, *qn, *kn, *wo, *ln2, *wg, *wu, *wd, *fnorm, *embed;
  const bf16 *kcache, *vcache;
  const bf16 *rope_cos, *rope_sin;  // [128] bf16, position CTX
  // outputs
  float* logits;
  int64_t* next_token;
  bf16 *k_write, *v_write;
  // scratch
  bf16 *x, *qkv, *attn_o, *act;
  float* blk_val;
  int* blk_idx;
  unsigned* sync;  // [SYNC_WORDS] zero-initialised once in build(); zero again at kernel exit
  float* att_part;  // [QH][ATT_NS][HD] fp32 attention partials
  int* att_cnt;     // [QH] arrival counters, zero between uses
};

struct Smem {
  __align__(16) bf16 xs[INTER];  // matvec input vector (bf16 values)
  float red[NWARPS];
  float rstat;
  // attention
  float q[HD], k[HD], v[HD];
  float p[NPOS + 3];
  float pv[NTHREADS];
  float bval[NWARPS];
  int bidx[NWARPS];
  __align__(8) unsigned long long bkey[NWARPS];  // lm_head per-warp packed argmax keys
  float part[96];  // split-K per-(row, 256-col segment) partial sums
  __align__(8) uint64_t wbar[2];  // TMA weight-staging mbarriers of buffers A, B
};

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ float bfr(float f) {  // round to bf16 and back
  return __bfloat162float(__float2bfloat16_rn(f));
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
// streaming weight load: read-only, do not allocate in L1
__device__ __forceinline__ uint4 ld_w(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ float dot8(uint4 w, uint4 x) {
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w);
  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x);
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 a = __bfloat1622float2(wp[i]);
    float2 b = __bfloat1622float2(xp[i]);
    acc = fmaf(a.x, b.x, acc);
    acc = fmaf(a.y, b.y, acc);
  }
  return acc;
}
// ---- plan 15 matvec body flags
// MV_RS 1: reduce-scatter butterfly for the per-value warp reductions of qkv/oproj/down
//   (every value sees exactly warp_sum's pairs (l, l^o) at every level -> bitwise equal).
// MV_XH 1: hoist the x chunks (load + bf16->fp32 once) out of the per-row/segment dots.
// GU_RS 1: reduce-scatter in gateup's one-pass body.
#ifndef MV_RS
#define MV_RS 1
#endif
#ifndef MV_XH
#define MV_XH 1
#endif
#ifndef GU_RS
#define GU_RS 1
#endif
// SK_DIRECTX 1: oproj/down lanes read their warp's x chunks straight from L2 into registers
// (no load_vec_smem STS + __syncthreads). RMS_1SYNC 1: rmsnorm_smem without the rstat sync.
#ifndef SK_DIRECTX
#define SK_DIRECTX 1
#endif
#ifndef RMS_1SYNC
#define RMS_1SYNC 0
#endif
// GU_ULD / QKV_ULD 1: the gateup one-pass body / the qkv MV_RS loop load every weight row
// slot of the warp unconditionally, the row index clamped to the block's last staged row
// (r0 + n - 1, inside the block's own slice), so all LDS.128 issue before the dots with no
// per-row branch; slots past the warp's rows are computed and discarded (stores keep their
// row predicates), so stored values are bitwise unchanged.
#ifndef GU_ULD
#define GU_ULD 1
#endif
#ifndef QKV_ULD
#define QKV_ULD 1
#endif
// Reduce-scatter of NS per-lane partials over a warp. At level o (16, 8, ...) a lane pair
// (l, l^o) splits its c values into A = [0, h) and B = [h, c) (h = ceil(c/2)); lanes with
// bit o clear keep A, set keep B, and each kept value k becomes own_k + partner_k, which is
// warp_sum's v + shfl_xor(v, o) for that value. Once one value is left, plain xor levels.
// Returns in a[0] the full sum of value *idx; valid is false on lanes whose slot is empty.
// All lanes holding a given index hold bitwise the same sum (fp add is commutative).
template <int NS>
__device__ __forceinline__ void rs_reduce(float (&a)[NS], int lane, int& idx, bool& valid) {
  int base = 0, cnt = NS;
  constexpr int c0 = NS;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    // compile-time c at this level: ceil(NS / 2^level)
    const int lvl = (o == 16) ? 0 : (o == 8) ? 1 : (o == 4) ? 2 : (o == 2) ? 3 : 4;
    const int c = (c0 + (1 << lvl) - 1) >> lvl;
    if (c > 1) {
      const int h = (c + 1) / 2;
      const bool hi = (lane & o) != 0;
#pragma unroll
      for (int k = 0; k < (NS + 1) / 2; k++) {
        if (k < h) {
          float send, keep;
          if (k + h < c) {
            send = hi ? a[k] : a[k + h];
            keep = hi ? a[k + h] : a[k];
          } else {
            send = a[k];
            keep = a[k];
          }
          a[k] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
      }
      base += hi ? h : 0;
      cnt = hi ? cnt - h : min(cnt, h);
    } else {
      a[0] += __shfl_xor_sync(0xffffffffu, a[0], o);
    }
  }
  idx = base;
  valid = cnt >= 1;
}
// number of reduce-scatter levels for NS values: lanes with the low (32 >> that) bits zero
// are the single writers of their index
template <int NS>
struct RsInfo {
  static constexpr int LV = NS <= 1 ? 0 : NS <= 2 ? 1 : NS <= 4 ? 2 : NS <= 8 ? 3 : NS <= 16 ? 4 : 5;
  static constexpr int LOWMASK = (32 >> LV) - 1;
};
__device__ __forceinline__ float dot8f(uint4 w, const float (&x)[8]) {
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w);
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 a = __bfloat1622float2(wp[i]);
    acc = fmaf(a.x, x[2 * i], acc);
    acc = fmaf(a.y, x[2 * i + 1], acc);
  }
  return acc;
}
__device__ __forceinline__ void cvt8(uint4 x, float (&f)[8]) {
  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 b = __bfloat1622float2(xp[i]);
    f[2 * i] = b.x;
    f[2 * i + 1] = b.y;
  }
}
// one warp: dot(W[row, 0:K], xs[0:K]), result in all lanes
template <int K>
__device__ __forceinline__ float warp_dot(const bf16* __restrict__ wrow, const bf16* xs) {
  constexpr int N = K / 256;
  const int lane = threadIdx.x & 31;
  const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
  const uint4* x4 = reinterpret_cast<const uint4*>(xs);
  uint4 w[N];
#pragma unroll
  for (int i = 0; i < N; i++) w[i] = ld_w(w4 + i * 32 + lane);
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < N; i++) acc += dot8(w[i], x4[i * 32 + lane]);
  return warp_sum(acc);
}

// Thread/block indices read through volatile asm: the compiler re-derives each phase's
// addresses from them instead of keeping them live across the 28-layer loop, which keeps
// the register budget of the weight-streaming phases for in-flight loads.
__device__ __forceinline__ int vtid() {
  int r;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(r));
  return r;
}
__device__ __forceinline__ int vbid() {
  int r;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(r));
  return r;
}
__device__ __forceinline__ int vgrid() {
  int r;
  asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(r));
  return r;
}

// ---------------------------------------------------------------- TMA weight staging
// Each block's weight slice of a matvec phase is copied HBM -> smem by the TMA engine
// (cp.async.bulk + mbarrier complete_tx), issued by thread 0 right after the grid barrier
// that frees the target buffer, i.e. one phase (or more) ahead of its use. Two dynamic smem
// buffers alternate per layer: qkv -> A, oproj -> B, gateup -> A, down -> B, so each buffer
// is used twice per layer and the phase parity of its mbarrier is static (first use of a
// layer: 0, second: 1). Weights are read from HBM on every launch; nothing survives it.
constexpr int SLICE_GRID = 148;  // smallest grid whose slices fit the buffers (checked in init)
constexpr int QKV_MAXR = (QKV + SLICE_GRID - 1) / SLICE_GRID;    // 28
constexpr int GU_MAXR = (INTER + SLICE_GRID - 1) / SLICE_GRID;   // 21
constexpr int SKR_MAXR = (H + SLICE_GRID - 1) / SLICE_GRID;      // 7
constexpr int BUF_A_BYTES = (QKV_MAXR * H > 2 * GU_MAXR * H ? QKV_MAXR * H : 2 * GU_MAXR * H) * 2;
constexpr int BUF_B_BYTES = (SKR_MAXR * QD > SKR_MAXR * INTER ? SKR_MAXR * QD : SKR_MAXR * INTER) * 2;
constexpr int DSMEM_BYTES = BUF_A_BYTES + BUF_B_BYTES;
enum { ST_QKV = 0, ST_OPROJ = 1, ST_GATEUP = 2, ST_DOWN = 3 };
// OPROJ_REBAL 1: at grid 148 the 12 six-row oproj slices (1024 = 136x7 + 12x6) go to blocks
// 0-11 (the attention blocks, which start oproj last); block b owns rows
// [b<12 ? 6b : 7b-12, ...). Every other grid, and down, keep the even split b*H/nb. Used by
// both staging paths and by splitk_residual, so each block's staged slice is its rows.
// j105 (eval_flags, 3 procs, median): 0.4864 ms vs 0.4894 ms with 0, bitwise equal.
#ifndef OPROJ_REBAL
#define OPROJ_REBAL 1
#endif
__device__ __forceinline__ int sk_row0(int kind, int b, int nb) {
#if OPROJ_REBAL
  if (kind == ST_OPROJ && nb == 148) return b < 12 ? 6 * b : 7 * b - 12;
#endif
  return b * H / nb;
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr_) {
  return (uint32_t)__cvta_generic_to_shared(ptr_);
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count)
               : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)),
               "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  const uint32_t a = smem_u32(bar);
  uint32_t done;
  do {
    asm volatile(
        "{\n .reg .pred P;\n"
        " mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\n"
        " selp.u32 %0, 1, 0, P;\n}"
        : "=r"(done)
        : "r"(a), "r"(parity)
        : "memory");
  } while (!done);
}
__device__ __forceinline__ void tma_g2s(void* dst, const void* src, uint32_t bytes,
                                        uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
          "r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}
// copy [src, src+bytes) to dst in <= 16 KB bulk copies
__device__ __forceinline__ void tma_piece(uint8_t* dst, const bf16* src, uint32_t bytes,
                                          uint64_t* bar) {
  const uint8_t* s8 = reinterpret_cast<const uint8_t*>(src);
  for (uint32_t o = 0; o < bytes; o += 16384u)
    tma_g2s(dst + o, s8 + o, min(16384u, bytes - o), bar);
}

// Thread 0 only: stage this block's slice of phase `kind` of layer l into buf (mbarrier bar).
// The slice layout in smem is the block's rows in order, as the consumer phases index it.
__device__ __forceinline__ void stage_weights(const Params& p, int kind, int l, uint8_t* buf,
                                           uint64_t* bar) {
  const int bid = vbid(), nb = vgrid();
  // order earlier generic-proxy reads of buf (released by the grid barrier) before the
  // async-proxy writes
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (kind == ST_QKV) {
    const int r0 = bid * QKV / nb, r1 = (bid + 1) * QKV / nb;
    mbar_expect_tx(bar, (uint32_t)(r1 - r0) * H * 2);
    const bf16* ws[3] = {p.wq + (size_t)l * QD * H, p.wk + (size_t)l * KD * H,
                         p.wv + (size_t)l * KD * H};
    const int base[3] = {0, QD, QD + KD}, rows[3] = {QD, KD, KD};
#pragma unroll
    for (int m = 0; m < 3; m++) {
      const int lo = max(r0, base[m]), hi = min(r1, base[m] + rows[m]);
      if (lo < hi)
        tma_piece(buf + (size_t)(lo - r0) * H * 2, ws[m] + (size_t)(lo - base[m]) * H,
                  (uint32_t)(hi - lo) * H * 2, bar);
    }
  } else if (kind == ST_GATEUP) {
    const int r0 = bid * INTER / nb, n = (bid + 1) * INTER / nb - r0;
    const uint32_t bytes = (uint32_t)n * H * 2;
    mbar_expect_tx(bar, 2 * bytes);
    tma_piece(buf, p.wg + ((size_t)l * INTER + r0) * H, bytes, bar);
    tma_piece(buf + bytes, p.wu + ((size_t)l * INTER + r0) * H, bytes, bar);
  } else {
    const int K = kind == ST_OPROJ ? QD : INTER;
    const bf16* W = kind == ST_OPROJ ? p.wo + (size_t)l * H * QD : p.wd + (size_t)l * H * INTER;
    const int r0 = sk_row0(kind, bid, nb), r1 = sk_row0(kind, bid + 1, nb);
    const uint32_t bytes = (uint32_t)(r1 - r0) * K * 2;
    mbar_expect_tx(bar, bytes);
    tma_piece(buf, W + (size_t)r0 * K, bytes, bar);
  }
}

// Copy n bf16 values produced inside this kernel (L2-coherent loads) into smem.
__device__ __forceinline__ void load_vec_smem(const bf16* src, bf16* dst, int n) {
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
  uint4* d4 = reinterpret_cast<uint4*>(dst);
  for (int i = threadIdx.x; i < n / 8; i += NTHREADS) d4[i] = __ldcg(s4 + i);
  __syncthreads();
}

// RMSNorm of H-vector x (bf16) with bf16 weight w -> smem xs (bf16), reference
// semantics: bf16( bf16(x * rsqrt(mean(x^2)+eps)) * w ).
__device__ void rmsnorm_smem(const bf16* x, const bf16* __restrict__ w, Smem& sm) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // 256 threads x 4 elements
  uint2 raw = __ldcg(reinterpret_cast<const uint2*>(x) + tid);
  // norm weight read together with x (both latencies overlap), not after the reduction
  const uint2 wraw = *(reinterpret_cast<const uint2*>(w) + tid);
  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float2 a = __bfloat1622float2(xp[0]), b = __bfloat1622float2(xp[1]);
  float ss = a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
  ss = warp_sum(ss);
  if (lane == 0) sm.red[warp] = ss;
  __syncthreads();
#if RMS_1SYNC
  // every warp performs warp 0's reduction (same values, same tree) -> same r
  float t = lane < NWARPS ? sm.red[lane] : 0.f;
  t = warp_sum(t);
  const float r = rsqrtf(t / (float)H + EPS);
#else
  if (warp == 0) {
    float t = lane < NWARPS ? sm.red[lane] : 0.f;
    t = warp_sum(t);
    if (lane == 0) sm.rstat = rsqrtf(t / (float)H + EPS);
  }
  __syncthreads();
  const float r = sm.rstat;
#endif
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wraw);
  float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
  bf16* o = sm.xs + tid * 4;
  o[0] = __float2bfloat16_rn(bfr(a.x * r) * wa.x);
  o[1] = __float2bfloat16_rn(bfr(a.y * r) * wa.y);
  o[2] = __float2bfloat16_rn(bfr(b.x * r) * wb.x);
  o[3] = __float2bfloat16_rn(bfr(b.y * r) * wb.y);
  __syncthreads();
}

__device__ __forceinline__ int gwarp() { return blockIdx.x * NWARPS + (threadIdx.x >> 5); }
__device__ __forceinline__ int nwarps_total() { return gridDim.x * NWARPS; }

// The staging request a phase issues once its own activation prologue has landed (kind < 0:
// none). Issuing it there, not at the phase start, keeps the phase's latency-critical
// activation reads ahead of the bulk stream in the SM's memory queue.
struct Stage {
  int kind, l;
  uint8_t* buf;
  uint64_t* bar;
};
// ISSUE_WARP 0: thread 0 issues (stage_weights). ISSUE_WARP 1: the issue runs on the
// least-loaded warp of the phase that issues it, so it stays off the critical warp: oproj and
// down slices are issued in qkv and gateup, whose warp 0 holds the fewest rows (3 of 3-4,
// 2 of 2-3); qkv and gateup slices are issued in down and oproj, whose warp 7 holds the
// fewest split-K segments. ISSUE_SPREAD 1 (with ISSUE_WARP 1): that warp's lane 0 arms the
// mbarrier with the full byte count, __syncwarp, then lane j issues 16 KB piece j.
// Both measured slower than thread 0 (j59, tools/variants.py, p50 per step): ISSUE_WARP 1
// +13 us, ISSUE_WARP 1 + ISSUE_SPREAD 1 +37 us. Kept off, for reference.
#ifndef ISSUE_WARP
#define ISSUE_WARP 0
#endif
#ifndef ISSUE_SPREAD
#define ISSUE_SPREAD 0
#endif
static_assert(BUF_A_BYTES / 16384 + 3 <= 32 && BUF_B_BYTES / 16384 + 1 <= 32,
              "one 16 KB piece per lane");
static_assert(QKV_MAXR * H * 2 >= GU_MAXR * H * 2 && QKV_MAXR * H * 2 >= SKR_MAXR * INTER * 2,
              "MAXP bounds every segment");
__device__ __forceinline__ int issue_warp(int kind) {
  return (kind == ST_OPROJ || kind == ST_DOWN) ? 0 : NWARPS - 1;
}
// Lane `lane` of the issuing warp: issue piece `lane` (<= 16 KB) of the slice of phase kind
// (same pieces, in the same smem places, as stage_weights). Pieces are counted over the
// slice's contiguous source ranges in order.
__device__ __forceinline__ void stage_spread(const Params& p, int kind, int l, uint8_t* buf,
                                             uint64_t* bar, int lane) {
  const int bid = vbid(), nb = vgrid();
  const bf16* src[3];
  uint32_t off[3], len[3];
  uint32_t total = 0;
  if (kind == ST_QKV) {
    const int r0 = bid * QKV / nb, r1 = (bid + 1) * QKV / nb;
    const bf16* ws[3] = {p.wq + (size_t)l * QD * H, p.wk + (size_t)l * KD * H,
                         p.wv + (size_t)l * KD * H};
    const int base[3] = {0, QD, QD + KD}, rows[3] = {QD, KD, KD};
#pragma unroll
    for (int m = 0; m < 3; m++) {
      const int lo = max(r0, base[m]), hi = min(r1, base[m] + rows[m]);
      src[m] = ws[m] + (size_t)(lo - base[m]) * H;  // empty segment: len 0, unused
      off[m] = (uint32_t)(lo - r0) * H * 2;
      len[m] = lo < hi ? (uint32_t)(hi - lo) * H * 2 : 0u;
    }
    total = (uint32_t)(r1 - r0) * H * 2;
  } else if (kind == ST_GATEUP) {
    const int r0 = bid * INTER / nb, n = (bid + 1) * INTER / nb - r0;
    const uint32_t bytes = (uint32_t)n * H * 2;
    src[0] = p.wg + ((size_t)l * INTER + r0) * H;
    src[1] = p.wu + ((size_t)l * INTER + r0) * H;
    off[0] = 0; off[1] = bytes;
    len[0] = len[1] = bytes;
    src[2] = src[1]; off[2] = 0; len[2] = 0;
    total = 2 * bytes;
  } else {
    const int K = kind == ST_OPROJ ? QD : INTER;
    const bf16* W = kind == ST_OPROJ ? p.wo + (size_t)l * H * QD : p.wd + (size_t)l * H * INTER;
    const int r0 = sk_row0(kind, bid, nb), r1 = sk_row0(kind, bid + 1, nb);
    src[0] = W + (size_t)r0 * K;
    off[0] = 0;
    len[0] = (uint32_t)(r1 - r0) * K * 2;
    src[1] = src[2] = src[0];
    off[1] = off[2] = 0;
    len[1] = len[2] = 0;
    total = len[0];
  }
  if (lane == 0) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_expect_tx(bar, total);
  }
  __syncwarp();
  // fully unrolled (register-resident segment table): a lane's piece index is the number
  // of pieces before it in segment order
  constexpr int MAXP = (QKV_MAXR * H * 2 + 16383) / 16384;  // pieces per segment, <= 4
  int idx = 0;
#pragma unroll
  for (int m = 0; m < 3; m++) {
#pragma unroll
    for (int c = 0; c < MAXP; c++) {
      const uint32_t o = (uint32_t)c * 16384u;
      if (o >= len[m]) break;
      if (idx++ == lane) {
        // each issuing thread orders the block's earlier generic reads of buf (released by
        // the barrier before this phase) before its own async-proxy writes
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        tma_g2s(buf + off[m] + o, reinterpret_cast<const uint8_t*>(src[m]) + o,
                min(16384u, len[m] - o), bar);
      }
    }
  }
}
__device__ __forceinline__ void stage_next(const Params& p, const Stage& s) {
#if ISSUE_WARP
  const int tid = vtid();
  if (s.kind >= 0 && (tid >> 5) == issue_warp(s.kind)) {
#if ISSUE_SPREAD
    stage_spread(p, s.kind, s.l, s.buf, s.bar, tid & 31);
#else
    if ((tid & 31) == 0) stage_weights(p, s.kind, s.l, s.buf, s.bar);
#endif
  }
#else
  if (vtid() == 0 && s.kind >= 0) stage_weights(p, s.kind, s.l, s.buf, s.bar);
#endif
}

// ---------------------------------------------------------------- phases
// ---- 4-row warp groups for the K = H = 1024 matvecs (qkv, gateup, lmhead)
// A warp loads G rows (4 x 16 B per lane per row = 8 KB per warp, 64 KB per SM) before it
// reduces any of them. Per-row arithmetic is that of a one-row warp dot: lane partial over
// its 4 chunks in column order, then warp_sum.
constexpr int GR = 4;
// rowp(j) -> row pointer of group item j, or nullptr for an empty slot
template <class RowP>
__device__ __forceinline__ void grp_load(uint4 (&w)[GR][4], RowP rowp, int lane) {
#pragma unroll
  for (int j = 0; j < GR; j++) {
    const bf16* r = rowp(j);
#pragma unroll
    for (int i = 0; i < 4; i++) w[j][i] = make_uint4(0u, 0u, 0u, 0u);  // see SplitK::load
    if (r != nullptr) {
      const uint4* r4 = reinterpret_cast<const uint4*>(r) + lane;
#pragma unroll
      for (int i = 0; i < 4; i++) w[j][i] = ld_w(r4 + i * 32);
    }
  }
}
// same, from a smem-staged slice (rowp returns smem row pointers)
template <class RowP>
__device__ __forceinline__ void grp_load_s(uint4 (&w)[GR][4], RowP rowp, int lane) {
#pragma unroll
  for (int j = 0; j < GR; j++) {
    const bf16* r = rowp(j);
#pragma unroll
    for (int i = 0; i < 4; i++) w[j][i] = make_uint4(0u, 0u, 0u, 0u);
    if (r != nullptr) {
      const uint4* r4 = reinterpret_cast<const uint4*>(r) + lane;
#pragma unroll
      for (int i = 0; i < 4; i++) w[j][i] = r4[i * 32];
    }
  }
}
__device__ __forceinline__ void grp_dot(const uint4 (&w)[GR][4], const bf16* xs, int lane,
                                        float (&acc)[GR]) {
  const uint4* x4 = reinterpret_cast<const uint4*>(xs) + lane;
#pragma unroll
  for (int j = 0; j < GR; j++) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) a += dot8(w[j][i], x4[i * 32]);
    acc[j] = warp_sum(a);
  }
}

// Block b owns rows [b*QKV/grid, (b+1)*QKV/grid) (27-28 rows), warp w a contiguous 3-4 of
// them, read from the block's TMA-staged slice in buffer A (row r at (r - r0) * H).
__device__ void phase_qkv(const Params& p, int l, const bf16* xin, Smem& sm,
                          const bf16* ws, const Stage& nxt) {
  const int tid = vtid(), lane = tid & 31, warp = tid >> 5, bid = vbid(), nb = vgrid();
  const int r0 = bid * QKV / nb, n = (bid + 1) * QKV / nb - r0;
  int row = r0 + warp * n / NWARPS;
  const int end = r0 + (warp + 1) * n / NWARPS;
  uint4 w[GR][4];
  auto rowp = [&](int j) -> const bf16* {
    const int r = row + j;
    return r < end ? ws + (size_t)(r - r0) * H : nullptr;
  };
  rmsnorm_smem(xin, p.ln1 + (size_t)l * H, sm);
  mbar_wait(&sm.wbar[0], 0);
  stage_next(p, nxt);
#if MV_RS || MV_XH
  const uint4* x4 = reinterpret_cast<const uint4*>(sm.xs) + lane;
#if MV_XH
  float xf[4][8];
#pragma unroll
  for (int i = 0; i < 4; i++) cvt8(x4[i * 32], xf[i]);
#endif
  while (row < end) {
#if QKV_ULD
#pragma unroll
    for (int j = 0; j < GR; j++) {
      const int r = min(row + j, r0 + n - 1);  // clamped into the block's staged slice
      const uint4* r4 = reinterpret_cast<const uint4*>(ws + (size_t)(r - r0) * H) + lane;
#pragma unroll
      for (int i = 0; i < 4; i++) w[j][i] = r4[i * 32];
    }
#else
    grp_load_s(w, rowp, lane);
#endif
    float acc[GR];
#pragma unroll
    for (int j = 0; j < GR; j++) {
      float a = 0.f;
#if MV_XH
#pragma unroll
      for (int i = 0; i < 4; i++) a += dot8f(w[j][i], xf[i]);
#else
#pragma unroll
      for (int i = 0; i < 4; i++) a += dot8(w[j][i], x4[i * 32]);
#endif
      acc[j] = a;
    }
#if MV_RS
    int idx;
    bool valid;
    rs_reduce<GR>(acc, lane, idx, valid);
    if (valid && (lane & RsInfo<GR>::LOWMASK) == 0 && row + idx < end)
      p.qkv[row + idx] = __float2bfloat16_rn(acc[0]);
#else
#pragma unroll
    for (int j = 0; j < GR; j++) acc[j] = warp_sum(acc[j]);
#pragma unroll
    for (int j = 0; j < GR; j++)
      if (lane == j && row + j < end) p.qkv[row + j] = __float2bfloat16_rn(acc[j]);
#endif
    row += GR;
  }
#else
  while (row < end) {
    grp_load_s(w, rowp, lane);
    float acc[GR];
    grp_dot(w, sm.xs, lane, acc);
#pragma unroll
    for (int j = 0; j < GR; j++)
      if (lane == j && row + j < end) p.qkv[row + j] = __float2bfloat16_rn(acc[j]);
    row += GR;
  }
#endif
}

// per-head RMSNorm (128) of one warp's vector held as 4 values per lane
__device__ __forceinline__ void head_rms(float (&v)[4], const bf16* __restrict__ w, int lane) {
  float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  ss = warp_sum(ss);
  float r = rsqrtf(ss / (float)HD + EPS);
#pragma unroll
  for (int i = 0; i < 4; i++)
    v[i] = bfr(bfr(v[i] * r) * __bfloat162float(w[lane * 4 + i]));
}

// Attention, split over ATT_ITEMS = 16 q heads x ATT_NS position splits (one work
// item per block; a grid smaller than ATT_ITEMS loops). Every item recomputes the
// exact global softmax of its head over all 129 positions (same rounding points
// as before: bf16(q.k), bf16(*scale), fp32 softmax, bf16(p)), then does P@V for
// its slice of ATT_SL positions only, writes the fp32 partial to p.att_part, and
// the last item of a head to arrive (atomic counter p.att_cnt[h], reset by that
// item) sums the ATT_NS partials in fixed order and writes attn_o.
// Smem: reuses sm.q/k/v/p and, as scratch, the xs region (unused in this phase;
// phase_oproj reloads it): [NWARPS][HD] fp32 reduction + one int flag.
// ATT_NS 1: one item per head (16 blocks): every thread holds ATT_VR = 8 V chunks (rows
// tid/16 + 16 i), the block reduces P@V over all 129 positions and writes attn_o itself;
// no partials, no counter. ATT_NS 9: the 15-position split with the last-arriver combine.
// ATT_SOFTMAX_PAR 1: scores' max, expf and normalisation on all 8 warps (bitwise equal to 0).
#ifndef ATT_SOFTMAX_PAR
#define ATT_SOFTMAX_PAR 1
#endif
#ifndef ATT_NS_CFG
#define ATT_NS_CFG 1
#endif
constexpr int ATT_NS = ATT_NS_CFG;
constexpr int ATT_SL = ATT_NS == 1 ? CTX : (NPOS + ATT_NS - 1) / ATT_NS, ATT_ITEMS = QH * ATT_NS;
constexpr int ATT_VR = ATT_NS == 1 ? CTX / (NTHREADS / (HD / 8)) : 1;  // V chunks per thread
constexpr int ATT_KI = CTX / NWARPS;  // cached positions per warp in the score pass
static_assert(ATT_NS == 1 || (ATT_NS * ATT_SL >= NPOS && (ATT_NS - 1) * ATT_SL < NPOS),
              "split cover");
static_assert(ATT_NS == 1 || ATT_SL * (HD / 8) <= NTHREADS, "one V uint4 per thread");
static_assert(ATT_NS > 1 || ATT_VR * (NTHREADS / (HD / 8)) == CTX, "V rows cover the cache");
static_assert(sizeof(float) * (NWARPS * HD + 1) <= sizeof(bf16) * INTER, "xs alias");

// head_rms with the weights already in registers (same arithmetic)
__device__ __forceinline__ void head_rms_w(float (&v)[4], const float (&w)[4]) {
  float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  ss = warp_sum(ss);
  float r = rsqrtf(ss / (float)HD + EPS);
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = bfr(bfr(v[i] * r) * w[i]);
}

// Read-only loads of step inputs (K/V cache, RoPE table, norm weights) as volatile asm:
// they keep their place before the QKV-counter poll (also volatile asm), so they are in
// flight while the block waits for the other blocks' qkv rows.
__device__ __forceinline__ uint4 ld_in4(const void* a) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(a));
  return r;
}
__device__ __forceinline__ uint2 ld_in2(const void* a) {
  uint2 r;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(a));
  return r;
}
__device__ __forceinline__ float ld_in_bf(const bf16* a) {
  unsigned short r;
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(r) : "l"(a));
  return __bfloat162float(__ushort_as_bfloat16(r));
}

// The inputs of one attention item that do not depend on this step's activations,
// held in registers from attn_issue (before the QKV wait) to attn_run (after it).
struct AttnRegs {
  float rc, rs;         // RoPE cos/sin of d = tid (tid < HD)
  uint2 nw;             // q-norm (warp 0) / k-norm (warp 1) weights lane*4..+3, bf16
  uint4 vraw[ATT_VR];   // this thread's V chunk(s) of the item's position slice
  uint2 kraw[ATT_KI];   // this lane's K rows, positions warp + i * NWARPS
};

__device__ __forceinline__ void attn_issue(const Params& p, int l, int item, AttnRegs& r) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int h = item / ATT_NS, s = item % ATT_NS, g = h / (QH / KVH);
  r.rc = 0.f;
  r.rs = 0.f;
  if (tid < HD) {
    r.rc = ld_in_bf(p.rope_cos + tid);
    r.rs = ld_in_bf(p.rope_sin + tid);
  }
  r.nw = make_uint2(0u, 0u);
  if (warp < 2) r.nw = ld_in2((warp == 0 ? p.qn : p.kn) + (size_t)l * HD + lane * 4);
  const int vr = tid >> 4, vc = tid & 15;  // slice row, 8-wide d chunk
  const int vt = s * ATT_SL + vr;          // position of this thread's V row
  if (ATT_NS == 1) {
#pragma unroll
    for (int i = 0; i < ATT_VR; i++)
      r.vraw[i] = ld_in4(p.vcache + (((size_t)l * CTX + vr + i * (NTHREADS / 16)) * KVH + g) * HD +
                         vc * 8);
  } else {
    r.vraw[0] = make_uint4(0u, 0u, 0u, 0u);
    if (vr < ATT_SL && vt < CTX)
      r.vraw[0] = ld_in4(p.vcache + (((size_t)l * CTX + vt) * KVH + g) * HD + vc * 8);
  }
  const bf16* kb = p.kcache + ((size_t)l * CTX * KVH + g) * HD + lane * 4;
#pragma unroll
  for (int i = 0; i < ATT_KI; i++) r.kraw[i] = ld_in2(kb + (size_t)(warp + i * NWARPS) * KVH * HD);
}

// ATT_TAIL_NB 1 (ATT_NS 1, grid >= ATT_ITEMS: one item per block): the attn_o writers
// (warps 0-3) meet at named barrier 2 (bar.sync 2, 128; id 0 is __syncthreads, no other
// named barrier is used), then thread 0 releases the SY_ATTN arrival itself (cumulative
// over the writers' stores, which the barrier orders before it). Warps 4-7 return at once.
// The two trailing block-wide syncs (attn_run's and block_arrive's) are dropped: the
// next smem writer (phase_oproj) runs after block_wait_geq's __syncthreads, which every
// warp, including the red readers 0-3, reaches only after this tail.
#ifndef ATT_TAIL_NB
#define ATT_TAIL_NB 1
#endif
__device__ void attn_run(const Params& p, int l, int item, const AttnRegs& r, Smem& sm,
                         unsigned* nb_arrive = nullptr) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float* red = reinterpret_cast<float*>(sm.xs);           // [NWARPS][HD]
  int* last_flag = reinterpret_cast<int*>(red + NWARPS * HD);
  const float scale = 0.08838834764831845f;  // 128 ** -0.5
  const int h = item / ATT_NS, s = item % ATT_NS, g = h / (QH / KVH);
  if (warp < 3) {
    const int off = warp == 0 ? h * HD : warp == 1 ? QD + g * HD : QD + KD + g * HD;
    const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&r.nw);
    const float2 n0 = __bfloat1622float2(nwp[0]), n1 = __bfloat1622float2(nwp[1]);
    const float w[4] = {n0.x, n0.y, n1.x, n1.y};
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = __bfloat162float(__ldcg(p.qkv + off + lane * 4 + i));
    if (warp < 2) head_rms_w(v, w);
    float* dst = warp == 0 ? sm.q : warp == 1 ? sm.k : sm.v;
#pragma unroll
    for (int i = 0; i < 4; i++) dst[lane * 4 + i] = v[i];
  }
  __syncthreads();
  float qr = 0.f, kr = 0.f;
  if (tid < HD) {
    const int d = tid;
    const float c = r.rc, sn = r.rs;
    const float qrot = d < HD / 2 ? -sm.q[d + HD / 2] : sm.q[d - HD / 2];
    const float krot = d < HD / 2 ? -sm.k[d + HD / 2] : sm.k[d - HD / 2];
    qr = bfr(bfr(sm.q[d] * c) + bfr(qrot * sn));
    kr = bfr(bfr(sm.k[d] * c) + bfr(krot * sn));
  }
  __syncthreads();
  if (tid < HD) {
    sm.q[tid] = qr;
    sm.k[tid] = kr;
    if ((h % (QH / KVH)) == 0 && s == 0) {
      p.k_write[((size_t)l * KVH + g) * HD + tid] = __float2bfloat16_rn(kr);
      p.v_write[((size_t)l * KVH + g) * HD + tid] = __float2bfloat16_rn(sm.v[tid]);
    }
  }
  __syncthreads();
  const int vr = tid >> 4, vc = tid & 15;  // slice row, 8-wide d chunk
  const int vt = s * ATT_SL + vr;          // position of this thread's V row
  // ---- scores for all 129 positions: bf16(q.k), then bf16(score * scale)
#if ATT_SOFTMAX_PAR
  // 8-warp softmax, bitwise equal to the one-warp version below: lane i < 16 of warp w keeps
  // the score of position w + 8 i (warp 0 lane 16: position CTX) in a register; the max is
  // order-free; e = expf(s - m) per position; the denominator is summed by every warp in
  // the one-warp version's exact order (lane-strided over sm.p, then the xor butterfly);
  // probabilities go to sm.pv so no warp overwrites sm.p while another still sums it.
  float* prob = sm.pv;
  {
    const float q0 = sm.q[lane * 4], q1 = sm.q[lane * 4 + 1], q2 = sm.q[lane * 4 + 2],
                q3 = sm.q[lane * 4 + 3];
    float mine = -INFINITY;
#pragma unroll
    for (int i = 0; i < ATT_KI; i++) {
      const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&r.kraw[i]);
      float2 a = __bfloat1622float2(kp[0]), b = __bfloat1622float2(kp[1]);
      float acc = q0 * a.x + q1 * a.y + q2 * b.x + q3 * b.y;
      acc = warp_sum(acc);
      if (lane == i) mine = bfr(bfr(acc) * scale);
    }
    if (warp == 0) {  // the new position CTX
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) acc += sm.q[lane * 4 + i] * sm.k[lane * 4 + i];
      acc = warp_sum(acc);
      if (lane == ATT_KI) mine = bfr(bfr(acc) * scale);
    }
    const float wm = warp_max(mine);
    if (lane == 0) sm.red[warp] = wm;
    __syncthreads();
    float m = sm.red[0];
#pragma unroll
    for (int w = 1; w < NWARPS; w++) m = fmaxf(m, sm.red[w]);
    const bool own = lane < ATT_KI || (warp == 0 && lane == ATT_KI);
    const int pos = lane < ATT_KI ? warp + lane * NWARPS : CTX;
    const float e = expf(mine - m);
    if (own) sm.p[pos] = e;
    __syncthreads();
    float sum = 0.f;
    for (int t = lane; t < NPOS; t += 32) sum += sm.p[t];
    sum = warp_sum(sum);
    if (own) prob[pos] = bfr(e / sum);
  }
#else
  float* prob = sm.p;
  {
    const float q0 = sm.q[lane * 4], q1 = sm.q[lane * 4 + 1], q2 = sm.q[lane * 4 + 2],
                q3 = sm.q[lane * 4 + 3];
#pragma unroll
    for (int i = 0; i < ATT_KI; i++) {
      const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&r.kraw[i]);
      float2 a = __bfloat1622float2(kp[0]), b = __bfloat1622float2(kp[1]);
      float acc = q0 * a.x + q1 * a.y + q2 * b.x + q3 * b.y;
      acc = warp_sum(acc);
      if (lane == 0) sm.p[warp + i * NWARPS] = bfr(bfr(acc) * scale);
    }
    if (warp == 0) {  // the new position CTX
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) acc += sm.q[lane * 4 + i] * sm.k[lane * 4 + i];
      acc = warp_sum(acc);
      if (lane == 0) sm.p[CTX] = bfr(bfr(acc) * scale);
    }
  }
  __syncthreads();
  // ---- fp32 softmax over all positions, probabilities rounded to bf16
  if (warp == 0) {
    float m = -INFINITY;
    for (int t = lane; t < NPOS; t += 32) m = fmaxf(m, sm.p[t]);
    m = warp_max(m);
    float sum = 0.f;
    for (int t = lane; t < NPOS; t += 32) {
      float e = expf(sm.p[t] - m);
      sm.p[t] = e;
      sum += e;
    }
    sum = warp_sum(sum);
    for (int t = lane; t < NPOS; t += 32) sm.p[t] = bfr(sm.p[t] / sum);
  }
#endif
  __syncthreads();
  // ---- P@V: whole head (ATT_NS 1) or partial over this item's slice
  if (ATT_NS == 1) {
    // thread: d chunk vc, positions vr + 16 i (i < ATT_VR), then position CTX on vr == 0;
    // fp32 sums in that order, then the two row groups of the warp, then the 8 warps
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = 0.f;
#pragma unroll
    for (int i = 0; i < ATT_VR; i++) {
      const float pt = prob[vr + i * (NTHREADS / 16)];
      const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&r.vraw[i]);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float2 f = __bfloat1622float2(vp[j]);
        acc[2 * j] = fmaf(pt, f.x, acc[2 * j]);
        acc[2 * j + 1] = fmaf(pt, f.y, acc[2 * j + 1]);
      }
    }
    if (vr == 0) {
      const float pt = prob[CTX];
#pragma unroll
      for (int j = 0; j < 8; j++) acc[j] = fmaf(pt, sm.v[vc * 8 + j], acc[j]);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], 16);
    if (lane < 16) {
      float4* r4 = reinterpret_cast<float4*>(red + warp * HD + vc * 8);
      r4[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
      r4[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
    __syncthreads();
    if (tid < HD) {
      float o = 0.f;
#pragma unroll
      for (int w = 0; w < NWARPS; w++) o += red[w * HD + tid];
      p.attn_o[h * HD + tid] = __float2bfloat16_rn(o);
      if (nb_arrive != nullptr) {  // warp-uniform: warps 0-3 (HD = 128 threads)
        asm volatile("bar.sync 2, 128;" ::: "memory");
        if (tid == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(nb_arrive) : "memory");
      }
    }
    if (nb_arrive != nullptr) return;
    __syncthreads();  // smem reuse by the next item / next phase
    return;
  }
  {
    float acc[8];
    const bool valid = vr < ATT_SL && vt < NPOS;
    const float pt = valid ? prob[vt] : 0.f;
    if (vt < CTX) {
      const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&r.vraw[0]);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float2 f = __bfloat1622float2(vp[j]);
        acc[2 * j] = pt * f.x;
        acc[2 * j + 1] = pt * f.y;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; j++) acc[j] = valid ? pt * sm.v[vc * 8 + j] : 0.f;
    }
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], 16);
    if (lane < 16) {
      float4* r4 = reinterpret_cast<float4*>(red + warp * HD + vc * 8);
      r4[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
      r4[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
  }
  __syncthreads();
  float* part = p.att_part + ((size_t)h * ATT_NS + s) * HD;
  if (tid < HD) {
    float o = 0.f;
#pragma unroll
    for (int w = 0; w < NWARPS; w++) o += red[w * HD + tid];
    __stcg(part + tid, o);
  }
  // Arrival: the bar.sync orders the block's partial stores before thread 0's
  // release (cumulative), and its acquire orders the other items' partials
  // before the reads after the next bar.sync. acq_rel instead of
  // __threadfence (fence.sc.gpu) on each side.
  __syncthreads();
  if (tid == 0) {
    int prev;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(p.att_cnt + h) : "memory");
    *last_flag = prev == ATT_NS - 1;
  }
  __syncthreads();
  if (*last_flag) {
    if (tid < HD) {
      const float* hp = p.att_part + (size_t)h * ATT_NS * HD + tid;
      float o = 0.f;
#pragma unroll
      for (int j = 0; j < ATT_NS; j++) o += __ldcg(hp + j * HD);
      p.attn_o[h * HD + tid] = __float2bfloat16_rn(o);
    }
    if (tid == 0) p.att_cnt[h] = 0;  // next use is a later layer, after grid barriers
  }
  __syncthreads();  // smem reuse by the next item / next phase
}

// All items of this block; r holds the first item's step inputs (attn_issue before the
// wait), and each later item's are issued as soon as the previous one is done.
// nb_arrive: ATT_TAIL_NB path (one item per block), attn_run arrives on it itself.
__device__ void phase_attn(const Params& p, int l, Smem& sm, AttnRegs& r,
                           unsigned* nb_arrive = nullptr) {
  if (nb_arrive != nullptr) {
    attn_run(p, l, blockIdx.x, r, sm, nb_arrive);
    return;
  }
  for (int item = blockIdx.x; item < ATT_ITEMS; item += gridDim.x) {
    attn_run(p, l, item, r, sm);
    if (item + (int)gridDim.x < ATT_ITEMS) attn_issue(p, l, item + gridDim.x, r);
  }
}

// ---- block-sliced split-K matvec (oproj K=2048, down K=3072, H=1024 rows)
// Block b owns the contiguous rows [b*H/grid, (b+1)*H/grid) (6-7 rows on 148 SMs), so all
// SMs stream equal bytes, and its slice is one contiguous region of W. The slice is cut
// into segments of 256 columns (32 lanes x 16 B); segment s (row s/SEG, columns
// (s%SEG)*256) goes to warp s%NWARPS, so a lane's loads sit at fixed 4 KB strides. All of a
// warp's weight loads are issued at once, before the activation vector is staged;
// per-segment partials meet in sm.part[s] and are summed per row in column order.
__host__ __device__ constexpr int gcd_c(int a, int b) { return b == 0 ? a : gcd_c(b, a % b); }
template <int K, int MAXR>
struct SplitK {
  static constexpr int SEG = K / 256;                              // segments per row
  static constexpr int NS = (MAXR * SEG + NWARPS - 1) / NWARPS;    // loads per lane
  static_assert(K % 256 == 0 && MAXR * SEG <= 96, "part[] too small");
  // segment chunk (warp + i*NWARPS) % SEG repeats with period PER in i
  static constexpr int PER = SEG / gcd_c(SEG, NWARPS);
  // SK_DIRECTX: a lane's x chunks (warp + j*NWARPS) % SEG, j < PER, read from L2 (coherent)
  __device__ __forceinline__ static void load_x(uint4 (&xr)[PER], const bf16* vec) {
    const int tid = vtid(), lane = tid & 31, warp = tid >> 5;
    const uint4* v4 = reinterpret_cast<const uint4*>(vec) + lane;
#pragma unroll
    for (int j = 0; j < PER; j++) xr[j] = __ldcg(v4 + ((warp + j * NWARPS) % SEG) * 32);
  }
  // load a lane's segments from the smem-staged slice: Ws = smem address of row r0 of this load
  __device__ __forceinline__ static void load_s(uint4 (&w)[NS], const bf16* Ws, int nr) {
    const int tid = vtid();
    const uint4* base = reinterpret_cast<const uint4*>(Ws + tid * 8);
#pragma unroll
    for (int i = 0; i < NS; i++) {
      w[i] = make_uint4(0u, 0u, 0u, 0u);
      if ((tid >> 5) + i * NWARPS < nr * SEG) w[i] = base[i * NWARPS * 32];
    }
  }
  // per-segment dot + warp reduction into sm.part; returns after __syncthreads. Dots and
  // reductions run for every slot (empty slots hold zeros) so the NS shuffle chains
  // interleave; only the stores are predicated.
  __device__ __forceinline__ static void reduce(const uint4 (&w)[NS], const uint4 (&xr)[PER],
                                                int nr, Smem& sm) {
    const int tid = vtid(), lane = tid & 31, warp = tid >> 5;
    float a[NS];
#if SK_DIRECTX
    (void)warp;
#if MV_XH
    float xf[PER][8];
#pragma unroll
    for (int j = 0; j < PER; j++) cvt8(xr[j], xf[j]);
#pragma unroll
    for (int i = 0; i < NS; i++) a[i] = dot8f(w[i], xf[i % PER]);
#else
#pragma unroll
    for (int i = 0; i < NS; i++) a[i] = dot8(w[i], xr[i % PER]);
#endif
#else
    (void)xr;
    const uint4* x4 = reinterpret_cast<const uint4*>(sm.xs) + lane;
#if MV_XH
    float xf[PER][8];
#pragma unroll
    for (int j = 0; j < PER; j++) cvt8(x4[((warp + j * NWARPS) % SEG) * 32], xf[j]);
#pragma unroll
    for (int i = 0; i < NS; i++) a[i] = dot8f(w[i], xf[i % PER]);
#else
#pragma unroll
    for (int i = 0; i < NS; i++) a[i] = dot8(w[i], x4[((warp + i * NWARPS) % SEG) * 32]);
#endif
#endif
#if MV_RS
    int idx;
    bool valid;
    rs_reduce<NS>(a, lane, idx, valid);
    if (valid && (lane & RsInfo<NS>::LOWMASK) == 0 && warp + idx * NWARPS < nr * SEG)
      sm.part[warp + idx * NWARPS] = a[0];
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
      for (int i = 0; i < NS; i++) a[i] += __shfl_xor_sync(0xffffffffu, a[i], o);
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < NS; i++)
        if (warp + i * NWARPS < nr * SEG) sm.part[warp + i * NWARPS] = a[i];
    }
#endif
    __syncthreads();
  }
  // thread t < nr: fp32 sum of row t's segment partials, in column order
  __device__ __forceinline__ static float row_sum(int t, const Smem& sm) {
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < SEG; j++) acc += sm.part[t * SEG + j];
    return acc;
  }
};
constexpr int SK_MAXR = 7;  // ceil(1024 / 148); also the OPROJ_REBAL slice max
static_assert(QD != INTER, "splitk_residual tells oproj from down by K");

// out[row] = bf16(res[row] + bf16(W[row,:] . vec)) for this block's rows of W [H][K]
// Ws: this block's rows [r0, r1) of W, TMA-staged in smem (mbarrier bar, phase parity par)
template <int K>
__device__ __forceinline__ void splitk_residual(const bf16* Ws, uint64_t* bar, uint32_t par,
                                                const bf16* vec, const bf16* res, Smem& sm,
                                                bf16* out, const Params& p, const Stage& nxt) {
  typedef SplitK<K, SK_MAXR> S;
  const int bid = vbid(), nb = vgrid(), tid = vtid();
  constexpr int kind = K == QD ? ST_OPROJ : ST_DOWN;
  const int r0 = sk_row0(kind, bid, nb), r1 = sk_row0(kind, bid + 1, nb);
  int rb = r0, nr = min(SK_MAXR, r1 - rb);
  float rv = tid < nr ? __bfloat162float(__ldcg(res + rb + tid)) : 0.f;
  uint4 w[S::NS];
  uint4 xr[S::PER];
#if SK_DIRECTX
  // vec was published by the barrier this phase follows (its __syncthreads is behind us)
  S::load_x(xr, vec);
#else
  load_vec_smem(vec, sm.xs, K);
#endif
  mbar_wait(bar, par);
  stage_next(p, nxt);
  S::load_s(w, Ws, nr);
  while (true) {
    S::reduce(w, xr, nr, sm);
    if (tid < nr) out[rb + tid] = __float2bfloat16_rn(rv + bfr(S::row_sum(tid, sm)));
    rb += nr;
    if (rb >= r1) break;  // block-uniform
    __syncthreads();      // part[] reuse (only when grid < 147 blocks)
    nr = min(SK_MAXR, r1 - rb);
    rv = tid < nr ? __bfloat162float(__ldcg(res + rb + tid)) : 0.f;
    S::load_s(w, Ws + (size_t)(rb - r0) * K, nr);
  }
}

__device__ void phase_oproj(const Params& p, const bf16* xin, Smem& sm, const bf16* ws,
                            const Stage& nxt) {
  splitk_residual<QD>(ws, &sm.wbar[1], 0, p.attn_o, xin, sm, p.x, p, nxt);
}

// GU_ONEPASS 1: each warp's 2-3 act rows in one pass (j59: -4.4 us/step vs the 2-row
// groups, bitwise equal). 0: the padded 4-row groups.
#ifndef GU_ONEPASS
#define GU_ONEPASS 1
#endif
// Block b owns act rows [b*INTER/grid, (b+1)*INTER/grid) (20-21), warp w a contiguous 2-3
// of them; a group is 2 (gate, up) row pairs. The block's Wg rows then its Wu rows are
// TMA-staged in buffer A.
__device__ void phase_gateup(const Params& p, int l, Smem& sm, const bf16* ws,
                             const Stage& nxt) {
  const int tid = vtid(), lane = tid & 31, warp = tid >> 5, bid = vbid(), nb = vgrid();
  const int r0 = bid * INTER / nb, n = (bid + 1) * INTER / nb - r0;
  int row = r0 + warp * n / NWARPS;
  const int end = r0 + (warp + 1) * n / NWARPS;
  constexpr int NP = GR / 2;  // row pairs per group
  uint4 wa[GR][4];
  auto rows_at = [&](int r0_) {
    return [=](int j) -> const bf16* {
      const int r = r0_ + (j >> 1);
      if (r >= end) return nullptr;
      return ws + ((size_t)((j & 1) ? n : 0) + (r - r0)) * H;
    };
  };
  auto consume = [&](const uint4 (&w)[GR][4], int r) {
    float acc[GR];
    grp_dot(w, sm.xs, lane, acc);
#pragma unroll
    for (int j = 0; j < NP; j++) {
      if (lane == j && r + j < end) {
        float gb = bfr(acc[2 * j]), ub = bfr(acc[2 * j + 1]);
        float si = bfr(gb / (1.f + expf(-gb)));
        p.act[r + j] = __float2bfloat16_rn(si * ub);
      }
    }
  };
  rmsnorm_smem(p.x, p.ln2 + (size_t)l * H, sm);
  mbar_wait(&sm.wbar[0], 1);
  stage_next(p, nxt);
#if GU_ONEPASS
  // One pass over the warp's m <= GM act rows: per weight row the same lane partial
  // (4 chunks in column order) as grp_dot, then one interleaved xor butterfly over all
  // 2*GM partials (the warp_sum order per value), so every acc is bitwise that of grp_dot.
  // No zero-padded rows are loaded or dotted.
  (void)wa; (void)rows_at; (void)consume;
  constexpr int GM = (GU_MAXR + NWARPS - 1) / NWARPS;  // 3
  const int m = end - row;
  const uint4* x4 = reinterpret_cast<const uint4*>(sm.xs) + lane;
  uint4 xv[4];
#pragma unroll
  for (int i = 0; i < 4; i++) xv[i] = x4[i * 32];
  float a[2 * GM];
#if GU_ULD
  {
    uint4 gw[GM][4], uw[GM][4];
#pragma unroll
    for (int k = 0; k < GM; k++) {
      const int rk = min(row + k, r0 + n - 1) - r0;  // clamped into the block's staged slice
      const uint4* g4 = reinterpret_cast<const uint4*>(ws + (size_t)rk * H) + lane;
      const uint4* u4 = reinterpret_cast<const uint4*>(ws + ((size_t)n + rk) * H) + lane;
#pragma unroll
      for (int i = 0; i < 4; i++) { gw[k][i] = g4[i * 32]; uw[k][i] = u4[i * 32]; }
    }
#pragma unroll
    for (int k = 0; k < GM; k++) {
      float ag = 0.f, au = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) ag += dot8(gw[k][i], xv[i]);
#pragma unroll
      for (int i = 0; i < 4; i++) au += dot8(uw[k][i], xv[i]);
      a[2 * k] = ag;
      a[2 * k + 1] = au;
    }
  }
#else
#pragma unroll
  for (int k = 0; k < GM; k++) {
    a[2 * k] = 0.f;
    a[2 * k + 1] = 0.f;
    if (k < m) {
      const uint4* g4 = reinterpret_cast<const uint4*>(ws + (size_t)(row + k - r0) * H) + lane;
      const uint4* u4 =
          reinterpret_cast<const uint4*>(ws + ((size_t)n + (row + k - r0)) * H) + lane;
      float ag = 0.f, au = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) ag += dot8(g4[i * 32], xv[i]);
#pragma unroll
      for (int i = 0; i < 4; i++) au += dot8(u4[i * 32], xv[i]);
      a[2 * k] = ag;
      a[2 * k + 1] = au;
    }
  }
#endif
#if GU_RS
  // values ordered (g0..g_{GM-1}, u0..u_{GM-1}) so one lane ends with a (g, u) pair: reduce
  // the g half and the u half as two GM-value scatters sharing lanes (same idx per lane).
  float ga[GM], ua[GM];
#pragma unroll
  for (int k = 0; k < GM; k++) { ga[k] = a[2 * k]; ua[k] = a[2 * k + 1]; }
  int gi, ui;
  bool gv, uv;
  rs_reduce<GM>(ga, lane, gi, gv);
  rs_reduce<GM>(ua, lane, ui, uv);
  (void)ui; (void)uv;
  if (gv && (lane & RsInfo<GM>::LOWMASK) == 0 && gi < m) {
    float gb = bfr(ga[0]), ub = bfr(ua[0]);
    float si = bfr(gb / (1.f + expf(-gb)));
    p.act[row + gi] = __float2bfloat16_rn(si * ub);
  }
#else
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
#pragma unroll
    for (int k = 0; k < 2 * GM; k++) a[k] += __shfl_xor_sync(0xffffffffu, a[k], o);
#pragma unroll
  for (int k = 0; k < GM; k++) {
    if (lane == k && k < m) {
      float gb = bfr(a[2 * k]), ub = bfr(a[2 * k + 1]);
      float si = bfr(gb / (1.f + expf(-gb)));
      p.act[row + k] = __float2bfloat16_rn(si * ub);
    }
  }
#endif
#else
  for (; row < end; row += NP) {
    grp_load_s(wa, rows_at(row), lane);
    consume(wa, row);
  }
#endif
}

__device__ void phase_down(const Params& p, Smem& sm, const bf16* ws, const Stage& nxt) {
  splitk_residual<INTER>(ws, &sm.wbar[1], 1, p.act, p.x, sm, p.x, p, nxt);
}

__device__ __forceinline__ bool better(float v, int i, float bv, int bi) {
  return v > bv || (v == bv && i < bi);
}

// 64-bit key ordered exactly like better(): high word = value mapped to a monotone
// unsigned (+-0 canonicalised to +0, since better() treats them as equal), low word =
// ~index, so a larger key is a larger value, then a lower index. NaN never reaches a
// key (better() never selects it); the block identity (-inf, 0x7fffffff) maps to a
// nonzero key, so 0 is below every key and is the slot's reset value.
__device__ __forceinline__ unsigned long long argmax_key(float v, int i) {
  unsigned b = __float_as_uint(v == 0.f ? 0.f : v);
  b ^= (b >> 31) ? 0xffffffffu : 0x80000000u;
  return ((unsigned long long)b << 32) | (unsigned long long)(0xffffffffu - (unsigned)i);
}
__device__ __forceinline__ int argmax_key_index(unsigned long long k) {
  return (int)(0xffffffffu - (unsigned)(k & 0xffffffffull));
}
__device__ __forceinline__ unsigned long long* argmax_slot(const Params& p);

// Block b owns vocab rows [b*VOCAB/grid, (b+1)*VOCAB/grid) (1026-1027), warp w a contiguous
// ~128 of them, streamed in 4-row groups through two register buffers: group g+1 is in
// flight while group g is reduced (16 KB per warp, 128 KB per SM). The first group is
// loaded before the RMSNorm prologue.
__device__ void phase_lmhead(const Params& p, Smem& sm) {
  const int tid = vtid(), lane = tid & 31, warp = tid >> 5, bid = vbid(), nb = vgrid();
  const int r0 = (int)((long long)bid * VOCAB / nb);
  const int n = (int)((long long)(bid + 1) * VOCAB / nb) - r0;
  int row = r0 + warp * n / NWARPS;
  const int end = r0 + (warp + 1) * n / NWARPS;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  uint4 wa[GR][4], wb[GR][4];
  auto rows_at = [&](int r) {
    return [=](int j) -> const bf16* {
      return r + j < end ? p.embed + (size_t)(r + j) * H : nullptr;
    };
  };
  auto consume = [&](const uint4 (&w)[GR][4], int r) {
    float acc[GR];
    grp_dot(w, sm.xs, lane, acc);
#pragma unroll
    for (int j = 0; j < GR; j++) {
      if (r + j < end) {
        const float v = bfr(acc[j]);
        if (lane == j) p.logits[r + j] = v;
        if (better(v, r + j, bv, bi)) { bv = v; bi = r + j; }
      }
    }
  };
  grp_load(wa, rows_at(row), lane);
  rmsnorm_smem(p.x, p.fnorm, sm);
  while (row < end) {
    grp_load(wb, rows_at(row + GR), lane);
    consume(wa, row);
    row += GR;
    if (row >= end) break;
    grp_load(wa, rows_at(row + GR), lane);
    consume(wb, row);
    row += GR;
  }
#if ATTN_DEPS
  // Packed argmax: the block's best key goes to one 64-bit atomicMax slot (see
  // argmax_key); the last block to arrive (kernel tail) decodes it.
  if (lane == 0) sm.bkey[warp] = argmax_key(bv, bi);
  __syncthreads();
  if (warp == 0) {
    unsigned long long k = lane < NWARPS ? sm.bkey[lane] : 0ull;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const unsigned long long ok = __shfl_xor_sync(0xffffffffu, k, o);
      k = ok > k ? ok : k;
    }
    if (lane == 0) atomicMax(argmax_slot(p), k);
  }
#else
  if (lane == 0) { sm.bval[warp] = bv; sm.bidx[warp] = bi; }
  __syncthreads();
  if (tid == 0) {
    for (int w2 = 1; w2 < NWARPS; w2++)
      if (better(sm.bval[w2], sm.bidx[w2], bv, bi)) { bv = sm.bval[w2]; bi = sm.bidx[w2]; }
    p.blk_val[bid] = bv;
    p.blk_idx[bid] = bi;
  }
#endif
}

__device__ void phase_argmax(const Params& p, Smem& sm) {
  if (blockIdx.x != 0) return;
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int b = lane; b < (int)gridDim.x; b += 32) {
      float v = __ldcg(p.blk_val + b);
      int i = __ldcg(p.blk_idx + b);
      if (better(v, i, bv, bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) *p.next_token = (int64_t)bi;
  }
}


// ---------------------------------------------------------------- cross-phase sync
// Everything below owns how phases are joined; the phase_* bodies above are unchanged.
//
// BAR_MODE 0: cooperative-groups grid.sync.
// BAR_MODE 1: toggle barrier (the cg scheme, without its overhead): block 0 adds
//             0x80000000-(G-1), the others add 1 to one counter, bit 31 flips when all
//             arrived; the low bits return to 0 (self-resetting).
// BAR_MODE 2: flag barrier: block b publishes its arrival count in its own 128-byte line
//             (st.release), threads 0..G-1 of every block each poll one block's flag
//             (ld.acquire). No atomics, no serialisation on one address. The counts keep
//             growing across launches: each block starts from its own flag's value, which
//             is the same for all blocks because every launch runs every barrier.
// ATTN_DEPS 1: no full barriers around attention: every block arrives on a QKV counter,
//             (attention blocks issue their K/V cache, RoPE and norm loads before waiting),
//             only the attention blocks (min(grid, ATT_ITEMS)) wait on it; all blocks wait
//             for every attention block's arrival (each after its last-arriver combine)
//             before O-proj. The step ends with arrivals that only block 0 waits
//             for (argmax), and block 0 then zeroes the counters for the next launch.
// PF_BAR k:   while a block waits at a phase boundary (its own rows done), one otherwise
//             idle lane issues L2 bulk prefetches of the rows this block reads in the next
//             k weight phases (0: off). Measured a loss on B300 (j10, j12, j25): any
//             cp.async.bulk.prefetch.L2 of the weight stream, stream slices or own rows,
//             at phase start or while idle, added ~0.2 ms per step. Kept off for reference.
// GU_STAGE: where the non-attention blocks issue their gateup(l) TMA staging copy.
//   0: right after their SY_QKV arrive; 1: in phase_oproj's stage_next, like the attention
//   blocks; 2: after waiting for SY_QKV (as the attention blocks do); 3: right after the
//   SY_ATTN wait, before phase_oproj. Each placement issues it exactly once per layer.
//   Timed on B300 (j57, warm back-to-back loop, p50 ms): 0 0.5488, 1 0.5564, 2 0.5373,
//   3 0.5651; with ATT_SOFTMAX_PAR 1: 0 0.5333, 2 0.5160. In the task's own benchmark
//   (j66, fresh process, 1 warmup + 3 reps) 2 loses: 0 0.545, 2 0.555-0.558; so 0 stays.
#ifndef GU_STAGE
#define GU_STAGE 0
#endif
#ifndef BAR_MODE
#define BAR_MODE 1
#endif
#ifndef PF_BAR
#define PF_BAR 0
#endif
#ifndef PF_LM_ITERS  // strides of the lm head prefetched ahead of it
#define PF_LM_ITERS 4
#endif
#ifndef PF_CHUNK
#define PF_CHUNK 32768
#endif
constexpr int SYNC_WORDS = 8192;
enum { SY_BAR = 0, SY_QKV = 32, SY_ATTN = 64, SY_DONE = 96, SY_AMAX = 128, SY_FLAGS = 1024,
       FLAG_STRIDE = 32 };
// SY_AMAX: 64-bit packed argmax slot (words 128-129, 512 B into the 256 B-aligned sync
// buffer, so 8-byte aligned), zero between launches like the counters.
__device__ __forceinline__ unsigned long long* argmax_slot(const Params& p) {
  return reinterpret_cast<unsigned long long*>(p.sync + SY_AMAX);
}
static_assert(SY_FLAGS + 160 * FLAG_STRIDE <= SYNC_WORDS, "flags");

__device__ __forceinline__ unsigned ld_acquire(const unsigned* a) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ unsigned ld_relaxed(const unsigned* a) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ void st_release(unsigned* a, unsigned v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned atom_add_acq_rel(unsigned* a, unsigned v) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(a), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ void red_add_release(unsigned* a, unsigned v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}

// ---- L2 prefetch of this block's own rows (warp gw reads rows gw + k*grid*8, so block b
// reads runs of 8 consecutive rows starting at b*8 + k*grid*8).
__device__ __forceinline__ void pf_bytes(const void* p0, uint32_t bytes) {
  const char* ptr = reinterpret_cast<const char*>(p0);
  while (bytes > 0) {
    const uint32_t c = bytes > PF_CHUNK ? PF_CHUNK : bytes;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(ptr), "r"(c) : "memory");
    ptr += c;
    bytes -= c;
  }
}
__device__ __forceinline__ void pf_rows(const bf16* base, int rows, int row_elems, int k_max) {
  const int stride = gridDim.x * NWARPS;
  int k = 0;
  for (int r = blockIdx.x * NWARPS; r < rows && k < k_max; r += stride, k++) {
    const int n = rows - r < NWARPS ? rows - r : NWARPS;
    pf_bytes(base + (size_t)r * row_elems, (uint32_t)(n * row_elems * sizeof(bf16)));
  }
}
// weight phase wp = 4*l + {qkv, oproj, gateup, down}; wp = 4*LAYERS: lm head
__device__ __forceinline__ void prefetch_own_phase(const Params& p, int wp) {
  if (wp > 4 * LAYERS) return;
  if (wp == 4 * LAYERS) { pf_rows(p.embed, VOCAB, H, PF_LM_ITERS); return; }
  const int l = wp >> 2, k = wp & 3;
  if (k == 0) {  // qkv rows: Wq | Wk | Wv (boundaries are multiples of 8)
    const bf16* wq = p.wq + (size_t)l * QD * H;
    const bf16* wk = p.wk + (size_t)l * KD * H;
    const bf16* wv = p.wv + (size_t)l * KD * H;
    for (int r = blockIdx.x * NWARPS; r < QKV; r += gridDim.x * NWARPS) {
      const bf16* w = r < QD ? wq + (size_t)r * H
                    : r < QD + KD ? wk + (size_t)(r - QD) * H : wv + (size_t)(r - QD - KD) * H;
      pf_bytes(w, NWARPS * H * sizeof(bf16));
    }
  } else if (k == 1) {
    pf_rows(p.wo + (size_t)l * H * QD, H, QD, 1 << 30);
  } else if (k == 2) {
    pf_rows(p.wg + (size_t)l * INTER * H, INTER, H, 1 << 30);
    pf_rows(p.wu + (size_t)l * INTER * H, INTER, H, 1 << 30);
  } else {
    pf_rows(p.wd + (size_t)l * H * INTER, H, INTER, 1 << 30);
  }
}

struct SyncState {
  unsigned base;  // BAR_MODE 2: this launch's starting flag value (uniform over the grid)
  unsigned k;     // full barriers passed in this launch
  int pf_done;    // last weight phase prefetched
};

// Called by every thread while its block idles at a boundary before weight phase next_wp.
__device__ __forceinline__ void idle_prefetch(const Params& p, SyncState& st, int next_wp) {
  if (PF_BAR == 0) return;
  const int t = next_wp + PF_BAR - 1;
  if (threadIdx.x == 32) {  // warp 1, lane 0: never the poller
    for (int w = st.pf_done + 1; w <= t; w++) prefetch_own_phase(p, w);
  }
  if (t > st.pf_done) st.pf_done = t;
}

// Full grid barrier; next_wp is the weight phase that follows (for the idle prefetch).
__device__ __forceinline__ void grid_barrier(cg::grid_group& grid, const Params& p, SyncState& st,
                                             int next_wp) {
#if BAR_MODE == 0
  idle_prefetch(p, st, next_wp);
  grid.sync();
#elif BAR_MODE == 1
  __syncthreads();
  unsigned old = 0;
  if (threadIdx.x == 0) {
    const unsigned add = blockIdx.x == 0 ? 0x80000000u - (gridDim.x - 1) : 1u;
    old = atom_add_acq_rel(p.sync + SY_BAR, add);
  }
  idle_prefetch(p, st, next_wp);
  if (threadIdx.x == 0)
    while (((ld_acquire(p.sync + SY_BAR) ^ old) & 0x80000000u) == 0) { }
  __syncthreads();
#else
  __syncthreads();
  const unsigned target = st.base + (++st.k);
  if (threadIdx.x == 0) st_release(p.sync + SY_FLAGS + blockIdx.x * FLAG_STRIDE, target);
  idle_prefetch(p, st, next_wp);
  if (threadIdx.x < gridDim.x) {
    const unsigned* f = p.sync + SY_FLAGS + threadIdx.x * FLAG_STRIDE;
    while ((int)(ld_acquire(f) - target) < 0) { }
  }
  __syncthreads();
#endif
}

// whole block: publish this block's global writes, then add 1 to *a
__device__ __forceinline__ void block_arrive(unsigned* a) {
  __syncthreads();
  if (threadIdx.x == 0) red_add_release(a, 1u);
}
// whole block: wait until *a >= target, prefetching meanwhile
__device__ __forceinline__ void block_wait_geq(const Params& p, SyncState& st, const unsigned* a,
                                               unsigned target, int next_wp) {
  idle_prefetch(p, st, next_wp);
  if (threadIdx.x == 0)
    while (ld_acquire(a) < target) { }
  __syncthreads();
}

// ---------------------------------------------------------------- kernel
__global__ void __launch_bounds__(NTHREADS, 1) qwen3_step_kernel(Params p) {
  __shared__ Smem sm;
  extern __shared__ __align__(128) uint8_t dsm[];
  uint8_t* bufA = dsm;
  uint8_t* bufB = dsm + BUF_A_BYTES;
  const bf16* wsA = reinterpret_cast<const bf16*>(bufA);
  const bf16* wsB = reinterpret_cast<const bf16*>(bufB);
  cg::grid_group grid = cg::this_grid();
  SyncState st;
  st.k = 0;
  st.pf_done = 0;  // layer 0 QKV is read right away: no run-ahead for it
#if BAR_MODE == 2
  st.base = ld_relaxed(p.sync + SY_FLAGS + blockIdx.x * FLAG_STRIDE);
#else
  st.base = 0;
#endif
  if (threadIdx.x == 0) {
    mbar_init(&sm.wbar[0], 1);
    mbar_init(&sm.wbar[1], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    stage_weights(p, ST_QKV, 0, bufA, &sm.wbar[0]);
  }
  __syncthreads();
  const bf16* emb_row = p.embed + (size_t)(*p.token) * H;
  for (int l = 0; l < LAYERS; l++) {
    const bf16* xin = l == 0 ? emb_row : p.x;  // residual stream input of this layer
    // buffer A: qkv, gateup; B: oproj, down. Each phase stages the next one into the
    // other buffer, whose readers (the previous phase) are done.
    phase_qkv(p, l, xin, sm, wsA, Stage{ST_OPROJ, l, bufB, &sm.wbar[1]});
#if ATTN_DEPS
    block_arrive(p.sync + SY_QKV);
    // Attention runs on blocks [0, n_attn) (ATT_ITEMS work items; a smaller grid loops).
    // Each of them arrives on SY_ATTN after all of its items, including any last-arriver
    // combine that writes attn_o, so n_attn arrivals mean all 16 heads of attn_o are done.
    const unsigned n_attn = gridDim.x < ATT_ITEMS ? gridDim.x : ATT_ITEMS;
    if (blockIdx.x < n_attn) {  // attention blocks: wait for all QKV rows of this layer
      AttnRegs ar;  // K/V cache, RoPE and norm loads: in flight during the wait
      attn_issue(p, l, blockIdx.x, ar);
      block_wait_geq(p, st, p.sync + SY_QKV, (unsigned)(l + 1) * gridDim.x, 4 * l + 1);
      if (ATT_TAIL_NB && ATT_NS == 1 && gridDim.x >= ATT_ITEMS) {
        phase_attn(p, l, sm, ar, p.sync + SY_ATTN);  // arrives inside (named-barrier tail)
      } else {
        phase_attn(p, l, sm, ar);
        block_arrive(p.sync + SY_ATTN);
      }
    } else {
      // non-attention blocks idle until attention is done. Their gateup(l) staging into
      // buffer A (its qkv readers finished before block_arrive's __syncthreads; the copy's
      // fence.proxy.async is in stage_weights) is issued at the GU_STAGE point.
#if GU_STAGE == 0
      stage_next(p, Stage{ST_GATEUP, l, bufA, &sm.wbar[0]});
#elif GU_STAGE == 2
      block_wait_geq(p, st, p.sync + SY_QKV, (unsigned)(l + 1) * gridDim.x, 4 * l + 1);
      stage_next(p, Stage{ST_GATEUP, l, bufA, &sm.wbar[0]});
#endif
    }
    block_wait_geq(p, st, p.sync + SY_ATTN, (unsigned)(l + 1) * n_attn, 4 * l + 1);
#if GU_STAGE == 3
    if (blockIdx.x >= n_attn) stage_next(p, Stage{ST_GATEUP, l, bufA, &sm.wbar[0]});
#endif
#if GU_STAGE == 1
    const int gu_kind = ST_GATEUP;  // everyone stages gateup from oproj (276f017)
#else
    const int gu_kind = blockIdx.x < n_attn ? ST_GATEUP : -1;  // staged above otherwise
#endif
#else
    AttnRegs ar;
    if (blockIdx.x < ATT_ITEMS) attn_issue(p, l, blockIdx.x, ar);
    grid_barrier(grid, p, st, 4 * l + 1);
    phase_attn(p, l, sm, ar);
    grid_barrier(grid, p, st, 4 * l + 1);
    const int gu_kind = ST_GATEUP;
#endif
    phase_oproj(p, xin, sm, wsB, Stage{gu_kind, l, bufA, &sm.wbar[0]});
    grid_barrier(grid, p, st, 4 * l + 2);
    phase_gateup(p, l, sm, wsA, Stage{ST_DOWN, l, bufB, &sm.wbar[1]});
    grid_barrier(grid, p, st, 4 * l + 3);
    phase_down(p, sm, wsB, Stage{l + 1 < LAYERS ? ST_QKV : -1, l + 1, bufA, &sm.wbar[0]});
    grid_barrier(grid, p, st, 4 * l + 4);
  }
  phase_lmhead(p, sm);
#if ATTN_DEPS
  // Last-arriver ticket: each block's tid 0 (lane 0 of warp 0, which issued the block's
  // atomicMax in phase_lmhead) takes a ticket with acq_rel; its own atomicMax precedes it
  // in program order, so the block drawing ticket G-1 sees every block's atomicMax in the
  // slot. Nobody spins. Every block has passed its last wait on SY_QKV/SY_ATTN (layer 27)
  // and its last use of SY_DONE/SY_AMAX before taking its ticket, so the last arriver
  // zeroes them all for the next launch.
  if (threadIdx.x == 0) {
    if (atom_add_acq_rel(p.sync + SY_DONE, 1u) == gridDim.x - 1) {
      const unsigned long long k = atomicExch(argmax_slot(p), 0ull);
      *p.next_token = (int64_t)argmax_key_index(k);
      p.sync[SY_QKV] = 0;
      p.sync[SY_ATTN] = 0;
      p.sync[SY_DONE] = 0;
    }
  }
#else
  grid_barrier(grid, p, st, 4 * LAYERS + 1);
  phase_argmax(p, sm);
#endif
}

// ---------------------------------------------------------------- host
static int g_grid = 0;

int64_t init(int64_t blocks_per_sm_req) {
  int dev;
  cudaGetDevice(&dev);
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, dev);
  cudaError_t e = cudaFuncSetAttribute(qwen3_step_kernel,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, DSMEM_BYTES);
  TORCH_CHECK(e == cudaSuccess, "smem attribute: ", cudaGetErrorString(e));
  int occ = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, qwen3_step_kernel, NTHREADS, DSMEM_BYTES);
  TORCH_CHECK(occ >= 1, "kernel cannot be resident");
  int bps = (int)blocks_per_sm_req < occ ? (int)blocks_per_sm_req : occ;
  g_grid = prop.multiProcessorCount * bps;
  TORCH_CHECK(g_grid >= SLICE_GRID, "weight-staging buffers need a grid of >= 148 blocks");
  return g_grid;
}

template <typename T>
static T* ptr(const torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }

void launch(std::vector<torch::Tensor> t) {
  // order: token ln1 wq wk wv qn kn wo ln2 wg wu wd fnorm embed kcache vcache cos sin
  //        logits next_token k_write v_write x qkv attn_o act blk_val blk_idx sync
  //        att_part att_cnt
  TORCH_CHECK(t.size() == 31, "bad arg count");
  TORCH_CHECK(g_grid > 0, "init() not called");
  for (auto& x : t) TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "tensors must be contiguous cuda");
  Params p;
  p.token = ptr<const int64_t>(t[0]);
  p.ln1 = ptr<const bf16>(t[1]); p.wq = ptr<const bf16>(t[2]); p.wk = ptr<const bf16>(t[3]);
  p.wv = ptr<const bf16>(t[4]); p.qn = ptr<const bf16>(t[5]); p.kn = ptr<const bf16>(t[6]);
  p.wo = ptr<const bf16>(t[7]); p.ln2 = ptr<const bf16>(t[8]); p.wg = ptr<const bf16>(t[9]);
  p.wu = ptr<const bf16>(t[10]); p.wd = ptr<const bf16>(t[11]); p.fnorm = ptr<const bf16>(t[12]);
  p.embed = ptr<const bf16>(t[13]); p.kcache = ptr<const bf16>(t[14]);
  p.vcache = ptr<const bf16>(t[15]); p.rope_cos = ptr<const bf16>(t[16]);
  p.rope_sin = ptr<const bf16>(t[17]);
  p.logits = ptr<float>(t[18]); p.next_token = ptr<int64_t>(t[19]);
  p.k_write = ptr<bf16>(t[20]); p.v_write = ptr<bf16>(t[21]);
  p.x = ptr<bf16>(t[22]); p.qkv = ptr<bf16>(t[23]); p.attn_o = ptr<bf16>(t[24]);
  p.act = ptr<bf16>(t[25]); p.blk_val = ptr<float>(t[26]); p.blk_idx = ptr<int>(t[27]);
  TORCH_CHECK(t[28].numel() * t[28].element_size() >= SYNC_WORDS * 4, "sync buffer too small");
  p.sync = ptr<unsigned>(t[28]);
  p.att_part = ptr<float>(t[29]); p.att_cnt = ptr<int>(t[30]);
  void* args[] = {&p};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  cudaError_t e = cudaLaunchCooperativeKernel((const void*)qwen3_step_kernel, dim3(g_grid),
                                              dim3(NTHREADS), args, DSMEM_BYTES, stream);
  TORCH_CHECK(e == cudaSuccess, "launch failed: ", cudaGetErrorString(e));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init);
  m.def("launch", &launch);
}
