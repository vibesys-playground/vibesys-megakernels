// tcgen05 / TMEM flash-attention segment for the megakernel (sm_100a / sm_103a).
//
// One segment = 128 query rows (Q, bf16, head_dim 64) against nc chunks of 64
// keys (K, V bf16, row stride kv_stride elements), processed as local chunks
// of 128 keys (64-key chunks 2c, 2c+1; the last is half when nc is odd: S with
// N = 64, one PV step). 256 threads = two
// independent warpgroups (ping-pong): warpgroup w takes the chunks w, w+2, ...
// with its own TMEM S_w, O_w and P_w, 3 K/V stages, mbarriers and a
// 128-thread named barrier; the warpgroups meet only at the segment's start
// (Q) and end (merge of their (m, l, O)), so one warpgroup's waits are filled
// by the other's work.
//   - thread 128w issues every MMA of warpgroup w, at one point per chunk (one
//     named barrier per chunk): once P(k) is in TMEM (and S(k) read),
//     S(k+1) = Q K^T into S_w, then O_w += P(k) V(k); each is tcgen05.commit'ed
//     to the warpgroup's own S / PV mbarrier. The wait for S(k+1) is filled by
//     the other warpgroup's softmax.
//   - every thread owns one row (TMEM lane 32*(warp%4)+lane) and all 128 keys
//     of the chunk: row max without exchange (S read in two 64-key halves,
//     the first re-read after the max so only 64 scores are live), exp, bf16 P
//     into TMEM P_w (tcgen05.st, two keys per column: the TMEM A operand of PV).
//   - O stays in TMEM. The reference max m of a row only moves when the chunk
//     max exceeds it by more than RESCALE_LOG2 (log2 units); then the warp waits
//     for the previous PV, and rescales its O_w row in TMEM (ld, *alpha, st).
//     P is computed against the reference max, so P <= 2^RESCALE_LOG2; m, l and
//     O stay consistent (exact up to rounding).
//   - K/V chunks stream through a 3-stage cp.async ring per warpgroup in the
//     SW128 layout (row r, 16-byte chunk j at j ^ (r % 8)). K is the K-major B
//     operand of QK^T; the same bytes of V are the MN-major B operand of PV
//     (transpose-B bit, SBO = 1024 B between 8-key groups).
//   - segment end: M = max(m_0, m_1), O = O_0 2^((m_0-M)c) + O_1 2^((m_1-M)c),
//     l likewise (fp32); warpgroup w writes columns [32w, 32w+32).
// Numerics as the mma.sync path: fp32 scores, p = exp2(s*c - m*c) in fp32
// (ex2.approx.ftz), the row sum from fp32 p, P rounded to bf16 once for PV,
// fp32 O accumulation; m is a reference max lagging the row max by < 8 log2
// units (tools/attn_tile_test.py checks O against exact softmax).
// TMEM: all 512 columns tc::tc_init() allocates; the GEMM engine and this
// phase never hold live TMEM across a grid barrier.
#pragma once
#include <stdint.h>

namespace atc {

// KC = 128 keys per local chunk (two 64-key chunks of the segment API); a
// segment with an odd number of 64-key chunks ends with a half chunk.
constexpr int ROWS = 128, KC = 128, KH = 64, DH = 64, STG = 6;
// per warpgroup: STG_W K/V stages, prefetch distance PF_W local chunks
constexpr int STG_W = STG / 2, PF_W = STG_W - 1;
// The reference max lags the true row max by < 8 log2 units, so P <= 256. P is
// still rounded to bf16 once (as in the register path), only against a
// different reference; the tile test shows O within a bf16 ulp of exact, and
// the check's errors stay below the reference's own. 0 (exact running max)
// makes most chunks wait for the PV just issued (+1.8 ms per step, j67).
constexpr float RESCALE_LOG2 = 8.f;
constexpr int Q_BYTES = ROWS * DH * 2;      // 16 KB
constexpr int KV_BYTES = KC * DH * 2;       // 16 KB per K or V stage (two 64-row halves back to back)
constexpr int SMEM = Q_BYTES + 2 * STG * KV_BYTES + 1024;  // + alignment slack
// TMEM columns: S_0 [0,128), S_1 [128,256), O_0 [256,320), O_1 [320,384),
// P_0 [384,448), P_1 [448,512) (bf16 P, two keys per 32-bit column: the TMEM
// A operand of PV).
constexpr uint32_t COL_S = 0, COL_O = 256, COL_P = 384;
static_assert(tc::TMEM_COLS >= 512, "attention needs 512 TMEM columns");

__shared__ __align__(8) uint64_t s_bar[4];  // bS[0], bS[1], bPV[0], bPV[1]
__shared__ float2 s_ml[2][ROWS];  // (m, l) of each warpgroup's row

#ifdef WFS_PROF
// In-loop timing (block 0): [role][k] clock64 cycles, role w = thread 128w (issuer of warpgroup w).
__device__ unsigned long long g_atc_prof[2][8];
#define ATC_T(k) do { const long long _n = clock64(); pt[k] += _n - _t; _t = _n; } while (0)
#else
#define ATC_T(k) do { } while (0)
#endif

// Shared-memory descriptor, MN-major, 128B swizzle: 64 MN elements per 128-B
// row, 8 K rows per 1024-B atom; SBO = 1024 B to the next 8 K rows. LBO (the
// stride to the next 64 MN elements) is unused for N = 64.
__device__ __forceinline__ uint64_t make_desc_mn(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)(8192 >> 4) << 16;  // LBO (unused, N = 64)
  d |= (uint64_t)(1024 >> 4) << 32;  // SBO
  d |= (uint64_t)1 << 46;
  d |= (uint64_t)2 << 61;            // SWIZZLE_128B
  return d;
}
__device__ __forceinline__ void cp16(uint32_t s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(g));
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// Share of the exponentials computed on the FMA pipe (ex2_poly2) instead of
// MUFU.EX2: key pair i of a 64-key half (i < 32) is emulated iff emu_pair(i).
// 0: none; 4: i % 4 == 3 (25%); 8: i % 8 in {3, 6, 7} (37.5%).
#ifndef ATC_EMU
#define ATC_EMU 0
#endif
__device__ __forceinline__ constexpr bool emu_pair(int i) {
  return ATC_EMU == 4 ? (i % 4 == 3) : ATC_EMU == 8 ? (i % 8 == 3 || i % 8 == 6 || i % 8 == 7) : false;
}
// 2^x for a pair on the FMA pipe (packed f32x2): x clamped to >= -125 (the
// exponent insert must not wrap; MUFU's ftz gives 0 there, this 2^-125), j =
// round(x) from the low mantissa bits of t = x + 1.5*2^23, r = x - j in
// [-0.5, 0.5], 2^r by a degree-3 polynomial (max rel. error 1.4e-4, far below
// the bf16 rounding of P), then j added to the exponent field.
__device__ __forceinline__ float2 ex2_poly2(float2 x) {
  x.x = fmaxf(x.x, -125.f);
  x.y = fmaxf(x.y, -125.f);
  const float2 t = __fadd2_rn(x, make_float2(0x1.8p23f, 0x1.8p23f));
  const float2 j = __fadd2_rn(t, make_float2(-0x1.8p23f, -0x1.8p23f));
  const float2 r = __ffma2_rn(j, make_float2(-1.f, -1.f), x);
  float2 p = __ffma2_rn(make_float2(0.05547079f, 0.05547079f), r, make_float2(0.24239360f, 0.24239360f));
  p = __ffma2_rn(p, r, make_float2(0.69318908f, 0.69318908f));
  p = __ffma2_rn(p, r, make_float2(0.99993980f, 0.99993980f));
  return make_float2(__uint_as_float(__float_as_uint(p.x) + (__float_as_uint(t.x) << 23)),
                     __uint_as_float(__float_as_uint(p.y) + (__float_as_uint(t.y) << 23)));
}
__device__ __forceinline__ void ld32_nowait(uint32_t taddr, float* v) {
  uint32_t* r = reinterpret_cast<uint32_t*>(v);
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
        "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
        "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
        "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
      : "r"(taddr));
}
__device__ __forceinline__ void ld_wait(float* v, int n) {
  // the registers of the loads are only valid after the wait: tie them to it
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
  for (int i = 0; i < n; i++) asm volatile("" : "+f"(v[i]));
}
__device__ __forceinline__ void st32(uint32_t taddr, const float* v) {
  const uint32_t* r = reinterpret_cast<const uint32_t*>(v);
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
      "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};\n" ::"r"(taddr),
      "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]),
      "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]), "r"(r[16]),
      "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]), "r"(r[24]),
      "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31])
      : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void st32u_nowait(uint32_t taddr, const uint32_t* r) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
      "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};\n" ::"r"(taddr),
      "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]),
      "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]), "r"(r[16]),
      "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]), "r"(r[24]),
      "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31])
      : "memory");
}
__device__ __forceinline__ void st_wait() { asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory"); }

// PV with A (P, bf16, K-major: 16 keys = 8 columns per K step) in TMEM at
// tmem_a: four K steps (A at tmem_a + 8j, B at db + BSTEP*j) and the commit.
template <int BSTEP>
__device__ __forceinline__ void mma4_ts(uint32_t tmem_d, uint32_t tmem_a, uint64_t db, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n.reg .pred p;\n.reg .b32 a1, a2, a3;\n.reg .b64 b1, b2, b3;\n"
      "setp.ne.b32 p, %4, 0;\n"
      "add.u32 a1, %1, 8;\nadd.u32 a2, %1, 16;\nadd.u32 a3, %1, 24;\n"
      "add.s64 b1, %2, %5;\nadd.s64 b2, %2, %6;\nadd.s64 b3, %2, %7;\n"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [a1], b1, %3, 1;\n"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [a2], b2, %3, 1;\n"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [a3], b3, %3, 1;\n}\n" ::"r"(tmem_d),
      "r"(tmem_a), "l"(db), "r"(idesc), "r"(acc), "n"(BSTEP), "n"(2 * BSTEP), "n"(3 * BSTEP)
      : "memory");
}
template <int BSTEP>
__device__ __forceinline__ void mma4_ts_commit(uint32_t tmem_d, uint32_t tmem_a, uint64_t db, uint32_t idesc,
                                               uint32_t acc, uint64_t* bar) {
  asm volatile(
      "{\n.reg .pred p;\n.reg .b32 a1, a2, a3;\n.reg .b64 b1, b2, b3;\n"
      "setp.ne.b32 p, %4, 0;\n"
      "add.u32 a1, %1, 8;\nadd.u32 a2, %1, 16;\nadd.u32 a3, %1, 24;\n"
      "add.s64 b1, %2, %6;\nadd.s64 b2, %2, %7;\nadd.s64 b3, %2, %8;\n"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [a1], b1, %3, 1;\n"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [a2], b2, %3, 1;\n"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [a3], b3, %3, 1;\n"
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%5];\n}\n" ::"r"(tmem_d),
      "r"(tmem_a), "l"(db), "r"(idesc), "r"(acc), "r"(tc::smem_u32(bar)), "n"(BSTEP), "n"(2 * BSTEP), "n"(3 * BSTEP)
      : "memory");
}

// Four K-steps of one UMMA (M=128, N=64, K=4x16) and the commit of their
// completion to bar, in one asm block: the operands cross to the uniform
// datapath once (not once per MMA, as with four separate tc::mma calls), the
// K steps are uniform adds. K step j reads A at da + 2j and B at db + BSTEP*j
// (16-byte units); the first MMA accumulates iff acc != 0.
template <int BSTEP>
__device__ __forceinline__ void mma4_commit(uint32_t tmem_d, uint64_t da, uint64_t db, uint32_t idesc, uint32_t acc,
                                            uint64_t* bar) {
  asm volatile(
      "{\n.reg .pred p;\n.reg .b64 a1, a2, a3, b1, b2, b3;\n"
      "setp.ne.b32 p, %4, 0;\n"
      "add.s64 a1, %1, 2;\nadd.s64 a2, %1, 4;\nadd.s64 a3, %1, 6;\n"
      "add.s64 b1, %2, %6;\nadd.s64 b2, %2, %7;\nadd.s64 b3, %2, %8;\n"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], a1, b1, %3, 1;\n"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], a2, b2, %3, 1;\n"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], a3, b3, %3, 1;\n"
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%5];\n}\n" ::"r"(tmem_d),
      "l"(da), "l"(db), "r"(idesc), "r"(acc), "r"(tc::smem_u32(bar)), "n"(BSTEP), "n"(2 * BSTEP), "n"(3 * BSTEP)
      : "memory");
}

// Per phase call, all threads; every commit of the previous call has been waited.
__device__ __forceinline__ void init() {
  if (threadIdx.x == 0) {
    for (int i = 0; i < 4; i++) tc::mbar_init(&s_bar[i], 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
}

// Named barrier of one warpgroup (ids 1, 2; id 0 is __syncthreads).
__device__ __forceinline__ void wg_sync(int w) {
  if (w == 0)
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
  else
    asm volatile("bar.sync 2, 128;\n" ::: "memory");
}

// Ping-pong: warpgroup w (= warp / 4) runs the local chunks c = w, w+2, ... of
// the segment on its own S_w / O_w TMEM buffers, P_w buffer, K/V stages and
// barriers bS[w] = s_bar[w], bPV[w] = s_bar[2 + w]; the two warpgroups only
// meet at the segment's start and end, where their (m, l, O) are merged.
// gc (per thread, so per warpgroup): number of chunks this thread's warpgroup
// ran in the previous segments of this phase call (0 after init); its k-th
// chunk overall commits S and PV as commit number gc + k of bS[w] / bPV[w].
// qrow(R): pointer to Q row R (64 bf16). kv(c, kb, vb): base of chunk c's K and V
// rows (row stride kv_stride). Returns, per thread (warp, lane; w = warp / 4,
// row = (warp % 4) * 32 + lane), columns [32w, 32w+32) of its row of O (fp32,
// unnormalised) in o and the row's (m, l) in M, L (m in raw score units).
template <class QRow, class KV>
__device__ __forceinline__ void segment_regs(QRow qrow, KV kv, int kv_stride, int nc, float sl2, char* smem,
                                             float (&o)[32], float& M, float& L, uint32_t& gc) {
  constexpr uint32_t IDESC_S = tc::make_idesc<ROWS, KC>();    // N = 128 keys
  constexpr uint32_t IDESC_SH = tc::make_idesc<ROWS, KH>();   // half chunk: N = 64
  constexpr uint32_t IDESC_PV = tc::make_idesc<ROWS, DH>() | (1u << 16);  // B MN-major
  const uint32_t sraw = tc::smem_u32(smem), sb = (sraw + 1023) & ~1023u;
  const uint32_t sQ = sb, sK = sQ + Q_BYTES, sV = sK + STG * KV_BYTES;
  int tid;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));  // not hoisted out of the caller's loops
  const int warp = tid / 32, lane = tid % 32;
  const int w = warp / 4, wt = tid % 128;  // warpgroup, thread in warpgroup
  const int row = (warp % 4) * 32 + lane;
  const bool issuer = wt == 0;
  const int nc2 = (nc + 1) / 2;       // 128-key chunks (the last one is half when nc is odd)
  const int nw = (nc2 - w + 1) / 2;   // chunks of this warpgroup (nw of WG 1 may be 0)
  const uint32_t tbase = tc::s_tmem;  // read once: the asm memory clobbers would reload it per MMA
  const uint32_t tmem = tbase + ((uint32_t)((warp % 4) * 32) << 16);
  const uint32_t colS = COL_S + w * KC, colO = COL_O + w * DH, colP = COL_P + w * (KC / 2);
  uint64_t* bS = &s_bar[w];
  uint64_t* bPV = &s_bar[2 + w];
  const uint32_t g0 = gc;
  gc += nw;
  // local chunk k of this warpgroup covers the 64-key chunks 2c, 2c+1 (c = w + 2k);
  // half iff 2c+1 == nc (warpgroup-uniform)
  auto is_half = [&](int k) { return 2 * (w + 2 * k) + 1 == nc; };

  auto load = [&](int k) {  // local chunk k of this warpgroup -> stage 3w + k % 3
    if (k < nw) {
      const uint32_t st = w * STG_W + (k % STG_W);
      const int r0 = wt >> 3, j = wt & 7;
      const uint32_t o = r0 * 128 + ((j ^ (r0 & 7)) << 4);
      const size_t gs = (size_t)16 * kv_stride;
      const int c = 2 * (w + 2 * k);
      const int nh = (c + 1 < nc) ? 2 : 1;
      for (int h = 0; h < nh; h++) {
        const bf16 *kb, *vb;
        kv(c + h, kb, vb);
        const uint32_t kk = sK + st * KV_BYTES + h * (KV_BYTES / 2), v = sV + st * KV_BYTES + h * (KV_BYTES / 2);
        // thread wt copies rows r0 + 16i (i < 4), 16-byte chunk j: same swizzle
        const bf16* kg = kb + (size_t)r0 * kv_stride + j * 8;
        const bf16* vg = vb + (size_t)r0 * kv_stride + j * 8;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          cp16(kk + o + i * 2048, kg + i * gs);
          cp16(v + o + i * 2048, vg + i * gs);
        }
      }
    }
    cp_async_commit();
  };
  // Base descriptors, built once per segment; a K step or a stage only adds
  // to the 14-bit start-address field (smem addresses < 256 KB, no carry out).
  const uint64_t dQ = tc::make_desc(sQ), dK = tc::make_desc(sK), dV = make_desc_mn(sV);
  auto issue_s = [&](int k) {  // issuer of WG w
    const uint32_t st = w * STG_W + (k % STG_W);
    const uint64_t dk = dK + (uint64_t)((st * KV_BYTES) >> 4);
    mma4_commit<2>(tbase + colS, dQ, dk, is_half(k) ? IDESC_SH : IDESC_S, 0, bS);
  };
  auto issue_pv = [&](int k, bool half) {  // issuer of WG w
    const uint32_t st = w * STG_W + (k % STG_W);
    const uint64_t dv = dV + (uint64_t)((st * KV_BYTES) >> 4);
    if (half) {
      mma4_ts_commit<128>(tbase + colO, tbase + colP, dv, IDESC_PV, k != 0, bPV);
    } else {
      mma4_ts<128>(tbase + colO, tbase + colP, dv, IDESC_PV, k != 0);
      mma4_ts_commit<128>(tbase + colO, tbase + colP + 32, dv + ((KV_BYTES / 2) >> 4), IDESC_PV, 1, bPV);
    }
  };
  auto wait_s = [&](int k) { tc::mbar_wait(bS, (g0 + k) & 1); };
  auto wait_pv = [&](int k) { tc::mbar_wait(bPV, (g0 + k) & 1); };

  // Q (with each WG's chunk 0), then chunk 1 of each WG
#pragma unroll
  for (int i = tid; i < ROWS * DH / 8; i += 256) {
    const int r = i >> 3, j = i & 7;
    cp16(sQ + r * 128 + ((j ^ (r & 7)) << 4), qrow(r) + j * 8);
  }
#pragma unroll
  for (int k = 0; k < PF_W; k++) load(k);
  cp_async_wait<PF_W - 1>();  // Q and local chunk 0
  tc::fence_proxy_async();
  __syncthreads();
  if (issuer && nw > 0) {
    tc::fence_after_sync();
    issue_s(0);
  }
  const float thr = RESCALE_LOG2 / sl2;  // raw score units
  float m = -INFINITY, lsum = 0.f;
#ifdef WFS_PROF
  long long pt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  long long _t = clock64();
#endif
#pragma unroll 1
  for (int k = 0; k < nw; k++) {
    const bool half = is_half(k);
    wait_s(k);
    ATC_T(0);
    tc::fence_after_sync();
    // S row in two 64-key halves: only one half is in registers at a time
    // (s[128] pushes the kernel past 255 registers); the first half is re-read
    // after the max (S_w is not overwritten before this chunk's wg_sync).
    float s[KH];
    float mx;
    {  // 8 independent max chains, then a tree (max is exact in any order)
      float t[8];
      ld32_nowait(tmem + colS, s);
      ld32_nowait(tmem + colS + 32, s + 32);
      ld_wait(s, KH);
#pragma unroll
      for (int j = 0; j < 8; j++) t[j] = s[j];
#pragma unroll
      for (int i = 8; i < KH; i++) t[i & 7] = fmaxf(t[i & 7], s[i]);
      if (!half) {
        ld32_nowait(tmem + colS + 64, s);
        ld32_nowait(tmem + colS + 96, s + 32);
        ld_wait(s, KH);
#pragma unroll
        for (int i = 0; i < KH; i++) t[i & 7] = fmaxf(t[i & 7], s[i]);
      }
      mx = fmaxf(fmaxf(fmaxf(t[0], t[1]), fmaxf(t[2], t[3])), fmaxf(fmaxf(t[4], t[5]), fmaxf(t[6], t[7])));
    }
    ATC_T(1);
    const bool up = mx > m + thr;  // also true for the first chunk (m = -inf)
    if (__any_sync(0xffffffffu, up)) {
      const float n = up ? mx : m;
      const float alpha = ex2((m - n) * sl2);  // 0 on the first chunk, 1 where !up
      m = n;
      lsum *= alpha;
      if (k > 0) {
        wait_pv(k - 1);
        tc::fence_after_sync();
#pragma unroll 1
        for (int h = 0; h < 2; h++) {
          float ov[32];
          tc::ld32(tmem + colO + h * 32, ov);
#pragma unroll
          for (int i = 0; i < 32; i++) ov[i] *= alpha;
          st32(tmem + colO + h * 32, ov);
        }
      }
    }
    ATC_T(2);
    // P_w and stage (k-1) % 3 were last read by PV(k-1)
    if (k > 0) wait_pv(k - 1);
    ATC_T(3);
    const float nb = -m * sl2;
    const float2 sl2v = make_float2(sl2, sl2), nbv = make_float2(nb, nb);
    // 4 fp32 partial row sums as two packed pairs (shorter add chain)
    float2 ra = make_float2(0.f, 0.f), rb = make_float2(0.f, 0.f);
    // P_w row (this thread's TMEM lane): column i holds keys 2i (low half), 2i+1.
    // s holds keys [64, 128) of a full chunk (exp'd first), else keys [0, 64).
#pragma unroll 1
    for (int h = half ? 0 : 1; h >= 0; h--) {
      if (h == 0 && !half) {  // other TMEM columns than the P store just issued: no wait between
        ld32_nowait(tmem + colS, s);
        ld32_nowait(tmem + colS + 32, s + 32);
        ld_wait(s, KH);
      }
      uint32_t pk[32];
#pragma unroll
      for (int i = 0; i < 32; i++) {
        const float2 x = __ffma2_rn(make_float2(s[2 * i], s[2 * i + 1]), sl2v, nbv);
        const float2 p = emu_pair(i) ? ex2_poly2(x) : make_float2(ex2(x.x), ex2(x.y));
        if (i & 1)
          rb = __fadd2_rn(rb, p);
        else
          ra = __fadd2_rn(ra, p);
        pk[i] = pack2(p.x, p.y);
      }
      st32u_nowait(tmem + colP + 32 * h, pk);
    }
    st_wait();  // both P stores complete before the fence + wg_sync that hands P to the issuer
    lsum += (ra.x + rb.x) + (ra.y + rb.y);
    ATC_T(4);
    load(k + PF_W);  // into stage (k - 1) % 3
    cp_async_wait<PF_W - 1>();  // local chunk k + 1 landed
    ATC_T(5);
    tc::fence_before_sync();  // orders the ld of S(k) before S(k+1), the st of P(k) before PV(k)
    tc::fence_proxy_async();  // K/V cp.async -> async proxy
    wg_sync(w);
    ATC_T(6);
    if (issuer) {  // one issue point per chunk: S(k+1) first (the next wait), then PV(k)
      tc::fence_after_sync();
      if (k + 1 < nw) issue_s(k + 1);
      issue_pv(k, half);
    }
    ATC_T(7);
  }
#ifdef WFS_PROF
  if (blockIdx.x == 0 && wt == 0)
    for (int k = 0; k < 8; k++) g_atc_prof[w][k] += pt[k];
#endif
  if (nw > 0) wait_pv(nw - 1);  // tcgen05 ops complete in order: every PV of this WG is done
  cp_async_wait<0>();
  s_ml[w][row] = make_float2(m, lsum);
  tc::fence_before_sync();
  __syncthreads();
  tc::fence_after_sync();
  // merge: the thread of WG w writes columns [32w, 32w+32) of its row
  const int n1 = nc2 / 2;  // chunks of WG 1
  const float2 a = s_ml[0][row];
  tc::ld32(tmem + COL_O + w * 32, o);
  M = a.x;
  L = a.y;
  if (n1 > 0) {
    const float2 b = s_ml[1][row];
    float o1[32];
    tc::ld32(tmem + COL_O + DH + w * 32, o1);
    M = fmaxf(a.x, b.x);
    const float a0 = ex2((a.x - M) * sl2), a1 = ex2((b.x - M) * sl2);
    L = a.y * a0 + b.y * a1;
#pragma unroll
    for (int i = 0; i < 32; i++) o[i] = o[i] * a0 + o1[i] * a1;
  }
  tc::fence_before_sync();
}

// Old interface: writes O row (fp32, unnormalised) to o_out[R*64..] and (m, l)
// to ml_out[R*2..].
template <class QRow, class KV>
__device__ __forceinline__ void segment(QRow qrow, KV kv, int kv_stride, int nc, float sl2, char* smem,
                                        float* __restrict__ o_out, float* __restrict__ ml_out, uint32_t& gc) {
  float o[32], M, L;
  segment_regs(qrow, kv, kv_stride, nc, sl2, smem, o, M, L, gc);
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int w = warp / 4, row = (warp % 4) * 32 + lane;
  float4* op = reinterpret_cast<float4*>(o_out + (size_t)row * DH + w * 32);
#pragma unroll
  for (int j = 0; j < 8; j++) op[j] = make_float4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
  if (w == 0) *reinterpret_cast<float2*>(ml_out + row * 2) = make_float2(M, L);
}

}  // namespace atc
