// Causal and masked flash attention on the Metal-4 cooperative-tensor path,
// head_dim 256: the language models' full-attention prefill (16 query heads
// over 2 key heads on Qwen4-35B-A3B), with both products of every key block,
// S = Q K^T and O += P V, issued through `mpp::tensor_ops::matmul2d`.
// flash_t.metal is the bidirectional head_dim 128 kernel this one is modelled
// on and its header carries the facts both rest on: every tensor op at
// simdgroup scope, Q staged once as half, K and V read from the device as
// f16, P handed from the S op's destination to the O op's left input without
// a round trip through memory, the row statistics held in the S op's
// row-reduction layout and selected per element through a slot bitmask.
//
// Numerics. Scores, the running maximum, the denominator and O are f32. The
// softmax weights are rounded to half before they are summed and before the
// P V product reads them. The product still takes them as an f32 operand
// under relaxed precision, and what it does with one is not documented: that
// the denominator then matches the weights the numerator used is MEASURED,
// not guaranteed. Measured 2026-12-08, on 2d8529a with this kernel, over q,
// k, v and the selection captured from a 3851-token Qwen4-35B-A3B prefill at
// layers 3 and 39: relative L2 against an f64 host reference 2.1e-4 to
// 2.7e-4 with the weights unrounded, 7e-5 to 9e-5 rounded, and 2.6e-4 to
// 3.0e-4 for candle's steel kernel. llama.cpp's fa_tensor.metal rounds the
// same way. Non-relaxed precision on the P V
// product is not available in this form: with a cooperative left input it
// returns garbage on this SDK, and on Q K^T it changes nothing measurable.
//
// Range. Q is narrowed to half here and K and V were narrowed when they
// entered the cache, as on the steel path, which casts q to f16 itself: a
// component past 65504 becomes an infinity on either path and nothing checks
// for it.
//
// What differs here.
//
// Visibility. A query row sees a key column when all three hold: the column
// is inside the key range, it is not in the row's causal future, and the
// additive mask (when there is one) does not carry a set sign bit at
// (row, column). Nothing is added to a score: the mask is a visibility
// plane, +0.0 (or any positive value) visible and anything with the sign bit
// set hidden, and that includes -0.0, which an additive mask would treat as
// visible. The indexer writes +0.0 and negative infinity.
//
// V must be finite wherever a row group reads it, hidden keys included, as on
// the steel path: a hidden key inside a block the group runs has weight 0,
// and 0 times a non-finite V is not 0. Only a block no row of the group sees
// is never read. Causality is arithmetic: row i of the chunk sees the first
// `k_vis0 + i` keys, so the key loop of a row group stops at the last block
// any of its rows can see and only the blocks on the diagonal test elements.
// The mask is `[n_q, n_k]` (or `[batch, tile_q, n_k]`), f32 or f16, holding 0
// where a key is visible and negative infinity where it is not; only its sign
// byte is read, so the test is an integer one and does not depend on how this
// fast-math library treats an infinity. A key block that no row of the group
// can see is skipped before either product runs, which is what makes a
// selection that is sparse per query (the QSA indexer's) cheap here without
// gathering anything.
//
// A row that has seen no visible key yet keeps the running maximum at a
// sentinel far below any score and far above the masked value, so its masked
// elements weigh exactly 0 and its first visible block rescales the (zero)
// accumulators by exactly 0. The sentinel is -1e30, so a visible score must
// stay above it: the launcher bounds the scale so that no product of half
// operands can reach it. A row that sees no key at all (a mask that hides
// every key of a row) gets a zero output. The padding rows of a partial last
// group run on zero-filled queries under the last real row's mask and are
// clipped by the store.
//
// Head width. O is 16 x 256 per simdgroup, twice what one lane's 64-bit slot
// mask covers, so it is held as two 16 x 128 destination tensors and the P V
// product runs once per half against the matching half of V's columns. Both
// halves share one layout, so one slot mask serves them.
//
// Batches. With `tile_q < n_q` the query rows are tiles of `tile_q`, each
// attending over its own K, V and mask plane (`kv_stride_b`, `mask_stride_b`
// apart): the sparse-tile route's shape, where every tile carries the union of
// its queries' selected columns. `tile_q` is a multiple of a simdgroup's 16
// rows, and the batch is chosen per simdgroup, so a threadgroup may straddle
// two tiles and a simdgroup never does.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

// Pin the library math-mode axis (see flash_t.metal).
#pragma METAL fp math_mode(fast)

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

// Matches dispatch.rs's FlashTcArgs field for field.
typedef struct {
    int32_t n_q;          // query rows per head, the whole chunk
    int32_t n_k;          // key rows per head (per batch)
    int32_t gqa_factor;   // query heads per kv head
    float   scale_log2;   // softmax scale times log2(e)
    int32_t k_vis0;       // keys query row 0 sees; row i sees k_vis0 + i
    int32_t mask_esize;   // bytes per mask element (2 or 4), 0 for no mask
    int32_t tile_q;       // query rows per batch
    int32_t pad;
    int64_t q_stride_h;   // head strides, in elements
    int64_t k_stride_h;
    int64_t v_stride_h;
    int64_t o_stride_h;
    int64_t kv_stride_b;  // batch stride of K and of V, in elements
    int64_t mask_stride_b; // batch stride of the mask, in elements
} flash_tc_args;

constexpr constant int FLASH_TC_BD = 256;
constexpr constant int FLASH_TC_HALF = 128;
constexpr constant int FLASH_TC_NSG = 4;

// Stage the threadgroup's Q rows as half: 128 threads move 8 consecutive
// elements each per pass, rows past `valid` zero-filled.
template <int TILE_ROWS>
inline void stage_q_tile_256(threadgroup half * dst, device const float * src, int valid, ushort tiitg) {
    constexpr int PER_ROW = FLASH_TC_BD / 8;
    constexpr int CHUNKS = TILE_ROWS * PER_ROW;
    for (int c = tiitg; c < CHUNKS; c += 32 * FLASH_TC_NSG) {
        const int row = c / PER_ROW;
        const int col = (c % PER_ROW) * 8;
        threadgroup half4 * d = (threadgroup half4 *)(dst + row * FLASH_TC_BD + col);
        if (row < valid) {
            device const float4 * s = (device const float4 *)(src + row * FLASH_TC_BD + col);
            d[0] = half4(s[0]);
            d[1] = half4(s[1]);
        } else {
            d[0] = half4(0.0h);
            d[1] = half4(0.0h);
        }
    }
}

template <int ROWS, int BK>
kernel void flash_attn_tc(
        constant flash_tc_args & args [[buffer(0)]],
        device float * Q [[buffer(1)]],
        device half  * K [[buffer(2)]],
        device half  * V [[buffer(3)]],
        device float * O [[buffer(4)]],
        device const uchar * M [[buffer(5)]],
        threadgroup half * sQ [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BD = FLASH_TC_BD;
    constexpr int HD = FLASH_TC_HALF;
    constexpr int BQ = ROWS * FLASH_TC_NSG;
    constexpr int R_SLOTS = 2;
    static_assert(ROWS == 16, "the row-slot selects are written for 16-row tiles");
    static_assert(ROWS * BK / 32 <= 32, "s_slot is 32 bits wide, one per element of S");
    static_assert(ROWS * HD / 32 <= 64, "o_slot is 64 bits wide, one per element of an O half");

    const int h  = tgpig.y;
    const int qb = tgpig.x * BQ;
    const int q0 = qb + sgitg * ROWS;
    const int hk = h / args.gqa_factor;

    device float * q = Q + h  * args.q_stride_h;
    device float * o = O + h  * args.o_stride_h;

    stage_q_tile_256<BQ>(sQ, q + qb * BD, args.n_q - qb, tiitg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (q0 >= args.n_q) {
        return;
    }

    // Formed only for a simdgroup with real rows: a padding group's batch
    // index can lie past the last K and V plane.
    const int batch = q0 / args.tile_q;
    device half * k = K + hk * args.k_stride_h + batch * args.kv_stride_b;
    device half * v = V + hk * args.v_stride_h + batch * args.kv_stride_b;

    auto tQ = tensor(sQ, dextents<int32_t, 2>(BD, BQ));
    auto tK = tensor(k, dextents<int32_t, 2>(BD, args.n_k), array<int, 2>({1, BD}));
    auto tV = tensor(v, dextents<int32_t, 2>(BD, args.n_k), array<int, 2>({1, BD}));
    auto tO = tensor(o, dextents<int32_t, 2>(BD, args.n_q), array<int, 2>({1, BD}));

    // S = Q K^T: (ROWS x 256) x (BK x 256)^T -> ROWS x BK, fresh each block.
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            ROWS, BK, BD, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroup> mmS;
    // O += P V, one half of the head width: (ROWS x BK) x (BK x 128).
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            ROWS, HD, BK, false, false, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mmO;

    auto mQ = tQ.slice(0, sgitg * ROWS);

    auto S = mmS.template get_destination_cooperative_tensor<decltype(mQ), decltype(tK), float>();
    auto m_run = mmS.template get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(tK), float>();
    auto l_run = mmS.template get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(tK), float>();
    auto r_new = mmS.template get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(tK), float>();
    auto alpha = mmS.template get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(tK), float>();

    using P_t = decltype(mmO.template get_left_input_cooperative_tensor<float, half, float>(S));
    auto Olo = mmO.template get_destination_cooperative_tensor<P_t, decltype(tV), float>();
    auto Ohi = mmO.template get_destination_cooperative_tensor<P_t, decltype(tV), float>();

    // A device that lays the tiles out otherwise poisons its output rather
    // than computing a wrong one.
    if (alpha.get_capacity() != R_SLOTS || S.get_capacity() > 32 || Olo.get_capacity() > 64) {
        FOR_UNROLL (uint16_t i = 0; i < Olo.get_capacity(); ++i) {
            Olo[i] = as_type<float>(0x7fc00000u);
            Ohi[i] = as_type<float>(0x7fc00000u);
        }
        Olo.store(tO.slice(0, q0));
        Ohi.store(tO.slice(HD, q0));
        return;
    }

    uint32_t s_slot = 0;
    FOR_UNROLL (uint16_t i = 0; i < S.get_capacity(); ++i) {
        const uint32_t slot = uint32_t(alpha.map_iterator(S.begin() + i) - alpha.begin());
        s_slot |= (slot & 1u) << i;
    }
    uint64_t o_slot = 0;
    FOR_UNROLL (uint16_t i = 0; i < Olo.get_capacity(); ++i) {
        const uint64_t slot = uint64_t(alpha.map_iterator(Olo.begin() + i) - alpha.begin());
        o_slot |= (slot & 1u) << i;
    }
    const uint32_t s_all = S.get_capacity() >= 32 ? 0xffffffffu : ((1u << S.get_capacity()) - 1u);

    // The running maximum of a row that has seen nothing: below any score a
    // finite q and k can produce, and far enough above the masked value that
    // exp2 of their difference is exactly 0.
    const float lowest = numeric_limits<float>::lowest();
    const float unseen = -1.0e30f;
    FOR_UNROLL (uint16_t i = 0; i < R_SLOTS; ++i) {
        m_run[i] = unseen;
        l_run[i] = 0.0f;
    }
    FOR_UNROLL (uint16_t i = 0; i < Olo.get_capacity(); ++i) {
        Olo[i] = 0.0f;
        Ohi[i] = 0.0f;
    }

    const float c = args.scale_log2;
    // Keys the group's first row sees, and the last key any of its rows sees.
    const int vis0 = args.k_vis0 + q0;
    const int k_end = min(args.n_k, vis0 + ROWS - 1);
    const int nk = (k_end + BK - 1) / BK;

    const bool has_mask = args.mask_esize != 0;
    const int esz = args.mask_esize;
    const int mask_row0 = q0 - batch * args.tile_q;
    const int mask_rows = min(args.tile_q, args.n_q - batch * args.tile_q);
    // The sign byte of the batch's first element.
    device const uchar * mb = has_mask ? M + (batch * args.mask_stride_b) * esz + (esz - 1) : M;

    for (int kb = 0; kb < nk; ++kb) {
        const int k0 = kb * BK;

        // One bit per element of S the row cannot see. Only a block on the
        // causal diagonal, past the key range, or under a mask has any.
        uint32_t dead = 0;
        const bool edge = (k0 + BK > args.n_k) || (k0 + BK > vis0);
        if (edge || has_mask) {
            FOR_UNROLL (uint16_t i = 0; i < S.get_capacity(); ++i) {
                auto idx = S.get_multidimensional_index(i);
                const int col = k0 + idx[0];
                const int row = idx[1];
                bool d = (col >= args.n_k) || (col >= vis0 + row);
                if (has_mask) {
                    const int mr = min(mask_row0 + row, mask_rows - 1);
                    const int mc = min(col, args.n_k - 1);
                    const long at = (long(mr) * args.n_k + mc) * esz;
                    d = d || ((mb[at] & 0x80) != 0);
                }
                dead |= (d ? 1u : 0u) << i;
            }
            if (!simd_any(dead != s_all)) {
                continue;
            }
        }

        auto mK = tK.slice(0, k0);
        mmS.run(mQ, mK, S);

        // Into log2 units first, so the masked value below is written on an
        // already-scaled score (see flash_t.metal).
        FOR_UNROLL (uint16_t i = 0; i < S.get_capacity(); ++i) {
            S[i] = ((dead >> i) & 1u) ? lowest : S[i] * c;
        }

        mpp::tensor_ops::reduce_rows(S, r_new, mpp::tensor_ops::reduction_operation::max, lowest);
        FOR_UNROLL (uint16_t i = 0; i < R_SLOTS; ++i) {
            const float m_new = max(r_new[i], m_run[i]);
            alpha[i] = exp2(m_run[i] - m_new);
            m_run[i] = m_new;
        }
        const float m0 = m_run[0];
        const float m1 = m_run[1];

        // P = exp2(S - m) in place, rounded to half: the sum below and the
        // P V product then read the same values.
        FOR_UNROLL (uint16_t i = 0; i < S.get_capacity(); ++i) {
            const float m = ((s_slot >> i) & 1u) ? m1 : m0;
            S[i] = float(half(exp2(S[i] - m)));
        }

        mpp::tensor_ops::reduce_rows(S, r_new, mpp::tensor_ops::reduction_operation::sum, 0.0f);
        FOR_UNROLL (uint16_t i = 0; i < R_SLOTS; ++i) {
            l_run[i] = l_run[i] * alpha[i] + r_new[i];
        }

        const float a0 = alpha[0];
        const float a1 = alpha[1];
        if (simd_any(a0 != 1.0f || a1 != 1.0f)) {
            FOR_UNROLL (uint16_t i = 0; i < Olo.get_capacity(); ++i) {
                const float a = ((o_slot >> i) & 1u) ? a1 : a0;
                Olo[i] *= a;
                Ohi[i] *= a;
            }
        }

        auto P = mmO.template get_left_input_cooperative_tensor<float, half, float>(S);
        auto mVlo = tV.slice(0, k0);
        auto mVhi = tV.slice(HD, k0);
        mmO.run(P, mVlo, Olo);
        mmO.run(P, mVhi, Ohi);
    }

    // A row that saw no key has a zero denominator and a zero accumulator;
    // its output is zero.
    // Its zero is written through an integer mask and not as a product: a
    // non-finite V under one of its zero weights has put a NaN in the
    // accumulator, and this fast-math library may fold a select on that.
    const bool live0 = l_run[0] > 0.0f;
    const bool live1 = l_run[1] > 0.0f;
    const float r0 = live0 ? 1.0f / l_run[0] : 0.0f;
    const float r1 = live1 ? 1.0f / l_run[1] : 0.0f;
    const uint keep0 = live0 ? 0xffffffffu : 0u;
    const uint keep1 = live1 ? 0xffffffffu : 0u;
    FOR_UNROLL (uint16_t i = 0; i < Olo.get_capacity(); ++i) {
        const bool hi = ((o_slot >> i) & 1u) != 0;
        const float r = hi ? r1 : r0;
        const uint keep = hi ? keep1 : keep0;
        Olo[i] = as_type<float>(as_type<uint>(float(Olo[i]) * r) & keep);
        Ohi[i] = as_type<float>(as_type<uint>(float(Ohi[i]) * r) & keep);
    }

    Olo.store(tO.slice(0, q0));
    Ohi.store(tO.slice(HD, q0));
}

typedef decltype(flash_attn_tc<16, 32>) flash_attn_tc_fn;

template [[host_name("kernel_flash_attn_tc_k32")]] kernel flash_attn_tc_fn flash_attn_tc<16, 32>;
template [[host_name("kernel_flash_attn_tc_k64")]] kernel flash_attn_tc_fn flash_attn_tc<16, 64>;
