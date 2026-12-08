// The hyper-connection up projection and the mix-and-collapse that reads it,
// as one dispatch: the prefill gemm of `up` [hc_count * hidden, low_rank]
// against the bottleneck activation, with kernel_hc_mix (hc.metal) run on the
// result while it is still in the gemm's destination registers.
//
//     mixed[t, j] = mean_s sigmoid(up_out[t, s*hidden + j]) * normed[t, s*hidden + j]
//
// The separate pair writes `up_out`, [tokens, hc_count * hidden] f32, to device
// memory and reads it straight back, 2 x 126 MB per gate at 3851 tokens of
// Qwen4-35B-A3B, and both launches are bandwidth-bound. Here it is never
// written: one threadgroup owns a 64-column x 128-token tile of the OUTPUT,
// runs the gemm for that tile once per stream (the same 64 x 128 tile of
// `up_out` the separate gemm computes, at rows s*hidden + col), and after each
// stream folds the tile into a per-thread accumulator.
//
// BIT IDENTITY with the pair it replaces, which is the contract:
//   - each stream's tile is the separate kernel's tile: the same staging, the
//     same matmul2d descriptor and operand order, the same K walk, into a
//     destination zeroed first. Two kernels, one per weight form:
//       kernel_hc_up_mix_q8_0   dense_mm.metal's kernel_mul_mm_q8_0_f32_t
//       kernel_hc_up_mix_bf16   bf16_split.metal's kernel_mul_mm_bf16_f32_split
//   - the fold is kernel_hc_mix's statement, in its stream order, from a zero
//     accumulator: one fused multiply-add per term, written out as it is
//     there, with contraction and reassociation off. The final scale is its
//     multiply by 1/hc_count. The tests hold the result to the pair's bits
//     (src/ops/hc.rs, up_mix_matches_the_gemm_and_the_mix_bitwise).
//   - the two K loops are copies, not shared code. Each sits between
//     `hc_up_mix copy` markers here and in its original, and a unit test
//     holds the marked text equal (the_up_mix_k_loops_are_their_originals).
//
// Requirements, host-asserted: hidden a multiple of 64 (so a tile never
// straddles two streams), K a multiple of 32, one matrix, hc_count >= 1.
//
// Own library, compiled lazily on first dispatch, so a compile problem here
// reaches neither gemm it was copied from; the caller asks first and keeps the
// separate pair when a pipeline is missing.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

// Pinned for the reason dense_mm.metal pins it.
#pragma METAL fp math_mode(fast)

#define QK8_0 32

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

// dense_mm.metal's block and dequant, verbatim.
typedef struct {
    half   d;          // delta
    int8_t qs[QK8_0];  // quants
} block_q8_0;

template <typename type4x4>
void dequantize_q8_0(device const block_q8_0 *xb, short il, thread type4x4 & reg) {
    device const int8_t * qs = ((device const int8_t *)xb->qs);
    const float d = xb->d;

    float4x4 reg_f;

    for (int i = 0; i < 16; i++) {
        reg_f[i/4][i%4] = (qs[i + 16*il] * d);
    }

    reg = (type4x4) reg_f;
}

// Byte-for-byte the gemms' mm_args (dispatch.rs's MmArgs). ne0 is the up
// projection's row count, hc_count * hidden.
typedef struct {
    int32_t  ne00;
    int32_t  ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int16_t  r2;
    int16_t  r3;
} mm_args;

// Matches dispatch.rs HcUpMixArgs (#[repr(C)]).
typedef struct {
    int32_t hc_count;
    int32_t hidden;
    float   inv_hc; // 1 / hc_count, kernel_hc_mix's multiplier
    int32_t pad;
} hc_up_mix_args;

// Elements of a 64 x 128 destination one of the 128 threads holds. The host
// asks kernel_hc_up_mix_capacity_* for the real figure before the first
// launch and keeps the separate gemm and mix on a device that reports more.
#define HC_UP_MIX_CAP 64

// One stream's tile, still in the destination registers, folded into the
// accumulator: kernel_hc_mix's `acc = fma(sigmoid(u), normed, acc)`, for the
// elements this thread holds, under its pragmas. An element outside the token
// range holds a zero the gemm padded in and has no normed value to read.
#define HC_UP_MIX_FOLD(cT, acc, normed, s)                                              \
    FOR_UNROLL (uint16_t i = 0; i < HC_UP_MIX_CAP; ++i) {                               \
        if (i < cT.get_capacity() && cT.is_valid_element(i)) {                          \
            const auto idx = cT.get_multidimensional_index(i);                          \
            const int tok = rb + (int) idx[1];                                          \
            if (tok < N) {                                                              \
                _Pragma("clang fp contract(off)")                                       \
                _Pragma("clang fp reassociate(off)")                                    \
                const size_t at = (size_t) tok * (size_t) M                             \
                    + (size_t) (s) * (size_t) mix.hidden + (size_t) (col + (int) idx[0]); \
                const float u = cT[i];                                                  \
                acc[i] = fma(1.0f / (1.0f + exp(-u)), normed[at], acc[i]);              \
            }                                                                           \
        }                                                                               \
    }

// The accumulator scaled as kernel_hc_mix scales it, back into the destination
// registers and out to the [hidden, tokens] output tile.
#define HC_UP_MIX_STORE(cT, acc, dst)                                                   \
    FOR_UNROLL (uint16_t i = 0; i < HC_UP_MIX_CAP; ++i) {                               \
        if (i < cT.get_capacity()) {                                                    \
            cT[i] = acc[i] * mix.inv_hc;                                                \
        }                                                                               \
    }                                                                                   \
    {                                                                                   \
        device float * dstD = (device float *) (dst);                                   \
        auto tD = tensor(dstD, dextents<int32_t, 2>(mix.hidden, N),                     \
                         array<int, 2>({1, mix.hidden}));                               \
        cT.store(tD.slice(col, rb));                                                    \
    }

// A layout this kernel was not written for poisons the tile instead of
// computing a wrong one.
#define HC_UP_MIX_GUARD(cT, dst)                                                        \
    if (cT.get_capacity() > HC_UP_MIX_CAP) {                                            \
        FOR_UNROLL (uint16_t i = 0; i < cT.get_capacity(); ++i) {                       \
            cT[i] = as_type<float>(0x7fc00000u);                                        \
        }                                                                               \
        device float * dstP = (device float *) (dst);                                   \
        auto tP = tensor(dstP, dextents<int32_t, 2>(mix.hidden, N),                     \
                         array<int, 2>({1, mix.hidden}));                               \
        cT.store(tP.slice(col, rb));                                                    \
        return;                                                                         \
    }

// Q8_0 weight. Grid: (ceil(tokens/128), hidden/64, 1); 128 threads; 4096 B of
// threadgroup memory (the half weight tile).
kernel void kernel_hc_up_mix_q8_0(
        constant mm_args        & args   [[buffer(0)]],
        device const char       * src0   [[buffer(1)]],
        device const char       * src1   [[buffer(2)]],
        device       char       * dst    [[buffer(3)]],
        device const float      * normed [[buffer(4)]],
        constant hc_up_mix_args & mix    [[buffer(5)]],
        threadgroup  char       * shmem  [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    constexpr int NR0 = 64;
    constexpr int NR1 = 128;
    constexpr int NK  = 32;

    constexpr int NK_CHUNK = 16;
    constexpr int NCHUNK   = NK / NK_CHUNK;
    constexpr int A_WORK_ITEMS = NR0 * NCHUNK;
    constexpr int NUM_THREADS  = 128;

    constexpr short nl = 2;
    constexpr int QK = NK_CHUNK * nl;

    const int col = tgpig.y * NR0;  // first output column of this tile
    const int rb  = tgpig.x * NR1;  // first token of this tile

    threadgroup half * sa = (threadgroup half *)(shmem);
    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NR0));

    device float * ptrB = (device float *)(src1);
    const int strideB = args.nb11 / sizeof(float);
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, strideB}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NR1, NR0, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    HC_UP_MIX_GUARD(cT, dst)

    float acc[HC_UP_MIX_CAP];
    FOR_UNROLL (uint16_t i = 0; i < HC_UP_MIX_CAP; ++i) {
        acc[i] = 0.0f;
    }

    for (int s = 0; s < mix.hc_count; ++s) {
        const int ra = s * mix.hidden + col;  // first row of `up` for this stream

        FOR_UNROLL (uint16_t i = 0; i < HC_UP_MIX_CAP; ++i) {
            if (i < cT.get_capacity()) {
                cT[i] = 0.0f;
            }
        }

        // hc_up_mix copy begin: dense_mm q8_0
        for (int loop_k = 0; loop_k < K; loop_k += NK) {
            for (int work = tiitg; work < A_WORK_ITEMS; work += NUM_THREADS) {
                const int   row     = work / NCHUNK;
                const int   k_chunk = work % NCHUNK;
                const int   k_pos   = loop_k + k_chunk * NK_CHUNK;
                const short k_base  = k_chunk * NK_CHUNK;

                if (ra + row < M) {
                    device const block_q8_0 * xb =
                        (device const block_q8_0 *)(src0 + args.nb01 * (ra + row)) + k_pos / QK;

                    half4x4 temp_a;
                    dequantize_q8_0(xb, (short)((k_pos / NK_CHUNK) % nl), temp_a);

                    FOR_UNROLL (short i = 0; i < 16; i++) {
                        sa[row * NK + (k_base + i)] = temp_a[i/4][i%4];
                    }
                } else {
                    FOR_UNROLL (short i = 0; i < 16; i++) {
                        sa[row * NK + (k_base + i)] = (half)0;
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto mA = tA.slice(0, 0);
            auto mB = tB.slice(loop_k, rb);

            mm.run(mB, mA, cT);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // hc_up_mix copy end

        HC_UP_MIX_FOLD(cT, acc, normed, s)
    }

    HC_UP_MIX_STORE(cT, acc, dst)
}

// BF16 weight, activation staged as two half tiles. Grid as above; 20480 B of
// threadgroup memory (the half weight tile and the two activation tiles).
kernel void kernel_hc_up_mix_bf16(
        constant mm_args        & args   [[buffer(0)]],
        device const char       * src0   [[buffer(1)]],
        device const char       * src1   [[buffer(2)]],
        device       char       * dst    [[buffer(3)]],
        device const float      * normed [[buffer(4)]],
        constant hc_up_mix_args & mix    [[buffer(5)]],
        threadgroup  char       * shmem  [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    constexpr int NR0 = 64;
    constexpr int NR1 = 128;
    constexpr int NK  = 32;

    constexpr int NK_CHUNK = 16;
    constexpr int NCHUNK   = NK / NK_CHUNK;
    constexpr int A_WORK_ITEMS = NR0 * NCHUNK;
    constexpr int NUM_THREADS  = 128;

    const int col = tgpig.y * NR0;
    const int rb  = tgpig.x * NR1;

    threadgroup half * sa  = (threadgroup half *)(shmem);
    threadgroup half * shi = (threadgroup half *)(shmem + 4096);
    threadgroup half * slo = (threadgroup half *)(shmem + 4096 + 8192);

    auto tA  = tensor(sa,  dextents<int32_t, 2>(NK, NR0));
    auto tHi = tensor(shi, dextents<int32_t, 2>(NK, NR1));
    auto tLo = tensor(slo, dextents<int32_t, 2>(NK, NR1));

    device const float * ptrB = (device const float *)(src1);
    const int strideB = args.nb11 / sizeof(float);

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NR1, NR0, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tHi), decltype(tA), float>();
    HC_UP_MIX_GUARD(cT, dst)

    float acc[HC_UP_MIX_CAP];
    FOR_UNROLL (uint16_t i = 0; i < HC_UP_MIX_CAP; ++i) {
        acc[i] = 0.0f;
    }

    for (int s = 0; s < mix.hc_count; ++s) {
        const int ra = s * mix.hidden + col;

        FOR_UNROLL (uint16_t i = 0; i < HC_UP_MIX_CAP; ++i) {
            if (i < cT.get_capacity()) {
                cT[i] = 0.0f;
            }
        }

        // hc_up_mix copy begin: bf16_split
        for (int loop_k = 0; loop_k < K; loop_k += NK) {
            for (int work = tiitg; work < A_WORK_ITEMS; work += NUM_THREADS) {
                const int   row     = work / NCHUNK;
                const int   k_chunk = work % NCHUNK;
                const int   k_pos   = loop_k + k_chunk * NK_CHUNK;
                const short k_base  = k_chunk * NK_CHUNK;

                if (ra + row < M) {
                    device const bfloat4 * row_ptr =
                        (device const bfloat4 *)(src0 + args.nb01 * (ra + row));

                    FOR_UNROLL (short j = 0; j < 4; j++) {
                        const half4 v = half4(float4(row_ptr[k_pos / 4 + j]));
                        FOR_UNROLL (short e = 0; e < 4; e++) {
                            sa[row * NK + (k_base + 4*j + e)] = v[e];
                        }
                    }
                } else {
                    FOR_UNROLL (short i = 0; i < 16; i++) {
                        sa[row * NK + (k_base + i)] = (half)0;
                    }
                }
            }

            {
                const int tok = rb + tiitg;
                if (tok < N) {
                    device const float4 * xp =
                        (device const float4 *)(ptrB + (size_t)tok * strideB + loop_k);
                    FOR_UNROLL (short j = 0; j < 8; j++) {
                        const float4 x  = xp[j];
                        const half4  hi = half4(x);
                        const half4  lo = half4(x - float4(hi));
                        FOR_UNROLL (short e = 0; e < 4; e++) {
                            shi[tiitg * NK + 4*j + e] = hi[e];
                            slo[tiitg * NK + 4*j + e] = lo[e];
                        }
                    }
                } else {
                    FOR_UNROLL (short i = 0; i < 32; i++) {
                        shi[tiitg * NK + i] = (half)0;
                        slo[tiitg * NK + i] = (half)0;
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto mA  = tA.slice(0, 0);
            auto mHi = tHi.slice(0, 0);
            auto mLo = tLo.slice(0, 0);
            mm.run(mHi, mA, cT);
            mm.run(mLo, mA, cT);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // hc_up_mix copy end

        HC_UP_MIX_FOLD(cT, acc, normed, s)
    }

    HC_UP_MIX_STORE(cT, acc, dst)
}

// The per-thread element count of each kernel's destination, for the host's
// admission check: thread 0 writes `get_capacity()` of a destination built
// from the same operand types and descriptor. Nothing is multiplied; `b` is
// bound only so the Q8_0 kernel's device operand has a pointer to wrap.
kernel void kernel_hc_up_mix_capacity_q8_0(
        device float * out [[buffer(0)]],
        device float * b   [[buffer(1)]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    constexpr int NR1 = 128;
    constexpr int NK  = 32;
    threadgroup half sa[NK * NR0];
    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor(b, dextents<int32_t, 2>(NK, NR1), array<int, 2>({1, NK}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NR1, NR0, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    if (tiitg == 0) {
        out[0] = (float) cT.get_capacity();
    }
}

kernel void kernel_hc_up_mix_capacity_bf16(
        device float * out [[buffer(0)]],
        device float * b   [[buffer(1)]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    (void) b;
    constexpr int NR0 = 64;
    constexpr int NR1 = 128;
    constexpr int NK  = 32;
    threadgroup half sa[NK * NR0];
    threadgroup half shi[NK * NR1];
    auto tA  = tensor(sa,  dextents<int32_t, 2>(NK, NR0));
    auto tHi = tensor(shi, dextents<int32_t, 2>(NK, NR1));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NR1, NR0, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tHi), decltype(tA), float>();
    if (tiitg == 0) {
        out[0] = (float) cT.get_capacity();
    }
}
