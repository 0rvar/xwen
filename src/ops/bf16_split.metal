// Metal-4 cooperative-tensor bf16-weight x f32-activation prefill gemm with
// the activation carried at f32 precision: bf16_t.metal's geometry, with the
// activation tile staged to threadgroup memory as TWO half tiles instead of
// being read from device as f32.
//
// Why it exists. `matmul2d` under reduced precision consumes an f32 operand
// at less than f16 precision, which is where bf16_t.metal's ~3.6e-4 relative
// error comes from (the weight tile is not the cause: bf16 narrows to half
// exactly in f16's normal range). Two half operands are consumed exactly and
// accumulate in f32. So each activation x is split as
//
//     hi = half(x)            lo = half(x - float(hi))
//
// and the kernel accumulates hi*w and lo*w into the same destination. The
// subtraction is exact in f32, hi carries 11 significant bits and lo the next
// 11, so x is represented to 2^-22 of its magnitude, or to half's smallest
// subnormal step (6e-8) for an element below 0.125, and an element below
// 3e-8 is dropped. Measured against an f64 host reference on the
// hyper-connection inputs of a real 3851-token prefill of Qwen4-35B-A3B,
// 2026-12-08, ten planes, with the accumulation order below: relative L2
// 5.8e-7 to 1.1e-6 on the [256, 8192] projection and 1.9e-7 to 2.4e-7 on the
// [8192, 256] one, where candle's f32 gemm reads 8.2e-7 to 1.5e-6 and 2.5e-7
// to 3.2e-7 on the same planes, and the one-term bf16_t.metal 3.5e-4 to
// 4.1e-4.
//
// What half's floor costs there, as the exact product over the values the
// kernel can represent against the exact product: 2.9e-8 to 5.2e-8 in all,
// 1.7e-10 to 1.1e-8 of it the weight tile. 4e-4 to 2e-3 of those weights are
// in half's subnormal range and at most 1.4e-6 of them flush to zero; 5% to
// 72% of the activations have a subnormal low term and up to 2.7% of one
// plane's are dropped whole. It is a twentieth of the figures above, and it
// is a property of those planes: a plane made mostly of weights under 6e-5
// would lose far more, which is why the caller bounds it.
//
// Contract, the CALLER's to establish because the kernel cannot report any of
// it: every weight inside f16's range (65504), every activation inside it
// too, and a weight plane that loses little to half's subnormal range. An
// activation past the range stages as infinity. Weights in f16's subnormal
// range round or flush as they do in bf16_t.metal.
//
// The reduced-precision flag stays set: with two half operands it changes no
// bit of the result (measured on the same inputs) and it is the descriptor
// every other tensor kernel here compiles.
//
// Own library, compiled lazily on first dispatch, so a compile problem here
// cannot reach the drafter's bf16_t.metal or the Metal-4-free bf16.metal.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

// Pinned for the reason bf16_t.metal pins it.
#pragma METAL fp math_mode(fast)

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

// Byte-for-byte bf16_t.metal's mm_args (dispatch.rs's MmArgs).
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

// A(M,K) bf16 x B(K,N) f32 -> C(M,N) f32. Grid: (ceil(ne1/128), ceil(ne0/64),
// 1); 128 threads (4 simdgroups); 20480 B of threadgroup memory: the half
// weight tile (64 x 32, 4096 B) and the two half activation tiles (128 x 32,
// 8192 B each). K % 32 == 0 and a single matrix are host-asserted.
kernel void kernel_mul_mm_bf16_f32_split(
        constant mm_args   & args [[buffer(0)]],
        device const char * src0  [[buffer(1)]],
        device const char * src1  [[buffer(2)]],
        device       char * dst   [[buffer(3)]],
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    constexpr int NR0 = 64;   // out rows per tile
    constexpr int NR1 = 128;  // tokens per tile, one per thread
    constexpr int NK  = 32;   // K step

    constexpr int NK_CHUNK = 16;
    constexpr int NCHUNK   = NK / NK_CHUNK;
    constexpr int A_WORK_ITEMS = NR0 * NCHUNK;
    constexpr int NUM_THREADS  = 128;

    const int ra = tgpig.y * NR0;
    const int rb = tgpig.x * NR1;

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

    // Activation first, weight second: bf16_t.metal's operand order.
    auto cT = mm.get_destination_cooperative_tensor<decltype(tHi), decltype(tA), float>();

    // hc_up_mix.metal holds a copy of this loop, held equal by a unit test:
    // change both.
    // hc_up_mix copy begin: bf16_split
    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        // The weight tile, bf16 narrowed to half, as bf16_t.metal stages it.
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

        // The activation tile: this thread's token, 32 K values, split in two.
        // A token past the end stages zeros, which is what the device tensor's
        // extent gives bf16_t.metal.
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
        // The two orders agree to about 1e-7 of the result and are equally
        // close to an exact product.
        mm.run(mHi, mA, cT);
        mm.run(mLo, mA, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // hc_up_mix copy end

    device float * dstD = (device float *)dst;
    auto tD = tensor(dstD, dextents<int32_t, 2>(M, N), array<int, 2>({1, M}));
    cT.store(tD.slice(ra, rb));
}
