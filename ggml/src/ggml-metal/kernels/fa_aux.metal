#include "common.h"
#include "dequantize.h"

// dequantize a quantized KV cache tensor to contiguous F16 before running the F16 flash attention kernels
// - one thread per block; dispatched separately for K and V
// - ref: https://github.com/ggml-org/llama.cpp/pull/27390
template <
    typename block_t,
    short QK,
    void (*deq_t4x4)(device const block_t *, short, thread float4x4 &)>
kernel void kernel_flash_attn_ext_kv_f16(
        constant ggml_metal_kargs_flash_attn_ext_kv_f16 & args,
        device const char * x,
        device       half * x_dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint) args.nblocks) {
        return;
    }

    const uint nb = args.ne0/QK;
    const uint i0 = gid%nb;
    uint ib       = gid/nb;
    const uint i1 = ib%args.ne1;
    ib /= args.ne1;
    const uint i2 = ib%args.ne2;
    const uint i3 = ib/args.ne2;

    const uint64_t offs = i0*args.nb0 + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;

    device const block_t * src = (device const block_t *) (x + offs);
    device half4 * dst = (device half4 *) x_dst + (QK/4)*gid;

    for (short i = 0; i < QK/16; ++i) {
        float4x4 reg;
        deq_t4x4(src, i, reg);
        dst[4*i + 0] = (half4) reg[0];
        dst[4*i + 1] = (half4) reg[1];
        dst[4*i + 2] = (half4) reg[2];
        dst[4*i + 3] = (half4) reg[3];
    }
}

typedef decltype(kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>) kernel_flash_attn_ext_kv_f16_t;

template [[host_name("kernel_flash_attn_ext_kv_q4_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_0, 32, dequantize_q4_0>;
template [[host_name("kernel_flash_attn_ext_kv_q4_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_1, 32, dequantize_q4_1>;
template [[host_name("kernel_flash_attn_ext_kv_q5_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_0, 32, dequantize_q5_0>;
template [[host_name("kernel_flash_attn_ext_kv_q5_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_1, 32, dequantize_q5_1>;
template [[host_name("kernel_flash_attn_ext_kv_q8_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>;

// gather the K/V cache rows referenced by the kv_rows lists into contiguous buffers
// - one threadgroup per (row, stream); the attention is then run as a standard dense op over the
//   gathered rows, which avoids the per-tile K/V gather in the main kernels
// - negative rows are padding: filled with zeros, their mask entries are -INF so they contribute nothing
// - T is the K/V cache type, or F16 for the dequantized scratch
template <typename T>
kernel void kernel_flash_attn_ext_rows(
        constant ggml_metal_kargs_flash_attn_ext_rows & args,
        device const char * k_src,
        device const char * v_src,
        device const int  * rows,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const int64_t i1 = tgpig[0]; // row index
    const int64_t i3 = tgpig[1]; // stream

    const int64_t row = rows[i1 + i3*args.ne11];

    // gathered layout: [DK, n_rows, n_head_kv, n_streams] and [DV, n_rows, n_head_kv, n_streams]
    device T4 * k_dst = (device T4 *) (dst + i3*args.ne_12_2*args.ne11*args.ne10*sizeof(T));
    device T4 * v_dst = (device T4 *) (dst + args.v_off + i3*args.ne_12_2*args.ne11*args.ne20*sizeof(T));

    // note: the K/V cache is shared by all streams (ne13 = ne23 = 1), the row list selects the rows
    // each thread copies up to 4 T4 values (32 bytes) to keep the memory transactions large

    // K: all heads of this row
    {
        const int64_t per_head = args.ne10/4;

        for (int64_t i2 = 0; i2 < args.ne_12_2; ++i2) {
            for (int64_t i0 = 4*tiitg; i0 < per_head; i0 += 4*ntg.x) {
                const int n = (int) min((int64_t) 4, per_head - i0);

                device T4 * dst4 = k_dst + (i2*args.ne11 + i1)*per_head + i0;

                if (row >= 0) {
                    device const T4 * src4 = (device const T4 *) (k_src + row*args.nb11 + i2*args.nb12) + i0;
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = src4[j];
                    }
                } else {
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        }
    }

    // V: all heads of this row
    {
        const int64_t per_head = args.ne20/4;

        for (int64_t i2 = 0; i2 < args.ne_12_2; ++i2) {
            for (int64_t i0 = 4*tiitg; i0 < per_head; i0 += 4*ntg.x) {
                const int n = (int) min((int64_t) 4, per_head - i0);

                device T4 * dst4 = v_dst + (i2*args.ne11 + i1)*per_head + i0;

                if (row >= 0) {
                    device const T4 * src4 = (device const T4 *) (v_src + row*args.nb21 + i2*args.nb22) + i0;
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = src4[j];
                    }
                } else {
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_flash_attn_ext_rows<half>) kernel_flash_attn_ext_rows_t;

template [[host_name("kernel_flash_attn_ext_rows_f16")]]  kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_rows_bf16")]] kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<bfloat>;
#endif
template [[host_name("kernel_flash_attn_ext_rows_f8_e4m3")]] kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<uint8_t>;

constant bool FC_flash_attn_ext_pad_has_mask [[function_constant(FC_FLASH_ATTN_EXT_PAD + 0)]];
constant bool FC_flash_attn_ext_pad_has_rows [[function_constant(FC_FLASH_ATTN_EXT_PAD + 1)]];

constant int32_t FC_flash_attn_ext_pad_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_PAD + 25)]];

// pad the last chunk of C elements of k and v into a an extra pad buffer
// - with kv_rows, the rows of the last chunk are gathered through the row list (the K/V cache is shared by all streams)
kernel void kernel_flash_attn_ext_pad(
        constant ggml_metal_kargs_flash_attn_ext_pad & args,
        device const char * k,
        device const char * v,
        device const char * mask,
        device       char * dst,
        device const int  * rows,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t C = FC_flash_attn_ext_pad_ncpsg;

    device char * k_pad    = dst;
    device char * v_pad    = k_pad + args.nb11*C*args.ne_12_2*args.ne_12_3;
    device char * mask_pad = v_pad + args.nb21*C*args.ne_12_2*args.ne_12_3;

    const int32_t icp = args.ne11 % C;
    const int32_t ic0 = args.ne11 - icp;

    const int32_t i1 = tgpig[0];
    const int32_t i2 = tgpig[1];
    const int32_t i3 = tgpig[2];

    if (i2 < args.ne_12_2 && i3 < args.ne_12_3) {
        device char * k_dst = k_pad + args.nb11*i1 + args.nb11*C*i2 + args.nb11*C*args.ne_12_2*i3;
        device char * v_dst = v_pad + args.nb21*i1 + args.nb21*C*i2 + args.nb21*C*args.ne_12_2*i3;

        // the row list of this stream selects the K/V cache rows of the last chunk
        // note: the cache rows can span all K/V heads, so only the per-head bytes are copied
        const int64_t ic  = ic0 + i1;
        const int64_t row = FC_flash_attn_ext_pad_has_rows && ic < args.ne11 ? rows[ic + (int64_t) i3*args.ne11] : -1;

        const bool pad = FC_flash_attn_ext_pad_has_rows ? row < 0 : i1 >= icp;

        const uint64_t nb_k = FC_flash_attn_ext_pad_has_rows && args.nb12 < args.nb11 ? args.nb12 : args.nb11;
        const uint64_t nb_v = FC_flash_attn_ext_pad_has_rows && args.nb22 < args.nb21 ? args.nb22 : args.nb21;

        if (pad) {
            // here it is not important the exact value that will be used as we rely on masking out the scores in the attention
            for (uint64_t i = tiitg; i < nb_k; i += ntg.x) {
                k_dst[i] = 0;
            }
            for (uint64_t i = tiitg; i < nb_v; i += ntg.x) {
                v_dst[i] = 0;
            }
        } else {
            device const char * k_src = FC_flash_attn_ext_pad_has_rows
                ? k + (int64_t) row*args.nb11 + args.nb12*i2
                : k + args.nb11*(ic0 + i1) + args.nb12*i2 + args.nb13*i3;
            device const char * v_src = FC_flash_attn_ext_pad_has_rows
                ? v + (int64_t) row*args.nb21 + args.nb22*i2
                : v + args.nb21*(ic0 + i1) + args.nb22*i2 + args.nb23*i3;

            for (uint64_t i = tiitg; i < nb_k; i += ntg.x) {
                k_dst[i] = k_src[i];
            }
            for (uint64_t i = tiitg; i < nb_v; i += ntg.x) {
                v_dst[i] = v_src[i];
            }
        }
    }

    if (FC_flash_attn_ext_pad_has_mask) {
        if (i2 < args.ne32 && i3 < args.ne33) {
            for (int ib = i1; ib < args.ne31; ib += C) {
                device const half * mask_src = (device const half *)(mask      + args.nb31*ib + args.nb32*i2 + args.nb33*i3) + ic0;
                device       half * mask_dst = (device       half *)(mask_pad) + C*ib + C*args.ne31*i2 + C*args.ne31*args.ne32*i3;

                for (int i = tiitg; i < C; i += ntg.x) {
                    if (i >= icp) {
                        mask_dst[i] = -MAXHALF;
                    } else {
                        mask_dst[i] = mask_src[i];
                    }
                }
            }
        }
    }
}

constant int32_t FC_flash_attn_ext_blk_nqptg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 24)]];
constant int32_t FC_flash_attn_ext_blk_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 25)]];

// scan the blocks of the mask that are not masked
// 0 -     masked (i.e. full of -INF, skip)
// 1 - not masked (i.e. at least one element of the mask is not -INF)
// 2 - all zero
kernel void kernel_flash_attn_ext_blk(
        constant ggml_metal_kargs_flash_attn_ext_blk & args,
        device const char * mask,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    // block size C x Q
    const int32_t Q = FC_flash_attn_ext_blk_nqptg;
    const int32_t C = FC_flash_attn_ext_blk_ncpsg;

    constexpr short NW  = N_SIMDWIDTH;

    const int32_t i3 = tgpig[2]/args.ne32;
    const int32_t i2 = tgpig[2]%args.ne32;
    const int32_t i1 = tgpig[1];
    const int32_t i0 = tgpig[0];

    char res = i0*C + C > args.ne30 || i1*Q + Q > args.ne31 ? 1 : 0;

    device const half * mask_src = (device const half *) (mask + (i1*Q)*args.nb31 + i2*args.nb32 + i3*args.nb33) + i0*C + tiisg;

    // detailed check of the elements of the block
    if ((C > NW || Q > 1) && res == 0) {
        half mmin =  MAXHALF;
        half mmax = -MAXHALF;

        FOR_UNROLL (short j = 0; j < Q; ++j) {
            FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                mmin = min(mmin, mask_src[ii*NW]);
                mmax = max(mmax, mask_src[ii*NW]);
            }

            mask_src += args.nb31/2;
        }

        mmin = simd_min(mmin);
        mmax = simd_max(mmax);

        if (mmax > -MAXHALF) {
            if (mmin == 0.0 && mmax == 0.0) {
                res = 2;
            } else {
                res = 1;
            }
        }
    }

    const int32_t nblk1 = ((args.ne01 + Q - 1)/Q);
    const int32_t nblk0 = ((args.ne30 + C - 1)/C);

    if (tiisg == 0) {
        dst[((i3*args.ne32 + i2)*nblk1 + i1)*nblk0 + i0] = res;
    }
}
// compress the finite entries of each KQ mask row into a list of KV indices (ascending order),
// padded with -1 up to n_kv_max_padded (a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG)
// one threadgroup per mask row; the mask remains the single source of truth for the values
kernel void kernel_flash_attn_ext_vec_idx(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const half * mask,
        device       int  * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NLOCAL = 32; // max finite positions kept in registers per thread

    const int i1 = tgpig[0];
    const int i2 = tgpig[1];
    const int i3 = tgpig[2];

    device const half * pm  = (device const half *) ((device const char *) mask + i1*args.nb31 + i2*args.nb32 + i3*args.nb33);
    device int * pidx = idx + (((int64_t)i3*args.ne32 + i2)*args.ne31 + i1)*args.n_kv_max_padded;

    const int n  = args.ne30;
    const int q  = n/ntg.x;
    const int r  = n%ntg.x;

    // each thread handles a contiguous slice of the mask row
    const int r0 = q*tiitg + min((int) tiitg, r);
    const int r1 = r0 + q + (tiitg < r ? 1 : 0);

    // count the finite entries in the slice and keep their positions in registers (single mask read)
    int cnt = 0;  // total finite entries in the slice
    int nloc = 0; // finite entries kept in registers
    int local[NLOCAL];
    for (int i = r0; i < r1; ++i) {
        if (isfinite((float) pm[i])) {
            if (nloc < NLOCAL) {
                local[nloc] = i;
                nloc++;
            }
            cnt++;
        }
    }

    const short sgitg = tiitg/NW;
    const short tiisg = tiitg%NW;

    threadgroup int tcount[8];

    // simd_sum is a collective: all lanes must evaluate it
    const int sg_sum = simd_sum(cnt);
    if (tiisg == 0) {
        tcount[sgitg] = sg_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = 0;
    for (short s = 0; s < ntg.x/NW; ++s) {
        total += tcount[s];
    }

    // base offset of this thread's slice in the output list (exclusive scan within the simdgroup)
    int sg_base = 0;
    for (short s = 0; s < sgitg; ++s) {
        sg_base += tcount[s];
    }

    // exclusive prefix scan of the per-thread counts within the simdgroup
    int incl = cnt;
    for (int d = 1; d < NW; d <<= 1) {
        const int v = simd_shuffle_up(incl, d);
        if (tiisg >= d) {
            incl += v;
        }
    }
    const int base = sg_base + (incl - cnt);

    // write the finite positions in order; if the hint is violated, keep only the first n_kv_max entries
    int j = 0;
    for (; j < nloc && base + j < args.n_kv_max; ++j) {
        pidx[base + j] = local[j];
    }

    // a dense mask may have more than NLOCAL finite entries in a slice; re-read the mask to write the rest
    if (cnt > nloc && base + nloc < args.n_kv_max) {
        int j2 = 0;
        for (int i = r0; i < r1; ++i) {
            if (isfinite((float) pm[i])) {
                if (j2 >= nloc) {
                    pidx[base + j2] = i;
                }
                j2++;
                if (base + j2 >= args.n_kv_max) {
                    break;
                }
            }
        }
    }

    // pad the tail of the list with -1
    const int count = min(total, args.n_kv_max);
    for (int i = count + tiitg; i < args.n_kv_max_padded; i += ntg.x) {
        pidx[i] = -1;
    }
}

constant int32_t FC_flash_attn_ext_vec_reduce_DV  [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 0)]];
constant int32_t FC_flash_attn_ext_vec_reduce_NWG [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1)]];

kernel void kernel_flash_attn_ext_vec_reduce(
        constant ggml_metal_kargs_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_vec_reduce_NWG)
#define DV  (FC_flash_attn_ext_vec_reduce_DV)

    const uint64_t rid = tgpig;

    const short iwg = tiisg;

    device const float  * ss    = (device const float  *) htmp + (uint64_t)args.nrows*DV*NWG;

    float S = ss[rid*(2*NWG) + 2*iwg + 0];
    float M = ss[rid*(2*NWG) + 2*iwg + 1];

    const float m  = simd_max(M);
    const float ms = exp(M - m);

    S = simd_sum(S*ms);
    S = S == 0.0f ? 0.0f : 1.0f/S;

    const short DV4 = DV/4;

    device const float4 * htmp4 = (device const float4 *) htmp + rid*DV4*NWG;
    device       float4 * dst4  = (device       float4 *) dst  + rid*DV4;

    for (short i = sgitg; i < DV4; i += NWG) {
        const float4 v = simd_sum(htmp4[i*NWG + iwg]*ms);

        if (iwg == 0) {
            dst4[i] = v*S;
        }
    }

#undef NWG
#undef DV
}

constant int32_t FC_flash_attn_ext_top_k_nwg [[function_constant(FC_FLASH_ATTN_EXT_TOP_K + 0)]];

// attention over the listed cells of one query token, for a single K/V head that is shared by NH query heads
// - each gathered K/V tile serves all query heads
// - the cells of a token are split between NWG threadgroups. for NWG > 1 the result goes to kernel_flash_attn_ext_vec_reduce
template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &),
    short DK,
    short DV,
    short NH>
kernel void kernel_flash_attn_ext_top_k(
        constant ggml_metal_kargs_flash_attn_ext_top_k & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * top_k,
        device       char * dst,
        threadgroup  half * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_top_k_nwg)
    constexpr short C    = OP_FLASH_ATTN_EXT_TOP_K_NCPTG;
    constexpr short NSG  = OP_FLASH_ATTN_EXT_TOP_K_NSG;
    constexpr short NW   = N_SIMDWIDTH;
    constexpr short NHT  = NH/8;
    constexpr short NHSG = NH/NSG;
    constexpr short DK4  = DK/4;
    constexpr short DK16 = DK/16;
    constexpr short DV4  = DV/4;
    constexpr short NVT  = DV/NSG/8;  // V tiles per simdgroup
    constexpr short NV4  = DV/NSG/4;
    constexpr short NV16 = DV/NSG/16;

    static_assert(DK % 64 == 0 && DV == 64*NSG, "unsupported head size");
    static_assert(NH % 8 == 0 && NH % NSG == 0, "unsupported number of heads");
    static_assert(C == 2*NW, "each lane handles 2 cells");

    const int it  = tgpig.x;
    const int iwg = tgpig.y;

    q += it*args.nb01;

    device const half    * pm  = (device const half    *) (mask  + it*args.nb31);
    device const int32_t * idx = (device const int32_t *) (top_k + it*args.nbk1);

    threadgroup half    * sq    = shmem;                                    // [DK, NH]
    threadgroup half4   * sq4   = (threadgroup half4   *) sq;
    threadgroup float   * ss    = (threadgroup float   *) (sq + NH*DK);     // [C, NH]
    threadgroup float2  * ss2   = (threadgroup float2  *) ss;
    threadgroup float   * sr    = ss + NH*C;                                // [2, NH]
    threadgroup half    * st    = (threadgroup half    *) (sr + 2*NH) + sgitg*(8*64); // [64, 8] per simdgroup
    threadgroup half4x4 * st4x4 = (threadgroup half4x4 *) st;

    const short tx = tiisg%4;
    const short ty = tiisg/4;

    FOR_UNROLL (short jj = 0; jj < NHSG; ++jj) {
        const short j = jj*NSG + sgitg;

        device const float4 * q4 = (device const float4 *) (q + j*args.nb02);

        for (short i = tiisg; i < DK4; i += NW) {
            sq4[j*DK4 + i] = half4(q4[i]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float S[NHSG] = { [0 ... NHSG-1] = 0.0f };
    float M[NHSG] = { [0 ... NHSG-1] = -FLT_MAX/2 };

    simdgroup_float8x8 lo[NHT*NVT];

    FOR_UNROLL (short i = 0; i < NHT*NVT; ++i) {
        lo[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    for (int ic = iwg*C; ic < args.n_top; ic += NWG*C) {
        // Q*K^T
        FOR_UNROLL (short cc = sgitg; cc < C/8; cc += NSG) {
            device const kd4x4_t * pk = (device const kd4x4_t *) (k + idx[ic + 8*cc + ty]*args.nb11);

            simdgroup_float8x8 mqk[NHT];

            FOR_UNROLL (short h = 0; h < NHT; ++h) {
                mqk[h] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }

            for (short ii = 0; ii < DK16; ii += 4) {
                half4x4 tmp;
                deq_k(pk + (ii + tx)/nl_k, (ii + tx)%nl_k, tmp);
                st4x4[4*ty + tx] = tmp;

                simdgroup_barrier(mem_flags::mem_threadgroup);

                FOR_UNROLL (short i = 0; i < 8; ++i) {
                    simdgroup_half8x8 mk;
                    simdgroup_load(mk, st + 8*i, 64, 0, true);

                    FOR_UNROLL (short h = 0; h < NHT; ++h) {
                        simdgroup_half8x8 mq;
                        simdgroup_load(mq, sq + h*(8*DK) + 16*ii + 8*i, DK);
                        simdgroup_multiply_accumulate(mqk[h], mq, mk, mqk[h]);
                    }
                }

                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            FOR_UNROLL (short h = 0; h < NHT; ++h) {
                simdgroup_store(mqk[h], ss + h*(8*C) + 8*cc, C, 0, false);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // softmax relative to a reference M that moves only when the exponent can become too large
        {
            const float2 m2 = float2(max(half2(pm[idx[ic + 2*tiisg + 0]], pm[idx[ic + 2*tiisg + 1]]), -MAXHALF));

            FOR_UNROLL (short jj = 0; jj < NHSG; ++jj) {
                const short j = jj*NSG + sgitg;

                const float2 s2 = ss2[j*(C/2) + tiisg]*args.scale + m2;
                const float  mc = simd_max(max(s2[0], s2[1]));

                float ms = 1.0f;
                if (mc > M[jj] + 32.0f) {
                    ms    = exp(M[jj] - mc);
                    M[jj] = mc;
                }

                const float2 w2 = exp(s2 - M[jj]);

                S[jj] = S[jj]*ms + simd_sum(w2[0] + w2[1]);

                ss2[j*(C/2) + tiisg] = w2;

                if (tiisg == 0) {
                    sr[j] = ms;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_any(tiisg < NH && sr[tiisg % NH] != 1.0f)) {
            threadgroup float2 * sd2 = (threadgroup float2 *) st;

            FOR_UNROLL (short h = 0; h < NHT; ++h) {
                // diagonal matrix, 2 elements per lane
                const short r = tiisg/4;
                const short c = 2*(tiisg%4);

                sd2[tiisg] = float2(c == r ? sr[8*h + r] : 0.0f, c + 1 == r ? sr[8*h + r] : 0.0f);

                simdgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_float8x8 md;
                simdgroup_load(md, (threadgroup float *) st, 8);

                simdgroup_barrier(mem_flags::mem_threadgroup);

                FOR_UNROLL (short i = 0; i < NVT; ++i) {
                    lo[h*NVT + i] = md*lo[h*NVT + i];
                }
            }
        }

        // O = O + softmax(Q*K^T)*V
        for (short cc = 0; cc < C/8; ++cc) {
            device const kd4x4_t * pv = (device const kd4x4_t *) (v + idx[ic + 8*cc + ty]*args.nb21);

            const short i16 = sgitg*NV16 + tx;

            half4x4 tmp;
            deq_k(pv + i16/nl_k, i16%nl_k, tmp);
            st4x4[4*ty + tx] = tmp;

            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 vs[NHT];

            FOR_UNROLL (short h = 0; h < NHT; ++h) {
                simdgroup_load(vs[h], ss + h*(8*C) + 8*cc, C);
            }

            FOR_UNROLL (short i = 0; i < NVT; ++i) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, st + 8*i, 64);

                FOR_UNROLL (short h = 0; h < NHT; ++h) {
                    simdgroup_multiply_accumulate(lo[h*NVT + i], vs[h], mv, lo[h*NVT + i]);
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (short jj = 0; jj < NHSG; ++jj) {
        if (tiisg == 0) {
            sr[2*(jj*NSG + sgitg) + 0] = S[jj];
            sr[2*(jj*NSG + sgitg) + 1] = M[jj];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the queries are not needed anymore, use their memory to write the result
    threadgroup float  * so  = (threadgroup float  *) shmem + sgitg*(8*8*NVT);
    threadgroup float4 * so4 = (threadgroup float4 *) so;

    device float4 * dst4 = (device float4 *) dst;

    FOR_UNROLL (short h = 0; h < NHT; ++h) {
        FOR_UNROLL (short i = 0; i < NVT; ++i) {
            simdgroup_store(lo[h*NVT + i], so + 8*i, 8*NVT, 0, false);
        }

        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (short i = tiisg; i < 8*NV4; i += NW) {
            const short j  = 8*h + i/NV4;
            const short i4 = sgitg*NV4 + i%NV4;

            const uint64_t row = (uint64_t) it*NH + j;

            if (NWG == 1) {
                const float s = sr[2*j];

                dst4[row*DV4 + i4] = so4[i]*(s == 0.0f ? 0.0f : 1.0f/s);
            } else {
                dst4[(row*DV4 + i4)*NWG + iwg] = so4[i];
            }
        }

        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (NWG > 1 && sgitg == 0 && tiisg < NH) {
        device float2 * dst2 = (device float2 *) (dst4 + (uint64_t) args.nrows*DV4*NWG);

        dst2[((uint64_t) it*NH + tiisg)*NWG + iwg] = float2(sr[2*tiisg + 0], sr[2*tiisg + 1]);
    }
#undef NWG
}

typedef decltype(kernel_flash_attn_ext_top_k<half4x4, 1, dequantize_f16, 256, 256, 16>) kernel_flash_attn_ext_top_k_t;

template [[host_name("kernel_flash_attn_ext_top_k_f16_dk256_dv256_nh16")]]     kernel kernel_flash_attn_ext_top_k_t kernel_flash_attn_ext_top_k<half4x4,       1, dequantize_f16,     256, 256, 16>;
template [[host_name("kernel_flash_attn_ext_top_k_f8_e4m3_dk256_dv256_nh16")]] kernel kernel_flash_attn_ext_top_k_t kernel_flash_attn_ext_top_k<block_f8_e4m3, 2, dequantize_f8_e4m3, 256, 256, 16>;
template [[host_name("kernel_flash_attn_ext_top_k_q8_0_dk256_dv256_nh16")]]    kernel kernel_flash_attn_ext_top_k_t kernel_flash_attn_ext_top_k<block_q8_0,    2, dequantize_q8_0,    256, 256, 16>;
template [[host_name("kernel_flash_attn_ext_top_k_q4_0_dk256_dv256_nh16")]]    kernel kernel_flash_attn_ext_top_k_t kernel_flash_attn_ext_top_k<block_q4_0,    2, dequantize_q4_0,    256, 256, 16>;

constant short FC_lightning_indexer_nh [[function_constant(FC_LIGHTNING_INDEXER + 0)]];

template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &)>
kernel void kernel_lightning_indexer(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = OP_LIGHTNING_INDEXER_DK;
    const     short NH    = FC_lightning_indexer_nh;
    constexpr short NHPTG = OP_LIGHTNING_INDEXER_NHPTG;
    constexpr short NKPSG = OP_LIGHTNING_INDEXER_NKPSG;
    constexpr short NSG   = OP_LIGHTNING_INDEXER_NSG;
    constexpr short NBPTG = OP_LIGHTNING_INDEXER_NBPTG;

    constexpr short DK4  = DK/4;
    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;

    constexpr short NK  = NKPSG*NSG; // keys    per threadgroup
    constexpr short NTG = 32*NSG;    // threads per threadgroup

    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x*NK;            // first key of this threadgroup
    const int i_kv     = i_kv_0 + sgitg*NKPSG;  // first key of this simdgroup

    threadgroup half sk[NK * DK16 * 16];
    threadgroup half4x4 * sk4x4 = (threadgroup half4x4 *) sk;

    for (short i = tiitg; i < NK*DK16; i += NTG) {
        const short ik  = i/DK16;
        const short i16 = i%DK16;

        half4x4 tmp;

        if (i_kv_0 + ik < args.n_kv) {
            device const kd4x4_t * kr = (device const kd4x4_t *) (k + (i_kv_0 + ik)*args.nbk2 + i_stream*args.nbk3);

            deq_k(kr + i16/nl_k, i16%nl_k, tmp);
        } else {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                tmp[j] = half4(0.0h);
            }
        }

        sk4x4[i] = tmp;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K tile of this simdgroup, transposed to [DK, NKPSG]
    simdgroup_half8x8 mk[DK8];

    FOR_UNROLL (short i = 0; i < DK8; ++i) {
        simdgroup_load(mk[i], sk + sgitg*NKPSG*DK + 8*i, DK, 0, true);
    }

    threadgroup half4   sq4[NHPTG*DK4];
    threadgroup half  * sq = (threadgroup half *) sq4;

    threadgroup float sw [NHPTG];
    threadgroup float sqk[NSG*NHPTG*NKPSG];

    const int i_batch_0 = tgpig.y*NBPTG;
    const int n_batch   = min((int) NBPTG, args.n_batch - i_batch_0);

    if (NH == 4 && NHPTG == 8) {
        // Pack 4 query tokens (2 x 8x8 MMA tiles, sharing loaded K registers mk[DK8])
        threadgroup half4 sq4_b[NHPTG*DK4];
        threadgroup half  * sq_b = (threadgroup half *) sq4_b;
        threadgroup float sw_b[NHPTG];

        for (short ib = 0; ib < n_batch; ib += 4) {
            const int  ib0 = i_batch_0 + ib;
            const bool has1 = (ib + 1) < n_batch;
            const bool has2 = (ib + 2) < n_batch;
            const bool has3 = (ib + 3) < n_batch;

            device const char * pq0 = q + (ib0 + 0)*args.nbq2 + i_stream*args.nbq3;
            device const char * pw0 = w + (ib0 + 0)*args.nbw1 + i_stream*args.nbw3;
            device const char * pq1 = has1 ? (q + (ib0 + 1)*args.nbq2 + i_stream*args.nbq3) : pq0;
            device const char * pw1 = has1 ? (w + (ib0 + 1)*args.nbw1 + i_stream*args.nbw3) : pw0;
            device const char * pq2 = has2 ? (q + (ib0 + 2)*args.nbq2 + i_stream*args.nbq3) : pq0;
            device const char * pw2 = has2 ? (w + (ib0 + 2)*args.nbw1 + i_stream*args.nbw3) : pw0;
            device const char * pq3 = has3 ? (q + (ib0 + 3)*args.nbq2 + i_stream*args.nbq3) : pq0;
            device const char * pw3 = has3 ? (w + (ib0 + 3)*args.nbw1 + i_stream*args.nbw3) : pw0;

            for (short i = tiitg; i < NHPTG*DK4; i += NTG) {
                const short ih = i/DK4;
                const short i4 = i%DK4;

                if (ih < 4) {
                    sq4[ih*DK4 + i4]   = half4(((device const float4 *) (pq0 + ih*args.nbq1))[i4]);
                    sq4_b[ih*DK4 + i4] = has2 ? half4(((device const float4 *) (pq2 + ih*args.nbq1))[i4]) : half4(0.0h);
                } else {
                    sq4[ih*DK4 + i4]   = has1 ? half4(((device const float4 *) (pq1 + (ih - 4)*args.nbq1))[i4]) : half4(0.0h);
                    sq4_b[ih*DK4 + i4] = has3 ? half4(((device const float4 *) (pq3 + (ih - 4)*args.nbq1))[i4]) : half4(0.0h);
                }
            }

            if (tiitg < NHPTG) {
                if (tiitg < 4) {
                    sw[tiitg]   = ((device const float *) pw0)[tiitg];
                    sw_b[tiitg] = has2 ? ((device const float *) pw2)[tiitg] : 0.0f;
                } else {
                    sw[tiitg]   = has1 ? ((device const float *) pw1)[tiitg - 4] : 0.0f;
                    sw_b[tiitg] = has3 ? ((device const float *) pw3)[tiitg - 4] : 0.0f;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mqk0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 mqk1 = make_filled_simdgroup_matrix<float, 8>(0.0f);

            if (has2) {
                FOR_UNROLL (short i = 0; i < DK8; ++i) {
                    simdgroup_half8x8 mq0, mq1;
                    simdgroup_load(mq0, sq   + 8*i, DK, 0, false);
                    simdgroup_load(mq1, sq_b + 8*i, DK, 0, false);
                    simdgroup_multiply_accumulate(mqk0, mq0, mk[i], mqk0);
                    simdgroup_multiply_accumulate(mqk1, mq1, mk[i], mqk1);
                }
            } else {
                FOR_UNROLL (short i = 0; i < DK8; ++i) {
                    simdgroup_half8x8 mq0;
                    simdgroup_load(mq0, sq + 8*i, DK, 0, false);
                    simdgroup_multiply_accumulate(mqk0, mq0, mk[i], mqk0);
                }
            }

            threadgroup float * pqk = sqk + sgitg*NHPTG*NKPSG;

            simdgroup_store(mqk0, pqk, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (tiisg < NKPSG) {
                const int ik = i_kv + tiisg;
                if (ik < args.n_kv) {
                    float score0 = 0.0f;
                    FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                        score0 += max(pqk[ih*NKPSG + tiisg], 0.0f)*sw[ih];
                    }
                    device const half  * pm0 = (device const half  *) (m   + (ib0 + 0)*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                    device       float * pd0 = (device       float *) (dst + (ib0 + 0)*args.nb1  + i_stream*args.nb3);
                    pd0[ik] = score0 + (float) pm0[ik];

                    if (has1) {
                        float score1 = 0.0f;
                        FOR_UNROLL (short ih = 4; ih < 8; ++ih) {
                            score1 += max(pqk[ih*NKPSG + tiisg], 0.0f)*sw[ih];
                        }
                        device const half  * pm1 = (device const half  *) (m   + (ib0 + 1)*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                        device       float * pd1 = (device       float *) (dst + (ib0 + 1)*args.nb1  + i_stream*args.nb3);
                        pd1[ik] = score1 + (float) pm1[ik];
                    }
                }
            }

            if (has2) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_store(mqk1, pqk, NKPSG, 0, false);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (tiisg < NKPSG) {
                    const int ik = i_kv + tiisg;
                    if (ik < args.n_kv) {
                        float score2 = 0.0f;
                        FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                            score2 += max(pqk[ih*NKPSG + tiisg], 0.0f)*sw_b[ih];
                        }
                        device const half  * pm2 = (device const half  *) (m   + (ib0 + 2)*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                        device       float * pd2 = (device       float *) (dst + (ib0 + 2)*args.nb1  + i_stream*args.nb3);
                        pd2[ik] = score2 + (float) pm2[ik];

                        if (has3) {
                            float score3 = 0.0f;
                            FOR_UNROLL (short ih = 4; ih < 8; ++ih) {
                                score3 += max(pqk[ih*NKPSG + tiisg], 0.0f)*sw_b[ih];
                            }
                            device const half  * pm3 = (device const half  *) (m   + (ib0 + 3)*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                            device       float * pd3 = (device       float *) (dst + (ib0 + 3)*args.nb1  + i_stream*args.nb3);
                            pd3[ik] = score3 + (float) pm3[ik];
                        }
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    for (short ib = 0; ib < n_batch; ++ib) {
        const int i_batch = i_batch_0 + ib;

        device const char * pq = q + i_batch*args.nbq2 + i_stream*args.nbq3;
        device const char * pw = w + i_batch*args.nbw1 + i_stream*args.nbw3;

        float score = 0.0f;

        FOR_UNROLL (short i_head = 0; i_head < NH; i_head += NHPTG) {
            // stage the Q tile [DK, NHPTG] and the (prescaled) head weights, heads past NH are zero
            for (short i = tiitg; i < NHPTG*DK4; i += NTG) {
                const short ih = i/DK4;
                const short i4 = i%DK4;

                if (i_head + ih < NH) {
                    device const float4 * q4 = (device const float4 *) (pq + (i_head + ih)*args.nbq1);

                    sq4[ih*DK4 + i4] = half4(q4[i4]);
                } else {
                    sq4[ih*DK4 + i4] = half4(0.0h);
                }
            }

            if (tiitg < NHPTG) {
                sw[tiitg] = i_head + tiitg < NH ? ((device const float *) pw)[i_head + tiitg] : 0.0f;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_half8x8 mq;

                simdgroup_load(mq, sq + 8*i, DK, 0, false);
                simdgroup_multiply_accumulate(mqk, mq, mk[i], mqk);
            }

            threadgroup float * pqk = sqk + sgitg*NHPTG*NKPSG;

            simdgroup_store(mqk, pqk, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // one lane per key: ReLU, apply the head weight and accumulate over the head tile
            if (tiisg < NKPSG) {
                FOR_UNROLL (short ih = 0; ih < NHPTG; ++ih) {
                    score += max(pqk[ih*NKPSG + tiisg], 0.0f)*sw[ih];
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tiisg < NKPSG) {
            const int ik = i_kv + tiisg;
            if (ik < args.n_kv) {
                device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3);

                pd[ik] = score + (float) pm[ik];
            }
        }
    }
}

typedef decltype(kernel_lightning_indexer<half4x4, 1, dequantize_f16>) kernel_lightning_indexer_t;

template [[host_name("kernel_lightning_indexer_f32")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<float4x4, 1, dequantize_f32>;
template [[host_name("kernel_lightning_indexer_f16")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<half4x4,  1, dequantize_f16>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_lightning_indexer_bf16")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<bfloat4x4, 1, dequantize_bf16>;
#endif

template [[host_name("kernel_lightning_indexer_q4_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_lightning_indexer_q4_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_lightning_indexer_q5_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_lightning_indexer_q5_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_lightning_indexer_q8_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_lightning_indexer_f8_e4m3")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_f8_e4m3, 2, dequantize_f8_e4m3>;

// Dedicated streaming decode kernel for n_batch == 1, NH == 4:
// - 8 lanes per key (each dequantizes 16 of DK=128 elements), 4 keys/simdgroup, 4 simdgroups/TG, 8 steps = 128 keys/TG
// - Q slice held in registers (zero threadgroup memory, zero threadgroup_barrier)
template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &)>
kernel void kernel_lightning_indexer_dec(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = OP_LIGHTNING_INDEXER_DK;
    constexpr short DK16  = DK/16;
    constexpr short NSG   = 4;
    constexpr short KPS   = 32/DK16; // 4 keys per simdgroup per step
    constexpr short KPTG  = NSG*KPS; // 16 keys per TG per step
    constexpr short STEPS = 8;       // 128 keys per TG

    const int i_stream = tgpig.z;
    const int ik_base  = tgpig.x*(KPTG*STEPS);

    const short ik_sg = tiisg/DK16;
    const short i16   = tiisg%DK16;

    device const char  * pq = q + i_stream*args.nbq3;
    device const float * pw = (device const float *) (w + i_stream*args.nbw3);

    half4 rq0[4], rq1[4], rq2[4], rq3[4];
    {
        device const float4 * q0 = (device const float4 *) (pq + 0*args.nbq1) + i16*4;
        device const float4 * q1 = (device const float4 *) (pq + 1*args.nbq1) + i16*4;
        device const float4 * q2 = (device const float4 *) (pq + 2*args.nbq1) + i16*4;
        device const float4 * q3 = (device const float4 *) (pq + 3*args.nbq1) + i16*4;
        FOR_UNROLL (short j = 0; j < 4; ++j) {
            rq0[j] = half4(q0[j]);
            rq1[j] = half4(q1[j]);
            rq2[j] = half4(q2[j]);
            rq3[j] = half4(q3[j]);
        }
    }
    const float rw0 = pw[0];
    const float rw1 = pw[1];
    const float rw2 = pw[2];
    const float rw3 = pw[3];

    device const half  * pm = (device const half  *) (m   + (i_stream % args.mask_ne3)*args.nbm3);
    device       float * pd = (device       float *) (dst + i_stream*args.nb3);

    FOR_UNROLL (short st = 0; st < STEPS; ++st) {
        const int ik = ik_base + st*KPTG + sgitg*KPS + ik_sg;
        if (ik < args.n_kv) {
            device const kd4x4_t * kr = (device const kd4x4_t *) (k + ik*args.nbk2 + i_stream*args.nbk3);
            half4x4 k16;
            deq_k(kr + i16/nl_k, i16%nl_k, k16);

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                const float4 kf = float4(k16[j]);
                d0 += dot(kf, float4(rq0[j]));
                d1 += dot(kf, float4(rq1[j]));
                d2 += dot(kf, float4(rq2[j]));
                d3 += dot(kf, float4(rq3[j]));
            }

            d0 += simd_shuffle_xor(d0, 1); d0 += simd_shuffle_xor(d0, 2); d0 += simd_shuffle_xor(d0, 4);
            d1 += simd_shuffle_xor(d1, 1); d1 += simd_shuffle_xor(d1, 2); d1 += simd_shuffle_xor(d1, 4);
            d2 += simd_shuffle_xor(d2, 1); d2 += simd_shuffle_xor(d2, 2); d2 += simd_shuffle_xor(d2, 4);
            d3 += simd_shuffle_xor(d3, 1); d3 += simd_shuffle_xor(d3, 2); d3 += simd_shuffle_xor(d3, 4);

            if (i16 == 0) {
                const float score = max(d0, 0.0f)*rw0 + max(d1, 0.0f)*rw1
                                  + max(d2, 0.0f)*rw2 + max(d3, 0.0f)*rw3;
                pd[ik] = score + (float) pm[ik];
            }
        }
    }
}

typedef decltype(kernel_lightning_indexer_dec<half4x4, 1, dequantize_f16>) kernel_lightning_indexer_dec_t;

template [[host_name("kernel_lightning_indexer_dec_f32")]]     kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<float4x4,      1, dequantize_f32>;
template [[host_name("kernel_lightning_indexer_dec_f16")]]     kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<half4x4,       1, dequantize_f16>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_lightning_indexer_dec_bf16")]]    kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<bfloat4x4,     1, dequantize_bf16>;
#endif
template [[host_name("kernel_lightning_indexer_dec_q4_0")]]    kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<block_q4_0,    2, dequantize_q4_0>;
template [[host_name("kernel_lightning_indexer_dec_q4_1")]]    kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<block_q4_1,    2, dequantize_q4_1>;
template [[host_name("kernel_lightning_indexer_dec_q5_0")]]    kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<block_q5_0,    2, dequantize_q5_0>;
template [[host_name("kernel_lightning_indexer_dec_q5_1")]]    kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<block_q5_1,    2, dequantize_q5_1>;
template [[host_name("kernel_lightning_indexer_dec_q8_0")]]    kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<block_q8_0,    2, dequantize_q8_0>;
template [[host_name("kernel_lightning_indexer_dec_f8_e4m3")]] kernel kernel_lightning_indexer_dec_t kernel_lightning_indexer_dec<block_f8_e4m3, 2, dequantize_f8_e4m3>;
