#include "common.h"

constant bool FC_topk_moe_with_norm [[function_constant(FC_TOPK_MOE + 0)]];
constant int  FC_topk_moe_n_expert  [[function_constant(FC_TOPK_MOE + 1)]];
constant int  FC_topk_moe_top_k     [[function_constant(FC_TOPK_MOE + 2)]];
constant int  FC_topk_moe_gating    [[function_constant(FC_TOPK_MOE + 3)]];
constant bool FC_topk_moe_pbias     [[function_constant(FC_TOPK_MOE + 4)]];

constant int  FC_moe_reduce_n_expert_used [[function_constant(FC_MOE_REDUCE + 0)]];

// bitonic sort implementation following the CUDA kernels as reference
typedef void (argsort_t)(
        constant   ggml_metal_kargs_argsort & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]);

template<ggml_sort_order order>
kernel void kernel_argsort_f32_i32(
        constant   ggml_metal_kargs_argsort & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    // bitonic sort
    const int col = tpitg[0];
    const int ib  = tgpig[0] / args.ne01;

    const int i00 = ib*ntg.x;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);

    // initialize indices
    shmem_i32[col] = i00 + col;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 2; k <= ntg.x; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            int ixj = col ^ j;
            if (ixj > col) {
                if ((col & k) == 0) {
                    if (shmem_i32[col] >= args.ne00 ||
                       (shmem_i32[ixj] <  args.ne00 && (order == GGML_SORT_ORDER_ASC ?
                            src0_row[shmem_i32[col]] > src0_row[shmem_i32[ixj]] :
                            src0_row[shmem_i32[col]] < src0_row[shmem_i32[ixj]]))
                    ) {
                        SWAP(shmem_i32[col], shmem_i32[ixj]);
                    }
                } else {
                    if (shmem_i32[ixj] >= args.ne00 ||
                       (shmem_i32[col] <  args.ne00 && (order == GGML_SORT_ORDER_ASC ?
                            src0_row[shmem_i32[col]] < src0_row[shmem_i32[ixj]] :
                            src0_row[shmem_i32[col]] > src0_row[shmem_i32[ixj]]))
                    ) {
                        SWAP(shmem_i32[col], shmem_i32[ixj]);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int64_t i0 = ib*args.top_k;

    // copy the result to dst without the padding
    if (i0 + col < args.ne0 && col < args.top_k) {
        dst += i0 + args.ne0*i01 + args.ne0*args.ne1*i02 + args.ne0*args.ne1*args.ne2*i03;

        dst[col] = shmem_i32[col];
    }
}

template [[host_name("kernel_argsort_f32_i32_asc")]]  kernel argsort_t kernel_argsort_f32_i32<GGML_SORT_ORDER_ASC>;
template [[host_name("kernel_argsort_f32_i32_desc")]] kernel argsort_t kernel_argsort_f32_i32<GGML_SORT_ORDER_DESC>;

typedef void (argsort_merge_t)(
        constant   ggml_metal_kargs_argsort_merge & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]);

template<ggml_sort_order order>
kernel void kernel_argsort_merge_f32_i32(
        constant   ggml_metal_kargs_argsort_merge & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    const int im  = tgpig[0] / args.ne01;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    const int start = im * (2 * args.len);

    const int len0 = MIN(args.len, MAX(0, args.ne0 - (int)(start)));
    const int len1 = MIN(args.len, MAX(0, args.ne0 - (int)(start + args.len)));

    const int total = len0 + len1;

    device const int32_t * tmp0 = tmp + start
        + i01*args.ne0
        + i02*args.ne0*args.ne01
        + i03*args.ne0*args.ne01*args.ne02;

    device const int32_t * tmp1 = tmp0 + args.len;

    dst += start
        + i01*args.top_k
        + i02*args.top_k*args.ne01
        + i03*args.top_k*args.ne01*args.ne02;

    device const float * src0_row = (device const float *)(src0
        + args.nb01*i01
        + args.nb02*i02
        + args.nb03*i03);

    if (total == 0) {
        return;
    }

    const int chunk = (total + ntg.x - 1) / ntg.x;

    const int k0 = tpitg.x * chunk;
    const int k1 = MIN(MIN(k0 + chunk, total), args.top_k);

    if (k0 >= args.top_k) {
        return;
    }

    if (k0 >= total) {
        return;
    }

    int low  = k0 > len1 ? k0 - len1 : 0;
    int high = MIN(k0, len0);

    // binary-search partition (i, j) such that i + j = k
    while (low < high) {
        const int mid = (low + high) >> 1;

        const int32_t idx0 = tmp0[mid];
        const int32_t idx1 = tmp1[k0 - mid - 1];

        const float val0 = src0_row[idx0];
        const float val1 = src0_row[idx1];

        bool take_left;
        if (order == GGML_SORT_ORDER_ASC) {
            take_left = (val0 <= val1);
        } else {
            take_left = (val0 >= val1);
        }

        if (take_left) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }

    int i = low;
    int j = k0 - i;

    // keep the merge fronts into registers
    int32_t idx0 = 0;
    float   val0 = 0.0f;
    if (i < len0) {
        idx0 = tmp0[i];
        val0 = src0_row[idx0];
    }

    int32_t idx1 = 0;
    float   val1 = 0.0f;
    if (j < len1) {
        idx1 = tmp1[j];
        val1 = src0_row[idx1];
    }

    for (int k = k0; k < k1; ++k) {
        int32_t out_idx;

        if (i >= len0) {
            while (k < k1) {
                dst[k++] = tmp1[j++];
            }
            break;
        } else if (j >= len1) {
            while (k < k1) {
                dst[k++] = tmp0[i++];
            }
            break;
        } else {
            bool take_left;

            if (order == GGML_SORT_ORDER_ASC) {
                take_left = (val0 <= val1);
            } else {
                take_left = (val0 >= val1);
            }

            if (take_left) {
                out_idx = idx0;
                ++i;
                if (i < len0) {
                    idx0 = tmp0[i];
                    val0 = src0_row[idx0];
                }
            } else {
                out_idx = idx1;
                ++j;
                if (j < len1) {
                    idx1 = tmp1[j];
                    val1 = src0_row[idx1];
                }
            }
        }

        dst[k] = out_idx;
    }
}

template [[host_name("kernel_argsort_merge_f32_i32_asc")]]  kernel argsort_merge_t kernel_argsort_merge_f32_i32<GGML_SORT_ORDER_ASC>;
template [[host_name("kernel_argsort_merge_f32_i32_desc")]] kernel argsort_merge_t kernel_argsort_merge_f32_i32<GGML_SORT_ORDER_DESC>;

static inline uint ggml_top_k_f2ui(float x) {
    uint y = as_type<uint>(x);
    if ((y & 0x80000000u) != 0u) {
        y ^= 0xFFFFFFFFu; // negative floats: flip all bits
    } else {
        y |= 0x80000000u; // positive floats: set the sign bit
    }
    return y;
}

static inline void ggml_top_k_histo_add_simd(threadgroup atomic_uint * histo, uint bin, uint lane) {
    const uint b0 = simd_broadcast_first(bin);
    const simd_vote::vote_t eq = simd_vote::vote_t(simd_ballot(bin == b0));
    if (bin == b0) {
        if (lane == (uint) ctz(eq)) {
            atomic_fetch_add_explicit(&histo[b0], (uint) popcount(eq), memory_order_relaxed);
        }
    } else {
        atomic_fetch_add_explicit(&histo[bin], 1u, memory_order_relaxed);
    }
}

kernel void kernel_top_k_f32_i32(
        constant   ggml_metal_kargs_top_k & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup atomic_uint * histo     [[threadgroup(0)]],
        threadgroup        uint * sh_bucket [[threadgroup(1)]],
        threadgroup        uint * sh_above  [[threadgroup(2)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    const uint ncols = args.ne00;
    const uint top_k = args.top_k;
    const uint i01   = tgpig[0];
    const uint i02   = tgpig[1];
    const uint i03   = tgpig[2];

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);

    device int32_t * dst_row = dst + top_k*(i01 + args.ne01*i02 + args.ne01*args.ne02*i03);

    const uint tid   = tpitg.x;
    const uint ntg_x = ntg.x;
    const uint lane  = tid & 31u;
    const uint wg    = tid >> 5u;
    const uint nw    = ntg_x >> 5u;

    uint prefix  = 0;     // fixed high bits of the threshold key
    uint desired = top_k; // count still needed from the candidate range

    // 3-pass 11-bit / 11-bit / 10-bit radix select (2048 bins = 8 KiB smem)
    const int  shifts[3]   = { 21, 10, 0 };
    const uint bin_cnts[3] = { 2048u, 2048u, 1024u };
    const uint bin_msks[3] = { 0x7FFu, 0x7FFu, 0x3FFu };
    const uint hi_masks[3] = { 0u, 0xFFE00000u, 0xFFFFFC00u };

    threadgroup uint sg_totals[32];

    for (int pass = 0; pass < 3; ++pass) {
        const int  shift = shifts[pass];
        const uint nbins = bin_cnts[pass];
        const uint bmask = bin_msks[pass];
        const uint hi_mask   = hi_masks[pass];
        const uint prefix_hi = prefix & hi_mask;

        for (uint i = tid; i < nbins; i += ntg_x) {
            atomic_store_explicit(&histo[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pass == 0) {
            const uint ncols4 = ncols >> 2u;
            device const float4 * src4 = (device const float4 *) src0_row;
            for (uint i = tid; i < ncols4; i += ntg_x) {
                const float4 v = src4[i];
                const uint k0 = ggml_top_k_f2ui(v.x) >> 21u;
                const uint k1 = ggml_top_k_f2ui(v.y) >> 21u;
                const uint k2 = ggml_top_k_f2ui(v.z) >> 21u;
                const uint k3 = ggml_top_k_f2ui(v.w) >> 21u;
                ggml_top_k_histo_add_simd(histo, k0, lane);
                ggml_top_k_histo_add_simd(histo, k1, lane);
                ggml_top_k_histo_add_simd(histo, k2, lane);
                ggml_top_k_histo_add_simd(histo, k3, lane);
            }
            for (uint i = (ncols4 << 2u) + tid; i < ncols; i += ntg_x) {
                const uint k = ggml_top_k_f2ui(src0_row[i]) >> 21u;
                atomic_fetch_add_explicit(&histo[k], 1u, memory_order_relaxed);
            }
        } else {
            const uint ncols4 = ncols >> 2u;
            device const float4 * src4 = (device const float4 *) src0_row;
            for (uint i = tid; i < ncols4; i += ntg_x) {
                const float4 v = src4[i];
                const uint k0 = ggml_top_k_f2ui(v.x);
                const uint k1 = ggml_top_k_f2ui(v.y);
                const uint k2 = ggml_top_k_f2ui(v.z);
                const uint k3 = ggml_top_k_f2ui(v.w);
                if ((k0 & hi_mask) == prefix_hi) atomic_fetch_add_explicit(&histo[(k0 >> uint(shift)) & bmask], 1u, memory_order_relaxed);
                if ((k1 & hi_mask) == prefix_hi) atomic_fetch_add_explicit(&histo[(k1 >> uint(shift)) & bmask], 1u, memory_order_relaxed);
                if ((k2 & hi_mask) == prefix_hi) atomic_fetch_add_explicit(&histo[(k2 >> uint(shift)) & bmask], 1u, memory_order_relaxed);
                if ((k3 & hi_mask) == prefix_hi) atomic_fetch_add_explicit(&histo[(k3 >> uint(shift)) & bmask], 1u, memory_order_relaxed);
            }
            for (uint i = (ncols4 << 2u) + tid; i < ncols; i += ntg_x) {
                const uint k = ggml_top_k_f2ui(src0_row[i]);
                if ((k & hi_mask) == prefix_hi) {
                    atomic_fetch_add_explicit(&histo[(k >> uint(shift)) & bmask], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Top-down parallel scan across 256 threads (8 simdgroups): each thread sums (nbins / 256) bins
        uint c[8];
        uint sum = 0u;
        uint sg_excl = 0u;
        uint per_th = nbins >> 8u;
        uint top = (nbins - 1u) - per_th * tid;
        if (tid < 256u) {
            for (uint j = 0u; j < per_th; ++j) {
                c[j] = atomic_load_explicit(&histo[top - j], memory_order_relaxed);
                sum += c[j];
            }
            sg_excl = simd_prefix_exclusive_sum(sum);
            const uint sg_tot = simd_sum(sum);
            if (lane == 0u) {
                sg_totals[wg] = sg_tot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256u) {
            uint sg_base = 0u;
            for (uint s = 0u; s < wg; ++s) {
                sg_base += sg_totals[s];
            }
            uint acc = sg_base + sg_excl;
            if (acc < desired && acc + sum >= desired) {
                for (uint j = 0u; j < per_th; ++j) {
                    if (acc + c[j] >= desired) {
                        *sh_bucket = top - j;
                        *sh_above  = acc;
                        break;
                    }
                    acc += c[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prefix  |= (*sh_bucket) << uint(shift);
        desired -= (*sh_above);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // deterministic compaction: rank the kept elements by column order, so the
    // result does not depend on the thread scheduling
    const uint threshold = prefix;

    // each warp scans a contiguous chunk of the row, and the lanes of the warp
    // interleave within the chunk with stride 32 to keep the accesses coalesced
    const uint wlo   = wg*((ncols + nw - 1) / nw);
    const uint whi   = MIN(wlo + (ncols + nw - 1) / nw, ncols);
    const uint wlen  = wlo < whi ? whi - wlo : 0;
    const uint nstep = (wlen + 31) >> 5;

    uint ca = 0; // elements above the threshold in this lane's substream
    uint ct = 0; // elements tied with the threshold in this lane's substream
    for (uint i = wlo + lane; i < whi; i += 32u) {
        const uint key = ggml_top_k_f2ui(src0_row[i]);
        ca += (key >  threshold) ? 1u : 0u;
        ct += (key == threshold) ? 1u : 0u;
    }

    // per-warp totals into the now unused histogram, so that the first warp can
    // compute the exclusive base of each warp with a scan across its lanes
    const uint wca = simd_sum(ca);
    const uint wct = simd_sum(ct);
    if (lane == 0) {
        atomic_store_explicit(&histo[wg],      wca, memory_order_relaxed);
        atomic_store_explicit(&histo[32 + wg], wct, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32) {
        const bool valid = tid < nw;
        const uint sa = valid ? atomic_load_explicit(&histo[tid],      memory_order_relaxed) : 0u;
        const uint st = valid ? atomic_load_explicit(&histo[32 + tid], memory_order_relaxed) : 0u;
        const uint ea = simd_prefix_exclusive_sum(sa);
        const uint et = simd_prefix_exclusive_sum(st);
        if (valid) {
            atomic_store_explicit(&histo[tid],      ea, memory_order_relaxed);
            atomic_store_explicit(&histo[32 + tid], et, memory_order_relaxed);
        }
        const uint ta = simd_sum(sa);
        const uint tt = simd_sum(st);
        if (tid == 0) {
            *sh_bucket = ta; // total above the threshold
            *sh_above  = tt; // total tied with the threshold
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint above_total = *sh_bucket;
    const uint tie_total   = *sh_above;
    const uint base_wa = atomic_load_explicit(&histo[wg],      memory_order_relaxed);
    const uint base_wt = above_total + atomic_load_explicit(&histo[32 + wg], memory_order_relaxed);

    // the lanes write their kept elements at lane-major ranks, which does not
    // depend on the thread scheduling. with more tied candidates than remaining
    // slots, the ties are instead ranked in column order with a per-step
    // cross-lane scan, so that the lowest tied indices are the ones kept
    const uint excl_a = simd_prefix_exclusive_sum(ca);
    const uint excl_t = simd_prefix_exclusive_sum(ct);

    if (tie_total <= top_k - above_total) {
        uint na = 0;
        uint nt = 0;
        for (uint i = wlo + lane; i < whi; i += 32u) {
            const uint key = ggml_top_k_f2ui(src0_row[i]);
            if (key > threshold) {
                dst_row[base_wa + excl_a + na] = (int32_t) i;
                ++na;
            } else if (key == threshold) {
                dst_row[base_wt + excl_t + nt] = (int32_t) i;
                ++nt;
            }
        }
    } else {
        uint na = 0;
        for (uint i = wlo + lane; i < whi; i += 32u) {
            if (ggml_top_k_f2ui(src0_row[i]) > threshold) {
                dst_row[base_wa + excl_a + na] = (int32_t) i;
                ++na;
            }
        }

        uint tt = 0; // tied elements in the earlier steps of this warp
        for (uint s = 0; s < nstep; ++s) {
            const uint i   = wlo + 32u*s + lane;
            const bool ok  = i < whi;
            const bool t   = ok && ggml_top_k_f2ui(src0_row[i]) == threshold;
            const uint pos = base_wt + tt + simd_prefix_exclusive_sum((uint) t);
            if (t && pos < top_k) {
                dst_row[pos] = (int32_t) i;
            }
            tt += simd_sum((uint) t);
        }
    }
}

// Multi-threadgroup parallel top-k for single-row decode (nrows == 1, large ncols)
// Scratch buffer layout (uint32_t words):
//   [0 .. 2047]         : g_histo[2048]
//   [2048 .. 2063]      : g_state[16]: [0]=b0, [1]=above_total, [2]=desired_rem, [3]=cand_cnt, [4]=above_written
//   [2064 .. 2064+N-1]  : g_cand_keys[ncols]
//   [2064+N .. 2064+2N] : g_cand_idxs[ncols]
#define TOPK_DEC_HISTO_OFF 0u
#define TOPK_DEC_STATE_OFF 2048u
#define TOPK_DEC_CAND_OFF  2064u

kernel void kernel_top_k_dec_clear(
        device atomic_uint * scratch,
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort3 ntg   [[threads_per_threadgroup]]) {
    const uint tid = tpitg.x;
    const uint ntg_x = ntg.x;
    for (uint i = tid; i < 2064u; i += ntg_x) {
        atomic_store_explicit(&scratch[i], 0u, memory_order_relaxed);
    }
}

kernel void kernel_top_k_dec_histo(
        constant ggml_metal_kargs_top_k & args,
        device const char  * src0,
        device atomic_uint * scratch,
        threadgroup atomic_uint * l_histo [[threadgroup(0)]],
        uint3   tgpig [[threadgroup_position_in_grid]],
        uint3   ntpg  [[threadgroups_per_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort3 ntg   [[threads_per_threadgroup]]) {
    const uint ncols = args.ne00;
    const uint tid   = tpitg.x;
    const uint ntg_x = ntg.x;
    const uint lane  = tid & 31u;

    for (uint i = tid; i < 2048u; i += ntg_x) {
        atomic_store_explicit(&l_histo[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint npart = ntpg.x;
    const uint chunk = ((ncols + npart - 1u) / npart + 3u) & ~3u;
    const uint lo    = min(tgpig.x * chunk, ncols);
    const uint hi    = min(lo + chunk, ncols);

    device const float * src0_row = (device const float *) src0;
    const uint lo4 = lo >> 2u;
    const uint hi4 = hi >> 2u;
    device const float4 * src4 = (device const float4 *) src0_row;

    for (uint i = lo4 + tid; i < hi4; i += ntg_x) {
        const float4 v = src4[i];
        ggml_top_k_histo_add_simd(l_histo, ggml_top_k_f2ui(v.x) >> 21u, lane);
        ggml_top_k_histo_add_simd(l_histo, ggml_top_k_f2ui(v.y) >> 21u, lane);
        ggml_top_k_histo_add_simd(l_histo, ggml_top_k_f2ui(v.z) >> 21u, lane);
        ggml_top_k_histo_add_simd(l_histo, ggml_top_k_f2ui(v.w) >> 21u, lane);
    }
    for (uint i = (hi4 << 2u) + tid; i < hi; i += ntg_x) {
        const uint b = ggml_top_k_f2ui(src0_row[i]) >> 21u;
        atomic_fetch_add_explicit(&l_histo[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 2048u; i += ntg_x) {
        const uint c = atomic_load_explicit(&l_histo[i], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(&scratch[TOPK_DEC_HISTO_OFF + i], c, memory_order_relaxed);
        }
    }
}

kernel void kernel_top_k_dec_select(
        constant ggml_metal_kargs_top_k & args,
        device uint * scratch,
        ushort3 tpitg [[thread_position_in_threadgroup]]) {
    const uint top_k = args.top_k;
    const uint tid   = tpitg.x;
    const uint lane  = tid & 31u;
    const uint wg    = tid >> 5u;

    threadgroup uint sg_totals[8];

    const uint top = 2047u - 8u * tid;
    uint c[8];
    uint sum = 0u;
    for (uint j = 0u; j < 8u; ++j) {
        c[j] = scratch[TOPK_DEC_HISTO_OFF + top - j];
        sum += c[j];
    }
    const uint sg_excl = simd_prefix_exclusive_sum(sum);
    const uint sg_tot  = simd_sum(sum);
    if (lane == 0u) {
        sg_totals[wg] = sg_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u;
    for (uint s = 0u; s < wg; ++s) {
        sg_base += sg_totals[s];
    }
    uint acc = sg_base + sg_excl;
    if (acc < top_k && acc + sum >= top_k) {
        for (uint j = 0u; j < 8u; ++j) {
            if (acc + c[j] >= top_k) {
                scratch[TOPK_DEC_STATE_OFF + 0u] = top - j;       // b0
                scratch[TOPK_DEC_STATE_OFF + 1u] = acc;           // above_total
                scratch[TOPK_DEC_STATE_OFF + 2u] = top_k - acc;   // desired_rem
                break;
            }
            acc += c[j];
        }
    }
}

kernel void kernel_top_k_dec_filter(
        constant ggml_metal_kargs_top_k & args,
        device const char  * src0,
        device int32_t     * dst,
        device atomic_uint * scratch,
        uint3   tgpig [[threadgroup_position_in_grid]],
        uint3   ntpg  [[threadgroups_per_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort3 ntg   [[threads_per_threadgroup]]) {
    const uint ncols = args.ne00;
    const uint tid   = tpitg.x;
    const uint ntg_x = ntg.x;
    const uint b0    = atomic_load_explicit(&scratch[TOPK_DEC_STATE_OFF + 0u], memory_order_relaxed);
    const uint npart = ntpg.x;
    const uint chunk = ((ncols + npart - 1u) / npart + 3u) & ~3u;
    const uint lo    = min(tgpig.x * chunk, ncols);
    const uint hi    = min(lo + chunk, ncols);

    device const float * src0_row  = (device const float *) src0;
    device uint        * cand_keys = (device uint *)    (scratch + TOPK_DEC_CAND_OFF);
    device int32_t     * cand_idxs = (device int32_t *) (scratch + TOPK_DEC_CAND_OFF + ncols);

    const uint lo4 = lo >> 2u;
    const uint hi4 = hi >> 2u;
    device const float4 * src4 = (device const float4 *) src0_row;

    for (uint i = lo4 + tid; i < hi4; i += ntg_x) {
        const float4 v = src4[i];
        const uint base_i = i << 2u;
        const uint ks[4] = {
            ggml_top_k_f2ui(v.x), ggml_top_k_f2ui(v.y),
            ggml_top_k_f2ui(v.z), ggml_top_k_f2ui(v.w)
        };
        FOR_UNROLL (uint u = 0u; u < 4u; ++u) {
            const uint k = ks[u];
            const uint b = k >> 21u;
            if (b > b0) {
                const uint p = atomic_fetch_add_explicit(&scratch[TOPK_DEC_STATE_OFF + 4u], 1u, memory_order_relaxed);
                dst[p] = (int32_t) (base_i + u);
            } else if (b == b0) {
                const uint p = atomic_fetch_add_explicit(&scratch[TOPK_DEC_STATE_OFF + 3u], 1u, memory_order_relaxed);
                cand_keys[p] = k;
                cand_idxs[p] = (int32_t) (base_i + u);
            }
        }
    }
    for (uint i = (hi4 << 2u) + tid; i < hi; i += ntg_x) {
        const uint k = ggml_top_k_f2ui(src0_row[i]);
        const uint b = k >> 21u;
        if (b > b0) {
            const uint p = atomic_fetch_add_explicit(&scratch[TOPK_DEC_STATE_OFF + 4u], 1u, memory_order_relaxed);
            dst[p] = (int32_t) i;
        } else if (b == b0) {
            const uint p = atomic_fetch_add_explicit(&scratch[TOPK_DEC_STATE_OFF + 3u], 1u, memory_order_relaxed);
            cand_keys[p] = k;
            cand_idxs[p] = (int32_t) i;
        }
    }
}

kernel void kernel_top_k_dec_finish(
        constant ggml_metal_kargs_top_k & args,
        device int32_t * dst,
        device uint    * scratch,
        threadgroup atomic_uint * histo [[threadgroup(0)]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort3 ntg   [[threads_per_threadgroup]]) {
    const uint tid     = tpitg.x;
    const uint ntg_x   = ntg.x;
    const uint ncols   = args.ne00;
    const uint b0      = scratch[TOPK_DEC_STATE_OFF + 0u];
    const uint above   = scratch[TOPK_DEC_STATE_OFF + 1u];
    uint       desired = scratch[TOPK_DEC_STATE_OFF + 2u];
    const uint ncand   = scratch[TOPK_DEC_STATE_OFF + 3u];

    if (desired == 0u || ncand == 0u) {
        return;
    }

    device const uint    * cand_keys = scratch + TOPK_DEC_CAND_OFF;
    device const int32_t * cand_idxs = (device const int32_t *) (scratch + TOPK_DEC_CAND_OFF + ncols);

    if (ncand <= desired) {
        for (uint i = tid; i < ncand; i += ntg_x) {
            dst[above + i] = cand_idxs[i];
        }
        return;
    }

    const uint lane = tid & 31u;
    const uint wg   = tid >> 5u;

    threadgroup uint sg_totals[32];
    threadgroup uint sh_bucket;
    threadgroup uint sh_above;
    threadgroup atomic_uint sh_w_above;
    threadgroup atomic_uint sh_w_tie;

    uint prefix = b0 << 21u;
    const int  shifts[2]   = { 10, 0 };
    const uint bin_cnts[2] = { 2048u, 1024u };
    const uint bin_msks[2] = { 0x7FFu, 0x3FFu };
    const uint hi_masks[2] = { 0xFFE00000u, 0xFFFFFC00u };

    for (int pass = 0; pass < 2; ++pass) {
        const int  shift = shifts[pass];
        const uint nbins = bin_cnts[pass];
        const uint bmask = bin_msks[pass];
        const uint hi_mask   = hi_masks[pass];
        const uint prefix_hi = prefix & hi_mask;

        for (uint i = tid; i < nbins; i += ntg_x) {
            atomic_store_explicit(&histo[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < ncand; i += ntg_x) {
            const uint k = cand_keys[i];
            if ((k & hi_mask) == prefix_hi) {
                atomic_fetch_add_explicit(&histo[(k >> uint(shift)) & bmask], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint c[8];
        uint sum = 0u;
        uint sg_excl = 0u;
        const uint per_th = nbins >> 8u;
        const uint top = (nbins - 1u) - per_th * tid;
        if (tid < 256u) {
            for (uint j = 0u; j < per_th; ++j) {
                c[j] = atomic_load_explicit(&histo[top - j], memory_order_relaxed);
                sum += c[j];
            }
            sg_excl = simd_prefix_exclusive_sum(sum);
            const uint sg_tot = simd_sum(sum);
            if (lane == 0u) {
                sg_totals[wg] = sg_tot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256u) {
            uint sg_base = 0u;
            for (uint s = 0u; s < wg; ++s) {
                sg_base += sg_totals[s];
            }
            uint acc = sg_base + sg_excl;
            if (acc < desired && acc + sum >= desired) {
                for (uint j = 0u; j < per_th; ++j) {
                    if (acc + c[j] >= desired) {
                        sh_bucket = top - j;
                        sh_above  = acc;
                        break;
                    }
                    acc += c[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prefix  |= sh_bucket << uint(shift);
        desired -= sh_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint threshold = prefix;
    const uint rem_total = scratch[TOPK_DEC_STATE_OFF + 2u];
    const uint above_in_cand = rem_total - desired; // number of candidates strictly > threshold

    if (tid == 0u) {
        atomic_store_explicit(&sh_w_above, 0u, memory_order_relaxed);
        atomic_store_explicit(&sh_w_tie,   0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < ncand; i += ntg_x) {
        const uint k = cand_keys[i];
        if (k > threshold) {
            const uint p = atomic_fetch_add_explicit(&sh_w_above, 1u, memory_order_relaxed);
            dst[above + p] = cand_idxs[i];
        } else if (k == threshold) {
            const uint p = atomic_fetch_add_explicit(&sh_w_tie, 1u, memory_order_relaxed);
            if (p < desired) {
                dst[above + above_in_cand + p] = cand_idxs[i];
            }
        }
    }
}

// fused SOFT_MAX or sqrt(softplus) + top-k + GET_ROWS (+ optional norm/scale) for MoE routing.
// One SIMDgroup handles one token row; n_expert is limited to 1024 by the host.
kernel void kernel_topk_moe_f32(
        constant   ggml_metal_kargs_topk_moe & args,
        device const char * src0,
        device       float * weights,
        device      int32_t * ids,
        device const float * probs_bias,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    const int row = (int) tgpig.x;
    if (row >= args.ne01) {
        return;
    }

    const int n_expert   = FC_topk_moe_n_expert;
    const int top_k      = FC_topk_moe_top_k;
    const int lane       = (int) tiisg;
    const int n_per_lane = (n_expert + 31) / 32;

    device const float * logits_row = (device const float *) (src0 + row * args.nb01);
    device       float * weights_row = weights + row * top_k;
    device      int32_t * ids_row   = ids + row * (args.nb1_ids / sizeof(int32_t));

    float wt[32];
    float output_weights[32];
    FOR_UNROLL (int i = 0; i < 32; ++i) {
        wt[i]            = -INFINITY;
        output_weights[i] = 0.0f;
    }

    for (int i = lane; i < n_expert; i += 32) {
        const float v = logits_row[i];
        wt[i / 32] = isnan(v) ? -FLT_MAX : v;
    }

    if (FC_topk_moe_gating == 1) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const float v = wt[i];
            wt[i] = sqrt(v > 20.0f ? v : log(1.0f + exp(v)));
        }
    } else if (FC_topk_moe_gating == 2) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] = 1.0f / (1.0f + exp(-wt[i]));
        }
    } else {
        // softmax over the expert logits
        float max_val = -INFINITY;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            max_val = max(max_val, wt[i]);
        }
        max_val = simd_max(max_val);

        float sum_val = 0.0f;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] = exp(wt[i] - max_val);
            sum_val += wt[i];
        }
        sum_val = simd_sum(sum_val);

        const float inv_sum = 1.0f / sum_val;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] *= inv_sum;
        }
    }

    // the ranking keys add the selection bias, the output weights stay unbiased
    float sel[32];
    if (FC_topk_moe_pbias) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const int expert = lane + i * 32;
            sel[i] = expert < n_expert ? wt[i] + probs_bias[expert] : -INFINITY;
        }
    }

    float wt_sum = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float best_val  = -INFINITY;
        float best_key  = -INFINITY;
        int   best_expert = -1;

        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const int   expert = lane + i * 32;
            const float key    = FC_topk_moe_pbias ? sel[i] : wt[i];
            if (expert < n_expert && (key > best_key || (key == best_key && expert < best_expert))) {
                best_val    = wt[i];
                best_key    = key;
                best_expert = expert;
            }
        }

        FOR_UNROLL (int mask = 16; mask > 0; mask >>= 1) {
            const float val    = simd_shuffle_xor(best_val, mask);
            const float key    = simd_shuffle_xor(best_key, mask);
            const int   expert = simd_shuffle_xor(best_expert, mask);
            if (key > best_key || (key == best_key && expert < best_expert)) {
                best_val    = val;
                best_key    = key;
                best_expert = expert;
            }
        }

        if ((best_expert & 31) == lane) {
            wt[best_expert / 32] = -INFINITY;
            if (FC_topk_moe_pbias) {
                sel[best_expert / 32] = -INFINITY;
            }
        }

        if ((k & 31) == lane) {
            output_weights[k / 32] = best_val;
        }

        if ((best_expert & 31) == lane) {
            ids_row[k] = best_expert;
            if (FC_topk_moe_with_norm) {
                wt_sum += best_val;
            }
        }
    }

    if (FC_topk_moe_with_norm) {
        wt_sum = simd_sum(wt_sum);
        wt_sum = max(wt_sum, args.clamp) + args.bias;
        const float inv = 1.0f / wt_sum;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            output_weights[i] *= inv;
        }
    }

    FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
        const int idx = i * 32 + lane;
        if (idx < top_k) {
            weights_row[idx] = output_weights[i] * args.scale;
        }
    }
}

// fused MoE expert weighting + reduction: weighted = sum(experts[e] * weights[e]).
// The host guarantees all tensors are contiguous F32.
kernel void kernel_moe_reduce_f32(
        constant   ggml_metal_kargs_moe_reduce & args,
        device const float * experts,
        device const float * weights,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t token = tgpig.x;
    const int64_t col   = (int64_t) tgpig.y * ntg.x + tpitg.x;
    if (token >= args.ne02 || col >= args.ne00) {
        return;
    }

    const int n_expert_used = FC_moe_reduce_n_expert_used;

    const int64_t base = token * (int64_t) n_expert_used * args.ne00 + col;
    float sum = 0.0f;
    FOR_UNROLL (int e = 0; e < n_expert_used; ++e) {
        sum += experts[base + e * args.ne00] * weights[token * n_expert_used + e];
    }
    dst[token * args.ne00 + col] = sum;
}
