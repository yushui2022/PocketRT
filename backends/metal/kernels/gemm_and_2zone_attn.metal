// ============================================================================
// 2. ZERO-SPILL COALESCED MATRIX-CORE GEMMs (4 accumulators -> 0 stack spill!)
//    (A) prt_gemm_sg8x32:  BM=8, BN=32, BK=32, 1 simdgroup (32 thr) for M=8..32
//    (B) prt_gemm_sg32x32: BM=32, BN=32, BK=64, 4 simdgroups (128 thr) for M>32 & ViT
// ============================================================================

inline void dequant_row32_4lanes(
    device const uchar* w_row,
    uint k0,
    uint in_dim,
    uint sl, // 0..3 (each lane writes 8 elems of a 32-elem chunk!)
    threadgroup half* dst32
) {
    if (W_TYPE == 2u) {
        device const uchar* blk = w_row + ulong(k0 >> 5) * 18ul;
        const half d   = *reinterpret_cast<device const half*>(blk);
        const half m8d = d * half(-8.0h);
        const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + 2u + sl * 4u);
        *reinterpret_cast<threadgroup half4*>(dst32 + sl * 4u)       = fma(half4(q & 0x0Fu), d, m8d);
        *reinterpret_cast<threadgroup half4*>(dst32 + 16u + sl * 4u) = fma(half4(q >> 4),    d, m8d);
    } else if (W_TYPE == 3u) {
        device const uchar* blk = w_row + ulong(k0 >> 5) * 20ul;
        const half d   = *reinterpret_cast<device const half*>(blk);
        const half m   = *reinterpret_cast<device const half*>(blk + 2u);
        const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + 4u + sl * 4u);
        *reinterpret_cast<threadgroup half4*>(dst32 + sl * 4u)       = fma(half4(q & 0x0Fu), d, m);
        *reinterpret_cast<threadgroup half4*>(dst32 + 16u + sl * 4u) = fma(half4(q >> 4),    d, m);
    } else if (W_TYPE == 6u) {
        device const uchar* blk = w_row + ulong(k0 >> 5) * 22ul;
        const half d = *reinterpret_cast<device const half*>(blk);
        const uchar4 hb = *reinterpret_cast<device const packed_uchar4*>(blk + 2u);
        const uint qh = uint(hb.x) | (uint(hb.y) << 8) | (uint(hb.z) << 16) | (uint(hb.w) << 24);
        const uint xs = sl * 4u;
        const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + 6u + xs);
        const uint hl = (qh >> xs) & 0xFu, hh = (qh >> (xs + 16u)) & 0xFu;
        const half4 olo = half4((hl & 1u) ? 0.0h : -16.0h, (hl & 2u) ? 0.0h : -16.0h, (hl & 4u) ? 0.0h : -16.0h, (hl & 8u) ? 0.0h : -16.0h);
        const half4 ohi = half4((hh & 1u) ? 0.0h : -16.0h, (hh & 2u) ? 0.0h : -16.0h, (hh & 4u) ? 0.0h : -16.0h, (hh & 8u) ? 0.0h : -16.0h);
        *reinterpret_cast<threadgroup half4*>(dst32 + xs)       = (half4(q & 0x0Fu) + olo) * d;
        *reinterpret_cast<threadgroup half4*>(dst32 + 16u + xs) = (half4(q >> 4)    + ohi) * d;
    } else if (W_TYPE == 7u) {
        device const uchar* blk = w_row + ulong(k0 >> 5) * 24ul;
        const half d = *reinterpret_cast<device const half*>(blk);
        const half m = *reinterpret_cast<device const half*>(blk + 2u);
        const uchar4 hb = *reinterpret_cast<device const packed_uchar4*>(blk + 4u);
        const uint qh = uint(hb.x) | (uint(hb.y) << 8) | (uint(hb.z) << 16) | (uint(hb.w) << 24);
        const uint xs = sl * 4u;
        const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + 8u + xs);
        const uint hl = (qh >> xs) & 0xFu, hh = (qh >> (xs + 16u)) & 0xFu;
        const half4 olo = half4((hl & 1u) ? 16.0h : 0.0h, (hl & 2u) ? 16.0h : 0.0h, (hl & 4u) ? 16.0h : 0.0h, (hl & 8u) ? 16.0h : 0.0h);
        const half4 ohi = half4((hh & 1u) ? 16.0h : 0.0h, (hh & 2u) ? 16.0h : 0.0h, (hh & 4u) ? 16.0h : 0.0h, (hh & 8u) ? 16.0h : 0.0h);
        *reinterpret_cast<threadgroup half4*>(dst32 + xs)       = fma(half4(q & 0x0Fu) + olo, d, m);
        *reinterpret_cast<threadgroup half4*>(dst32 + 16u + xs) = fma(half4(q >> 4)    + ohi, d, m);
    } else if (W_TYPE == 8u) {
        device const uchar* blk = w_row + ulong(k0 >> 5) * 34ul;
        const half d = *reinterpret_cast<device const half*>(blk);
        const uint c0 = sl * 8u;
        const char4 q0 = *reinterpret_cast<device const packed_char4*>(blk + 2u + c0);
        const char4 q1 = *reinterpret_cast<device const packed_char4*>(blk + 6u + c0);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = half4(q0) * d;
        *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = half4(q1) * d;
    } else if (W_TYPE == 10u) {
        device const uchar* blk = w_row + ulong(k0 >> 8) * 84ul;
        const uint sub   = (k0 >> 5) & 7u;
        const uint hi    = sub >> 2;
        const uint shift = (sub & 3u) * 2u;
        const uint s     = sub * 2u + (sl >> 1);
        const uint c0    = sl * 8u;
        const float d    = float(*reinterpret_cast<device const half*>(blk + 80ul));
        const float dm   = float(*reinterpret_cast<device const half*>(blk + 82ul));
        const uchar sc   = blk[s];
        const half ds    = half(d * float(sc & 0x0Fu));
        const half ms    = half(-dm * float(sc >> 4));
        device const uchar* qp = blk + 16ul + ulong(hi * 32u + c0);
        const uchar4 q0 = ((*reinterpret_cast<device const packed_uchar4*>(qp))      >> shift) & uchar(3u);
        const uchar4 q1 = ((*reinterpret_cast<device const packed_uchar4*>(qp + 4u)) >> shift) & uchar(3u);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = fma(half4(q0), ds, ms);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = fma(half4(q1), ds, ms);
    } else if (W_TYPE == 11u) {
        device const uchar* blk = w_row + ulong(k0 >> 8) * 110ul;
        const uint sub   = (k0 >> 5) & 7u;
        const uint hi    = sub >> 2;
        const uint shift = (sub & 3u) * 2u;
        const uint s     = sub * 2u + (sl >> 1);
        const uint c0    = sl * 8u;
        const uchar hm_m = uchar(1u << sub);
        const float d    = float(*reinterpret_cast<device const half*>(blk + 108ul));
        const uchar lo   = (s < 8u) ? (blk[96u + s] & 0x0Fu) : (blk[96u + s - 8u] >> 4);
        const uchar hb   = (blk[104u + (s & 3u)] >> ((s >> 2) * 2u)) & 3u;
        const half dsc   = half(d * float(int(lo | (hb << 4)) - 32));
        device const uchar* qp = blk + 32ul + ulong(hi * 32u + c0);
        device const uchar* hp = blk + ulong(c0);
        const uchar4 q0 = ((*reinterpret_cast<device const packed_uchar4*>(qp))      >> shift) & uchar(3u);
        const uchar4 h0 = (*reinterpret_cast<device const packed_uchar4*>(hp))       & hm_m;
        const uchar4 q1 = ((*reinterpret_cast<device const packed_uchar4*>(qp + 4u)) >> shift) & uchar(3u);
        const uchar4 h1 = (*reinterpret_cast<device const packed_uchar4*>(hp + 4u))  & hm_m;
        *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = half4(int4(q0) - select(int4(4), int4(0), h0 != uchar4(0))) * dsc;
        *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = half4(int4(q1) - select(int4(4), int4(0), h1 != uchar4(0))) * dsc;
    } else if (W_TYPE == 12u) {
        device const uchar* blk = w_row + ulong(k0 >> 8) * 144ul;
        const uint s   = (k0 >> 5) & 7u;
        const uint grp = s >> 1;
        const uint hi  = s & 1u;
        const float d  = float(*reinterpret_cast<device const half*>(blk));
        const float dm = float(*reinterpret_cast<device const half*>(blk + 2ul));
        uchar scv = (s < 4u) ? (blk[4u + s] & 63u) : uchar((blk[8u + s] & 0x0Fu) | ((blk[s] >> 6) << 4));
        uchar mnv = (s < 4u) ? (blk[8u + s] & 63u) : uchar((blk[8u + s] >> 4)    | ((blk[4u + s] >> 6) << 4));
        const half ds = half(d * float(scv));
        const half ms = half(-dm * float(mnv));
        const uint c0 = sl * 8u;
        device const uchar* qp = blk + 16ul + ulong(grp) * 32ul + c0;
        const uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(qp);
        const uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(qp + 4u);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = fma(hi ? half4(q0 >> 4) : half4(q0 & 0x0Fu), ds, ms);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = fma(hi ? half4(q1 >> 4) : half4(q1 & 0x0Fu), ds, ms);
    } else if (W_TYPE == 13u) {
        device const uchar* blk = w_row + ulong(k0 >> 8) * 176ul;
        const uint s   = (k0 >> 5) & 7u;
        const uint grp = s >> 1;
        const uint hi  = s & 1u;
        const float d  = float(*reinterpret_cast<device const half*>(blk));
        const float dm = float(*reinterpret_cast<device const half*>(blk + 2ul));
        uchar scv = (s < 4u) ? (blk[4u + s] & 63u) : uchar((blk[8u + s] & 0x0Fu) | ((blk[s] >> 6) << 4));
        uchar mnv = (s < 4u) ? (blk[8u + s] & 63u) : uchar((blk[8u + s] >> 4)    | ((blk[4u + s] >> 6) << 4));
        const half ds = half(d * float(scv));
        const half ms = half(-dm * float(mnv));
        const uint c0 = sl * 8u;
        device const uchar* qp = blk + 48ul + ulong(grp) * 32ul + c0;
        device const uchar* hp = blk + 16ul + c0;
        const uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(qp);
        const uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(qp + 4u);
        const uchar4 h0 = *reinterpret_cast<device const packed_uchar4*>(hp);
        const uchar4 h1 = *reinterpret_cast<device const packed_uchar4*>(hp + 4u);
        const uchar4 v0 = (hi ? (q0 >> 4) : (q0 & 0x0Fu)) | (((h0 >> s) & uchar(1u)) << 4);
        const uchar4 v1 = (hi ? (q1 >> 4) : (q1 & 0x0Fu)) | (((h1 >> s) & uchar(1u)) << 4);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = fma(half4(v0), ds, ms);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = fma(half4(v1), ds, ms);
    } else if (W_TYPE == 14u) {
        device const uchar* blk = w_row + ulong(k0 >> 8) * 210ul;
        const uint sub      = (k0 >> 5) & 7u;
        const uint half_idx = sub >> 2;
        const uint quad     = sub & 3u;
        const float d       = float(*reinterpret_cast<device const half*>(blk + 208ul));
        const uint c0       = sl * 8u;
        const uint sc_idx   = half_idx * 8u + quad * 2u + (sl >> 1);
        const half dsc      = half(d * float(as_type<char>(blk[192u + sc_idx])));
        const half m32      = dsc * half(-32.0h);
        const ulong qlo     = ulong(half_idx * 64u + ((quad & 1u) ? 32u : 0u) + c0);
        const ulong qho     = 128ul + ulong(half_idx * 32u + c0);
        const uchar nsh     = uchar((quad >= 2u) ? 4u : 0u);
        const uchar qsh     = uchar(quad * 2u);
        for (uint j = 0; j < 8u; j += 4u) {
            const uchar4 ql = *reinterpret_cast<device const packed_uchar4*>(blk + qlo + j);
            const uchar4 qh = *reinterpret_cast<device const packed_uchar4*>(blk + qho + j);
            const half4 q6  = half4(((ql >> nsh) & uchar(0x0Fu)) | (((qh >> qsh) & uchar(3u)) << 4));
            *reinterpret_cast<threadgroup half4*>(dst32 + c0 + j) = fma(q6, dsc, m32);
        }
    } else if (W_TYPE == 20u) {
        device const uchar* blk = w_row + ulong(k0 >> 5) * 18ul;
        const float d  = float(*reinterpret_cast<device const half*>(blk));
        const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + 2u + sl * 4u);
        *reinterpret_cast<threadgroup half4*>(dst32 + sl * 4u)       = half4(iq4nl_lut4(q & 0x0Fu) * d);
        *reinterpret_cast<threadgroup half4*>(dst32 + 16u + sl * 4u) = half4(iq4nl_lut4(q >> 4)    * d);
    } else if (W_TYPE == 23u) {
        device const uchar* blk = w_row + ulong(k0 >> 8) * 136ul;
        const uint ib  = (k0 >> 5) & 7u;
        const float d  = float(*reinterpret_cast<device const half*>(blk));
        const ushort sh = *reinterpret_cast<device const ushort*>(blk + 2ul);
        const int ls   = int((blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0x0Fu) | int(((sh >> (2u * ib)) & 3u) << 4);
        const float dl = d * float(ls - 32);
        const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + 8ul + ulong(ib * 16u + sl * 4u));
        *reinterpret_cast<threadgroup half4*>(dst32 + sl * 4u)       = half4(iq4nl_lut4(q & 0x0Fu) * dl);
        *reinterpret_cast<threadgroup half4*>(dst32 + 16u + sl * 4u) = half4(iq4nl_lut4(q >> 4)    * dl);
    } else if (W_TYPE == 1u) {
        const uint c0 = sl * 8u;
        device const half* hp = reinterpret_cast<device const half*>(w_row) + k0 + c0;
        if ((k0 + c0 + 7u) < in_dim) {
            *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = *reinterpret_cast<device const packed_half4*>(hp);
            *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = *reinterpret_cast<device const packed_half4*>(hp + 4u);
        } else {
            for (uint j = 0; j < 8u; ++j) dst32[c0 + j] = ((k0 + c0 + j) < in_dim) ? hp[j] : half(0.0h);
        }
    } else if (W_TYPE == 30u) {
        const uint c0 = sl * 8u;
        device const ushort* bp = reinterpret_cast<device const ushort*>(w_row) + k0 + c0;
        if ((k0 + c0 + 7u) < in_dim) {
            for (uint j = 0; j < 8u; j += 4u) {
                const ushort4 u = *reinterpret_cast<device const packed_ushort4*>(bp + j);
                const float4 fv = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                                         as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
                *reinterpret_cast<threadgroup half4*>(dst32 + c0 + j) = half4(clamp(fv, -65504.0f, 65504.0f));
            }
        } else {
            for (uint j = 0; j < 8u; ++j)
                dst32[c0 + j] = ((k0 + c0 + j) < in_dim) ? half(clamp(as_type<float>(uint(bp[j]) << 16), -65504.0f, 65504.0f)) : half(0.0h);
        }
    } else {
        const uint c0 = sl * 8u;
        device const float* fp = reinterpret_cast<device const float*>(w_row) + k0 + c0;
        if ((k0 + c0 + 7u) < in_dim) {
            *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = half4(clamp(*reinterpret_cast<device const packed_float4*>(fp), -65504.0f, 65504.0f));
            *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = half4(clamp(*reinterpret_cast<device const packed_float4*>(fp + 4u), -65504.0f, 65504.0f));
        } else {
            for (uint j = 0; j < 8u; ++j)
                dst32[c0 + j] = ((k0 + c0 + j) < in_dim) ? half(clamp(fp[j], -65504.0f, 65504.0f)) : half(0.0h);
        }
    }
}

inline ulong type_rstride(uint in_dim) {
    return type_rstride_wt(in_dim, W_TYPE);
}

// (A) 1-Simdgroup Coalesced Matrix-Core GEMM (BM=8, BN=32, BK=32, 32 threads, ZERO stack spill!)
kernel void prt_gemm_sg8x32(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 8u;
    if (n0 >= p.out_dim || m0 >= p.batch_m) return;

    threadgroup half  sa[8 * 36];   // 576 B
    threadgroup half  sb[32 * 36];  // 2304 B
    threadgroup float sc[64];       // 256 B -> ONLY 3.1 KB TOTAL!

    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = c0, c2 = c0, c3 = c0;

    const uint r8   = tiisg >> 2;        // 0..7
    const uint sl   = tiisg & 3u;        // 0..3 (4 consecutive lanes per row -> coalesced!)
    const uint col8 = sl * 8u;
    const ulong rs  = type_rstride(p.in_dim);
    const bool mv   = (m0 + r8) < p.batch_m;
    device const float* xr = mv ? (x + ulong(m0 + r8) * ulong(p.in_dim)) : nullptr;

    for (uint k0 = 0; k0 < p.in_dim; k0 += 32u) {
        threadgroup half* sad = sa + r8 * 36u + col8;
        if (mv && (k0 + col8 + 7u) < p.in_dim) {
            *reinterpret_cast<threadgroup half4*>(sad)      = half4(clamp(*reinterpret_cast<device const packed_float4*>(xr + k0 + col8), -65504.0f, 65504.0f));
            *reinterpret_cast<threadgroup half4*>(sad + 4u) = half4(clamp(*reinterpret_cast<device const packed_float4*>(xr + k0 + col8 + 4u), -65504.0f, 65504.0f));
        } else {
            for (uint j = 0; j < 8u; ++j)
                sad[j] = (mv && (k0 + col8 + j) < p.in_dim) ? half(clamp(xr[k0 + col8 + j], -65504.0f, 65504.0f)) : half(0.0h);
        }

        // 4 coalesced passes of 8 rows x 4 lanes = 32 rows of B!
        for (uint pass = 0; pass < 4u; ++pass) {
            const uint br = pass * 8u + r8;
            threadgroup half* sbd = sb + br * 36u;
            if ((n0 + br) < p.out_dim) {
                dequant_row32_4lanes(w_raw + p.w_off + ulong(n0 + br) * rs, k0, p.in_dim, sl, sbd);
            } else {
                *reinterpret_cast<threadgroup half4*>(sbd + col8)      = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sbd + col8 + 4u) = half4(0.0h);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a, b0, b1, b2, b3;
            simdgroup_load(a,  sa + kk, 36, ulong2(0), false);
            simdgroup_load(b0, sb + 0u  * 36u + kk, 36, ulong2(0), true);
            simdgroup_load(b1, sb + 8u  * 36u + kk, 36, ulong2(0), true);
            simdgroup_load(b2, sb + 16u * 36u + kk, 36, ulong2(0), true);
            simdgroup_load(b3, sb + 24u * 36u + kk, 36, ulong2(0), true);
            simdgroup_multiply_accumulate(c0, a, b0, c0);
            simdgroup_multiply_accumulate(c1, a, b1, c1);
            simdgroup_multiply_accumulate(c2, a, b2, c2);
            simdgroup_multiply_accumulate(c3, a, b3, c3);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.mode == 0u && p.scale == 1.0f && (m0 + 8u) <= p.batch_m && (n0 + 32u) <= p.out_dim) {
        simdgroup_store(c0, y + ulong(m0) * ulong(p.out_dim) + ulong(n0 + 0u),  p.out_dim);
        simdgroup_store(c1, y + ulong(m0) * ulong(p.out_dim) + ulong(n0 + 8u),  p.out_dim);
        simdgroup_store(c2, y + ulong(m0) * ulong(p.out_dim) + ulong(n0 + 16u), p.out_dim);
        simdgroup_store(c3, y + ulong(m0) * ulong(p.out_dim) + ulong(n0 + 24u), p.out_dim);
    } else {
        simdgroup_float8x8 cs[4] = { c0, c1, c2, c3 };
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(cs[j], sc, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tiisg; idx < 64u; idx += 32u) {
                const uint gm = m0 + (idx >> 3);
                const uint gn = n0 + j * 8u + (idx & 7u);
                if (gm < p.batch_m && gn < p.out_dim) store_mv_out(y, w_raw, p, gm, gn, sc[idx]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// (B) 4-Simdgroup Coalesced Matrix-Core GEMM (BM=32, BN=32, BK=64, 128 threads, ZERO stack spill!)
kernel void prt_gemm_sg32x32(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tiisg                [[thread_index_in_simdgroup]],
    uint sgitg                [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 32u;
    if (n0 >= p.out_dim || m0 >= p.batch_m) return;

    threadgroup half sa[32 * 68]; // 4352 B
    threadgroup half sb[32 * 68]; // 4352 B -> TOTAL 8.7 KB (reuses sa for epilogue!)

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = c00, c10 = c00, c11 = c00;

    const uint sg_m = (sgitg >> 1) * 16u;
    const uint sg_n = (sgitg & 1u) * 16u;
    const uint r16  = tid >> 3;        // 0..15
    const uint lane = tid & 7u;        // 0..7 (8 coalesced lanes per row = 64 elems!)
    const uint blk_rel = lane >> 2;    // 0 or 1 (32-elem sub-chunk)
    const uint sl   = lane & 3u;       // 0..3
    const ulong rs  = type_rstride(p.in_dim);

    for (uint k0 = 0; k0 < p.in_dim; k0 += 64u) {
        const uint k_sub = k0 + blk_rel * 32u;
        for (uint pass = 0; pass < 2u; ++pass) {
            const uint ar = pass * 16u + r16;
            const uint ac = lane * 8u;
            threadgroup half* sad = sa + ar * 68u + ac;
            if ((m0 + ar) < p.batch_m && (k0 + ac + 7u) < p.in_dim) {
                device const float* xp = x + ulong(m0 + ar) * ulong(p.in_dim) + k0 + ac;
                *reinterpret_cast<threadgroup half4*>(sad)      = half4(clamp(*reinterpret_cast<device const packed_float4*>(xp), -65504.0f, 65504.0f));
                *reinterpret_cast<threadgroup half4*>(sad + 4u) = half4(clamp(*reinterpret_cast<device const packed_float4*>(xp + 4u), -65504.0f, 65504.0f));
            } else {
                device const float* xp = ((m0 + ar) < p.batch_m) ? (x + ulong(m0 + ar) * ulong(p.in_dim)) : nullptr;
                for (uint j = 0; j < 8u; ++j)
                    sad[j] = (xp && (k0 + ac + j) < p.in_dim) ? half(clamp(xp[k0 + ac + j], -65504.0f, 65504.0f)) : half(0.0h);
            }
        }
        for (uint pass = 0; pass < 2u; ++pass) {
            const uint br = pass * 16u + r16;
            threadgroup half* sbd = sb + br * 68u + blk_rel * 32u;
            if ((n0 + br) < p.out_dim && k_sub < p.in_dim) {
                dequant_row32_4lanes(w_raw + p.w_off + ulong(n0 + br) * rs, k_sub, p.in_dim, sl, sbd);
            } else {
                const uint c0 = sl * 8u;
                *reinterpret_cast<threadgroup half4*>(sbd + c0)      = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sbd + c0 + 4u) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sa + (sg_m + 0u) * 68u + kk, 68, ulong2(0), false);
            simdgroup_load(a1, sa + (sg_m + 8u) * 68u + kk, 68, ulong2(0), false);
            simdgroup_load(b0, sb + (sg_n + 0u) * 68u + kk, 68, ulong2(0), true);
            simdgroup_load(b1, sb + (sg_n + 8u) * 68u + kk, 68, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.mode == 0u && p.scale == 1.0f && (m0 + 32u) <= p.batch_m && (n0 + 32u) <= p.out_dim) {
        simdgroup_store(c00, y + ulong(m0 + sg_m + 0u) * ulong(p.out_dim) + ulong(n0 + sg_n + 0u), p.out_dim);
        simdgroup_store(c01, y + ulong(m0 + sg_m + 0u) * ulong(p.out_dim) + ulong(n0 + sg_n + 8u), p.out_dim);
        simdgroup_store(c10, y + ulong(m0 + sg_m + 8u) * ulong(p.out_dim) + ulong(n0 + sg_n + 0u), p.out_dim);
        simdgroup_store(c11, y + ulong(m0 + sg_m + 8u) * ulong(p.out_dim) + ulong(n0 + sg_n + 8u), p.out_dim);
    } else {
        threadgroup float* sc_sg = reinterpret_cast<threadgroup float*>(sa) + sgitg * 64u;
        simdgroup_float8x8 cs[4] = { c00, c01, c10, c11 };
        for (uint t = 0; t < 4u; ++t) {
            simdgroup_store(cs[t], sc_sg, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tiisg; idx < 64u; idx += 32u) {
                const uint gm = m0 + sg_m + (t >> 1) * 8u + (idx >> 3);
                const uint gn = n0 + sg_n + (t & 1u) * 8u + (idx & 7u);
                if (gm < p.batch_m && gn < p.out_dim) store_mv_out(y, w_raw, p, gm, gn, sc_sg[idx]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// (C) Wide-M 4-Simdgroup Matrix-Core GEMM (BM=64, BN=32, BK=32, 128 threads, ONLY 6.75 KB SRAM!)
// Halves quantized weight DRAM traffic & unpacking ALU vs 32x32 on ViT vision (N=256..1024) & long prefill (M>=64)!
kernel void prt_gemm_sg64x32(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tiisg                [[thread_index_in_simdgroup]],
    uint sgitg                [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 64u;
    if (n0 >= p.out_dim || m0 >= p.batch_m) return;

    threadgroup half sa[64 * 36]; // 4608 B
    threadgroup half sb[32 * 36]; // 2304 B -> TOTAL 6.75 KB SRAM!

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = c00, c02 = c00, c03 = c00;
    simdgroup_float8x8 c10 = c00, c11 = c00, c12 = c00, c13 = c00;

    const uint sg_m = sgitg * 16u;
    const uint r32  = tid >> 2;        // 0..31
    const uint sl   = tid & 3u;        // 0..3 (4 coalesced lanes x 8 elems = 32 elems!)
    const uint col8 = sl * 8u;
    const ulong rs  = type_rstride(p.in_dim);

    const bool full_mn = ((m0 + 64u) <= p.batch_m) && ((n0 + 32u) <= p.out_dim);

    for (uint k0 = 0; k0 < p.in_dim; k0 += 32u) {
        if (W_TYPE == 1u && full_mn && (k0 + 32u) <= p.in_dim) {
            #pragma clang loop unroll(full)
            for (uint pass = 0; pass < 2u; ++pass) {
                const uint ar = pass * 32u + r32;
                device const float* xp = x + ulong(m0 + ar) * ulong(p.in_dim) + k0 + col8;
                threadgroup half* sad = sa + ar * 36u + col8;
                *reinterpret_cast<threadgroup half4*>(sad)      = half4(*reinterpret_cast<device const packed_float4*>(xp));
                *reinterpret_cast<threadgroup half4*>(sad + 4u) = half4(*reinterpret_cast<device const packed_float4*>(xp + 4u));
            }
            device const half* wp = reinterpret_cast<device const half*>(w_raw + p.w_off) + ulong(n0 + r32) * ulong(p.in_dim) + k0 + col8;
            threadgroup half* sbd = sb + r32 * 36u + col8;
            *reinterpret_cast<threadgroup half4*>(sbd)      = *reinterpret_cast<device const packed_half4*>(wp);
            *reinterpret_cast<threadgroup half4*>(sbd + 4u) = *reinterpret_cast<device const packed_half4*>(wp + 4u);
        } else {
            #pragma clang loop unroll(full)
            for (uint pass = 0; pass < 2u; ++pass) {
                const uint ar = pass * 32u + r32;
                threadgroup half* sad = sa + ar * 36u + col8;
                if ((m0 + ar) < p.batch_m && (k0 + col8 + 7u) < p.in_dim) {
                    device const float* xp = x + ulong(m0 + ar) * ulong(p.in_dim) + k0 + col8;
                    *reinterpret_cast<threadgroup half4*>(sad)      = half4(clamp(*reinterpret_cast<device const packed_float4*>(xp), -65504.0f, 65504.0f));
                    *reinterpret_cast<threadgroup half4*>(sad + 4u) = half4(clamp(*reinterpret_cast<device const packed_float4*>(xp + 4u), -65504.0f, 65504.0f));
                } else {
                    device const float* xp = ((m0 + ar) < p.batch_m) ? (x + ulong(m0 + ar) * ulong(p.in_dim)) : nullptr;
                    for (uint j = 0; j < 8u; ++j)
                        sad[j] = (xp && (k0 + col8 + j) < p.in_dim) ? half(clamp(xp[k0 + col8 + j], -65504.0f, 65504.0f)) : half(0.0h);
                }
            }
            // Single-pass 32-row x 4-lane weight dequantization reused across all 64 M rows!
            threadgroup half* sbd = sb + r32 * 36u;
            if ((n0 + r32) < p.out_dim) {
                dequant_row32_4lanes(w_raw + p.w_off + ulong(n0 + r32) * rs, k0, p.in_dim, sl, sbd);
            } else {
                *reinterpret_cast<threadgroup half4*>(sbd + col8)      = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sbd + col8 + 4u) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sa + (sg_m + 0u) * 36u + kk, 36, ulong2(0), false);
            simdgroup_load(a1, sa + (sg_m + 8u) * 36u + kk, 36, ulong2(0), false);
            simdgroup_load(b0, sb + 0u  * 36u + kk, 36, ulong2(0), true);
            simdgroup_load(b1, sb + 8u  * 36u + kk, 36, ulong2(0), true);
            simdgroup_load(b2, sb + 16u * 36u + kk, 36, ulong2(0), true);
            simdgroup_load(b3, sb + 24u * 36u + kk, 36, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02);
            simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12);
            simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.mode == 0u && p.scale == 1.0f && full_mn) {
        simdgroup_store(c00, y + ulong(m0 + sg_m + 0u) * ulong(p.out_dim) + ulong(n0 + 0u),  p.out_dim);
        simdgroup_store(c01, y + ulong(m0 + sg_m + 0u) * ulong(p.out_dim) + ulong(n0 + 8u),  p.out_dim);
        simdgroup_store(c02, y + ulong(m0 + sg_m + 0u) * ulong(p.out_dim) + ulong(n0 + 16u), p.out_dim);
        simdgroup_store(c03, y + ulong(m0 + sg_m + 0u) * ulong(p.out_dim) + ulong(n0 + 24u), p.out_dim);
        simdgroup_store(c10, y + ulong(m0 + sg_m + 8u) * ulong(p.out_dim) + ulong(n0 + 0u),  p.out_dim);
        simdgroup_store(c11, y + ulong(m0 + sg_m + 8u) * ulong(p.out_dim) + ulong(n0 + 8u),  p.out_dim);
        simdgroup_store(c12, y + ulong(m0 + sg_m + 8u) * ulong(p.out_dim) + ulong(n0 + 16u), p.out_dim);
        simdgroup_store(c13, y + ulong(m0 + sg_m + 8u) * ulong(p.out_dim) + ulong(n0 + 24u), p.out_dim);
    } else {
        // Zero-spill 32-lane coalesced epilogue (4 barriers instead of 16, 0 dynamic matrix array indexing!)
        threadgroup float* sc_sg = reinterpret_cast<threadgroup float*>(sa) + sgitg * 256u;
        const uint gn = n0 + tiisg;
        simdgroup_store(c00, sc_sg + 0u,  32);
        simdgroup_store(c01, sc_sg + 8u,  32);
        simdgroup_store(c02, sc_sg + 16u, 32);
        simdgroup_store(c03, sc_sg + 24u, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (gn < p.out_dim) {
            #pragma clang loop unroll(full)
            for (uint u = 0; u < 8u; ++u) {
                const uint gm = m0 + sg_m + u;
                if (gm < p.batch_m) store_mv_out(y, w_raw, p, gm, gn, sc_sg[u * 32u + tiisg]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(c10, sc_sg + 0u,  32);
        simdgroup_store(c11, sc_sg + 8u,  32);
        simdgroup_store(c12, sc_sg + 16u, 32);
        simdgroup_store(c13, sc_sg + 24u, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (gn < p.out_dim) {
            #pragma clang loop unroll(full)
            for (uint u = 0; u < 8u; ++u) {
                const uint gm = m0 + sg_m + 8u + u;
                if (gm < p.batch_m) store_mv_out(y, w_raw, p, gm, gn, sc_sg[u * 32u + tiisg]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 3. FUSED ON-GPU TRANSFORMER + HYBRID RECURRENT PRIMITIVES
// ============================================================================

struct RmsParams { ulong w_off; uint batch_m; uint dim; float eps; uint add_res; float res_scale; };
kernel void prt_rmsnorm(
    device const float* x     [[buffer(0)]],
    device const uchar* w_raw [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant RmsParams& p     [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tiisg                [[thread_index_in_simdgroup]],
    uint sgitg                [[simdgroup_index_in_threadgroup]]
) {
    if (tgid >= p.batch_m) return;
    device const float* xr = x + ulong(tgid) * ulong(p.dim);
    device float* yr       = y + ulong(tgid) * ulong(p.dim);
    device const float* wr = reinterpret_cast<device const float*>(w_raw + p.w_off);

    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 128u) { float v = xr[i]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    threadgroup float sbuf[4];
    if (tiisg == 0) sbuf[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(((sbuf[0] + sbuf[1]) + (sbuf[2] + sbuf[3])) / float(p.dim) + p.eps);
    if (p.add_res != 0u) {
        for (uint i = tid; i < p.dim; i += 128u) yr[i] = fma(xr[i] * inv * wr[i], p.res_scale, yr[i]);
    } else {
        for (uint i = tid; i < p.dim; i += 128u) yr[i] = xr[i] * inv * wr[i];
    }
}

// ULTRA-FUSED QK-Norm + RoPE/IMRoPE + Quantized KV-Write (Q8_0 / Q4_0 / Turbo3 Hadamard Lloyd-Max)
constant float kTurbo3Centroids[8] = {
    -2.1519927f, -1.3439093f, -0.7560052f, -0.2450942f,
     0.2450942f,  0.7560052f,  1.3439093f,  2.1519927f
};
constant float kTurbo3Bounds[7] = {
    -1.7479510f, -1.0499573f, -0.5005497f, 0.0f,
     0.5005497f,  1.0499573f,  1.7479510f
};

inline float turbo3_rht_sign(uint i) {
    uint h = (i + 0x9E3779B9u) * 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return (h & 1u) != 0u ? -1.0f : 1.0f;
}

// 100% Register-only Randomized Fast Walsh-Hadamard Transform across 32 SIMD lanes!
// Zero threadgroup SRAM traffic and zero simdgroup_barrier(mem_threadgroup) (immune to
// multi-simdgroup threadgroup fence quirks on Apple Paravirtual / M1-M5 GPUs & faster!).
inline void turbo3_rht_regs_32(thread float* reg, uint bph, uint hd, bool inverse, uint tiisg) {
    if (!inverse) {
        for (uint c = 0u; c < bph; ++c) reg[c] *= turbo3_rht_sign(c * 32u + tiisg);
    }
    // Intra-32 FWHT stages (len = 1, 2, 4, 8, 16) via pure register simd_shuffle_xor
    for (uint c = 0u; c < bph; ++c) {
        float x = reg[c];
        for (uint s = 1u; s < 32u; s <<= 1u) {
            const float peer = simd_shuffle_xor(x, s);
            x = ((tiisg & s) == 0u) ? (x + peer) : (peer - x);
        }
        reg[c] = x;
    }
    // Inter-32 FWHT stages (len = 32, 64, 128) strictly in-register when hd is a power of two
    const bool pow2 = ((hd & (hd - 1u)) == 0u);
    if (pow2 && bph > 1u) {
        for (uint stride = 1u; stride < bph; stride <<= 1u) {
            const uint step = stride << 1u;
            for (uint base = 0u; base < bph; base += step) {
                for (uint j = 0u; j < stride; ++j) {
                    const float a = reg[base + j];
                    const float b = reg[base + j + stride];
                    reg[base + j]          = a + b;
                    reg[base + j + stride] = a - b;
                }
            }
        }
    }
    const float inv_sqrt = rsqrt(float(pow2 ? hd : 32u));
    if (inverse) {
        for (uint c = 0u; c < bph; ++c) reg[c] *= inv_sqrt * turbo3_rht_sign(c * 32u + tiisg);
    } else {
        for (uint c = 0u; c < bph; ++c) reg[c] *= inv_sqrt;
    }
}

inline uint turbo3_encode_scalar(float z) {
    return uint(z >= kTurbo3Bounds[0]) + uint(z >= kTurbo3Bounds[1]) +
           uint(z >= kTurbo3Bounds[2]) + uint(z >= kTurbo3Bounds[3]) +
           uint(z >= kTurbo3Bounds[4]) + uint(z >= kTurbo3Bounds[5]) +
           uint(z >= kTurbo3Bounds[6]);
}

inline float turbo3_unpack_elem(device const uchar* blk, uint tiisg) {
    const float d = float(*reinterpret_cast<device const half*>(blk));
    const uint g  = tiisg >> 3;
    const uint j  = tiisg & 7u;
    const uint base = 2u + g * 3u;
    const uint u24 = uint(blk[base]) | (uint(blk[base + 1u]) << 8) | (uint(blk[base + 2u]) << 16);
    return d * kTurbo3Centroids[(u24 >> (j * 3u)) & 7u];
}

struct QkRopeKvParams {
    ulong qn_off;
    ulong kn_off;
    ulong k_layer_off;
    ulong v_layer_off;
    uint  batch_m;
    uint  start_pos;
    uint  nh;
    uint  nkv;
    uint  hd;
    uint  rope_dims;
    uint  rope_base;
    uint  flags; // bit0:neox, bit1:pos4d, bit2:qnorm, bit3:knorm, bit4:q4_kv, bit5:q_interleaved_gate, bit6:turbo3_kv, bit7:k8v3_kv
    int   sec0;
    int   sec1;
    int   sec2;
    int   sect_dims;
    float theta;
    float eps;
    uint  rope_scaling_type;
    uint  rope_orig_ctx;
    float rope_scaling_factor;
    float attn_temp_scale;
};

inline void quant_write_kv_head_regs(
    thread const float* reg,
    device uchar* kv_mmap,
    ulong layer_off,
    uint pos,
    uint nkv,
    uint kh,
    uint bph,
    uint kv_mode,
    uint tiisg
) {
    for (uint blk = 0; blk < bph; ++blk) {
        const float val = reg[blk];
        const ulong blk_idx = (ulong(pos) * ulong(nkv) + ulong(kh)) * ulong(bph) + ulong(blk);
        if (kv_mode == 2u) {
            device uchar* dst = kv_mmap + layer_off + blk_idx * 14ul;
            const float ss = simd_sum(val * val);
            const float d0 = sqrt(ss * 0.03125f);
            const float inv0 = (d0 > 0.0f) ? (1.0f / d0) : 0.0f;
            const float c0 = kTurbo3Centroids[turbo3_encode_scalar(val * inv0)];
            const float xc = simd_sum(val * c0);
            const float cc = simd_sum(c0 * c0);
            const float d_opt = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : d0;
            const half dh = half(d_opt);
            const float fd = float(dh);
            const float id = (fd > 0.0f) ? (1.0f / fd) : 0.0f;
            const uint code = turbo3_encode_scalar(val * id);
            uint pack = code << ((tiisg & 7u) * 3u);
            pack |= simd_shuffle_xor(pack, 1u);
            pack |= simd_shuffle_xor(pack, 2u);
            pack |= simd_shuffle_xor(pack, 4u);
            if (tiisg == 0u) *reinterpret_cast<device half*>(dst) = dh;
            if ((tiisg & 7u) == 0u) {
                const uint g = tiisg >> 3;
                dst[2u + g * 3u + 0u] = uchar(pack & 0xFFu);
                dst[2u + g * 3u + 1u] = uchar((pack >> 8) & 0xFFu);
                dst[2u + g * 3u + 2u] = uchar((pack >> 16) & 0xFFu);
            }
        } else if (kv_mode == 1u) {
            device uchar* dst = kv_mmap + layer_off + blk_idx * 18ul;
            const float amax = simd_max(fabs(val));
            const uint winner = simd_min((fabs(val) == amax) ? tiisg : 32u);
            const float max_val = simd_broadcast(val, winner);
            const float d = max_val / -8.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const uint q = uint(clamp(int(rint(val * id)) + 8, 0, 15));
            const uint q_hi = simd_shuffle_xor(q, 16u);
            if (tiisg == 0) *reinterpret_cast<device half*>(dst) = half(d);
            if (tiisg < 16u) dst[2u + tiisg] = uchar(q | (q_hi << 4));
        } else {
            device uchar* dst = kv_mmap + layer_off + blk_idx * 34ul;
            const float amax = simd_max(fabs(val));
            const float d = amax / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const char q = char(clamp(int(rint(val * id)), -127, 127));
            if (tiisg == 0) *reinterpret_cast<device half*>(dst) = half(d);
            dst[2u + tiisg] = as_type<uchar>(q);
        }
    }
}

inline float rope_inv_freq_msl(
    uint i,
    uint rope_dims,
    float theta,
    uint scaling_type,
    float factor,
    uint orig_ctx
) {
    const float base = pow(theta, -2.0f * float(i) / float(rope_dims));
    if (scaling_type == 0u || factor <= 1.0f) return base;
    if (scaling_type == 1u) return base / factor;
    const float kTwoPi   = 6.28318530717958647692f;
    const float l_orig   = float(orig_ctx > 0u ? orig_ctx : 4096u);
    const float log_base = 2.0f * log(theta);
    const float d_f      = float(rope_dims);
    const float low  = max(0.0f, floor(d_f * log(l_orig / (32.0f * kTwoPi)) / log_base));
    const float high = min(d_f - 1.0f, ceil(d_f * log(l_orig / kTwoPi) / log_base));
    const float ramp = clamp((float(i) - low) / max(high - low, 1e-3f), 0.0f, 1.0f);
    return base * (1.0f - ramp) + (base / factor) * ramp;
}

inline void apply_rope_hbuf(
    threadgroup float* hbuf,
    device const int* pos_4d,
    constant QkRopeKvParams& p,
    uint m,
    uint tiisg
) {
    const uint half_rot = p.rope_dims >> 1;
    const bool neox = (p.flags & 1u) != 0u;
    const bool use_pos4d = (p.flags & 2u) != 0u;
    for (uint i = tiisg; i < half_rot; i += 32u) {
        float pos = float(p.rope_base + m);
        if (use_pos4d) {
            device const int* p4 = pos_4d + ulong(m) * 4ul;
            const int sector = int(i) % p.sect_dims;
            if      (sector % 3 == 1 && sector < 3 * p.sec1) pos = float(p4[1]);
            else if (sector % 3 == 2 && sector < 3 * p.sec2) pos = float(p4[2]);
            else if (sector % 3 == 0 && sector < 3 * p.sec0) pos = float(p4[0]);
            else                                             pos = float(p4[3]);
        }
        const float ang = pos * rope_inv_freq_msl(i, p.rope_dims, p.theta,
                                                  p.rope_scaling_type, p.rope_scaling_factor, p.rope_orig_ctx);
        const float c = cos(ang), s = sin(ang);
        if (neox) {
            const float x0 = hbuf[i], x1 = hbuf[i + half_rot];
            hbuf[i]            = x0 * c - x1 * s;
            hbuf[i + half_rot] = x0 * s + x1 * c;
        } else {
            const float x0 = hbuf[2u * i], x1 = hbuf[2u * i + 1u];
            hbuf[2u * i]      = x0 * c - x1 * s;
            hbuf[2u * i + 1u] = x0 * s + x1 * c;
        }
    }
}

kernel void prt_qk_norm_rope_kv(
    device const float* q_src [[buffer(0)]],
    device float* q_dst       [[buffer(1)]],
    device float* k_src       [[buffer(2)]],
    device const float* v_src [[buffer(3)]],
    device const uchar* w_raw [[buffer(4)]],
    device const int* pos_4d  [[buffer(5)]],
    device uchar* kv_mmap     [[buffer(6)]],
    constant QkRopeKvParams& p [[buffer(7)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint hid = tgid.x;
    const uint m   = tgid.y;
    if (m >= p.batch_m) return;

    const uint hd = p.hd;
    const uint bph = hd >> 5;
    const uint k_mode = ((p.flags & 64u) != 0u) ? 2u : (((p.flags & 16u) != 0u) ? 1u : 0u);
    const uint v_mode = (((p.flags & 64u) != 0u) || ((p.flags & 128u) != 0u)) ? 2u : (((p.flags & 16u) != 0u) ? 1u : 0u);
    threadgroup float hbuf[256];
    float reg[8];

    if (hid < p.nh) {
        const bool interleaved = (p.flags & 32u) != 0u;
        const ulong q_stride = interleaved ? ulong(2u * hd) : ulong(hd);
        device const float* qs = q_src + (ulong(m) * ulong(p.nh) + ulong(hid)) * q_stride;
        float ss = 0.0f;
        for (uint i = tiisg; i < hd; i += 32u) {
            const float v = qs[i];
            hbuf[i] = v;
            ss = fma(v, v, ss);
        }
        if ((p.flags & 4u) != 0u) {
            const float inv = rsqrt(simd_sum(ss) / float(hd) + p.eps);
            device const float* qnw = reinterpret_cast<device const float*>(w_raw + p.qn_off);
            for (uint i = tiisg; i < hd; i += 32u) hbuf[i] *= inv * qnw[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        apply_rope_hbuf(hbuf, pos_4d, p, m, tiisg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0u; c < bph; ++c) reg[c] = hbuf[c * 32u + tiisg];
        if ((p.flags & 512u) == 0u && k_mode == 2u) turbo3_rht_regs_32(reg, bph, hd, false, tiisg);
        const float q_tscale = (p.attn_temp_scale > 0.0f && p.rope_orig_ctx > 0u)
            ? (1.0f + p.attn_temp_scale * log(1.0f + floor(float(p.rope_base + m) / float(p.rope_orig_ctx))))
            : 1.0f;
        device float* qd = q_dst + (ulong(m) * ulong(p.nh) + ulong(hid)) * ulong(hd);
        for (uint c = 0u; c < bph; ++c) qd[c * 32u + tiisg] = reg[c] * q_tscale;
    } else if (hid < p.nh + p.nkv) {
        const uint kh = hid - p.nh;
        device float* ks = k_src + (ulong(m) * ulong(p.nkv) + ulong(kh)) * ulong(hd);
        float ss = 0.0f;
        for (uint i = tiisg; i < hd; i += 32u) {
            const float v = ks[i];
            hbuf[i] = v;
            ss = fma(v, v, ss);
        }
        if ((p.flags & 8u) != 0u) {
            const float inv = rsqrt(simd_sum(ss) / float(hd) + p.eps);
            device const float* knw = reinterpret_cast<device const float*>(w_raw + p.kn_off);
            for (uint i = tiisg; i < hd; i += 32u) hbuf[i] *= inv * knw[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        apply_rope_hbuf(hbuf, pos_4d, p, m, tiisg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0u; c < bph; ++c) reg[c] = hbuf[c * 32u + tiisg];
        // Flag bit8 (256u) / bit9 (512u): export post-knorm, post-RoPE unrotated FP32 K in-place!
        if ((p.flags & (256u | 512u)) != 0u) {
            for (uint c = 0u; c < bph; ++c) ks[c * 32u + tiisg] = reg[c];
            if ((p.flags & 512u) != 0u) return;
        }
        if (k_mode == 2u) turbo3_rht_regs_32(reg, bph, hd, false, tiisg);
        quant_write_kv_head_regs(reg, kv_mmap, p.k_layer_off, p.start_pos + m, p.nkv, kh, bph, k_mode, tiisg);
    } else if (hid < p.nh + 2u * p.nkv) {
        const uint vh = hid - p.nh - p.nkv;
        device const float* vs = v_src + (ulong(m) * ulong(p.nkv) + ulong(vh)) * ulong(hd);
        for (uint c = 0u; c < bph; ++c) reg[c] = vs[c * 32u + tiisg];
        if (v_mode == 2u) turbo3_rht_regs_32(reg, bph, hd, false, tiisg);
        quant_write_kv_head_regs(reg, kv_mmap, p.v_layer_off, p.start_pos + m, p.nkv, vh, bph, v_mode, tiisg);
    }
}

// Compile-time HeadDim-Specialized 8-SG Online-Softmax GQA (zero register spill, dynamic smem!)
struct GqaParams {
    ulong k_layer_off;
    ulong v_layer_off;
    uint  batch_m;
    uint  start_pos;
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  kv_mode; // low 8b: 0=Q8_0, 1=Q4_0, 2=Turbo3, 3=K8V3; high 24b: sliding_window (0 = full causal)
    float scale;
};
kernel void prt_gqa_attn(
    device const float* q_buf   [[buffer(0)]],
    device const uchar* kv_mmap [[buffer(1)]],
    device float* attn_out      [[buffer(2)]],
    constant GqaParams& p       [[buffer(3)]],
    threadgroup float* sg_acc   [[threadgroup(0)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tiisg                  [[thread_index_in_simdgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= p.n_heads || m >= p.batch_m) return;

    const uint kv_mode  = p.kv_mode & 0xFFu;
    const uint swa_win  = p.kv_mode >> 8;
    const uint kv_len   = p.start_pos + m + 1u;
    const uint kv_start = (swa_win > 0u && kv_len > swa_win) ? (kv_len - swa_win) : 0u;
    const uint kv_h     = h / (p.n_heads / p.n_kv_heads);
    const uint hd       = (ATTN_HD > 0u) ? ATTN_HD : p.head_dim;
    const uint bph      = hd >> 5;
    constexpr float kLog2E = 1.4426950408889634f;

    device const float* qh = q_buf + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
    float q_reg[8];
    float acc[8];
    for (uint c = 0; c < bph; ++c) {
        q_reg[c] = qh[c * 32u + tiisg] * p.scale;
        acc[c]   = 0.0f;
    }

    device const uchar* kl = kv_mmap + p.k_layer_off;
    device const uchar* vl = kv_mmap + p.v_layer_off;
    float m_i = -1e30f;
    float l_i = 0.0f;

    if (kv_mode == 3u) {
        for (uint pos = kv_start + sgitg; pos < kv_len; pos += 8u) {
            const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
            float dot_local = 0.0f;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* kb = kl + (base_blk + ulong(c)) * 34ul;
                const float dk = float(*reinterpret_cast<device const half*>(kb));
                dot_local = fma(q_reg[c], dk * float(as_type<char>(kb[2u + tiisg])), dot_local);
            }
            const float score = simd_sum(dot_local);
            const float m_new = max(m_i, score);
            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
            const float w     = fast::exp2((score - m_new) * kLog2E);
            l_i = fma(l_i, alpha, w);
            m_i = m_new;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* vb = vl + (base_blk + ulong(c)) * 14ul;
                acc[c] = fma(acc[c], alpha, w * turbo3_unpack_elem(vb, tiisg));
            }
        }
    } else if (kv_mode == 2u) {
        for (uint pos = kv_start + sgitg; pos < kv_len; pos += 8u) {
            const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
            float dot_local = 0.0f;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* kb = kl + (base_blk + ulong(c)) * 14ul;
                dot_local = fma(q_reg[c], turbo3_unpack_elem(kb, tiisg), dot_local);
            }
            const float score = simd_sum(dot_local);
            const float m_new = max(m_i, score);
            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
            const float w     = fast::exp2((score - m_new) * kLog2E);
            l_i = fma(l_i, alpha, w);
            m_i = m_new;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* vb = vl + (base_blk + ulong(c)) * 14ul;
                acc[c] = fma(acc[c], alpha, w * turbo3_unpack_elem(vb, tiisg));
            }
        }
    } else if (kv_mode == 1u) {
        const uint q_idx = 2u + (tiisg & 15u);
        const bool is_lo = (tiisg < 16u);
        for (uint pos = kv_start + sgitg; pos < kv_len; pos += 8u) {
            const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
            float dot_local = 0.0f;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* kb = kl + (base_blk + ulong(c)) * 18ul;
                const float dk = float(*reinterpret_cast<device const half*>(kb));
                const uchar qb = kb[q_idx];
                dot_local = fma(q_reg[c], dk * (float(is_lo ? (qb & 0xFu) : (qb >> 4)) - 8.0f), dot_local);
            }
            const float score = simd_sum(dot_local);
            const float m_new = max(m_i, score);
            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
            const float w     = fast::exp2((score - m_new) * kLog2E);
            l_i = fma(l_i, alpha, w);
            m_i = m_new;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* vb = vl + (base_blk + ulong(c)) * 18ul;
                const float dv = float(*reinterpret_cast<device const half*>(vb));
                const uchar qb = vb[q_idx];
                acc[c] = fma(acc[c], alpha, w * dv * (float(is_lo ? (qb & 0xFu) : (qb >> 4)) - 8.0f));
            }
        }
    } else {
        for (uint pos = kv_start + sgitg; pos < kv_len; pos += 8u) {
            const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
            float dot_local = 0.0f;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* kb = kl + (base_blk + ulong(c)) * 34ul;
                const float dk = float(*reinterpret_cast<device const half*>(kb));
                dot_local = fma(q_reg[c], dk * float(as_type<char>(kb[2u + tiisg])), dot_local);
            }
            const float score = simd_sum(dot_local);
            const float m_new = max(m_i, score);
            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
            const float w     = fast::exp2((score - m_new) * kLog2E);
            l_i = fma(l_i, alpha, w);
            m_i = m_new;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* vb = vl + (base_blk + ulong(c)) * 34ul;
                const float dv = float(*reinterpret_cast<device const half*>(vb));
                acc[c] = fma(acc[c], alpha, w * dv * float(as_type<char>(vb[2u + tiisg])));
            }
        }
    }

    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    if (tiisg == 0) { sg_m[sgitg] = m_i; sg_l[sgitg] = l_i; }
    for (uint c = 0; c < bph; ++c) sg_acc[sgitg * hd + c * 32u + tiisg] = acc[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float gm = sg_m[0];
        for (uint k = 1u; k < 8u; ++k) gm = max(gm, sg_m[k]);
        float w_sg[8];
        float sum_l = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            w_sg[k] = (sg_l[k] > 0.0f) ? fast::exp2((sg_m[k] - gm) * kLog2E) : 0.0f;
            sum_l = fma(w_sg[k], sg_l[k], sum_l);
        }
        const float inv_l = 1.0f / max(1e-30f, sum_l);
        device float* out_h = attn_out + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
        float out_reg[8];
        for (uint c = 0; c < bph; ++c) {
            const uint idx = c * 32u + tiisg;
            float sum_v = 0.0f;
            for (uint k = 0u; k < 8u; ++k) sum_v = fma(w_sg[k], sg_acc[k * hd + idx], sum_v);
            out_reg[c] = sum_v * inv_l;
        }
        if (kv_mode == 2u || kv_mode == 3u) {
            turbo3_rht_regs_32(out_reg, bph, hd, true, tiisg);
        }
        for (uint c = 0; c < bph; ++c) {
            out_h[c * 32u + tiisg] = out_reg[c];
        }
    }
}

// Flash-Prefill GQA (BQ=16 queries/TG = 2 queries/simdgroup, BKV=8 keys/tile -> 2x less KV DRAM & dequant vs BQ=8!)
// Supports compile-time specialized head_dim = 64, 128, and 256 (MiniCPM-V 4.7 & Qwen4-35B-A3B!).
// Uses full-precision FP32 threadgroup tile (4/8/16 KB <= 32 KB Apple GPU SRAM) to avoid FP16 truncation
// and eliminate half* -> float* type-punning on Turbo3 inverse RHT across all Apple GPU generations.
kernel void prt_gqa_flash_prefill(
    device const float* q_buf   [[buffer(0)]],
    device const uchar* kv_mmap [[buffer(1)]],
    device float* attn_out      [[buffer(2)]],
    constant GqaParams& p       [[buffer(3)]],
    threadgroup float* smem_kv  [[threadgroup(0)]], // 2 * 8 * hd floats (4/8/16 KB)
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tiisg                  [[thread_index_in_simdgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    const uint h  = tgid.x;
    const uint m0 = tgid.y * 16u;
    const uint ma = m0 + sgitg;
    const uint mb = m0 + sgitg + 8u;
    if (h >= p.n_heads || m0 >= p.batch_m) return;

    const bool m_valid_a = (ma < p.batch_m);
    const bool m_valid_b = (mb < p.batch_m);
    const uint kv_h      = h / (p.n_heads / p.n_kv_heads);
    const uint hd        = (ATTN_HD > 0u) ? ATTN_HD : p.head_dim;
    const uint bph       = hd >> 5;
    const uint max_kv    = p.start_pos + min(m0 + 16u, p.batch_m);
    const uint my_kv_a   = p.start_pos + ma + 1u;
    const uint my_kv_b   = p.start_pos + mb + 1u;
    const uint kv_mode   = p.kv_mode & 0xFFu;
    const uint swa_win   = p.kv_mode >> 8;
    const uint min_kv_a  = (swa_win > 0u && my_kv_a > swa_win) ? (my_kv_a - swa_win) : 0u;
    const uint min_kv_b  = (swa_win > 0u && my_kv_b > swa_win) ? (my_kv_b - swa_win) : 0u;
    const uint min_kv_tg = (m_valid_a && m_valid_b) ? min(min_kv_a, min_kv_b)
                         : (m_valid_a ? min_kv_a : min_kv_b);
    const uint k0_start  = (min_kv_tg & ~7u);
    constexpr float kLog2E = 1.4426950408889634f;

    float q_a[8], q_b[8];
    float acc_a[8], acc_b[8];
    if (m_valid_a) {
        device const float* qh = q_buf + (ulong(ma) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
        for (uint c = 0; c < bph; ++c) {
            q_a[c]   = qh[c * 32u + tiisg] * p.scale;
            acc_a[c] = 0.0f;
        }
    } else {
        for (uint c = 0; c < bph; ++c) { q_a[c] = 0.0f; acc_a[c] = 0.0f; }
    }
    if (m_valid_b) {
        device const float* qh = q_buf + (ulong(mb) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
        for (uint c = 0; c < bph; ++c) {
            q_b[c]   = qh[c * 32u + tiisg] * p.scale;
            acc_b[c] = 0.0f;
        }
    } else {
        for (uint c = 0; c < bph; ++c) { q_b[c] = 0.0f; acc_b[c] = 0.0f; }
    }
    float m_ia = -1e30f, l_ia = 0.0f;
    float m_ib = -1e30f, l_ib = 0.0f;

    threadgroup float* sk = smem_kv;
    threadgroup float* sv = smem_kv + 8u * hd;
    device const uchar* kl = kv_mmap + p.k_layer_off;
    device const uchar* vl = kv_mmap + p.v_layer_off;
    const uint q4_idx = 2u + (tiisg & 15u);
    const bool is_lo  = (tiisg < 16u);

    for (uint k0 = k0_start; k0 < max_kv; k0 += 8u) {
        const uint kpos = k0 + sgitg;
        if (kpos < max_kv) {
            const ulong bb = (ulong(kpos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
            threadgroup float* kd = sk + sgitg * hd;
            threadgroup float* vd = sv + sgitg * hd;
            if (kv_mode == 3u) {
                for (uint c = 0; c < bph; ++c) {
                    device const uchar* kb = kl + (bb + ulong(c)) * 34ul;
                    device const uchar* vb = vl + (bb + ulong(c)) * 14ul;
                    kd[c * 32u + tiisg] = float(*reinterpret_cast<device const half*>(kb)) * float(as_type<char>(kb[2u + tiisg]));
                    vd[c * 32u + tiisg] = turbo3_unpack_elem(vb, tiisg);
                }
            } else if (kv_mode == 2u) {
                for (uint c = 0; c < bph; ++c) {
                    device const uchar* kb = kl + (bb + ulong(c)) * 14ul;
                    device const uchar* vb = vl + (bb + ulong(c)) * 14ul;
                    kd[c * 32u + tiisg] = turbo3_unpack_elem(kb, tiisg);
                    vd[c * 32u + tiisg] = turbo3_unpack_elem(vb, tiisg);
                }
            } else if (kv_mode == 1u) {
                for (uint c = 0; c < bph; ++c) {
                    device const uchar* kb = kl + (bb + ulong(c)) * 18ul;
                    device const uchar* vb = vl + (bb + ulong(c)) * 18ul;
                    const float dk = float(*reinterpret_cast<device const half*>(kb));
                    const float dv = float(*reinterpret_cast<device const half*>(vb));
                    const uchar qk = kb[q4_idx], qv = vb[q4_idx];
                    kd[c * 32u + tiisg] = dk * (float(is_lo ? (qk & 0xFu) : (qk >> 4)) - 8.0f);
                    vd[c * 32u + tiisg] = dv * (float(is_lo ? (qv & 0xFu) : (qv >> 4)) - 8.0f);
                }
            } else {
                for (uint c = 0; c < bph; ++c) {
                    device const uchar* kb = kl + (bb + ulong(c)) * 34ul;
                    device const uchar* vb = vl + (bb + ulong(c)) * 34ul;
                    kd[c * 32u + tiisg] = float(*reinterpret_cast<device const half*>(kb)) * float(as_type<char>(kb[2u + tiisg]));
                    vd[c * 32u + tiisg] = float(*reinterpret_cast<device const half*>(vb)) * float(as_type<char>(vb[2u + tiisg]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Full causal & window interior fast path: both queries attend to all 8 keys in tile (no per-key branches!)
        if (m_valid_a && m_valid_b && k0 >= max(min_kv_a, min_kv_b) && (k0 + 8u) <= my_kv_a) {
            for (uint j = 0; j < 8u; ++j) {
                threadgroup const float* kj = sk + j * hd;
                threadgroup const float* vj = sv + j * hd;
                float dla = 0.0f, dlb = 0.0f;
                for (uint c = 0; c < bph; ++c) {
                    const float kval = kj[c * 32u + tiisg];
                    dla = fma(q_a[c], kval, dla);
                    dlb = fma(q_b[c], kval, dlb);
                }
                const float sca = simd_sum(dla);
                const float scb = simd_sum(dlb);
                const float mna = max(m_ia, sca);
                const float mnb = max(m_ib, scb);
                const float ala = fast::exp2((m_ia - mna) * kLog2E);
                const float alb = fast::exp2((m_ib - mnb) * kLog2E);
                const float wa  = fast::exp2((sca  - mna) * kLog2E);
                const float wb  = fast::exp2((scb  - mnb) * kLog2E);
                l_ia = fma(l_ia, ala, wa);
                l_ib = fma(l_ib, alb, wb);
                m_ia = mna;
                m_ib = mnb;
                for (uint c = 0; c < bph; ++c) {
                    const float vval = vj[c * 32u + tiisg];
                    acc_a[c] = fma(acc_a[c], ala, wa * vval);
                    acc_b[c] = fma(acc_b[c], alb, wb * vval);
                }
            }
        } else {
            if (m_valid_a) {
                const uint jbeg = (k0 < min_kv_a) ? (min_kv_a - k0) : 0u;
                const uint kenda = min(8u, (k0 < my_kv_a) ? (my_kv_a - k0) : 0u);
                for (uint j = jbeg; j < kenda; ++j) {
                    threadgroup const float* kj = sk + j * hd;
                    float dl = 0.0f;
                    for (uint c = 0; c < bph; ++c) dl = fma(q_a[c], kj[c * 32u + tiisg], dl);
                    const float sc = simd_sum(dl);
                    const float mn = max(m_ia, sc);
                    const float al = fast::exp2((m_ia - mn) * kLog2E);
                    const float w  = fast::exp2((sc  - mn) * kLog2E);
                    l_ia = fma(l_ia, al, w);
                    m_ia = mn;
                    threadgroup const float* vj = sv + j * hd;
                    for (uint c = 0; c < bph; ++c) acc_a[c] = fma(acc_a[c], al, w * vj[c * 32u + tiisg]);
                }
            }
            if (m_valid_b) {
                const uint jbeg = (k0 < min_kv_b) ? (min_kv_b - k0) : 0u;
                const uint kendb = min(8u, (k0 < my_kv_b) ? (my_kv_b - k0) : 0u);
                for (uint j = jbeg; j < kendb; ++j) {
                    threadgroup const float* kj = sk + j * hd;
                    float dl = 0.0f;
                    for (uint c = 0; c < bph; ++c) dl = fma(q_b[c], kj[c * 32u + tiisg], dl);
                    const float sc = simd_sum(dl);
                    const float mn = max(m_ib, sc);
                    const float al = fast::exp2((m_ib - mn) * kLog2E);
                    const float w  = fast::exp2((sc  - mn) * kLog2E);
                    l_ib = fma(l_ib, al, w);
                    m_ib = mn;
                    threadgroup const float* vj = sv + j * hd;
                    for (uint c = 0; c < bph; ++c) acc_b[c] = fma(acc_b[c], al, w * vj[c * 32u + tiisg]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m_valid_a) {
        const float il = 1.0f / max(1e-30f, l_ia);
        device float* oh = attn_out + (ulong(ma) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
        for (uint c = 0; c < bph; ++c) acc_a[c] *= il;
        if (kv_mode == 2u || kv_mode == 3u) {
            turbo3_rht_regs_32(acc_a, bph, hd, true, tiisg);
        }
        for (uint c = 0; c < bph; ++c) oh[c * 32u + tiisg] = acc_a[c];
    }
    if (m_valid_b) {
        const float il = 1.0f / max(1e-30f, l_ib);
        device float* oh = attn_out + (ulong(mb) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
        for (uint c = 0; c < bph; ++c) acc_b[c] *= il;
        if (kv_mode == 2u || kv_mode == 3u) {
            turbo3_rht_regs_32(acc_b, bph, hd, true, tiisg);
        }
        for (uint c = 0; c < bph; ++c) oh[c * 32u + tiisg] = acc_b[c];
    }
}

// ============================================================================
// 3A-2. TWO-ZONE LOSSLESS FP16 HOT-RING + PINNED SPANS + MIT QUEST BOUNDING-BOX
//       SPARSE FAR-ZONE TURBO3 GQA (EXACT DISJOINT ONLINE-SOFTMAX LSE MERGE)
// ============================================================================

inline ushort fp32_to_fp16_floor_msl(float v) {
    const half hh = half(v);
    ushort u = as_type<ushort>(hh);
    if (float(hh) > v) {
        if ((u & 0x7FFFu) == 0u) u = 0x8001u;
        else if ((u & 0x8000u) != 0u) ++u;
        else --u;
    }
    return u;
}

inline ushort fp32_to_fp16_ceil_msl(float v) {
    const half hh = half(v);
    ushort u = as_type<ushort>(hh);
    if (float(hh) < v) {
        if ((u & 0x7FFFu) == 0u) u = 0x0001u;
        else if ((u & 0x8000u) != 0u) --u;
        else ++u;
    }
    return u;
}

struct TwoZoneWriteParams {
    ulong k_layer_off;
    ulong hot_k_layer_off;
    ulong hot_v_layer_off;
    ulong pin_k_layer_off;
    ulong pin_v_layer_off;
    ulong pos_to_pin_off;
    ulong quest_layer_off;
    uint  batch_m;
    uint  start_pos;
    uint  n_kv_heads;
    uint  head_dim;
    uint  hot_ring_cap;
    uint  first_page;
    uint  num_pages;
};

// Writes lossless post-RoPE unrotated FP16 K/V to Hot-Ring + Pinned Pool (race-free on M > hot_ring_cap!)
kernel void prt_2zone_hot_fp16_store(
    device const float* k_unrot    [[buffer(0)]],
    device const float* v_unrot    [[buffer(1)]],
    device uchar*       hot_mmap   [[buffer(2)]],
    constant TwoZoneWriteParams& p [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  tiisg                    [[thread_index_in_simdgroup]]
) {
    const uint kh = tgid.x;
    const uint m  = tgid.y;
    if (kh >= p.n_kv_heads || m >= p.batch_m) return;

    const uint pos     = p.start_pos + m;
    const uint end_pos = p.start_pos + p.batch_m;
    const uint hd      = p.head_dim;
    const ulong src_off = (ulong(m) * ulong(p.n_kv_heads) + ulong(kh)) * ulong(hd);
    device const float* ks = k_unrot + src_off;
    device const float* vs = v_unrot + src_off;

    device const short* pin_map = reinterpret_cast<device const short*>(hot_mmap + p.pos_to_pin_off);
    const short pslot = pin_map[pos];

    // Only the trailing `hot_ring_cap` positions write to the modulo ring (zero write-after-write race when M > 2W!)
    if (p.hot_ring_cap > 0u && (pos + p.hot_ring_cap) >= end_pos) {
        const uint rslot = pos % p.hot_ring_cap;
        const ulong dst_el = (ulong(rslot) * ulong(p.n_kv_heads) + ulong(kh)) * ulong(hd);
        device half* kr = reinterpret_cast<device half*>(hot_mmap + p.hot_k_layer_off) + dst_el;
        device half* vr = reinterpret_cast<device half*>(hot_mmap + p.hot_v_layer_off) + dst_el;
        for (uint d = tiisg; d < hd; d += 32u) {
            kr[d] = half(ks[d]);
            vr[d] = half(vs[d]);
        }
    }
    if (pslot >= 0) {
        const ulong pin_el = (ulong(uint(pslot)) * ulong(p.n_kv_heads) + ulong(kh)) * ulong(hd);
        device half* kp = reinterpret_cast<device half*>(hot_mmap + p.pin_k_layer_off) + pin_el;
        device half* vp = reinterpret_cast<device half*>(hot_mmap + p.pin_v_layer_off) + pin_el;
        for (uint d = tiisg; d < hd; d += 32u) {
            kp[d] = half(ks[d]);
            vp[d] = half(vs[d]);
        }
    }
}

// Recomputes exact outward-rounded FP16 [k_min, k_max] Quest bounding boxes for touched 16-token pages
kernel void prt_quest_update_pages(
    device const uchar* kv_mmap    [[buffer(0)]],
    device uchar*       quest_mmap [[buffer(1)]],
    constant TwoZoneWriteParams& p [[buffer(2)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  tiisg                    [[thread_index_in_simdgroup]]
) {
    if (tgid.x >= p.num_pages || tgid.y >= p.n_kv_heads) return;
    const uint page_id = p.first_page + tgid.x;
    const uint kv_h    = tgid.y;
    const uint hd      = p.head_dim;
    const uint bph     = hd >> 5;
    const uint t_begin = page_id << 4;
    const uint t_end   = min(t_begin + 16u, p.start_pos + p.batch_m);
    if (t_begin >= t_end) return;

    device const uchar* kl = kv_mmap + p.k_layer_off;
    float fmin[8];
    float fmax[8];
    for (uint c = 0; c < bph; ++c) {
        fmin[c] =  3.402823466e+38f;
        fmax[c] = -3.402823466e+38f;
    }
    for (uint t = t_begin; t < t_end; ++t) {
        const ulong base_blk = (ulong(t) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
        for (uint c = 0; c < bph; ++c) {
            const float v = turbo3_unpack_elem(kl + (base_blk + ulong(c)) * 14ul, tiisg);
            fmin[c] = min(fmin[c], v);
            fmax[c] = max(fmax[c], v);
        }
    }
    device ushort* qbase = reinterpret_cast<device ushort*>(quest_mmap + p.quest_layer_off) +
                           ((ulong(page_id) * ulong(p.n_kv_heads) + ulong(kv_h)) * 2ul) * ulong(hd);
    device ushort* kmin = qbase;
    device ushort* kmax = qbase + hd;
    for (uint c = 0; c < bph; ++c) {
        const uint d = c * 32u + tiisg;
        kmin[d] = fp32_to_fp16_floor_msl(fmin[c]);
        kmax[d] = fp32_to_fp16_ceil_msl(fmax[c]);
    }
}

struct Gqa2ZoneParams {
    ulong k_layer_off;
    ulong v_layer_off;
    ulong hot_k_layer_off;
    ulong hot_v_layer_off;
    ulong pin_k_layer_off;
    ulong pin_v_layer_off;
    ulong pos_to_pin_off;
    ulong quest_layer_off;
    uint  batch_m;
    uint  start_pos;
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  hot_window;
    uint  hot_ring_cap;
    uint  hot_valid_floor;
    uint  hot_max_written_end;
    uint  quest_far_page_budget;
    float scale;
    uint  _pad0;
};

kernel void prt_gqa_2zone_attn(
    device const float* q_buf      [[buffer(0)]],
    device const uchar* kv_mmap    [[buffer(1)]],
    device const uchar* hot_mmap   [[buffer(2)]],
    device const uchar* quest_mmap [[buffer(3)]],
    device float*       attn_out   [[buffer(4)]],
    constant Gqa2ZoneParams& p     [[buffer(5)]],
    threadgroup float*  sg_acc     [[threadgroup(0)]], // 8 * hd floats
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  tiisg                    [[thread_index_in_simdgroup]],
    uint  sgitg                    [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= p.n_heads || m >= p.batch_m) return;

    const uint q_pos      = p.start_pos + m;
    const uint causal_len = q_pos + 1u;
    const uint kv_h       = h / (p.n_heads / p.n_kv_heads);
    const uint hd         = (ATTN_HD > 0u) ? ATTN_HD : p.head_dim;
    const uint bph        = hd >> 5;
    constexpr float kLog2E = 1.4426950408889634f;

    device const float* qh = q_buf + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
    float q_rot[8];
    float q_raw[8];
    float acc_raw[8];
    float acc_rot[8];
    for (uint c = 0; c < bph; ++c) {
        const float qv = qh[c * 32u + tiisg] * p.scale;
        q_rot[c]   = qv;
        q_raw[c]   = qv;
        acc_raw[c] = 0.0f;
        acc_rot[c] = 0.0f;
    }
    // Recover exact unrotated query in registers for lossless FP16 Zone-1 dot products!
    turbo3_rht_regs_32(q_raw, bph, hd, true, tiisg);

    const uint win_start = (causal_len > p.hot_window) ? (causal_len - p.hot_window) : 0u;
    const uint hot_start = max(win_start, p.hot_valid_floor);
    const uint far_limit = (p.hot_max_written_end >= causal_len) ? min(causal_len, hot_start) : causal_len;
    const uint n_cand_pages = min(8192u, (far_limit + 15u) >> 4);

    device const short* pin_map = reinterpret_cast<device const short*>(hot_mmap + p.pos_to_pin_off);
    device const half*  hot_k   = reinterpret_cast<device const half*>(hot_mmap + p.hot_k_layer_off);
    device const half*  hot_v   = reinterpret_cast<device const half*>(hot_mmap + p.hot_v_layer_off);
    device const half*  pin_k   = reinterpret_cast<device const half*>(hot_mmap + p.pin_k_layer_off);
    device const half*  pin_v   = reinterpret_cast<device const half*>(hot_mmap + p.pin_v_layer_off);
    device const uchar* kl      = kv_mmap + p.k_layer_off;
    device const uchar* vl      = kv_mmap + p.v_layer_off;

    threadgroup uint        pg_valid_bits[256]; // 1 KB bitset covering up to 8,192 pages (128K context!)
    threadgroup uint        pg_z1_bits[256];    // 1 KB bitset marking pages containing Zone-1 (hot or pinned) tokens
    threadgroup uint        pg_cache[2048];     // 8 KB L1 SRAM cache for fast single-read radix select
    threadgroup atomic_uint hist[256];
    threadgroup uint        sg_tmp[8];
    threadgroup uint        s_n_far_pages;
    threadgroup uint        s_match;
    threadgroup uint        s_mask;
    threadgroup uint        s_rem;

    bool use_quest_mask = false;
    if (p.quest_far_page_budget > 0u && n_cand_pages > p.quest_far_page_budget) {
        const uint n_words = (n_cand_pages + 31u) >> 5;
        uint mask_w = 0u;
        uint z1_w   = 0u;
        if (tid < n_words) {
            const uint p0 = tid << 5;
            for (uint bit = 0u; bit < 32u; ++bit) {
                const uint pid = p0 + bit;
                if (pid >= n_cand_pages) break;
                const uint tb = pid << 4;
                const uint te = min(tb + 16u, far_limit);
                if (tb >= hot_start && te <= p.hot_max_written_end) {
                    z1_w |= (1u << bit);
                    continue;
                }
                bool has_z2 = false;
                bool has_z1 = false;
                for (uint t = tb; t < te; ++t) {
                    if (pin_map[t] >= 0 || (t >= hot_start && t < p.hot_max_written_end)) {
                        has_z1 = true;
                    } else {
                        has_z2 = true;
                    }
                    if (has_z1 && has_z2) break;
                }
                if (has_z2) mask_w |= (1u << bit);
                if (has_z1) z1_w   |= (1u << bit);
            }
        }
        pg_valid_bits[tid] = mask_w;
        pg_z1_bits[tid]    = z1_w;
        const uint sg_cnt = simd_sum(uint(popcount(mask_w)));
        if (tiisg == 0u) sg_tmp[sgitg] = sg_cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint tot = 0u;
            for (uint k = 0u; k < 8u; ++k) tot += sg_tmp[k];
            s_n_far_pages = tot;
            s_match = 0u;
            s_mask  = 0u;
            s_rem   = p.quest_far_page_budget;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (s_n_far_pages > p.quest_far_page_budget) {
            device const half* q_layer = reinterpret_cast<device const half*>(quest_mmap + p.quest_layer_off);
            auto eval_page_key = [&](uint pid) -> uint {
                device const half* kmin = q_layer + ((ulong(pid) * ulong(p.n_kv_heads) + ulong(kv_h)) * 2ul) * ulong(hd);
                device const half* kmax = kmin + hd;
                float ub_loc = 0.0f;
                for (uint c = 0; c < bph; ++c) {
                    const uint d = c * 32u + tiisg;
                    const float qv = q_rot[c];
                    ub_loc += max(qv * float(kmin[d]), qv * float(kmax[d]));
                }
                const float ub = simd_sum(ub_loc);
                const uint u = as_type<uint>(ub);
                return ((u & 0x80000000u) != 0u) ? (~u) : (u | 0x80000000u);
            };

            const uint cached_lim = min(n_cand_pages, 2048u);
            for (uint pid = sgitg; pid < cached_lim; pid += 8u) {
                if (((pg_valid_bits[pid >> 5] >> (pid & 31u)) & 1u) != 0u) {
                    const uint k = eval_page_key(pid);
                    if (tiisg == 0u) pg_cache[pid] = k;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int shift = 24; shift >= 0; shift -= 8) {
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint cmask = s_mask, cmatch = s_match;
                for (uint pid = tid; pid < cached_lim; pid += 256u) {
                    if (((pg_valid_bits[pid >> 5] >> (pid & 31u)) & 1u) != 0u) {
                        const uint bv = pg_cache[pid];
                        if ((bv & cmask) == cmatch) {
                            atomic_fetch_add_explicit(&hist[(bv >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
                        }
                    }
                }
                for (uint pid = 2048u + sgitg; pid < n_cand_pages; pid += 8u) {
                    if (((pg_valid_bits[pid >> 5] >> (pid & 31u)) & 1u) != 0u) {
                        const uint bv = eval_page_key(pid);
                        if (tiisg == 0u && (bv & cmask) == cmatch) {
                            atomic_fetch_add_explicit(&hist[(bv >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint acc = 0u, b_cut = 0u;
                    for (int b = 255; b >= 0; --b) {
                        const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (acc + c >= s_rem) { b_cut = uint(b); break; }
                        acc += c;
                    }
                    s_rem   -= acc;
                    s_match |= (b_cut << uint(shift));
                    s_mask  |= (0xFFu << uint(shift));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Mark surviving top `quest_far_page_budget` pages in ascending `pid` order (2048-page SRAM windows)
            const uint threshold = s_match;
            threadgroup uint s_eq_taken;
            if (tid == 0u) s_eq_taken = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint base_p = 0u; base_p < n_cand_pages; base_p += 2048u) {
                const uint end_p = min(base_p + 2048u, n_cand_pages);
                if (base_p >= 2048u) {
                    for (uint pid = base_p + sgitg; pid < end_p; pid += 8u) {
                        if (((pg_valid_bits[pid >> 5] >> (pid & 31u)) & 1u) != 0u) {
                            const uint k = eval_page_key(pid);
                            if (tiisg == 0u) pg_cache[pid - base_p] = k;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid == 0u) {
                    uint eq_t = s_eq_taken;
                    const uint eq_b = s_rem;
                    const uint w_beg = base_p >> 5;
                    const uint w_end = (end_p + 31u) >> 5;
                    for (uint w = w_beg; w < w_end; ++w) {
                        const uint old_m = pg_valid_bits[w];
                        if (old_m == 0u) continue;
                        uint new_m = 0u;
                        for (uint bit = 0u; bit < 32u; ++bit) {
                            if (((old_m >> bit) & 1u) == 0u) continue;
                            const uint pid = (w << 5) + bit;
                            if (pid < base_p || pid >= end_p) continue;
                            const uint bv = pg_cache[pid - base_p];
                            if (bv > threshold || (bv == threshold && eq_t < eq_b)) {
                                if (bv == threshold) ++eq_t;
                                new_m |= (1u << bit);
                            }
                        }
                        pg_valid_bits[w] = new_m;
                    }
                    s_eq_taken = eq_t;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            use_quest_mask = true;
        }
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    if (use_quest_mask) {
        // True page-skipping Quest far-zone scan: skips pruned 16-token pages in 1 bit-op (no pin_map/KV reads!)
        const uint n_words = (n_cand_pages + 31u) >> 5;
        for (uint w = 0u; w < n_words; ++w) {
            const uint z1_w = pg_z1_bits[w];
            uint active_w   = pg_valid_bits[w] | z1_w;
            while (active_w != 0u) {
                const uint bit = uint(ctz(active_w));
                active_w &= (active_w - 1u);
                const uint pid = (w << 5) + bit;
                const uint tb  = pid << 4;
                const uint te  = min(tb + 16u, far_limit);
                const bool page_has_z1 = ((z1_w >> bit) & 1u) != 0u;
                if (!page_has_z1) {
                    // Pure Zone-2 (Turbo3) page: zero pin_map loads!
                    for (uint pos = tb + sgitg; pos < te; pos += 8u) {
                        const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
                        float dot_local = 0.0f;
                        for (uint c = 0; c < bph; ++c) {
                            dot_local = fma(q_rot[c], turbo3_unpack_elem(kl + (base_blk + ulong(c)) * 14ul, tiisg), dot_local);
                        }
                        const float score = simd_sum(dot_local);
                        const float m_new = max(m_i, score);
                        const float alpha = fast::exp2((m_i - m_new) * kLog2E);
                        const float w_s   = fast::exp2((score - m_new) * kLog2E);
                        l_i = fma(l_i, alpha, w_s);
                        m_i = m_new;
                        for (uint c = 0; c < bph; ++c) {
                            acc_raw[c] *= alpha;
                            acc_rot[c] = fma(acc_rot[c], alpha, w_s * turbo3_unpack_elem(vl + (base_blk + ulong(c)) * 14ul, tiisg));
                        }
                    }
                } else {
                    const bool keep_z2 = ((pg_valid_bits[w] >> bit) & 1u) != 0u;
                    for (uint pos = tb + sgitg; pos < te; pos += 8u) {
                        const short pslot = pin_map[pos];
                        const bool in_z1  = (pslot >= 0) || (pos >= hot_start && pos < p.hot_max_written_end);
                        if (in_z1) {
                            const ulong row_el = (pslot >= 0)
                                ? ((ulong(uint(pslot)) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd))
                                : ((ulong(pos % p.hot_ring_cap) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd));
                            device const half* kp = ((pslot >= 0) ? pin_k : hot_k) + row_el;
                            device const half* vp = ((pslot >= 0) ? pin_v : hot_v) + row_el;
                            float dot_local = 0.0f;
                            for (uint c = 0; c < bph; ++c) {
                                dot_local = fma(q_raw[c], float(kp[c * 32u + tiisg]), dot_local);
                            }
                            const float score = simd_sum(dot_local);
                            const float m_new = max(m_i, score);
                            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
                            const float w_s   = fast::exp2((score - m_new) * kLog2E);
                            l_i = fma(l_i, alpha, w_s);
                            m_i = m_new;
                            for (uint c = 0; c < bph; ++c) {
                                acc_raw[c] = fma(acc_raw[c], alpha, w_s * float(vp[c * 32u + tiisg]));
                                acc_rot[c] *= alpha;
                            }
                        } else if (keep_z2) {
                            const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
                            float dot_local = 0.0f;
                            for (uint c = 0; c < bph; ++c) {
                                dot_local = fma(q_rot[c], turbo3_unpack_elem(kl + (base_blk + ulong(c)) * 14ul, tiisg), dot_local);
                            }
                            const float score = simd_sum(dot_local);
                            const float m_new = max(m_i, score);
                            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
                            const float w_s   = fast::exp2((score - m_new) * kLog2E);
                            l_i = fma(l_i, alpha, w_s);
                            m_i = m_new;
                            for (uint c = 0; c < bph; ++c) {
                                acc_raw[c] *= alpha;
                                acc_rot[c] = fma(acc_rot[c], alpha, w_s * turbo3_unpack_elem(vl + (base_blk + ulong(c)) * 14ul, tiisg));
                            }
                        }
                    }
                }
            }
        }
        // Tail [far_limit, causal_len): pure Zone-1 hot window (no Quest check!)
        for (uint pos = far_limit + sgitg; pos < causal_len; pos += 8u) {
            const short pslot = pin_map[pos];
            const ulong row_el = (pslot >= 0)
                ? ((ulong(uint(pslot)) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd))
                : ((ulong(pos % p.hot_ring_cap) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd));
            device const half* kp = ((pslot >= 0) ? pin_k : hot_k) + row_el;
            device const half* vp = ((pslot >= 0) ? pin_v : hot_v) + row_el;
            float dot_local = 0.0f;
            for (uint c = 0; c < bph; ++c) {
                dot_local = fma(q_raw[c], float(kp[c * 32u + tiisg]), dot_local);
            }
            const float score = simd_sum(dot_local);
            const float m_new = max(m_i, score);
            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
            const float w_s   = fast::exp2((score - m_new) * kLog2E);
            l_i = fma(l_i, alpha, w_s);
            m_i = m_new;
            for (uint c = 0; c < bph; ++c) {
                acc_raw[c] = fma(acc_raw[c], alpha, w_s * float(vp[c * 32u + tiisg]));
                acc_rot[c] *= alpha;
            }
        }
    } else {
        for (uint pos = sgitg; pos < causal_len; pos += 8u) {
            const short pslot = pin_map[pos];
            const bool in_z1  = (pslot >= 0) || (pos >= hot_start && pos < p.hot_max_written_end);
            if (in_z1) {
                const ulong row_el = (pslot >= 0)
                    ? ((ulong(uint(pslot)) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd))
                    : ((ulong(pos % p.hot_ring_cap) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd));
                device const half* kp = ((pslot >= 0) ? pin_k : hot_k) + row_el;
                device const half* vp = ((pslot >= 0) ? pin_v : hot_v) + row_el;
                float dot_local = 0.0f;
                for (uint c = 0; c < bph; ++c) {
                    dot_local = fma(q_raw[c], float(kp[c * 32u + tiisg]), dot_local);
                }
                const float score = simd_sum(dot_local);
                const float m_new = max(m_i, score);
                const float alpha = fast::exp2((m_i - m_new) * kLog2E);
                const float w     = fast::exp2((score - m_new) * kLog2E);
                l_i = fma(l_i, alpha, w);
                m_i = m_new;
                for (uint c = 0; c < bph; ++c) {
                    acc_raw[c] = fma(acc_raw[c], alpha, w * float(vp[c * 32u + tiisg]));
                    acc_rot[c] *= alpha;
                }
            } else {
                const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
                float dot_local = 0.0f;
                for (uint c = 0; c < bph; ++c) {
                    dot_local = fma(q_rot[c], turbo3_unpack_elem(kl + (base_blk + ulong(c)) * 14ul, tiisg), dot_local);
                }
                const float score = simd_sum(dot_local);
                const float m_new = max(m_i, score);
                const float alpha = fast::exp2((m_i - m_new) * kLog2E);
                const float w     = fast::exp2((score - m_new) * kLog2E);
                l_i = fma(l_i, alpha, w);
                m_i = m_new;
                for (uint c = 0; c < bph; ++c) {
                    acc_raw[c] *= alpha;
                    acc_rot[c] = fma(acc_rot[c], alpha, w * turbo3_unpack_elem(vl + (base_blk + ulong(c)) * 14ul, tiisg));
                }
            }
        }
    }

    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    if (tiisg == 0u) { sg_m[sgitg] = m_i; sg_l[sgitg] = l_i; }
    for (uint c = 0; c < bph; ++c) sg_acc[sgitg * hd + c * 32u + tiisg] = acc_rot[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w_sg[8];
    float inv_l = 0.0f;
    float rot_out[8];
    if (sgitg == 0u) {
        float gm = sg_m[0];
        for (uint k = 1u; k < 8u; ++k) gm = max(gm, sg_m[k]);
        float sum_l = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            w_sg[k] = (sg_l[k] > 0.0f) ? fast::exp2((sg_m[k] - gm) * kLog2E) : 0.0f;
            sum_l = fma(w_sg[k], sg_l[k], sum_l);
        }
        inv_l = 1.0f / max(1e-30f, sum_l);
        for (uint c = 0; c < bph; ++c) {
            const uint idx = c * 32u + tiisg;
            float sum_v = 0.0f;
            for (uint k = 0u; k < 8u; ++k) sum_v = fma(w_sg[k], sg_acc[k * hd + idx], sum_v);
            rot_out[c] = sum_v * inv_l;
        }
        turbo3_rht_regs_32(rot_out, bph, hd, true, tiisg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = 0; c < bph; ++c) sg_acc[sgitg * hd + c * 32u + tiisg] = acc_raw[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        device float* out_h = attn_out + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
        for (uint c = 0; c < bph; ++c) {
            const uint idx = c * 32u + tiisg;
            float sum_v = 0.0f;
            for (uint k = 0u; k < 8u; ++k) sum_v = fma(w_sg[k], sg_acc[k * hd + idx], sum_v);
            out_h[idx] = fma(sum_v, inv_l, rot_out[c]);
        }
    }
}

// ── Gemma-4 Unified Metal Kernels (PLE + Dual HeadDim 256/512 + p-RoPE + Shared KV) ──
struct G4PleCombineParams {
    ulong norm_off;
    uint  batch_m, n_layers, ple_d;
    float prj_eps, tok_sc, prj_sc;
};
kernel void prt_g4_ple_combine(
    device float* ple_tok        [[buffer(0)]],
    device const float* ple_proj [[buffer(1)]],
    device const uchar* w_raw    [[buffer(2)]],
    constant G4PleCombineParams& p [[buffer(3)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tiisg                   [[thread_index_in_simdgroup]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]]
) {
    const uint l = tgid.x;
    const uint m = tgid.y;
    if (l >= p.n_layers || m >= p.batch_m) return;
    const ulong off = (ulong(m) * ulong(p.n_layers) + ulong(l)) * ulong(p.ple_d);
    device float* dt = ple_tok + off;
    device const float* pt = ple_proj + off;
    device const float* pnw = reinterpret_cast<device const float*>(w_raw + p.norm_off);
    float ss = 0.0f;
    for (uint d = tid; d < p.ple_d; d += 128u) {
        const float v = pt[d];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float tg_ss[4];
    if (tiisg == 0u) tg_ss[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3];
    const float inv_rms = rsqrt(tot / float(p.ple_d) + p.prj_eps);
    for (uint d = tid; d < p.ple_d; d += 128u) {
        dt[d] = fma(dt[d], p.tok_sc, pt[d] * inv_rms * pnw[d] * p.prj_sc);
    }
}

struct G4PleGateParams { uint batch_m, n_layers, layer_idx, ple_d; };
kernel void prt_g4_ple_gate_mul(
    device float* g_buf            [[buffer(0)]],
    device const float* ple_in     [[buffer(1)]],
    constant G4PleGateParams& p    [[buffer(2)]],
    uint tid                       [[thread_position_in_grid]]
) {
    const uint total = p.batch_m * p.ple_d;
    if (tid >= total) return;
    const uint m = tid / p.ple_d;
    const uint d = tid - m * p.ple_d;
    const float v = g_buf[tid];
    const float gel = (v > 10.0f) ? v : ((v < -10.0f) ? 0.0f
        : (0.5f * v * (1.0f + tanh(clamp(0.7978845608028654f * v * (1.0f + 0.044715f * v * v), -15.0f, 15.0f)))));
    g_buf[tid] = gel * ple_in[(ulong(m) * ulong(p.n_layers) + ulong(p.layer_idx)) * ulong(p.ple_d) + ulong(d)];
}

struct G4ScaleParams { ulong scale_off; uint n_el; };
kernel void prt_scale_inplace(
    device float* x             [[buffer(0)]],
    device const uchar* w_raw   [[buffer(1)]],
    constant G4ScaleParams& p   [[buffer(2)]],
    uint tid                    [[thread_position_in_grid]]
) {
    if (tid >= p.n_el) return;
    x[tid] *= *reinterpret_cast<device const float*>(w_raw + p.scale_off);
}

struct G4QkParams {
    ulong qn_off, kn_off, rf_off, k_layer_off, v_layer_off;
    uint  batch_m, start_pos, nh, nkv, l_hd, slot_hd, rope_dims, rf_n, flags;
    float theta, eps;
};
kernel void prt_g4_qk_norm_rope_kv_512(
    device const float* q_src [[buffer(0)]],
    device float* q_dst       [[buffer(1)]],
    device const float* k_src [[buffer(2)]],
    device const float* v_src [[buffer(3)]],
    device const uchar* w_raw [[buffer(4)]],
    device uchar* kv_mmap     [[buffer(5)]],
    constant G4QkParams& p    [[buffer(6)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint hid = tgid.x;
    const uint m   = tgid.y;
    if (m >= p.batch_m) return;
    const uint l_hd = p.l_hd;
    const uint slot_hd = p.slot_hd;
    const uint bph = l_hd >> 5;
    const uint slot_bph = slot_hd >> 5;
    const uint k_mode = ((p.flags & 64u) != 0u) ? 2u : (((p.flags & 16u) != 0u) ? 1u : 0u);
    const uint v_mode = (((p.flags & 64u) != 0u) || ((p.flags & 128u) != 0u)) ? 2u : (((p.flags & 16u) != 0u) ? 1u : 0u);
    const bool use_rf = (p.flags & 1024u) != 0u;
    const bool skip_kv = (p.flags & 2048u) != 0u;
    const bool v_norm = (p.flags & 4096u) != 0u;
    threadgroup float hbuf[512];
    float reg[16];

    if (hid < p.nh) {
        device const float* qs = q_src + (ulong(m) * ulong(p.nh) + ulong(hid)) * ulong(l_hd);
        float ss = 0.0f;
        for (uint i = tiisg; i < l_hd; i += 32u) { const float v = qs[i]; hbuf[i] = v; ss = fma(v, v, ss); }
        if ((p.flags & 4u) != 0u) {
            const float inv = rsqrt(simd_sum(ss) / float(l_hd) + p.eps);
            device const float* qnw = reinterpret_cast<device const float*>(w_raw + p.qn_off);
            for (uint i = tiisg; i < l_hd; i += 32u) hbuf[i] *= inv * qnw[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint half_d = l_hd >> 1;
        const float pos = float(p.start_pos + m);
        if (use_rf) {
            device const float* rf = reinterpret_cast<device const float*>(w_raw + p.rf_off);
            for (uint i = tiisg; i < p.rf_n; i += 32u) {
                const float rfv = rf[i];
                if (rfv >= 1e20f) continue;
                const float ang = pos / (pow(p.theta, float(2u * i) / float(l_hd)) * rfv);
                const float c = cos(ang), s = sin(ang);
                const float x0 = hbuf[i], x1 = hbuf[i + half_d];
                hbuf[i] = x0 * c - x1 * s; hbuf[i + half_d] = x0 * s + x1 * c;
            }
        } else {
            const uint hr = p.rope_dims >> 1;
            for (uint i = tiisg; i < hr; i += 32u) {
                const float ang = pos * pow(p.theta, -2.0f * float(i) / float(p.rope_dims));
                const float c = cos(ang), s = sin(ang);
                const float x0 = hbuf[i], x1 = hbuf[i + hr];
                hbuf[i] = x0 * c - x1 * s; hbuf[i + hr] = x0 * s + x1 * c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float* qd = q_dst + (ulong(m) * ulong(p.nh) + ulong(hid)) * ulong(l_hd);
        for (uint c = 0u; c < bph; ++c) {
            const uint idx = c * 32u + tiisg;
            qd[idx] = hbuf[idx];
        }
    } else if (!skip_kv && hid < p.nh + p.nkv) {
        const uint kh = hid - p.nh;
        device const float* ks = k_src + (ulong(m) * ulong(p.nkv) + ulong(kh)) * ulong(l_hd);
        float ss = 0.0f;
        for (uint i = tiisg; i < l_hd; i += 32u) { const float v = ks[i]; hbuf[i] = v; ss = fma(v, v, ss); }
        if ((p.flags & 8u) != 0u) {
            const float inv = rsqrt(simd_sum(ss) / float(l_hd) + p.eps);
            device const float* knw = reinterpret_cast<device const float*>(w_raw + p.kn_off);
            for (uint i = tiisg; i < l_hd; i += 32u) hbuf[i] *= inv * knw[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint half_d = l_hd >> 1;
        const float pos = float(p.start_pos + m);
        if (use_rf) {
            device const float* rf = reinterpret_cast<device const float*>(w_raw + p.rf_off);
            for (uint i = tiisg; i < p.rf_n; i += 32u) {
                const float rfv = rf[i];
                if (rfv >= 1e20f) continue;
                const float ang = pos / (pow(p.theta, float(2u * i) / float(l_hd)) * rfv);
                const float c = cos(ang), s = sin(ang);
                const float x0 = hbuf[i], x1 = hbuf[i + half_d];
                hbuf[i] = x0 * c - x1 * s; hbuf[i + half_d] = x0 * s + x1 * c;
            }
        } else {
            const uint hr = p.rope_dims >> 1;
            for (uint i = tiisg; i < hr; i += 32u) {
                const float ang = pos * pow(p.theta, -2.0f * float(i) / float(p.rope_dims));
                const float c = cos(ang), s = sin(ang);
                const float x0 = hbuf[i], x1 = hbuf[i + hr];
                hbuf[i] = x0 * c - x1 * s; hbuf[i + hr] = x0 * s + x1 * c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0u; c < slot_bph; ++c) reg[c] = (c < bph) ? hbuf[c * 32u + tiisg] : 0.0f;
        if (k_mode == 2u) turbo3_rht_regs_32(reg, slot_bph, slot_hd, false, tiisg);
        quant_write_kv_head_regs(reg, kv_mmap, p.k_layer_off, p.start_pos + m, p.nkv, kh, slot_bph, k_mode, tiisg);
    } else if (!skip_kv && hid < p.nh + 2u * p.nkv) {
        const uint vh = hid - p.nh - p.nkv;
        device const float* vs = v_src + (ulong(m) * ulong(p.nkv) + ulong(vh)) * ulong(l_hd);
        float ss = 0.0f;
        for (uint c = 0u; c < bph; ++c) {
            const float v = vs[c * 32u + tiisg];
            reg[c] = v;
            ss = fma(v, v, ss);
        }
        if (v_norm) {
            const float inv = rsqrt(simd_sum(ss) / float(l_hd) + p.eps);
            for (uint c = 0u; c < bph; ++c) reg[c] *= inv;
        }
        for (uint c = bph; c < slot_bph; ++c) reg[c] = 0.0f;
        if (v_mode == 2u) turbo3_rht_regs_32(reg, slot_bph, slot_hd, false, tiisg);
        quant_write_kv_head_regs(reg, kv_mmap, p.v_layer_off, p.start_pos + m, p.nkv, vh, slot_bph, v_mode, tiisg);
    }
}

struct G4GqaParams {
    ulong k_layer_off, v_layer_off;
    uint  batch_m, start_pos, n_heads, n_kv_heads, l_hd, slot_hd, kv_mode;
    float scale;
};
kernel void prt_g4_gqa_attn_512(
    device const float* q_buf   [[buffer(0)]],
    device const uchar* kv_mmap [[buffer(1)]],
    device float* attn_out      [[buffer(2)]],
    constant G4GqaParams& p     [[buffer(3)]],
    threadgroup float* sg_acc   [[threadgroup(0)]], // 8 * out_hd floats (<= 16 KB)
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tiisg                  [[thread_index_in_simdgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= p.n_heads || m >= p.batch_m) return;
    const uint kv_mode  = p.kv_mode & 0xFFu;
    const uint swa_win  = p.kv_mode >> 8;
    const uint kv_len   = p.start_pos + m + 1u;
    const uint kv_start = (swa_win > 0u && kv_len > swa_win) ? (kv_len - swa_win) : 0u;
    const uint kv_h     = h / (p.n_heads / p.n_kv_heads);
    const uint l_hd     = p.l_hd;
    const uint slot_hd  = p.slot_hd;
    const uint bph      = l_hd >> 5;
    const uint slot_bph = slot_hd >> 5;
    const bool v_rot    = (kv_mode == 2u || kv_mode == 3u);
    const uint out_hd   = v_rot ? slot_hd : l_hd;
    const uint out_bph  = v_rot ? slot_bph : bph;
    constexpr float kLog2E = 1.4426950408889634f;

    device const float* qh = q_buf + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(l_hd);
    float q_reg[16];
    float acc[16];
    for (uint c = 0u; c < slot_bph; ++c) {
        q_reg[c] = (c < bph) ? (qh[c * 32u + tiisg] * p.scale) : 0.0f;
        acc[c]   = 0.0f;
    }
    if (kv_mode == 2u) {
        turbo3_rht_regs_32(q_reg, slot_bph, slot_hd, false, tiisg);
    }
    const uint q_bph = (kv_mode == 2u) ? slot_bph : bph;
    device const uchar* kl = kv_mmap + p.k_layer_off;
    device const uchar* vl = kv_mmap + p.v_layer_off;
    float m_i = -1e30f;
    float l_i = 0.0f;
    const uint q_idx = 2u + (tiisg & 15u);
    const bool is_lo = (tiisg < 16u);
    for (uint pos = kv_start + sgitg; pos < kv_len; pos += 8u) {
        const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(slot_bph);
        float dot_local = 0.0f;
        if (kv_mode == 2u) {
            for (uint c = 0u; c < q_bph; ++c)
                dot_local = fma(q_reg[c], turbo3_unpack_elem(kl + (base_blk + ulong(c)) * 14ul, tiisg), dot_local);
        } else if (kv_mode == 1u) {
            for (uint c = 0u; c < q_bph; ++c) {
                device const uchar* kb = kl + (base_blk + ulong(c)) * 18ul;
                const float dk = float(*reinterpret_cast<device const half*>(kb));
                const uchar qb = kb[q_idx];
                dot_local = fma(q_reg[c], dk * (float(is_lo ? (qb & 0xFu) : (qb >> 4)) - 8.0f), dot_local);
            }
        } else {
            for (uint c = 0u; c < q_bph; ++c) {
                device const uchar* kb = kl + (base_blk + ulong(c)) * 34ul;
                const float dk = float(*reinterpret_cast<device const half*>(kb));
                dot_local = fma(q_reg[c], dk * float(as_type<char>(kb[2u + tiisg])), dot_local);
            }
        }
        const float score = simd_sum(dot_local);
        if (m_i > -1e29f && score < m_i - 18.0f) continue; // lossless FP32 V-load skip (< 1.5e-8 rel weight)
        const float m_new = max(m_i, score);
        const float alpha = (m_i > -1e29f) ? fast::exp2((m_i - m_new) * kLog2E) : 0.0f;
        const float w     = fast::exp2((score - m_new) * kLog2E);
        l_i = fma(l_i, alpha, w);
        m_i = m_new;
        if (v_rot) {
            for (uint c = 0u; c < out_bph; ++c)
                acc[c] = fma(acc[c], alpha, w * turbo3_unpack_elem(vl + (base_blk + ulong(c)) * 14ul, tiisg));
        } else if (kv_mode == 1u) {
            for (uint c = 0u; c < out_bph; ++c) {
                device const uchar* vb = vl + (base_blk + ulong(c)) * 18ul;
                const float dv = float(*reinterpret_cast<device const half*>(vb));
                const uchar qb = vb[q_idx];
                acc[c] = fma(acc[c], alpha, w * dv * (float(is_lo ? (qb & 0xFu) : (qb >> 4)) - 8.0f));
            }
        } else {
            for (uint c = 0u; c < out_bph; ++c) {
                device const uchar* vb = vl + (base_blk + ulong(c)) * 34ul;
                const float dv = float(*reinterpret_cast<device const half*>(vb));
                acc[c] = fma(acc[c], alpha, w * dv * float(as_type<char>(vb[2u + tiisg])));
            }
        }
    }

    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    if (tiisg == 0u) { sg_m[sgitg] = m_i; sg_l[sgitg] = l_i; }
    for (uint c = 0u; c < out_bph; ++c) sg_acc[sgitg * out_hd + c * 32u + tiisg] = acc[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float gm = sg_m[0];
        for (uint k = 1u; k < 8u; ++k) gm = max(gm, sg_m[k]);
        float w_sg[8];
        float sum_l = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            w_sg[k] = (sg_l[k] > 0.0f) ? fast::exp2((sg_m[k] - gm) * kLog2E) : 0.0f;
            sum_l = fma(w_sg[k], sg_l[k], sum_l);
        }
        const float inv_l = 1.0f / max(1e-30f, sum_l);
        float out_reg[16];
        for (uint c = 0u; c < out_bph; ++c) {
            const uint idx = c * 32u + tiisg;
            float sum_v = 0.0f;
            for (uint k = 0u; k < 8u; ++k) sum_v = fma(w_sg[k], sg_acc[k * out_hd + idx], sum_v);
            out_reg[c] = sum_v * inv_l;
        }
        if (v_rot) turbo3_rht_regs_32(out_reg, slot_bph, slot_hd, true, tiisg);
        device float* out_h = attn_out + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(l_hd);
        for (uint c = 0u; c < bph; ++c) out_h[c * 32u + tiisg] = out_reg[c];
    }
}


