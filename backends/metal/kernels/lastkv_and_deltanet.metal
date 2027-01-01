// ============================================================================
// 3A-3. NATIVE LASTKV (`N -> 1L` SHARED DONOR + BOUNDED O(1) CONSUMER RING +
//       PARTIAL-ROPE DUAL-SUBSPACE ADAPTER + XHDUAL + SINGLE-POOL DONOR QSA)
// ============================================================================

inline float lkv_elem_msl(device const uchar* w_raw, ulong off, uint dt, ulong idx) {
    if (dt == 1u) return reinterpret_cast<device const float*>(w_raw + off)[idx];
    if (dt == 2u) return float(reinterpret_cast<device const half*>(w_raw + off)[idx]);
    return as_type<float>(uint(reinterpret_cast<device const ushort*>(w_raw + off)[idx]) << 16);
}

inline float lkv_rms_sram(threadgroup const float* v, uint n, uint tid, threadgroup float* s_red) {
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) ss = fma(v[i], v[i], ss);
    const float sg = simd_sum(ss);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]) + (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sqrt(tot / float(max(1u, n)) + 1e-6f);
}

struct LastKvGqaParams {
    ulong donor_k_off, donor_v_off;
    ulong cons_k_sink_off, cons_v_sink_off;
    ulong cons_k_ring_off, cons_v_ring_off;
    ulong cons_k_pin_off,  cons_v_pin_off;
    ulong cons_pin_map_off;
    ulong hot_k_off, hot_v_off, pin_k_off, pin_v_off, hot_pin_map_off;
    ulong mk_rope_a_off, mk_rope_b_off, mk_nope_off, mv_off;
    ulong dynq_w1_off, dynq_w2_off, dynq_w3_off;
    ulong dyno_w1_off, dyno_wq_off, dyno_w2_off;
    uint  batch_m, start_pos, n_heads, n_kv_heads, head_dim;
    uint  kv_mode, is_2zone, xhdual;
    uint  chunk_size, sink_tokens, cons_ring_cap, cons_valid_floor, cons_max_written_end;
    uint  pinned_len, max_seq_len, rotary_dim, dyn_rank, ad_types;
    uint  hot_window, hot_ring_cap, hot_valid_floor, hot_max_written_end;
    uint  use_donor_qsa, kpool, n_top_pool;
    float scale;
};

struct LastKvStoreParams {
    ulong cons_k_sink_off, cons_v_sink_off;
    ulong cons_k_ring_off, cons_v_ring_off;
    ulong cons_k_pin_off,  cons_v_pin_off;
    ulong cons_pin_map_off;
    uint  batch_m, start_pos, n_kv_heads, head_dim, sink_tokens, cons_ring_cap, _pad0, _pad1;
};

kernel void prt_lastkv_consumer_store(
    device const float*      k_new     [[buffer(0)]],
    device const float*      v_new     [[buffer(1)]],
    device uchar*            cons_mmap [[buffer(2)]],
    constant LastKvStoreParams& p      [[buffer(3)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  tiisg                        [[thread_index_in_simdgroup]]
) {
    const uint kh = tgid.x;
    const uint m  = tgid.y;
    if (kh >= p.n_kv_heads || m >= p.batch_m) return;

    const uint pos     = p.start_pos + m;
    const uint end_pos = p.start_pos + p.batch_m;
    const uint hd      = p.head_dim;
    const ulong src_el = (ulong(m) * ulong(p.n_kv_heads) + ulong(kh)) * ulong(hd);
    device const float* ks = k_new + src_el;
    device const float* vs = v_new + src_el;

    if (pos < p.sink_tokens) {
        const ulong dst_el = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kh)) * ulong(hd);
        device half* k_sink = reinterpret_cast<device half*>(cons_mmap + p.cons_k_sink_off) + dst_el;
        device half* v_sink = reinterpret_cast<device half*>(cons_mmap + p.cons_v_sink_off) + dst_el;
        for (uint d = tiisg; d < hd; d += 32u) {
            k_sink[d] = half(ks[d]);
            v_sink[d] = half(vs[d]);
        }
        return;
    }

    if (p.cons_ring_cap > 0u && (pos + p.cons_ring_cap) >= end_pos) {
        const uint rslot   = pos % p.cons_ring_cap;
        const ulong dst_el = (ulong(rslot) * ulong(p.n_kv_heads) + ulong(kh)) * ulong(hd);
        device half* k_ring = reinterpret_cast<device half*>(cons_mmap + p.cons_k_ring_off) + dst_el;
        device half* v_ring = reinterpret_cast<device half*>(cons_mmap + p.cons_v_ring_off) + dst_el;
        for (uint d = tiisg; d < hd; d += 32u) {
            k_ring[d] = half(ks[d]);
            v_ring[d] = half(vs[d]);
        }
    }
    device const short* pin_map = reinterpret_cast<device const short*>(cons_mmap + p.cons_pin_map_off);
    const short pslot = pin_map[pos];
    if (pslot >= 0) {
        const ulong pin_el = (ulong(uint(pslot)) * ulong(p.n_kv_heads) + ulong(kh)) * ulong(hd);
        device half* k_pin = reinterpret_cast<device half*>(cons_mmap + p.cons_k_pin_off) + pin_el;
        device half* v_pin = reinterpret_cast<device half*>(cons_mmap + p.cons_v_pin_off) + pin_el;
        for (uint d = tiisg; d < hd; d += 32u) {
            k_pin[d] = half(ks[d]);
            v_pin[d] = half(vs[d]);
        }
    }
}

kernel void prt_lastkv_consumer_gqa(
    device const float*      q_buf         [[buffer(0)]],
    device const float*      k_new         [[buffer(1)]],
    device const float*      v_new         [[buffer(2)]],
    device const uchar*      kv_mmap       [[buffer(3)]],
    device const uchar*      cons_mmap     [[buffer(4)]],
    device const uchar*      w_raw         [[buffer(5)]],
    device const uchar*      hot_mmap      [[buffer(6)]],
    device const uint*       qsa_sel_pools [[buffer(7)]],
    device const uint*       qsa_sel_cnt   [[buffer(8)]],
    device float*            attn_out      [[buffer(9)]],
    constant LastKvGqaParams& p            [[buffer(10)]],
    threadgroup float*       sg_acc        [[threadgroup(0)]], // 8 * hd floats
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint  tid                              [[thread_index_in_threadgroup]],
    uint  tiisg                            [[thread_index_in_simdgroup]],
    uint  sgitg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= p.n_heads || m >= p.batch_m) return;

    const uint q_pos      = p.start_pos + m;
    const uint causal_len = q_pos + 1u;
    const uint kv_h       = h / (p.n_heads / p.n_kv_heads);
    const uint hd         = p.head_dim;
    const uint bph        = hd >> 5;
    const bool use_xhdual = (p.xhdual != 0u) && (p.n_kv_heads == 2u);

    threadgroup float s_qh[256];
    threadgroup float s_qp0[256];
    threadgroup float s_qp0_raw[256];
    threadgroup float s_qp1[256];
    threadgroup float s_qp1_raw[256];
    threadgroup float s_own[256];
    threadgroup float s_don0[256];
    threadgroup float s_don1[256];
    threadgroup float s_u[512];
    threadgroup float s_mid[128];
    threadgroup float s_dq[512];
    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    threadgroup uint  sg_don_cnt[8];
    threadgroup float s_lse_own;
    threadgroup float s_lse_don;
    threadgroup uint  s_total_don;

    device const float* qh_ptr = q_buf + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
    if (tid < hd) s_qh[tid] = qh_ptr[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_reg[8];
    float acc0[8];
    for (uint c = 0u; c < bph; ++c) {
        q_reg[c] = s_qh[c * 32u + tiisg];
        acc0[c]  = 0.0f;
    }

    device const short* cons_pin_map = reinterpret_cast<device const short*>(cons_mmap + p.cons_pin_map_off);
    device const half*  cons_ks      = reinterpret_cast<device const half*>(cons_mmap + p.cons_k_sink_off);
    device const half*  cons_vs      = reinterpret_cast<device const half*>(cons_mmap + p.cons_v_sink_off);
    device const half*  cons_kr      = reinterpret_cast<device const half*>(cons_mmap + p.cons_k_ring_off);
    device const half*  cons_vr      = reinterpret_cast<device const half*>(cons_mmap + p.cons_v_ring_off);
    device const half*  cons_kp      = reinterpret_cast<device const half*>(cons_mmap + p.cons_k_pin_off);
    device const half*  cons_vp      = reinterpret_cast<device const half*>(cons_mmap + p.cons_v_pin_off);

    auto classify_pos = [&](uint pos, thread short& out_pslot, thread bool& out_own, thread bool& out_don) {
        out_pslot = (pos < p.max_seq_len) ? cons_pin_map[pos] : short(-1);
        const bool is_pin = (pos < p.pinned_len) || (out_pslot >= 0);
        const bool want_own = ((q_pos - pos) < p.chunk_size) || (pos < p.sink_tokens) || is_pin;
        const bool has_fp16 = (pos < p.sink_tokens && pos < p.cons_max_written_end) ||
                              (out_pslot >= 0) ||
                              (pos >= p.cons_valid_floor && pos < p.cons_max_written_end);
        out_own = want_own && (pos >= p.start_pos || has_fp16);
        out_don = (!out_own) && (pos < p.start_pos);
    };

    // 1. Own Zone Online-Softmax across 8 Simdgroups (intra-batch FP32 k_new/v_new + prior FP16 sink/ring/pin)
    float m_own = -1e30f;
    float l_own = 0.0f;
    uint  don_cnt_local = 0u;
    for (uint pos = sgitg; pos < causal_len; pos += 8u) {
        short pslot = -1;
        bool in_own = false, in_don = false;
        classify_pos(pos, pslot, in_own, in_don);
        if (in_don) ++don_cnt_local;
        if (!in_own) continue;

        float dot_loc = 0.0f;
        if (pos >= p.start_pos) {
            device const float* kf = k_new + (ulong(pos - p.start_pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd);
            for (uint c = 0u; c < bph; ++c) dot_loc = fma(q_reg[c], kf[c * 32u + tiisg], dot_loc);
        } else {
            device const half* kh = (pos < p.sink_tokens)
                ? (cons_ks + (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd))
                : ((pslot >= 0)
                    ? (cons_kp + (ulong(uint(pslot)) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd))
                    : (cons_kr + (ulong(pos % p.cons_ring_cap) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd)));
            for (uint c = 0u; c < bph; ++c) dot_loc = fma(q_reg[c], float(kh[c * 32u + tiisg]), dot_loc);
        }
        const float sc    = simd_sum(dot_loc) * p.scale;
        const float m_new = max(m_own, sc);
        const float alpha = (l_own > 0.0f) ? exp(m_own - m_new) : 0.0f;
        const float w     = exp(sc - m_new);
        l_own = fma(l_own, alpha, w);
        m_own = m_new;

        if (pos >= p.start_pos) {
            device const float* vf = v_new + (ulong(pos - p.start_pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd);
            for (uint c = 0u; c < bph; ++c) acc0[c] = fma(acc0[c], alpha, w * vf[c * 32u + tiisg]);
        } else {
            device const half* vh = (pos < p.sink_tokens)
                ? (cons_vs + (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd))
                : ((pslot >= 0)
                    ? (cons_vp + (ulong(uint(pslot)) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd))
                    : (cons_vr + (ulong(pos % p.cons_ring_cap) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd)));
            for (uint c = 0u; c < bph; ++c) acc0[c] = fma(acc0[c], alpha, w * float(vh[c * 32u + tiisg]));
        }
    }

    if (tiisg == 0u) {
        sg_m[sgitg]       = m_own;
        sg_l[sgitg]       = l_own;
        sg_don_cnt[sgitg] = don_cnt_local;
    }
    for (uint c = 0u; c < bph; ++c) sg_acc[sgitg * hd + c * 32u + tiisg] = acc0[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float gm = -1e30f;
        for (uint k = 0u; k < 8u; ++k) if (sg_l[k] > 0.0f) gm = max(gm, sg_m[k]);
        float w_sg[8];
        float sum_l = 0.0f;
        uint tot_don = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            w_sg[k] = (sg_l[k] > 0.0f) ? exp(sg_m[k] - gm) : 0.0f;
            sum_l   = fma(w_sg[k], sg_l[k], sum_l);
            tot_don += sg_don_cnt[k];
        }
        if (tiisg == 0u) {
            s_lse_own   = (sum_l > 0.0f) ? (gm + log(max(sum_l, 1e-30f))) : -INFINITY;
            s_total_don = tot_don;
        }
        const float inv_l = (sum_l > 0.0f) ? (1.0f / max(sum_l, 1e-30f)) : 0.0f;
        for (uint c = 0u; c < bph; ++c) {
            const uint idx = c * 32u + tiisg;
            float sv = 0.0f;
            for (uint k = 0u; k < 8u; ++k) sv = fma(w_sg[k], sg_acc[k * hd + idx], sv);
            s_own[idx] = sv * inv_l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // R04 Zero-Overhead Short-Context Bypass: when Donor Zone is empty, skip adapters & LSE merge completely!
    if (s_total_don == 0u) {
        if (tid < hd) attn_out[(ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd) + ulong(tid)] = s_own[tid];
        return;
    }

    // 2. Partial-RoPE Dual-Subspace Query Projection (`qh -> s_qp0` / `(s_qp0, s_qp1)`)
    const uint rot_d  = min(p.rotary_dim, hd);
    const uint half_r = rot_d >> 1;
    const uint nope_d = hd - rot_d;
    const uint R      = p.dyn_rank;
    const uint dt_ra  = (p.ad_types >>  0) & 3u;
    const uint dt_rb  = (p.ad_types >>  2) & 3u;
    const uint dt_mn  = (p.ad_types >>  4) & 3u;
    const uint dt_mv  = (p.ad_types >>  6) & 3u;
    const uint dt_q1  = (p.ad_types >>  8) & 3u;
    const uint dt_q2  = (p.ad_types >> 10) & 3u;
    const uint dt_q3  = (p.ad_types >> 12) & 3u;
    const uint dt_o1  = (p.ad_types >> 14) & 3u;
    const uint dt_oq  = (p.ad_types >> 16) & 3u;
    const uint dt_o2  = (p.ad_types >> 18) & 3u;

    if (!use_xhdual) {
        if (tid < half_r) {
            const float a = (dt_ra && dt_rb) ? lkv_elem_msl(w_raw, p.mk_rope_a_off, dt_ra, ulong(kv_h) * half_r + tid) : 1.0f;
            const float b = (dt_ra && dt_rb) ? lkv_elem_msl(w_raw, p.mk_rope_b_off, dt_rb, ulong(kv_h) * half_r + tid) : 0.0f;
            const float q0 = s_qh[tid], q1 = s_qh[half_r + tid];
            s_qp0[tid]          = fma(a, q0, b * q1);
            s_qp0[half_r + tid] = fma(-b, q0, a * q1);
        }
        if (nope_d > 0u) {
            if (dt_mn != 0u) {
                const ulong mat_off = ulong(kv_h) * ulong(nope_d) * ulong(nope_d);
                for (uint o = sgitg; o < nope_d; o += 8u) {
                    float dl = 0.0f;
                    for (uint j = tiisg; j < nope_d; j += 32u) {
                        dl = fma(s_qh[rot_d + j], lkv_elem_msl(w_raw, p.mk_nope_off, dt_mn, mat_off + ulong(o) * nope_d + j), dl);
                    }
                    const float tot = simd_sum(dl);
                    if (tiisg == 0u) s_qp0[rot_d + o] = tot;
                }
            } else if (tid < nope_d) {
                s_qp0[rot_d + tid] = s_qh[rot_d + tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (nope_d > 0u && R > 0u && dt_q1 && dt_q2 && dt_q3) {
            const float inv_rms_qn = 1.0f / lkv_rms_sram(s_qh + rot_d, nope_d, tid, sg_m);
            if (tid < nope_d) s_u[tid] = s_qh[rot_d + tid] * inv_rms_qn;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < R) {
                const ulong up_off = ulong(h) * ulong(nope_d) * ulong(R);
                float a1 = 0.0f, a3 = 0.0f;
                for (uint i = 0u; i < nope_d; ++i) {
                    const float x = s_u[i];
                    a1 = fma(x, lkv_elem_msl(w_raw, p.dynq_w1_off, dt_q1, up_off + ulong(i) * R + tid), a1);
                    a3 = fma(x, lkv_elem_msl(w_raw, p.dynq_w3_off, dt_q3, up_off + ulong(i) * R + tid), a3);
                }
                s_mid[tid] = (a1 / (1.0f + exp(-a1))) * a3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < nope_d) {
                const ulong dn_off = ulong(h) * ulong(R) * ulong(nope_d);
                float acc_d = 0.0f;
                for (uint r = 0u; r < R; ++r) {
                    acc_d = fma(s_mid[r], lkv_elem_msl(w_raw, p.dynq_w2_off, dt_q2, dn_off + ulong(r) * nope_d + tid), acc_d);
                }
                s_dq[tid] = acc_d;
            }
            const float rms_qpn = lkv_rms_sram(s_qp0 + rot_d, nope_d, tid, sg_m);
            if (tid < nope_d) s_qp0[rot_d + tid] = fma(tanh(s_dq[tid]), rms_qpn, s_qp0[rot_d + tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint d_h = 0u; d_h < 2u; ++d_h) {
            threadgroup float* q_dst = (d_h == 0u) ? s_qp0 : s_qp1;
            if (tid < half_r) {
                const ulong rbase = (ulong(d_h) * 2ul + ulong(kv_h)) * ulong(half_r);
                const float a = (dt_ra && dt_rb) ? lkv_elem_msl(w_raw, p.mk_rope_a_off, dt_ra, rbase + tid) : 1.0f;
                const float b = (dt_ra && dt_rb) ? lkv_elem_msl(w_raw, p.mk_rope_b_off, dt_rb, rbase + tid) : 0.0f;
                const float q0 = s_qh[tid], q1 = s_qh[half_r + tid];
                q_dst[tid]          = fma(a, q0, b * q1);
                q_dst[half_r + tid] = fma(-b, q0, a * q1);
            }
            if (nope_d > 0u) {
                if (dt_mn != 0u) {
                    const ulong stride = 2ul * ulong(nope_d);
                    for (uint o = sgitg; o < nope_d; o += 8u) {
                        const ulong row_off = (ulong(d_h) * nope_d + o) * stride + ulong(kv_h) * nope_d;
                        float dl = 0.0f;
                        for (uint j = tiisg; j < nope_d; j += 32u) {
                            dl = fma(s_qh[rot_d + j], lkv_elem_msl(w_raw, p.mk_nope_off, dt_mn, row_off + j), dl);
                        }
                        const float tot = simd_sum(dl);
                        if (tiisg == 0u) q_dst[rot_d + o] = tot;
                    }
                } else if (tid < nope_d) {
                    q_dst[rot_d + tid] = s_qh[rot_d + tid];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (nope_d > 0u && R > 0u && dt_q1 && dt_q2 && dt_q3) {
            const uint nope2 = 2u * nope_d;
            const float inv_rms_qn = 1.0f / lkv_rms_sram(s_qh + rot_d, nope_d, tid, sg_m);
            if (tid < nope_d) s_u[tid] = s_qh[rot_d + tid] * inv_rms_qn;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < R) {
                const ulong up_off = ulong(h) * ulong(nope_d) * ulong(R);
                float a1 = 0.0f, a3 = 0.0f;
                for (uint i = 0u; i < nope_d; ++i) {
                    const float x = s_u[i];
                    a1 = fma(x, lkv_elem_msl(w_raw, p.dynq_w1_off, dt_q1, up_off + ulong(i) * R + tid), a1);
                    a3 = fma(x, lkv_elem_msl(w_raw, p.dynq_w3_off, dt_q3, up_off + ulong(i) * R + tid), a3);
                }
                s_mid[tid] = (a1 / (1.0f + exp(-a1))) * a3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < nope2) {
                const ulong dn_off = ulong(h) * ulong(R) * ulong(nope2);
                float acc_d = 0.0f;
                for (uint r = 0u; r < R; ++r) {
                    acc_d = fma(s_mid[r], lkv_elem_msl(w_raw, p.dynq_w2_off, dt_q2, dn_off + ulong(r) * nope2 + tid), acc_d);
                }
                s_dq[tid] = acc_d;
            }
            if (tid < nope_d) { s_u[tid] = s_qp0[rot_d + tid]; s_u[nope_d + tid] = s_qp1[rot_d + tid]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float rms_flat = lkv_rms_sram(s_u, nope2, tid, sg_m);
            if (tid < nope_d) {
                s_qp0[rot_d + tid] = fma(tanh(s_dq[tid]),          rms_flat, s_qp0[rot_d + tid]);
                s_qp1[rot_d + tid] = fma(tanh(s_dq[nope_d + tid]), rms_flat, s_qp1[rot_d + tid]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < hd) {
        s_qp0_raw[tid] = s_qp0[tid];
        if (use_xhdual) s_qp1_raw[tid] = s_qp1[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.kv_mode == 2u) {
        if (sgitg == 0u) {
            float r0[8];
            for (uint c = 0u; c < bph; ++c) r0[c] = s_qp0[c * 32u + tiisg];
            turbo3_rht_regs_32(r0, bph, hd, false, tiisg);
            for (uint c = 0u; c < bph; ++c) s_qp0[c * 32u + tiisg] = r0[c];
        } else if (use_xhdual && sgitg == 1u) {
            float r1[8];
            for (uint c = 0u; c < bph; ++c) r1[c] = s_qp1[c * 32u + tiisg];
            turbo3_rht_regs_32(r1, bph, hd, false, tiisg);
            for (uint c = 0u; c < bph; ++c) s_qp1[c * 32u + tiisg] = r1[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Shared Donor Zone Online-Softmax across 8 Simdgroups
    device const uchar* kl = kv_mmap + p.donor_k_off;
    device const uchar* vl = kv_mmap + p.donor_v_off;
    device const short* hot_pin_map = (p.is_2zone != 0u) ? reinterpret_cast<device const short*>(hot_mmap + p.hot_pin_map_off) : nullptr;
    device const half*  hot_k       = (p.is_2zone != 0u) ? reinterpret_cast<device const half*>(hot_mmap + p.hot_k_off) : nullptr;
    device const half*  hot_v       = (p.is_2zone != 0u) ? reinterpret_cast<device const half*>(hot_mmap + p.hot_v_off) : nullptr;
    device const half*  pin_k       = (p.is_2zone != 0u) ? reinterpret_cast<device const half*>(hot_mmap + p.pin_k_off) : nullptr;
    device const half*  pin_v       = (p.is_2zone != 0u) ? reinterpret_cast<device const half*>(hot_mmap + p.pin_v_off) : nullptr;
    const uint hot_win_start = (causal_len > p.hot_window) ? (causal_len - p.hot_window) : 0u;
    const uint hot_start     = max(hot_win_start, p.hot_valid_floor);

    float qp0_reg[8], qp0_raw_reg[8], qp1_reg[8], qp1_raw_reg[8];
    float d0_raw[8], d0_rot[8], d1_raw[8], d1_rot[8];
    for (uint c = 0u; c < bph; ++c) {
        const uint idx = c * 32u + tiisg;
        qp0_reg[c]     = s_qp0[idx];
        qp0_raw_reg[c] = s_qp0_raw[idx];
        qp1_reg[c]     = use_xhdual ? s_qp1[idx]     : 0.0f;
        qp1_raw_reg[c] = use_xhdual ? s_qp1_raw[idx] : 0.0f;
        d0_raw[c] = 0.0f; d0_rot[c] = 0.0f;
        d1_raw[c] = 0.0f; d1_rot[c] = 0.0f;
    }

    auto donor_dot_head = [&](uint pos, uint dh, thread const float* q_use, thread const float* q_raw_use, bool exact_f16) -> float {
        float dl = 0.0f;
        if (exact_f16) {
            const short hp_s = hot_pin_map[pos];
            const ulong row_el = (hp_s >= 0)
                ? ((ulong(uint(hp_s)) * ulong(p.n_kv_heads) + ulong(dh)) * ulong(hd))
                : ((ulong(pos % p.hot_ring_cap) * ulong(p.n_kv_heads) + ulong(dh)) * ulong(hd));
            device const half* kp = ((hp_s >= 0) ? pin_k : hot_k) + row_el;
            for (uint c = 0u; c < bph; ++c) dl = fma(q_raw_use[c], float(kp[c * 32u + tiisg]), dl);
            return simd_sum(dl);
        }
        const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(dh)) * ulong(bph);
        if (p.kv_mode == 2u) {
            for (uint c = 0u; c < bph; ++c) dl = fma(q_use[c], turbo3_unpack_elem(kl + (base_blk + ulong(c)) * 14ul, tiisg), dl);
        } else if (p.kv_mode == 1u) {
            const uint qi = 2u + (tiisg & 15u);
            const bool lo = (tiisg < 16u);
            for (uint c = 0u; c < bph; ++c) {
                device const uchar* kb = kl + (base_blk + ulong(c)) * 18ul;
                const float dk = float(*reinterpret_cast<device const half*>(kb));
                const uchar qb = kb[qi];
                dl = fma(q_use[c], dk * (float(lo ? (qb & 0xFu) : (qb >> 4)) - 8.0f), dl);
            }
        } else {
            for (uint c = 0u; c < bph; ++c) {
                device const uchar* kb = kl + (base_blk + ulong(c)) * 34ul;
                const float dk = float(*reinterpret_cast<device const half*>(kb));
                dl = fma(q_use[c], dk * float(as_type<char>(kb[2u + tiisg])), dl);
            }
        }
        return simd_sum(dl);
    };

    auto donor_acc_v_head = [&](uint pos, uint dh, float alpha, float w, bool exact_f16,
                                thread float* ar, thread float* at) {
        if (exact_f16) {
            const short hp_s = hot_pin_map[pos];
            const ulong row_el = (hp_s >= 0)
                ? ((ulong(uint(hp_s)) * ulong(p.n_kv_heads) + ulong(dh)) * ulong(hd))
                : ((ulong(pos % p.hot_ring_cap) * ulong(p.n_kv_heads) + ulong(dh)) * ulong(hd));
            device const half* vp = ((hp_s >= 0) ? pin_v : hot_v) + row_el;
            for (uint c = 0u; c < bph; ++c) {
                ar[c] = fma(ar[c], alpha, w * float(vp[c * 32u + tiisg]));
                at[c] *= alpha;
            }
            return;
        }
        const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(dh)) * ulong(bph);
        if (p.kv_mode == 2u || p.kv_mode == 3u) {
            for (uint c = 0u; c < bph; ++c) {
                ar[c] *= alpha;
                at[c] = fma(at[c], alpha, w * turbo3_unpack_elem(vl + (base_blk + ulong(c)) * 14ul, tiisg));
            }
        } else if (p.kv_mode == 1u) {
            const uint qi = 2u + (tiisg & 15u);
            const bool lo = (tiisg < 16u);
            for (uint c = 0u; c < bph; ++c) {
                device const uchar* vb = vl + (base_blk + ulong(c)) * 18ul;
                const float dv = float(*reinterpret_cast<device const half*>(vb));
                const uchar qb = vb[qi];
                ar[c] = fma(ar[c], alpha, w * dv * (float(lo ? (qb & 0xFu) : (qb >> 4)) - 8.0f));
            }
        } else {
            for (uint c = 0u; c < bph; ++c) {
                device const uchar* vb = vl + (base_blk + ulong(c)) * 34ul;
                const float dv = float(*reinterpret_cast<device const half*>(vb));
                ar[c] = fma(ar[c], alpha, w * dv * float(as_type<char>(vb[2u + tiisg])));
            }
        }
    };

    const bool qsa_active = (p.use_donor_qsa != 0u && p.batch_m == 1u && qsa_sel_cnt[0] > 0u);
    const uint n_sel      = qsa_active ? qsa_sel_cnt[0] : 0u;
    const uint pooled_c   = n_sel * p.kpool;
    const uint tail_start = (p.kpool > 0u) ? ((p.start_pos / p.kpool) * p.kpool) : p.start_pos;
    const uint iter_lim   = qsa_active ? (pooled_c + (p.start_pos - tail_start)) : p.start_pos;

    float m_don = -1e30f;
    float l_don = 0.0f;
    for (uint idx = sgitg; idx < iter_lim; idx += 8u) {
        const uint pos = qsa_active
            ? ((idx < pooled_c) ? (qsa_sel_pools[idx / p.kpool] * p.kpool + (idx % p.kpool)) : (tail_start + (idx - pooled_c)))
            : idx;
        if (pos >= p.start_pos) continue;
        short pslot = -1;
        bool in_own = false, in_don = false;
        classify_pos(pos, pslot, in_own, in_don);
        if (!in_don) continue;

        const bool exact_f16 = (p.is_2zone != 0u) &&
                               ((hot_pin_map[pos] >= 0) || (pos >= hot_start && pos < p.hot_max_written_end));
        float dot_tot = 0.0f;
        if (!use_xhdual) {
            dot_tot = donor_dot_head(pos, kv_h, qp0_reg, qp0_raw_reg, exact_f16);
        } else {
            dot_tot = donor_dot_head(pos, 0u, qp0_reg, qp0_raw_reg, exact_f16) +
                      donor_dot_head(pos, 1u, qp1_reg, qp1_raw_reg, exact_f16);
        }
        const float sc    = dot_tot * p.scale;
        const float m_new = max(m_don, sc);
        const float alpha = (l_don > 0.0f) ? exp(m_don - m_new) : 0.0f;
        const float w     = exp(sc - m_new);
        l_don = fma(l_don, alpha, w);
        m_don = m_new;

        if (!use_xhdual) {
            donor_acc_v_head(pos, kv_h, alpha, w, exact_f16, d0_raw, d0_rot);
        } else {
            donor_acc_v_head(pos, 0u, alpha, w, exact_f16, d0_raw, d0_rot);
            donor_acc_v_head(pos, 1u, alpha, w, exact_f16, d1_raw, d1_rot);
        }
    }

    if (tiisg == 0u) { sg_m[sgitg] = m_don; sg_l[sgitg] = l_don; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w_sg[8];
    float inv_ld = 0.0f;
    if (sgitg == 0u) {
        float gm = -1e30f;
        for (uint k = 0u; k < 8u; ++k) if (sg_l[k] > 0.0f) gm = max(gm, sg_m[k]);
        float sum_l = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            w_sg[k] = (sg_l[k] > 0.0f) ? exp(sg_m[k] - gm) : 0.0f;
            sum_l   = fma(w_sg[k], sg_l[k], sum_l);
        }
        if (tiisg == 0u) s_lse_don = (sum_l > 0.0f) ? (gm + log(max(sum_l, 1e-30f))) : -INFINITY;
        inv_ld = (sum_l > 0.0f) ? (1.0f / max(sum_l, 1e-30f)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!isfinite(s_lse_don)) {
        if (tid < hd) attn_out[(ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd) + ulong(tid)] = s_own[tid];
        return;
    }

    const bool has_rot_v = (p.kv_mode == 2u || p.kv_mode == 3u);
    auto reduce_donor_head = [&](thread const float* v_raw, thread const float* v_rot, threadgroup float* dst_don) {
        float rot_out[8] = {0,0,0,0,0,0,0,0};
        if (has_rot_v) {
            for (uint c = 0u; c < bph; ++c) sg_acc[sgitg * hd + c * 32u + tiisg] = v_rot[c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgitg == 0u) {
                for (uint c = 0u; c < bph; ++c) {
                    const uint idx = c * 32u + tiisg;
                    float sv = 0.0f;
                    for (uint k = 0u; k < 8u; ++k) sv = fma(w_sg[k], sg_acc[k * hd + idx], sv);
                    rot_out[c] = sv * inv_ld;
                }
                turbo3_rht_regs_32(rot_out, bph, hd, true, tiisg);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint c = 0u; c < bph; ++c) sg_acc[sgitg * hd + c * 32u + tiisg] = v_raw[c];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u) {
            for (uint c = 0u; c < bph; ++c) {
                const uint idx = c * 32u + tiisg;
                float sv = 0.0f;
                for (uint k = 0u; k < 8u; ++k) sv = fma(w_sg[k], sg_acc[k * hd + idx], sv);
                dst_don[idx] = fma(sv, inv_ld, rot_out[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    reduce_donor_head(d0_raw, d0_rot, s_don0);
    if (use_xhdual) reduce_donor_head(d1_raw, d1_rot, s_don1);

    // 4. Donor Output Adapter Projection (`s_don0` / `(s_don0, s_don1)` -> `s_qp0_raw` as `o_don_proj`) + 2-Way LSE Merge
    threadgroup float* o_proj = s_qp0_raw;
    if (!use_xhdual) {
        if (dt_mv != 0u) {
            if (tid < hd) {
                const ulong mat_off = ulong(kv_h) * ulong(hd) * ulong(hd);
                float acc = 0.0f;
                for (uint i = 0u; i < hd; ++i) {
                    acc = fma(s_don0[i], lkv_elem_msl(w_raw, p.mv_off, dt_mv, mat_off + ulong(i) * hd + tid), acc);
                }
                o_proj[tid] = acc;
            }
        } else if (tid < hd) {
            o_proj[tid] = s_don0[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (R > 0u && dt_o1 && dt_oq && dt_o2) {
            const uint q_in_d = (nope_d > 0u) ? nope_d : hd;
            threadgroup const float* q_sub = (nope_d > 0u) ? (s_qh + rot_d) : s_qh;
            const float inv_rms_on = 1.0f / lkv_rms_sram(s_don0, hd, tid, sg_m);
            const float inv_rms_qn = 1.0f / lkv_rms_sram(q_sub, q_in_d, tid, sg_m);
            if (tid < hd)     s_u[tid]      = s_don0[tid] * inv_rms_on;
            if (tid < q_in_d) s_u[hd + tid] = q_sub[tid]  * inv_rms_qn;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < R) {
                const ulong o1_off = ulong(h) * ulong(hd)     * ulong(R);
                const ulong oq_off = ulong(h) * ulong(q_in_d) * ulong(R);
                float g1 = 0.0f, gq = 0.0f;
                for (uint i = 0u; i < hd; ++i)     g1 = fma(s_u[i],      lkv_elem_msl(w_raw, p.dyno_w1_off, dt_o1, o1_off + ulong(i) * R + tid), g1);
                for (uint i = 0u; i < q_in_d; ++i) gq = fma(s_u[hd + i], lkv_elem_msl(w_raw, p.dyno_wq_off, dt_oq, oq_off + ulong(i) * R + tid), gq);
                s_mid[tid] = (g1 / (1.0f + exp(-g1))) * gq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < hd) {
                const ulong o2_off = ulong(h) * ulong(R) * ulong(hd);
                float dv = 0.0f;
                for (uint r = 0u; r < R; ++r) dv = fma(s_mid[r], lkv_elem_msl(w_raw, p.dyno_w2_off, dt_o2, o2_off + ulong(r) * hd + tid), dv);
                s_dq[tid] = dv;
            }
            const float rms_od = lkv_rms_sram(o_proj, hd, tid, sg_m);
            if (tid < hd) o_proj[tid] = fma(tanh(s_dq[tid]), rms_od, o_proj[tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        if (dt_mv != 0u) {
            if (tid < hd) {
                const ulong stride  = 2ul * ulong(hd);
                const ulong col_off = ulong(kv_h) * ulong(hd) + ulong(tid);
                float acc = 0.0f;
                for (uint i = 0u; i < hd; ++i) {
                    acc = fma(s_don0[i], lkv_elem_msl(w_raw, p.mv_off, dt_mv, ulong(i)      * stride + col_off), acc);
                    acc = fma(s_don1[i], lkv_elem_msl(w_raw, p.mv_off, dt_mv, ulong(hd + i) * stride + col_off), acc);
                }
                o_proj[tid] = acc;
            }
        } else if (tid < hd) {
            o_proj[tid] = (kv_h == 0u) ? s_don0[tid] : s_don1[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (R > 0u && dt_o1 && dt_oq && dt_o2) {
            const uint hd2    = 2u * hd;
            const uint q_in_d = (nope_d > 0u) ? nope_d : hd;
            threadgroup const float* q_sub = (nope_d > 0u) ? (s_qh + rot_d) : s_qh;
            if (tid < hd) { s_u[tid] = s_don0[tid]; s_u[hd + tid] = s_don1[tid]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms_oh = 1.0f / lkv_rms_sram(s_u, hd2, tid, sg_m);
            const float inv_rms_qn = 1.0f / lkv_rms_sram(q_sub, q_in_d, tid, sg_m);
            if (tid < hd2)    s_u[tid]      *= inv_rms_oh;
            if (tid < q_in_d) s_dq[tid]      = q_sub[tid] * inv_rms_qn;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < R) {
                const ulong o1_off = ulong(h) * ulong(hd2)    * ulong(R);
                const ulong oq_off = ulong(h) * ulong(q_in_d) * ulong(R);
                float g1 = 0.0f, gq = 0.0f;
                for (uint i = 0u; i < hd2; ++i)    g1 = fma(s_u[i],  lkv_elem_msl(w_raw, p.dyno_w1_off, dt_o1, o1_off + ulong(i) * R + tid), g1);
                for (uint i = 0u; i < q_in_d; ++i) gq = fma(s_dq[i], lkv_elem_msl(w_raw, p.dyno_wq_off, dt_oq, oq_off + ulong(i) * R + tid), gq);
                s_mid[tid] = (g1 / (1.0f + exp(-g1))) * gq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < hd) {
                const ulong o2_off = ulong(h) * ulong(R) * ulong(hd);
                float dv = 0.0f;
                for (uint r = 0u; r < R; ++r) dv = fma(s_mid[r], lkv_elem_msl(w_raw, p.dyno_w2_off, dt_o2, o2_off + ulong(r) * hd + tid), dv);
                s_dq[tid] = dv;
            }
            const float rms_ol = lkv_rms_sram(o_proj, hd, tid, sg_m);
            if (tid < hd) o_proj[tid] = fma(tanh(s_dq[tid]), rms_ol, o_proj[tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < hd) {
        const float l1 = s_lse_own, l2 = s_lse_don;
        float out_v = 0.0f;
        if (!isfinite(l1)) {
            out_v = o_proj[tid];
        } else {
            const float mm = max(l1, l2);
            const float w1 = exp(l1 - mm);
            const float w2 = exp(l2 - mm);
            out_v = (w1 * s_own[tid] + w2 * o_proj[tid]) / max(w1 + w2, 1e-30f);
        }
        attn_out[(ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd) + ulong(tid)] = out_v;
    }
}

kernel void prt_swiglu(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                       device float* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    const float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

kernel void prt_geglu(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                      device float* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    const float g = gate[gid];
    const float t = clamp(0.7978845608f * g * (1.0f + 0.044715f * g * g), -15.0f, 15.0f);
    out[gid] = (0.5f * g * (1.0f + tanh(t))) * up[gid];
}

struct MulSigGateParams { uint batch_m; uint nh; uint hd; };
kernel void prt_mul_sigmoid_interleaved(
    device float* y              [[buffer(0)]],
    device const float* big      [[buffer(1)]],
    constant MulSigGateParams& p [[buffer(2)]],
    uint3 gid                    [[thread_position_in_grid]]
) {
    const uint d = gid.x, h = gid.y, m = gid.z;
    if (d >= p.hd || h >= p.nh || m >= p.batch_m) return;
    const ulong q_idx = (ulong(m) * ulong(p.nh) + ulong(h)) * ulong(p.hd) + ulong(d);
    const ulong g_idx = (ulong(m) * ulong(p.nh) + ulong(h)) * ulong(2u * p.hd) + ulong(p.hd + d);
    y[q_idx] *= (1.0f / (1.0f + exp(-big[g_idx])));
}

struct DeepStackParams { uint batch_offset; uint count; uint n_layers; uint layer_idx; uint hidden_dim; };
kernel void prt_deepstack_add(
    device float* x          [[buffer(0)]],
    device const float* ds   [[buffer(1)]],
    constant DeepStackParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x, k = gid.y;
    if (d >= p.hidden_dim || k >= p.count) return;
    x[ulong(p.batch_offset + k) * ulong(p.hidden_dim) + ulong(d)] +=
        ds[(ulong(k) * ulong(p.n_layers) + ulong(p.layer_idx)) * ulong(p.hidden_dim) + ulong(d)];
}

// LiquidAI LFM2 ShortConv
struct Lfm2ConvParams { ulong cw_off; ulong cs_off; uint batch_m; uint H; uint Kc; uint save_snap; ulong snap_layer_off; ulong snap_step_stride; };
kernel void prt_lfm2_shortconv(
    device const float* bcx   [[buffer(0)]],
    device const uchar* w_raw [[buffer(1)]],
    device float* rec_mmap    [[buffer(2)]],
    device float* y_out       [[buffer(3)]],
    device float* snap_buf    [[buffer(4)]],
    constant Lfm2ConvParams& p [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.H) return;
    device const float* cw = reinterpret_cast<device const float*>(w_raw + p.cw_off) + ulong(c) * ulong(p.Kc);
    device float* cs = rec_mmap + p.cs_off;
    const uint d_conv = p.Kc - 1u;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0; k < d_conv; ++k) s[k] = cs[ulong(k) * ulong(p.H) + ulong(c)];
    for (uint t = 0; t < p.batch_m; ++t) {
        device const float* row = bcx + ulong(t) * 3ul * ulong(p.H);
        const float B = row[c], C = row[p.H + c], X = row[2u * p.H + c];
        const float bx = B * X;
        float acc = cw[d_conv] * bx;
        for (uint k = 0; k < d_conv; ++k) acc = fma(cw[k], s[k], acc);
        for (uint k = 0; k + 1u < d_conv; ++k) s[k] = s[k + 1u];
        if (d_conv > 0u) s[d_conv - 1u] = bx;
        y_out[ulong(t) * ulong(p.H) + ulong(c)] = C * acc;
        if (p.save_snap != 0u) {
            device float* dst_s = snap_buf + ulong(t) * p.snap_step_stride + p.snap_layer_off;
            for (uint k = 0; k < d_conv; ++k) dst_s[ulong(k) * ulong(p.H) + ulong(c)] = s[k];
        }
    }
    for (uint k = 0; k < d_conv; ++k) cs[ulong(k) * ulong(p.H) + ulong(c)] = s[k];
}

// FUSED Qwen3.5 / MiniCPM-V-4.7 / Qwen4 Conv1D + SiLU + QK L2-Norm (+ optional step-0 snapshot for O(1) MTP rollback!)
struct Q35ConvL2Params {
    ulong cw_off; ulong cs_off;
    uint batch_m; uint conv_ch; uint Kc; uint Hk; uint Hv; uint Sk; uint Sv; uint src_stride; uint save_step0;
    float eps;
};
kernel void prt_q35_conv_silu_l2norm(
    device const float* big    [[buffer(0)]],
    device const uchar* w_raw  [[buffer(1)]],
    device float* rec_mmap     [[buffer(2)]],
    device float* conv_out     [[buffer(3)]],
    constant Q35ConvL2Params& p [[buffer(4)]],
    device float* snap_buf     [[buffer(5)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tiisg                 [[thread_index_in_simdgroup]]
) {
    const uint key_dim = p.Hk * p.Sk;
    const bool is_qk = (tgid < 2u * p.Hk);
    const uint head_dim = is_qk ? p.Sk : p.Sv;
    const uint c_base = is_qk
        ? ((tgid < p.Hk) ? (tgid * p.Sk) : (key_dim + (tgid - p.Hk) * p.Sk))
        : (2u * key_dim + (tgid - 2u * p.Hk) * p.Sv);
    const uint n_vec = head_dim >> 5;
    const uint d_conv = p.Kc - 1u;

    device const float* cw_all = reinterpret_cast<device const float*>(w_raw + p.cw_off);
    device float* cs_all = rec_mmap + p.cs_off;

    float st[8][6];
    for (uint v = 0; v < n_vec; ++v) {
        const uint c = c_base + v * 32u + tiisg;
        for (uint k = 0; k < d_conv; ++k) st[v][k] = cs_all[ulong(k) * ulong(p.conv_ch) + ulong(c)];
    }

    for (uint t = 0; t < p.batch_m; ++t) {
        float yv[8];
        float ss = 0.0f;
        for (uint v = 0; v < n_vec; ++v) {
            const uint c = c_base + v * 32u + tiisg;
            device const float* cw = cw_all + ulong(c) * ulong(p.Kc);
            const float xt = big[ulong(t) * ulong(p.src_stride) + ulong(c)];
            float sum = xt * cw[d_conv];
            for (uint k = 0; k < d_conv; ++k) sum = fma(st[v][k], cw[k], sum);
            for (uint k = 0; k + 1u < d_conv; ++k) st[v][k] = st[v][k + 1u];
            if (d_conv > 0u) st[v][d_conv - 1u] = xt;
            const float sv = sum / (1.0f + exp(-sum));
            yv[v] = sv;
            ss = fma(sv, sv, ss);
        }
        if (p.save_step0 != 0u && t == 0u) {
            device float* cs_snap = snap_buf + p.cs_off;
            for (uint v = 0; v < n_vec; ++v) {
                const uint c = c_base + v * 32u + tiisg;
                for (uint k = 0; k < d_conv; ++k) cs_snap[ulong(k) * ulong(p.conv_ch) + ulong(c)] = st[v][k];
            }
        }
        const float inv = is_qk ? rsqrt(simd_sum(ss) + p.eps) : 1.0f;
        for (uint v = 0; v < n_vec; ++v) {
            const uint c = c_base + v * 32u + tiisg;
            conv_out[ulong(t) * ulong(p.conv_ch) + ulong(c)] = yv[v] * inv;
        }
    }
    for (uint v = 0; v < n_vec; ++v) {
        const uint c = c_base + v * 32u + tiisg;
        for (uint k = 0; k < d_conv; ++k) cs_all[ulong(k) * ulong(p.conv_ch) + ulong(c)] = st[v][k];
    }
}

// Multi-step Register-Resident DeltaNet (+ optional step-0 snapshot for O(1) MTP rollback!)
struct Q35DeltaFusedParams {
    ulong s_off; ulong dt_off; ulong a_off; ulong nw_off;
    uint batch_m; uint conv_ch; uint Hk; uint Hv; uint Sk; uint Sv; uint ab_stride; uint alpha_col_off; uint save_step0;
    float out_scale; float eps;
};
kernel void prt_q35_delta_net_multi(
    device const float* conv_out [[buffer(0)]],
    device const float* alpha    [[buffer(1)]],
    device const float* beta     [[buffer(2)]],
    device const uchar* w_raw    [[buffer(3)]],
    device float* rec_mmap       [[buffer(4)]],
    device float* core_out       [[buffer(5)]],
    constant Q35DeltaFusedParams& p [[buffer(6)]],
    device float* snap_buf       [[buffer(7)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tiisg                   [[thread_index_in_simdgroup]]
) {
    const uint row_idx = tgid.x;
    if (row_idx >= p.Hv * p.Sv) return;
    const uint hv = row_idx / p.Sv;
    const uint j  = row_idx % p.Sv;
    const uint hk = hv % p.Hk;
    const uint n_vec = p.Sk >> 5;

    device const float* dt_b  = reinterpret_cast<device const float*>(w_raw + p.dt_off);
    device const float* a_neg = reinterpret_cast<device const float*>(w_raw + p.a_off);
    const ulong row_off = p.s_off + (ulong(hv) * ulong(p.Sv) + ulong(j)) * ulong(p.Sk);
    device float* s_row = rec_mmap + row_off;

    const uint key_dim = p.Hk * p.Sk;
    const float dt_h = dt_b[hv];
    const float a_h  = a_neg[hv];

    if (n_vec == 4u) {
        float s0 = s_row[tiisg], s1 = s_row[32u + tiisg], s2 = s_row[64u + tiisg], s3 = s_row[96u + tiisg];
        for (uint t = 0; t < p.batch_m; ++t) {
            device const float* co = conv_out + ulong(t) * ulong(p.conv_ch);
            device const float* qd = co + ulong(hk * p.Sk);
            device const float* kd = co + ulong(key_dim + hk * p.Sk);
            const float vd_j = co[2u * key_dim + hv * p.Sv + j];

            const float bta   = 1.0f / (1.0f + exp(-beta[ulong(t) * ulong(p.ab_stride) + ulong(hv)]));
            const float ab    = alpha[ulong(t) * ulong(p.ab_stride) + ulong(p.alpha_col_off + hv)] + dt_h;
            const float sp    = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
            const float decay = exp(sp * a_h);

            const float k0 = kd[tiisg], k1 = kd[32u + tiisg], k2 = kd[64u + tiisg], k3 = kd[96u + tiisg];
            const float dk_loc = fma(s0, k0, fma(s1, k1, fma(s2, k2, s3 * k3)));
            const float delta_j = bta * (vd_j - simd_sum(dk_loc) * decay);
            s0 = fma(s0, decay, k0 * delta_j);
            s1 = fma(s1, decay, k1 * delta_j);
            s2 = fma(s2, decay, k2 * delta_j);
            s3 = fma(s3, decay, k3 * delta_j);
            if (p.save_step0 != 0u && t == 0u) {
                device float* sr = snap_buf + row_off;
                sr[tiisg] = s0; sr[32u + tiisg] = s1; sr[64u + tiisg] = s2; sr[96u + tiisg] = s3;
            }
            const float o_loc = fma(s0, qd[tiisg], fma(s1, qd[32u + tiisg], fma(s2, qd[64u + tiisg], s3 * qd[96u + tiisg])));
            const float out_val = simd_sum(o_loc) * p.out_scale;
            if (tiisg == 0) core_out[ulong(t) * ulong(p.Hv * p.Sv) + ulong(hv * p.Sv + j)] = out_val;
        }
        s_row[tiisg] = s0; s_row[32u + tiisg] = s1; s_row[64u + tiisg] = s2; s_row[96u + tiisg] = s3;
        return;
    }

    float s_reg[8];
    for (uint c = 0; c < n_vec; ++c) s_reg[c] = s_row[c * 32u + tiisg];
    for (uint t = 0; t < p.batch_m; ++t) {
        device const float* co = conv_out + ulong(t) * ulong(p.conv_ch);
        device const float* qd = co + ulong(hk * p.Sk);
        device const float* kd = co + ulong(key_dim + hk * p.Sk);
        const float vd_j = co[2u * key_dim + hv * p.Sv + j];

        const float bta   = 1.0f / (1.0f + exp(-beta[ulong(t) * ulong(p.ab_stride) + ulong(hv)]));
        const float ab    = alpha[ulong(t) * ulong(p.ab_stride) + ulong(p.alpha_col_off + hv)] + dt_h;
        const float sp    = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
        const float decay = exp(sp * a_h);

        float dk_loc = 0.0f;
        float k_reg[8];
        for (uint c = 0; c < n_vec; ++c) {
            k_reg[c] = kd[c * 32u + tiisg];
            dk_loc = fma(s_reg[c], k_reg[c], dk_loc);
        }
        const float delta_j = bta * (vd_j - simd_sum(dk_loc) * decay);
        float o_loc = 0.0f;
        for (uint c = 0; c < n_vec; ++c) {
            const float sn = fma(s_reg[c], decay, k_reg[c] * delta_j);
            s_reg[c] = sn;
            o_loc = fma(sn, qd[c * 32u + tiisg], o_loc);
        }
        if (p.save_step0 != 0u && t == 0u) {
            device float* sr = snap_buf + row_off;
            for (uint c = 0; c < n_vec; ++c) sr[c * 32u + tiisg] = s_reg[c];
        }
        const float out_val = simd_sum(o_loc) * p.out_scale;
        if (tiisg == 0) core_out[ulong(t) * ulong(p.Hv * p.Sv) + ulong(hv * p.Sv + j)] = out_val;
    }
    for (uint c = 0; c < n_vec; ++c) s_row[c * 32u + tiisg] = s_reg[c];
}

struct Q35GatedNormParams {
    ulong nw_off;
    uint batch_m; uint Hv; uint Sv; uint z_stride; uint z_col_off; uint use_sigmoid;
    float eps;
};
kernel void prt_q35_gated_rmsnorm_silu(
    device float* inout       [[buffer(0)]],
    device const float* z     [[buffer(1)]],
    device const uchar* w_raw [[buffer(2)]],
    constant Q35GatedNormParams& p [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint mh = tgid.x;
    if (mh >= p.batch_m * p.Hv) return;
    const uint m  = mh / p.Hv;
    const uint hv = mh % p.Hv;
    device float* xr = inout + ulong(mh) * ulong(p.Sv);
    device const float* zr = z + ulong(m) * ulong(p.z_stride) + ulong(p.z_col_off) + ulong(hv) * ulong(p.Sv);
    device const float* wr = reinterpret_cast<device const float*>(w_raw + p.nw_off);

    float ss = 0.0f;
    for (uint i = tiisg; i < p.Sv; i += 32u) { float v = xr[i]; ss = fma(v, v, ss); }
    const float inv = rsqrt(simd_sum(ss) / float(p.Sv) + p.eps);
    for (uint i = tiisg; i < p.Sv; i += 32u) {
        const float zv = zr[i];
        const float gv = (p.use_sigmoid != 0u) ? (1.0f / (1.0f + exp(-zv))) : (zv / (1.0f + exp(-zv)));
        xr[i] = (xr[i] * inv * wr[i]) * gv;
    }
}

