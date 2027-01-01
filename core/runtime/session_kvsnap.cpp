#include "runtime_helpers.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace pocketrt {

namespace {

constexpr uint32_t kKvSnapMagic   = 0x53564B50u; // "PKVS"
constexpr uint32_t kKvSnapVersion = 3u;

#pragma pack(push, 1)
struct KvSnapHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t model_fingerprint;
    uint32_t kv_quant;
    uint32_t num_layers;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t token_row_bytes;
    uint32_t cur_len;
    uint32_t pinned_len;
    uint32_t rope_pos;
    uint32_t pinned_rope_pos;
    uint32_t mtp_kv_len;
    uint64_t total_evicted_tokens;
    uint32_t has_pending_unfed_token;
    uint32_t pending_unfed_token;
    uint32_t mtp_kv_synced;
    uint32_t mtp_pending_h_floats;
    uint32_t cached_tokens_count;
    uint64_t rec_floats;
    uint64_t rec_snap_floats;
    uint64_t ple_floats;
    uint64_t ple_snap_floats;
    int32_t  ple_prev_tokens[4];
    int32_t  ple_prev_snapshot[4];
    uint32_t qsa_num_layers;
    uint32_t qsa_idx_dim;
    uint32_t qsa_kpool;
    uint32_t qsa_raw_tokens;
    uint32_t qsa_pool_count;
    uint32_t num_pinned_spans;
    uint32_t hot_window;
    uint32_t hot_ring_cap;
    uint32_t pinned_fp16_cap;
    uint32_t pinned_fp16_used;
    uint32_t hot_valid_floor;
    uint32_t hot_max_written_end;
    uint32_t hot_ckpt_end;
    uint32_t hot_ckpt_len;
    uint64_t hot_payload_bytes;
    uint32_t cons_num_layers;
    uint32_t cons_chunk_size;
    uint32_t cons_sink_tokens;
    uint32_t cons_ring_cap;
    uint32_t cons_pin_cap;
    uint32_t cons_pin_used;
    uint32_t cons_valid_floor;
    uint32_t cons_max_written_end;
    uint32_t cons_ckpt_end;
    uint32_t cons_ckpt_len;
    uint64_t cons_payload_bytes;
    uint64_t payload_bytes;
    uint64_t payload_fnv64;
};
#pragma pack(pop)

inline uint64_t fnv1a_update(uint64_t h, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t compute_engine_fingerprint(const EngineImpl& eng) noexcept {
    const auto& hp = eng.hparams();
    uint64_t h = 14695981039346656037ULL;
    const uint64_t fields[] = {
        static_cast<uint64_t>(hp.family),
        static_cast<uint64_t>(hp.n_layers),
        static_cast<uint64_t>(hp.hidden_dim),
        static_cast<uint64_t>(hp.ffn_dim),
        static_cast<uint64_t>(hp.n_heads),
        static_cast<uint64_t>(hp.n_kv_heads),
        static_cast<uint64_t>(hp.head_dim),
        static_cast<uint64_t>(hp.vocab_size),
        static_cast<uint64_t>(hp.n_attn_layers),
        static_cast<uint64_t>(hp.n_rec_layers),
        static_cast<uint64_t>(hp.hc_mult),
        static_cast<uint64_t>(hp.has_ple ? 1u : 0u),
        static_cast<uint64_t>(hp.indexer_kpool),
        static_cast<uint64_t>(hp.is_moe ? hp.n_experts : 0u),
        static_cast<uint64_t>(hp.has_lastkv ? 1u : 0u),
        static_cast<uint64_t>(hp.has_lastkv ? hp.lastkv_donor_layer : 0u),
        static_cast<uint64_t>(hp.has_lastkv ? hp.lastkv_chunk_size : 0u),
        static_cast<uint64_t>(hp.has_lastkv ? hp.lastkv_sink_tokens : 0u),
        eng.weight_bytes()
    };
    return fnv1a_update(h, fields, sizeof(fields));
}

inline bool safe_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

inline bool safe_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > UINT64_MAX - a) return false;
    out = a + b;
    return true;
}

} // namespace

prt_status_t SessionImpl::save_kv_snapshot(const char* snapshot_path) const {
    if (!snapshot_path || snapshot_path[0] == '\0') return PRT_ERR_INVALID_ARGUMENT;
    engine_.backend().sync_llm_graph_to_host_kv(const_cast<QuantizedKVCache*>(&kv_cache_));
    const uint8_t* k_base = kv_cache_.raw_kv_mmap_base();
    const uint8_t* v_base = kv_cache_.raw_v_mmap_base();
    if (!k_base || !v_base) return PRT_ERR_INTERNAL;

    KvSnapHeader hdr {};
    hdr.magic                   = kKvSnapMagic;
    hdr.version                 = kKvSnapVersion;
    hdr.model_fingerprint       = compute_engine_fingerprint(engine_);
    hdr.kv_quant                = static_cast<uint32_t>(kv_cache_.kv_quant());
    hdr.num_layers              = kv_cache_.num_layers();
    hdr.num_kv_heads            = kv_cache_.num_kv_heads();
    hdr.head_dim                = kv_cache_.head_dim();
    hdr.token_row_bytes         = static_cast<uint32_t>(kv_cache_.raw_kv_token_row_bytes());
    hdr.cur_len                 = kv_cache_.current_len();
    hdr.pinned_len              = kv_cache_.pinned_len();
    hdr.rope_pos                = kv_cache_.current_rope_pos();
    hdr.pinned_rope_pos         = kv_cache_.pinned_rope_pos();
    hdr.mtp_kv_len              = kv_cache_.mtp_kv_len();
    hdr.total_evicted_tokens    = kv_cache_.total_evicted_tokens();
    hdr.has_pending_unfed_token = has_pending_unfed_token_ ? 1u : 0u;
    hdr.pending_unfed_token     = pending_unfed_token_;
    hdr.mtp_kv_synced           = mtp_kv_synced_ ? 1u : 0u;
    hdr.mtp_pending_h_floats    = static_cast<uint32_t>(mtp_pending_h_.size());
    hdr.cached_tokens_count     = (cached_tokens_.size() == hdr.cur_len) ? static_cast<uint32_t>(cached_tokens_.size()) : 0u;
    hdr.rec_floats              = kv_cache_.recurrent_floats();
    hdr.rec_snap_floats         = kv_cache_.rec_snapshot().size();
    hdr.ple_floats              = kv_cache_.ple_conv_floats();
    hdr.ple_snap_floats         = kv_cache_.ple_conv_snapshot().size();
    for (int i = 0; i < 4; ++i) {
        hdr.ple_prev_tokens[i]   = kv_cache_.ple_prev_tokens()[i];
        hdr.ple_prev_snapshot[i] = kv_cache_.ple_prev_snapshot()[i];
    }
    hdr.qsa_num_layers = kv_cache_.qsa_num_layers();
    hdr.qsa_idx_dim    = kv_cache_.qsa_idx_dim();
    hdr.qsa_kpool      = kv_cache_.qsa_kpool();
    hdr.qsa_raw_tokens = (hdr.qsa_num_layers > 0) ? std::min<uint32_t>(hdr.cur_len, kv_cache_.qsa_raw_ring_cap()) : 0u;
    hdr.qsa_pool_count = (hdr.qsa_num_layers > 0 && hdr.qsa_kpool > 0) ? (hdr.cur_len / hdr.qsa_kpool) : 0u;
    hdr.num_pinned_spans    = kv_cache_.pinned_span_count();
    hdr.hot_window          = kv_cache_.hot_window_tokens();
    hdr.hot_ring_cap        = kv_cache_.hot_ring_capacity();
    hdr.pinned_fp16_cap     = kv_cache_.pinned_fp16_capacity();
    hdr.pinned_fp16_used    = kv_cache_.pinned_fp16_used();
    hdr.hot_valid_floor     = kv_cache_.hot_valid_floor();
    hdr.hot_max_written_end = kv_cache_.hot_max_written_end();
    hdr.hot_ckpt_end        = kv_cache_.hot_ckpt_end();
    hdr.hot_ckpt_len        = kv_cache_.hot_ckpt_len();
    hdr.hot_payload_bytes   = kv_cache_.has_hot_ring() ? kv_cache_.raw_hot_payload_bytes() : 0ULL;
    hdr.cons_num_layers      = kv_cache_.is_lastkv_mode() ? kv_cache_.lastkv_num_consumers() : 0u;
    hdr.cons_chunk_size      = kv_cache_.is_lastkv_mode() ? kv_cache_.lastkv_chunk_size() : 0u;
    hdr.cons_sink_tokens     = kv_cache_.is_lastkv_mode() ? kv_cache_.lastkv_sink_tokens() : 0u;
    hdr.cons_ring_cap        = kv_cache_.is_lastkv_mode() ? kv_cache_.lastkv_ring_capacity() : 0u;
    hdr.cons_pin_cap         = kv_cache_.is_lastkv_mode() ? kv_cache_.lastkv_pin_capacity() : 0u;
    hdr.cons_pin_used        = kv_cache_.is_lastkv_mode() ? kv_cache_.lastkv_pin_used() : 0u;
    hdr.cons_valid_floor     = kv_cache_.is_lastkv_mode() ? kv_cache_.lastkv_valid_floor() : 0u;
    hdr.cons_max_written_end = kv_cache_.is_lastkv_mode() ? kv_cache_.lastkv_max_written_end() : 0u;
    hdr.cons_ckpt_end        = kv_cache_.is_lastkv_mode() ? kv_cache_.lastkv_ckpt_end() : 0u;
    hdr.cons_ckpt_len        = kv_cache_.is_lastkv_mode() ? kv_cache_.lastkv_ckpt_len() : 0u;

    const size_t cons_row_bytes = static_cast<size_t>(hdr.num_kv_heads) * hdr.head_dim * sizeof(uint16_t);
    const uint32_t cons_sink_rows = std::min(hdr.cons_max_written_end, hdr.cons_sink_tokens);
    const uint32_t cons_ring_rows = std::min(hdr.cons_max_written_end, hdr.cons_ring_cap);
    const uint32_t cons_ckpt_rows = hdr.cons_ckpt_len;
    const uint32_t cons_pin_rows  = hdr.cons_pin_used;
    const uint32_t cons_map_rows  = std::min(hdr.cons_max_written_end, kv_cache_.max_seq_len());
    hdr.cons_payload_bytes = (hdr.cons_num_layers > 0)
        ? (static_cast<uint64_t>(hdr.cons_num_layers) * 2ULL *
           static_cast<uint64_t>(cons_sink_rows + cons_ring_rows + cons_ckpt_rows + cons_pin_rows) * cons_row_bytes +
           static_cast<uint64_t>(cons_map_rows) * sizeof(int16_t))
        : 0ULL;

    const size_t k_layer_stride = kv_cache_.raw_kv_layer_stride_bytes();
    const size_t v_layer_stride = kv_cache_.raw_v_layer_stride_bytes();
    const size_t active_k_row   = static_cast<size_t>(hdr.cur_len) * kv_cache_.raw_kv_token_row_bytes();
    const size_t active_v_row   = static_cast<size_t>(hdr.cur_len) * kv_cache_.raw_v_token_row_bytes();
    const size_t qsa_raw_bytes  = static_cast<size_t>(hdr.qsa_raw_tokens) * hdr.qsa_idx_dim * sizeof(float);
    const size_t qsa_pl_bytes   = static_cast<size_t>(hdr.qsa_pool_count) * hdr.qsa_idx_dim * sizeof(uint16_t);

    uint64_t fnv = 14695981039346656037ULL;
    uint64_t total_payload = 0;
    auto hash_chunk = [&](const void* ptr, size_t n) {
        if (n == 0) return;
        fnv = fnv1a_update(fnv, ptr, n);
        total_payload += static_cast<uint64_t>(n);
    };

    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
        hash_chunk(k_base + static_cast<size_t>(l) * k_layer_stride, active_k_row);
        hash_chunk(v_base + static_cast<size_t>(l) * v_layer_stride, active_v_row);
    }
    if (hdr.rec_floats > 0 && kv_cache_.recurrent_data()) {
        hash_chunk(kv_cache_.recurrent_data(), static_cast<size_t>(hdr.rec_floats) * sizeof(float));
    }
    if (hdr.rec_snap_floats > 0) {
        hash_chunk(kv_cache_.rec_snapshot().data(), static_cast<size_t>(hdr.rec_snap_floats) * sizeof(float));
    }
    if (hdr.ple_floats > 0 && kv_cache_.ple_conv_state()) {
        hash_chunk(kv_cache_.ple_conv_state(), static_cast<size_t>(hdr.ple_floats) * sizeof(float));
    }
    if (hdr.ple_snap_floats > 0) {
        hash_chunk(kv_cache_.ple_conv_snapshot().data(), static_cast<size_t>(hdr.ple_snap_floats) * sizeof(float));
    }
    if (hdr.qsa_num_layers > 0 && kv_cache_.raw_qsa_mmap_base()) {
        const uint8_t* qb = kv_cache_.raw_qsa_mmap_base();
        const size_t raw_st  = kv_cache_.raw_qsa_raw_layer_stride_bytes();
        const size_t pl_base = kv_cache_.raw_qsa_pool_base_offset_bytes();
        const size_t pl_st   = kv_cache_.raw_qsa_pool_layer_stride_bytes();
        for (uint32_t l = 0; l < hdr.qsa_num_layers; ++l) {
            hash_chunk(qb + static_cast<size_t>(l) * raw_st, qsa_raw_bytes);
            hash_chunk(qb + pl_base + static_cast<size_t>(l) * pl_st, qsa_pl_bytes);
        }
    }
    if (hdr.mtp_pending_h_floats > 0) {
        hash_chunk(mtp_pending_h_.data(), static_cast<size_t>(hdr.mtp_pending_h_floats) * sizeof(float));
    }
    if (hdr.cached_tokens_count > 0) {
        hash_chunk(cached_tokens_.data(), static_cast<size_t>(hdr.cached_tokens_count) * sizeof(uint32_t));
    }
    if (hdr.num_pinned_spans > 0) {
        hash_chunk(kv_cache_.pinned_spans(), static_cast<size_t>(hdr.num_pinned_spans) * sizeof(QuantizedKVCache::PinnedSpan));
    }
    if (hdr.hot_payload_bytes > 0 && kv_cache_.raw_hot_mmap_base()) {
        hash_chunk(kv_cache_.raw_hot_mmap_base(), static_cast<size_t>(hdr.hot_payload_bytes));
    }
    if (hdr.cons_num_layers > 0) {
        for (uint32_t c = 0; c < hdr.cons_num_layers; ++c) {
            hash_chunk(kv_cache_.raw_cons_k_sink(c), static_cast<size_t>(cons_sink_rows) * cons_row_bytes);
            hash_chunk(kv_cache_.raw_cons_v_sink(c), static_cast<size_t>(cons_sink_rows) * cons_row_bytes);
            hash_chunk(kv_cache_.raw_cons_k_ring(c), static_cast<size_t>(cons_ring_rows) * cons_row_bytes);
            hash_chunk(kv_cache_.raw_cons_v_ring(c), static_cast<size_t>(cons_ring_rows) * cons_row_bytes);
            hash_chunk(kv_cache_.raw_cons_k_ckpt(c), static_cast<size_t>(cons_ckpt_rows) * cons_row_bytes);
            hash_chunk(kv_cache_.raw_cons_v_ckpt(c), static_cast<size_t>(cons_ckpt_rows) * cons_row_bytes);
            hash_chunk(kv_cache_.raw_cons_k_pin(c),  static_cast<size_t>(cons_pin_rows)  * cons_row_bytes);
            hash_chunk(kv_cache_.raw_cons_v_pin(c),  static_cast<size_t>(cons_pin_rows)  * cons_row_bytes);
        }
        if (cons_map_rows > 0) {
            hash_chunk(kv_cache_.raw_cons_pos_to_pin(), static_cast<size_t>(cons_map_rows) * sizeof(int16_t));
        }
    }
    hdr.payload_bytes = total_payload;
    hdr.payload_fnv64 = fnv;

    const std::string tmp_path = std::string(snapshot_path) + ".tmp";
    FILE* fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) return PRT_ERR_IO_MMAP_FAILED;

    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    auto write_chunk = [&](const void* ptr, size_t n) {
        if (!ok || n == 0) return;
        ok = (std::fwrite(ptr, 1, n, fp) == n);
    };

    for (uint32_t l = 0; l < hdr.num_layers && ok; ++l) {
        write_chunk(k_base + static_cast<size_t>(l) * k_layer_stride, active_k_row);
        write_chunk(v_base + static_cast<size_t>(l) * v_layer_stride, active_v_row);
    }
    if (hdr.rec_floats > 0 && kv_cache_.recurrent_data()) {
        write_chunk(kv_cache_.recurrent_data(), static_cast<size_t>(hdr.rec_floats) * sizeof(float));
    }
    if (hdr.rec_snap_floats > 0) {
        write_chunk(kv_cache_.rec_snapshot().data(), static_cast<size_t>(hdr.rec_snap_floats) * sizeof(float));
    }
    if (hdr.ple_floats > 0 && kv_cache_.ple_conv_state()) {
        write_chunk(kv_cache_.ple_conv_state(), static_cast<size_t>(hdr.ple_floats) * sizeof(float));
    }
    if (hdr.ple_snap_floats > 0) {
        write_chunk(kv_cache_.ple_conv_snapshot().data(), static_cast<size_t>(hdr.ple_snap_floats) * sizeof(float));
    }
    if (hdr.qsa_num_layers > 0 && kv_cache_.raw_qsa_mmap_base()) {
        const uint8_t* qb = kv_cache_.raw_qsa_mmap_base();
        const size_t raw_st  = kv_cache_.raw_qsa_raw_layer_stride_bytes();
        const size_t pl_base = kv_cache_.raw_qsa_pool_base_offset_bytes();
        const size_t pl_st   = kv_cache_.raw_qsa_pool_layer_stride_bytes();
        for (uint32_t l = 0; l < hdr.qsa_num_layers && ok; ++l) {
            write_chunk(qb + static_cast<size_t>(l) * raw_st, qsa_raw_bytes);
            write_chunk(qb + pl_base + static_cast<size_t>(l) * pl_st, qsa_pl_bytes);
        }
    }
    if (hdr.mtp_pending_h_floats > 0) {
        write_chunk(mtp_pending_h_.data(), static_cast<size_t>(hdr.mtp_pending_h_floats) * sizeof(float));
    }
    if (hdr.cached_tokens_count > 0) {
        write_chunk(cached_tokens_.data(), static_cast<size_t>(hdr.cached_tokens_count) * sizeof(uint32_t));
    }
    if (hdr.num_pinned_spans > 0) {
        write_chunk(kv_cache_.pinned_spans(), static_cast<size_t>(hdr.num_pinned_spans) * sizeof(QuantizedKVCache::PinnedSpan));
    }
    if (hdr.hot_payload_bytes > 0 && kv_cache_.raw_hot_mmap_base()) {
        write_chunk(kv_cache_.raw_hot_mmap_base(), static_cast<size_t>(hdr.hot_payload_bytes));
    }
    if (hdr.cons_num_layers > 0) {
        for (uint32_t c = 0; c < hdr.cons_num_layers && ok; ++c) {
            write_chunk(kv_cache_.raw_cons_k_sink(c), static_cast<size_t>(cons_sink_rows) * cons_row_bytes);
            write_chunk(kv_cache_.raw_cons_v_sink(c), static_cast<size_t>(cons_sink_rows) * cons_row_bytes);
            write_chunk(kv_cache_.raw_cons_k_ring(c), static_cast<size_t>(cons_ring_rows) * cons_row_bytes);
            write_chunk(kv_cache_.raw_cons_v_ring(c), static_cast<size_t>(cons_ring_rows) * cons_row_bytes);
            write_chunk(kv_cache_.raw_cons_k_ckpt(c), static_cast<size_t>(cons_ckpt_rows) * cons_row_bytes);
            write_chunk(kv_cache_.raw_cons_v_ckpt(c), static_cast<size_t>(cons_ckpt_rows) * cons_row_bytes);
            write_chunk(kv_cache_.raw_cons_k_pin(c),  static_cast<size_t>(cons_pin_rows)  * cons_row_bytes);
            write_chunk(kv_cache_.raw_cons_v_pin(c),  static_cast<size_t>(cons_pin_rows)  * cons_row_bytes);
        }
        if (cons_map_rows > 0) {
            write_chunk(kv_cache_.raw_cons_pos_to_pin(), static_cast<size_t>(cons_map_rows) * sizeof(int16_t));
        }
    }

    if (ok) ok = (std::fflush(fp) == 0);
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
    if (ok) ::fsync(fileno(fp));
#endif
    if (std::fclose(fp) != 0) ok = false;

    if (!ok) {
        std::remove(tmp_path.c_str());
        return PRT_ERR_IO_MMAP_FAILED;
    }
    if (std::rename(tmp_path.c_str(), snapshot_path) != 0) {
        std::remove(tmp_path.c_str());
        return PRT_ERR_IO_MMAP_FAILED;
    }
    return PRT_OK;
}

prt_status_t SessionImpl::load_kv_snapshot(const char* snapshot_path) {
    if (!snapshot_path || snapshot_path[0] == '\0') return PRT_ERR_INVALID_ARGUMENT;
    uint8_t* k_base = kv_cache_.raw_kv_mmap_base();
    uint8_t* v_base = kv_cache_.raw_v_mmap_base();
    if (!k_base || !v_base) return PRT_ERR_INTERNAL;

    FILE* fp = std::fopen(snapshot_path, "rb");
    if (!fp) return PRT_ERR_IO_MMAP_FAILED;

    uint64_t file_size = 0;
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
    struct stat st {};
    if (::fstat(fileno(fp), &st) != 0 || st.st_size < static_cast<off_t>(sizeof(KvSnapHeader))) {
        std::fclose(fp);
        return PRT_ERR_CORRUPT_GGUF;
    }
    file_size = static_cast<uint64_t>(st.st_size);
#else
    if (std::fseek(fp, 0, SEEK_END) != 0) { std::fclose(fp); return PRT_ERR_CORRUPT_GGUF; }
    long sz = std::ftell(fp);
    if (sz < static_cast<long>(sizeof(KvSnapHeader))) { std::fclose(fp); return PRT_ERR_CORRUPT_GGUF; }
    file_size = static_cast<uint64_t>(sz);
    std::rewind(fp);
#endif

    KvSnapHeader hdr {};
    if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) {
        std::fclose(fp);
        return PRT_ERR_CORRUPT_GGUF;
    }

    const uint64_t expected_fp = compute_engine_fingerprint(engine_);
    const bool header_ok =
        hdr.magic == kKvSnapMagic &&
        hdr.version == kKvSnapVersion &&
        hdr.model_fingerprint == expected_fp &&
        hdr.kv_quant == static_cast<uint32_t>(kv_cache_.kv_quant()) &&
        hdr.num_layers == kv_cache_.num_layers() &&
        hdr.num_kv_heads == kv_cache_.num_kv_heads() &&
        hdr.head_dim == kv_cache_.head_dim() &&
        hdr.token_row_bytes == kv_cache_.raw_kv_token_row_bytes() &&
        hdr.cur_len <= kv_cache_.max_seq_len() &&
        hdr.pinned_len <= hdr.cur_len &&
        hdr.mtp_kv_len <= kv_cache_.max_seq_len() &&
        hdr.rec_floats == kv_cache_.recurrent_floats() &&
        (hdr.rec_snap_floats == 0 || hdr.rec_snap_floats == hdr.rec_floats) &&
        hdr.ple_floats == kv_cache_.ple_conv_floats() &&
        (hdr.ple_snap_floats == 0 || hdr.ple_snap_floats == hdr.ple_floats) &&
        hdr.qsa_num_layers == kv_cache_.qsa_num_layers() &&
        hdr.qsa_idx_dim == kv_cache_.qsa_idx_dim() &&
        hdr.qsa_kpool == kv_cache_.qsa_kpool() &&
        hdr.qsa_raw_tokens == ((hdr.qsa_num_layers > 0) ? std::min<uint32_t>(hdr.cur_len, kv_cache_.qsa_raw_ring_cap()) : 0u) &&
        hdr.qsa_pool_count == ((hdr.qsa_num_layers > 0 && hdr.qsa_kpool > 0) ? (hdr.cur_len / hdr.qsa_kpool) : 0u) &&
        hdr.mtp_pending_h_floats <= static_cast<uint32_t>(std::max<uint32_t>(1u, engine_.hparams().hc_mult) * engine_.hparams().hidden_dim) &&
        (hdr.cached_tokens_count == 0u || hdr.cached_tokens_count == hdr.cur_len) &&
        hdr.num_pinned_spans <= QuantizedKVCache::kMaxPinnedSpans &&
        ((hdr.hot_window == 0u) == !kv_cache_.is_turbo3_2zone_kv()) &&
        (hdr.hot_window == 0u || (hdr.hot_ring_cap == 2u * hdr.hot_window &&
                                  hdr.hot_window <= kv_cache_.max_seq_len() &&
                                  hdr.pinned_fp16_cap <= kv_cache_.max_seq_len() &&
                                  hdr.pinned_fp16_used <= hdr.pinned_fp16_cap &&
                                  hdr.hot_ckpt_len <= hdr.hot_window)) &&
        hdr.cons_num_layers == (kv_cache_.is_lastkv_mode() ? kv_cache_.lastkv_num_consumers() : 0u) &&
        (hdr.cons_num_layers == 0u || (hdr.cons_chunk_size == kv_cache_.lastkv_chunk_size() &&
                                       hdr.cons_sink_tokens == kv_cache_.lastkv_sink_tokens() &&
                                       hdr.cons_ring_cap == kv_cache_.lastkv_ring_capacity() &&
                                       hdr.cons_pin_cap <= kv_cache_.max_seq_len() &&
                                       hdr.cons_pin_used <= hdr.cons_pin_cap &&
                                       hdr.cons_ckpt_len <= hdr.cons_chunk_size &&
                                       hdr.cons_max_written_end <= kv_cache_.max_seq_len()));

    if (!header_ok) {
        std::fclose(fp);
        return PRT_ERR_CORRUPT_GGUF;
    }

    uint64_t expected_payload = 0, tmp1 = 0, tmp2 = 0;
    const uint64_t active_k_row = static_cast<uint64_t>(hdr.cur_len) * kv_cache_.raw_kv_token_row_bytes();
    const uint64_t active_v_row = static_cast<uint64_t>(hdr.cur_len) * kv_cache_.raw_v_token_row_bytes();
    if (!safe_add_u64(active_k_row, active_v_row, tmp2) ||
        !safe_mul_u64(tmp2, hdr.num_layers, tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload) ||
        !safe_mul_u64(hdr.rec_floats, sizeof(float), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload) ||
        !safe_mul_u64(hdr.rec_snap_floats, sizeof(float), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload) ||
        !safe_mul_u64(hdr.ple_floats, sizeof(float), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload) ||
        !safe_mul_u64(hdr.ple_snap_floats, sizeof(float), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload)) {
        std::fclose(fp);
        return PRT_ERR_CORRUPT_GGUF;
    }
    const uint64_t qsa_raw_bytes = static_cast<uint64_t>(hdr.qsa_raw_tokens) * hdr.qsa_idx_dim * sizeof(float);
    const uint64_t qsa_pl_bytes  = static_cast<uint64_t>(hdr.qsa_pool_count) * hdr.qsa_idx_dim * sizeof(uint16_t);
    if (!safe_add_u64(qsa_raw_bytes, qsa_pl_bytes, tmp1) ||
        !safe_mul_u64(tmp1, hdr.qsa_num_layers, tmp2) ||
        !safe_add_u64(expected_payload, tmp2, expected_payload) ||
        !safe_mul_u64(hdr.mtp_pending_h_floats, sizeof(float), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload) ||
        !safe_mul_u64(hdr.cached_tokens_count, sizeof(uint32_t), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload) ||
        !safe_mul_u64(hdr.num_pinned_spans, sizeof(QuantizedKVCache::PinnedSpan), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload)) {
        std::fclose(fp);
        return PRT_ERR_CORRUPT_GGUF;
    }
    uint64_t expected_hot_bytes = 0;
    if (hdr.hot_window > 0) {
        const uint64_t row_elems = static_cast<uint64_t>(hdr.num_kv_heads) * hdr.head_dim;
        const uint64_t total_slots = static_cast<uint64_t>(hdr.hot_ring_cap) + hdr.hot_window + hdr.pinned_fp16_cap;
        uint64_t u16_elems = 0, u16_bytes = 0;
        if (!safe_mul_u64(total_slots, row_elems, tmp1) ||
            !safe_mul_u64(tmp1, hdr.num_layers, tmp2) ||
            !safe_mul_u64(tmp2, 2ULL, u16_elems) ||
            !safe_mul_u64(u16_elems, sizeof(uint16_t), u16_bytes) ||
            !safe_mul_u64(kv_cache_.max_seq_len(), sizeof(int16_t), tmp1) ||
            !safe_add_u64(u16_bytes, tmp1, expected_hot_bytes)) {
            std::fclose(fp);
            return PRT_ERR_CORRUPT_GGUF;
        }
    }
    if (hdr.hot_payload_bytes != expected_hot_bytes ||
        !safe_add_u64(expected_payload, expected_hot_bytes, expected_payload)) {
        std::fclose(fp);
        return PRT_ERR_CORRUPT_GGUF;
    }
    uint64_t expected_cons_bytes = 0;
    const uint64_t cons_row_bytes = static_cast<uint64_t>(hdr.num_kv_heads) * hdr.head_dim * sizeof(uint16_t);
    const uint32_t cons_sink_rows = std::min(hdr.cons_max_written_end, hdr.cons_sink_tokens);
    const uint32_t cons_ring_rows = std::min(hdr.cons_max_written_end, hdr.cons_ring_cap);
    const uint32_t cons_ckpt_rows = hdr.cons_ckpt_len;
    const uint32_t cons_pin_rows  = hdr.cons_pin_used;
    const uint32_t cons_map_rows  = std::min(hdr.cons_max_written_end, kv_cache_.max_seq_len());
    if (hdr.cons_num_layers > 0) {
        const uint64_t saved_rows = static_cast<uint64_t>(cons_sink_rows) + cons_ring_rows + cons_ckpt_rows + cons_pin_rows;
        uint64_t u16_bytes = 0;
        if (!safe_mul_u64(saved_rows, cons_row_bytes, tmp1) ||
            !safe_mul_u64(tmp1, hdr.cons_num_layers, tmp2) ||
            !safe_mul_u64(tmp2, 2ULL, u16_bytes) ||
            !safe_mul_u64(cons_map_rows, sizeof(int16_t), tmp1) ||
            !safe_add_u64(u16_bytes, tmp1, expected_cons_bytes)) {
            std::fclose(fp);
            return PRT_ERR_CORRUPT_GGUF;
        }
    }
    if (hdr.cons_payload_bytes != expected_cons_bytes ||
        !safe_add_u64(expected_payload, expected_cons_bytes, expected_payload)) {
        std::fclose(fp);
        return PRT_ERR_CORRUPT_GGUF;
    }
    if (expected_payload != hdr.payload_bytes ||
        sizeof(KvSnapHeader) + expected_payload != file_size) {
        std::fclose(fp);
        return PRT_ERR_CORRUPT_GGUF;
    }

    // Stream-verify FNV-1a checksum before mutating live session KV.
    {
        uint64_t check_fnv = 14695981039346656037ULL;
        uint8_t buf[16384];
        uint64_t rem = expected_payload;
        while (rem > 0) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, sizeof(buf)));
            if (std::fread(buf, 1, chunk, fp) != chunk) {
                std::fclose(fp);
                return PRT_ERR_CORRUPT_GGUF;
            }
            check_fnv = fnv1a_update(check_fnv, buf, chunk);
            rem -= chunk;
        }
        if (check_fnv != hdr.payload_fnv64) {
            std::fclose(fp);
            return PRT_ERR_CORRUPT_GGUF;
        }
        if (std::fseek(fp, static_cast<long>(sizeof(KvSnapHeader)), SEEK_SET) != 0) {
            std::fclose(fp);
            return PRT_ERR_IO_MMAP_FAILED;
        }
    }

    bool ok = true;
    auto read_chunk = [&](void* ptr, size_t n) {
        if (!ok || n == 0) return;
        ok = (std::fread(ptr, 1, n, fp) == n);
    };

    const size_t k_layer_stride = kv_cache_.raw_kv_layer_stride_bytes();
    const size_t v_layer_stride = kv_cache_.raw_v_layer_stride_bytes();
    for (uint32_t l = 0; l < hdr.num_layers && ok; ++l) {
        read_chunk(k_base + static_cast<size_t>(l) * k_layer_stride, static_cast<size_t>(active_k_row));
        read_chunk(v_base + static_cast<size_t>(l) * v_layer_stride, static_cast<size_t>(active_v_row));
    }
    if (hdr.rec_floats > 0 && kv_cache_.recurrent_data()) {
        read_chunk(kv_cache_.recurrent_data(), static_cast<size_t>(hdr.rec_floats) * sizeof(float));
    }
    kv_cache_.rec_snapshot_mut().resize(static_cast<size_t>(hdr.rec_snap_floats));
    if (hdr.rec_snap_floats > 0) {
        read_chunk(kv_cache_.rec_snapshot_mut().data(), static_cast<size_t>(hdr.rec_snap_floats) * sizeof(float));
    }
    if (hdr.ple_floats > 0 && kv_cache_.ple_conv_state()) {
        read_chunk(kv_cache_.ple_conv_state(), static_cast<size_t>(hdr.ple_floats) * sizeof(float));
    }
    kv_cache_.ple_conv_snapshot_mut().resize(static_cast<size_t>(hdr.ple_snap_floats));
    if (hdr.ple_snap_floats > 0) {
        read_chunk(kv_cache_.ple_conv_snapshot_mut().data(), static_cast<size_t>(hdr.ple_snap_floats) * sizeof(float));
    }
    if (hdr.qsa_num_layers > 0 && kv_cache_.raw_qsa_mmap_base()) {
        uint8_t* qb = kv_cache_.raw_qsa_mmap_base();
        const size_t raw_st  = kv_cache_.raw_qsa_raw_layer_stride_bytes();
        const size_t pl_base = kv_cache_.raw_qsa_pool_base_offset_bytes();
        const size_t pl_st   = kv_cache_.raw_qsa_pool_layer_stride_bytes();
        for (uint32_t l = 0; l < hdr.qsa_num_layers && ok; ++l) {
            read_chunk(qb + static_cast<size_t>(l) * raw_st, static_cast<size_t>(qsa_raw_bytes));
            read_chunk(qb + pl_base + static_cast<size_t>(l) * pl_st, static_cast<size_t>(qsa_pl_bytes));
        }
    }
    mtp_pending_h_.resize(hdr.mtp_pending_h_floats);
    if (hdr.mtp_pending_h_floats > 0) {
        read_chunk(mtp_pending_h_.data(), static_cast<size_t>(hdr.mtp_pending_h_floats) * sizeof(float));
    }
    cached_tokens_.resize(hdr.cached_tokens_count);
    if (hdr.cached_tokens_count > 0) {
        read_chunk(cached_tokens_.data(), static_cast<size_t>(hdr.cached_tokens_count) * sizeof(uint32_t));
    }
    QuantizedKVCache::PinnedSpan loaded_spans[QuantizedKVCache::kMaxPinnedSpans] {};
    if (hdr.num_pinned_spans > 0) {
        read_chunk(loaded_spans, static_cast<size_t>(hdr.num_pinned_spans) * sizeof(QuantizedKVCache::PinnedSpan));
    }
    if (hdr.hot_window > 0 && ok) {
        if (hdr.hot_window != kv_cache_.hot_window_tokens() ||
            hdr.pinned_fp16_cap != kv_cache_.pinned_fp16_capacity()) {
            ok = kv_cache_.configure_hot_ring(hdr.hot_window, hdr.pinned_fp16_cap);
        }
        if (ok && hdr.hot_payload_bytes > 0 && kv_cache_.raw_hot_mmap_base()) {
            read_chunk(kv_cache_.raw_hot_mmap_base(), static_cast<size_t>(hdr.hot_payload_bytes));
        }
    }
    if (hdr.cons_num_layers > 0 && ok) {
        if (hdr.cons_pin_cap != kv_cache_.lastkv_pin_capacity()) {
            ok = kv_cache_.init_lastkv_consumers(hdr.cons_num_layers, hdr.cons_chunk_size, hdr.cons_sink_tokens, hdr.cons_pin_cap);
        }
        if (ok) {
            std::fill_n(kv_cache_.raw_cons_pos_to_pin(), kv_cache_.max_seq_len(), static_cast<int16_t>(-1));
            for (uint32_t c = 0; c < hdr.cons_num_layers && ok; ++c) {
                read_chunk(kv_cache_.raw_cons_k_sink(c), static_cast<size_t>(cons_sink_rows) * cons_row_bytes);
                read_chunk(kv_cache_.raw_cons_v_sink(c), static_cast<size_t>(cons_sink_rows) * cons_row_bytes);
                read_chunk(kv_cache_.raw_cons_k_ring(c), static_cast<size_t>(cons_ring_rows) * cons_row_bytes);
                read_chunk(kv_cache_.raw_cons_v_ring(c), static_cast<size_t>(cons_ring_rows) * cons_row_bytes);
                read_chunk(kv_cache_.raw_cons_k_ckpt(c), static_cast<size_t>(cons_ckpt_rows) * cons_row_bytes);
                read_chunk(kv_cache_.raw_cons_v_ckpt(c), static_cast<size_t>(cons_ckpt_rows) * cons_row_bytes);
                read_chunk(kv_cache_.raw_cons_k_pin(c),  static_cast<size_t>(cons_pin_rows)  * cons_row_bytes);
                read_chunk(kv_cache_.raw_cons_v_pin(c),  static_cast<size_t>(cons_pin_rows)  * cons_row_bytes);
            }
            if (cons_map_rows > 0) {
                read_chunk(kv_cache_.raw_cons_pos_to_pin(), static_cast<size_t>(cons_map_rows) * sizeof(int16_t));
            }
        }
    }
    std::fclose(fp);

    if (!ok) {
        reset(false);
        return PRT_ERR_IO_MMAP_FAILED;
    }

    kv_cache_.restore_pinned_spans(loaded_spans, hdr.num_pinned_spans);
    if (hdr.hot_window > 0) {
        kv_cache_.restore_hot_ring_cursors(
            hdr.hot_valid_floor, hdr.hot_max_written_end,
            hdr.hot_ckpt_end, hdr.hot_ckpt_len, hdr.pinned_fp16_used
        );
    }
    if (hdr.cons_num_layers > 0) {
        kv_cache_.restore_lastkv_consumer_cursors(
            hdr.cons_valid_floor, hdr.cons_max_written_end,
            hdr.cons_ckpt_end, hdr.cons_ckpt_len, hdr.cons_pin_used
        );
    }

    for (int i = 0; i < 4; ++i) {
        kv_cache_.ple_prev_tokens()[i]       = hdr.ple_prev_tokens[i];
        kv_cache_.ple_prev_snapshot_mut()[i] = hdr.ple_prev_snapshot[i];
    }
    kv_cache_.restore_snapshot_cursors(
        hdr.cur_len, hdr.pinned_len, hdr.rope_pos,
        hdr.pinned_rope_pos, hdr.mtp_kv_len, hdr.total_evicted_tokens
    );
    if (kv_cache_.has_quest_bounds()) {
        kv_cache_.rebuild_quest_all_pages();
    }
    has_pending_unfed_token_ = (hdr.has_pending_unfed_token != 0u);
    pending_unfed_token_     = hdr.pending_unfed_token;
    mtp_kv_synced_           = (hdr.mtp_kv_synced != 0u);
    draft_provider_.reset();
    engine_.backend().invalidate_llm_graph(&kv_cache_);
    kv_cache_.trim_unused_pages();
    engine_.record_session_mem_telemetry(kv_cache_.committed_bytes(), arena_.peak_used(), arena_.capacity());
    return PRT_OK;
}


} // namespace pocketrt
