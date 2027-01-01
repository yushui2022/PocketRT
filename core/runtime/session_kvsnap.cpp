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
constexpr uint32_t kKvSnapVersion = 2u;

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
    hdr.qsa_raw_tokens = (hdr.qsa_num_layers > 0) ? hdr.cur_len : 0u;
    hdr.qsa_pool_count = (hdr.qsa_num_layers > 0 && hdr.qsa_kpool > 0) ? (hdr.cur_len / hdr.qsa_kpool) : 0u;

    const size_t k_layer_stride = kv_cache_.raw_kv_layer_stride_bytes();
    const size_t v_layer_stride = kv_cache_.raw_v_layer_stride_bytes();
    const size_t active_k_row   = static_cast<size_t>(hdr.cur_len) * kv_cache_.raw_kv_token_row_bytes();
    const size_t active_v_row   = static_cast<size_t>(hdr.cur_len) * kv_cache_.raw_v_token_row_bytes();
    const size_t qsa_raw_bytes  = static_cast<size_t>(hdr.qsa_raw_tokens) * hdr.qsa_idx_dim * sizeof(float);
    const size_t qsa_pl_bytes   = static_cast<size_t>(hdr.qsa_pool_count) * hdr.qsa_idx_dim * sizeof(float);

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
        hdr.qsa_raw_tokens == ((hdr.qsa_num_layers > 0) ? hdr.cur_len : 0u) &&
        hdr.qsa_pool_count == ((hdr.qsa_num_layers > 0 && hdr.qsa_kpool > 0) ? (hdr.cur_len / hdr.qsa_kpool) : 0u) &&
        hdr.mtp_pending_h_floats <= static_cast<uint32_t>(std::max<uint32_t>(1u, engine_.hparams().hc_mult) * engine_.hparams().hidden_dim) &&
        (hdr.cached_tokens_count == 0u || hdr.cached_tokens_count == hdr.cur_len);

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
    const uint64_t qsa_pl_bytes  = static_cast<uint64_t>(hdr.qsa_pool_count) * hdr.qsa_idx_dim * sizeof(float);
    if (!safe_add_u64(qsa_raw_bytes, qsa_pl_bytes, tmp1) ||
        !safe_mul_u64(tmp1, hdr.qsa_num_layers, tmp2) ||
        !safe_add_u64(expected_payload, tmp2, expected_payload) ||
        !safe_mul_u64(hdr.mtp_pending_h_floats, sizeof(float), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload) ||
        !safe_mul_u64(hdr.cached_tokens_count, sizeof(uint32_t), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload)) {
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
    std::fclose(fp);

    if (!ok) {
        reset(false);
        return PRT_ERR_IO_MMAP_FAILED;
    }

    for (int i = 0; i < 4; ++i) {
        kv_cache_.ple_prev_tokens()[i]       = hdr.ple_prev_tokens[i];
        kv_cache_.ple_prev_snapshot_mut()[i] = hdr.ple_prev_snapshot[i];
    }
    kv_cache_.restore_snapshot_cursors(
        hdr.cur_len, hdr.pinned_len, hdr.rope_pos,
        hdr.pinned_rope_pos, hdr.mtp_kv_len, hdr.total_evicted_tokens
    );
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
