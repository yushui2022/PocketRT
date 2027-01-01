#pragma once

#include "../include/pocket_rt.h"
#include "../internal/quant_types.hpp"
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <unordered_map>
#include <variant>

namespace pocketrt {

enum class GGUFMetaType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

using GGUFScalarOrVec = std::variant<
    uint64_t,
    int64_t,
    double,
    bool,
    std::string,
    std::vector<std::string>,
    std::vector<float>,
    std::vector<int64_t>
>;

struct TensorView {
    std::string name;
    TensorType type = TensorType::F32;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1}; // ggml convention: dims[0] is innermost (columns)
    uint64_t offset_from_data = 0;
    size_t byte_size = 0;
    const void* data = nullptr;

    uint64_t num_elements() const noexcept {
        return dims[0] * dims[1] * dims[2] * dims[3];
    }
};

// Zero-copy read-only mmap GGUF v2/v3 file loader
class GGUFModelFile {
public:
    GGUFModelFile() = default;
    ~GGUFModelFile();

    GGUFModelFile(const GGUFModelFile&) = delete;
    GGUFModelFile& operator=(const GGUFModelFile&) = delete;

    prt_status_t open_mmap(const char* path);
    void close() noexcept;

    bool is_open() const noexcept { return mmap_base_ != nullptr; }
    const void* mmap_base() const noexcept { return mmap_base_; }
    size_t mmap_size() const noexcept { return mmap_size_; }
    const void* tensor_data_base() const noexcept { return tensor_data_base_; }
    size_t tensor_data_bytes() const noexcept { return tensor_data_bytes_; }
    uint32_t version() const noexcept { return version_; }

    bool has_meta(const std::string& key) const;
    std::string get_string(const std::string& key, const std::string& def = "") const;
    uint64_t get_u64(const std::string& key, uint64_t def = 0) const;
    int64_t get_i64(const std::string& key, int64_t def = 0) const;
    float get_f32(const std::string& key, float def = 0.0f) const;
    bool get_bool(const std::string& key, bool def = false) const;
    const std::vector<std::string>* get_string_array(const std::string& key) const;
    const std::vector<float>* get_float_array(const std::string& key) const;
    const std::vector<int64_t>* get_int_array(const std::string& key) const;

    const TensorView* find_tensor(const std::string& name) const;
    const std::unordered_map<std::string, TensorView>& tensors() const noexcept { return tensors_; }

    // Free large duplicate tokenizer string arrays after Tokenizer has ingested them (~30-40 MB saved on 4GB devices)
    void release_tokenizer_metadata() noexcept;

private:
    void* mmap_base_ = nullptr;
    size_t mmap_size_ = 0;
    const uint8_t* tensor_data_base_ = nullptr;
    size_t tensor_data_bytes_ = 0;
    uint32_t version_ = 0;
    uint64_t alignment_ = 32;

    std::unordered_map<std::string, GGUFScalarOrVec> metadata_;
    std::unordered_map<std::string, TensorView> tensors_;
};

// Clean GGUF v3 binary writer (for building deterministic verification & micro-benchmark fixtures)
class GGUFBuilder {
public:
    void add_string(const std::string& key, const std::string& val);
    void add_u32(const std::string& key, uint32_t val);
    void add_f32(const std::string& key, float val);
    void add_bool(const std::string& key, bool val);
    void add_string_array(const std::string& key, const std::vector<std::string>& vals);
    void add_f32_array(const std::string& key, const std::vector<float>& vals);
    void add_i32_array(const std::string& key, const std::vector<int32_t>& vals);
    void add_u64_array(const std::string& key, const std::vector<uint64_t>& vals);
    void add_bool_array(const std::string& key, const std::vector<uint8_t>& vals);

    void add_tensor(
        const std::string& name,
        TensorType type,
        const std::vector<uint64_t>& dims,
        const void* raw_bytes,
        size_t byte_len
    );

    bool write_to_file(const std::string& path, uint64_t alignment = 4096) const;

private:
    struct KVEntry {
        std::string key;
        GGUFMetaType type;
        std::vector<uint8_t> encoded_val;
    };
    struct PendingTensor {
        std::string name;
        TensorType type;
        std::vector<uint64_t> dims;
        std::vector<uint8_t> bytes;
    };
    std::vector<KVEntry> kvs_;
    std::vector<PendingTensor> tensors_;
};

} // namespace pocketrt
