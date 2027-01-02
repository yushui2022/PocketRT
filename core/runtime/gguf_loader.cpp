#include "gguf_loader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>

namespace pocketrt {

namespace {

constexpr uint32_t GGUF_MAGIC_LE = 0x46554747u; // "GGUF"

struct ByteCursor {
    const uint8_t* ptr;
    const uint8_t* end;

    bool read_bytes(void* dst, size_t n) noexcept {
        if (static_cast<size_t>(end - ptr) < n) return false;
        std::memcpy(dst, ptr, n);
        ptr += n;
        return true;
    }

    template <typename T>
    bool read(T& out) noexcept {
        return read_bytes(&out, sizeof(T));
    }

    bool read_string(std::string& out) {
        uint64_t len = 0;
        if (!read(len)) return false;
        if (len > static_cast<uint64_t>(end - ptr)) return false;
        out.assign(reinterpret_cast<const char*>(ptr), static_cast<size_t>(len));
        ptr += len;
        return true;
    }
};

bool skip_or_parse_value(ByteCursor& cur, GGUFMetaType vtype, GGUFScalarOrVec* out_val, int depth = 0) {
    if (depth > 8) return false;
    switch (vtype) {
        case GGUFMetaType::UINT8: {
            uint8_t v = 0;
            if (!cur.read(v)) return false;
            if (out_val) *out_val = static_cast<uint64_t>(v);
            return true;
        }
        case GGUFMetaType::INT8: {
            int8_t v = 0;
            if (!cur.read(v)) return false;
            if (out_val) *out_val = static_cast<int64_t>(v);
            return true;
        }
        case GGUFMetaType::UINT16: {
            uint16_t v = 0;
            if (!cur.read(v)) return false;
            if (out_val) *out_val = static_cast<uint64_t>(v);
            return true;
        }
        case GGUFMetaType::INT16: {
            int16_t v = 0;
            if (!cur.read(v)) return false;
            if (out_val) *out_val = static_cast<int64_t>(v);
            return true;
        }
        case GGUFMetaType::UINT32: {
            uint32_t v = 0;
            if (!cur.read(v)) return false;
            if (out_val) *out_val = static_cast<uint64_t>(v);
            return true;
        }
        case GGUFMetaType::INT32: {
            int32_t v = 0;
            if (!cur.read(v)) return false;
            if (out_val) *out_val = static_cast<int64_t>(v);
            return true;
        }
        case GGUFMetaType::UINT64: {
            uint64_t v = 0;
            if (!cur.read(v)) return false;
            if (out_val) *out_val = v;
            return true;
        }
        case GGUFMetaType::INT64: {
            int64_t v = 0;
            if (!cur.read(v)) return false;
            if (out_val) *out_val = v;
            return true;
        }
        case GGUFMetaType::FLOAT32: {
            float v = 0.0f;
            if (!cur.read(v)) return false;
            if (out_val) *out_val = static_cast<double>(v);
            return true;
        }
        case GGUFMetaType::FLOAT64: {
            double v = 0.0;
            if (!cur.read(v)) return false;
            if (out_val) *out_val = v;
            return true;
        }
        case GGUFMetaType::BOOL: {
            uint8_t v = 0;
            if (!cur.read(v)) return false;
            if (out_val) *out_val = (v != 0);
            return true;
        }
        case GGUFMetaType::STRING: {
            std::string s;
            if (!cur.read_string(s)) return false;
            if (out_val) *out_val = std::move(s);
            return true;
        }
        case GGUFMetaType::ARRAY: {
            uint32_t elem_type_raw = 0;
            uint64_t count = 0;
            if (!cur.read(elem_type_raw) || !cur.read(count)) return false;
            auto elem_type = static_cast<GGUFMetaType>(elem_type_raw);
            const uint64_t rem = static_cast<uint64_t>(cur.end - cur.ptr);
            uint64_t min_elem_bytes = 1;
            switch (elem_type) {
                case GGUFMetaType::UINT8: case GGUFMetaType::INT8: case GGUFMetaType::BOOL: min_elem_bytes = 1; break;
                case GGUFMetaType::UINT16: case GGUFMetaType::INT16: min_elem_bytes = 2; break;
                case GGUFMetaType::UINT32: case GGUFMetaType::INT32: case GGUFMetaType::FLOAT32: min_elem_bytes = 4; break;
                case GGUFMetaType::UINT64: case GGUFMetaType::INT64: case GGUFMetaType::FLOAT64: case GGUFMetaType::STRING: min_elem_bytes = 8; break;
                case GGUFMetaType::ARRAY: min_elem_bytes = 12; break;
                default: return false;
            }
            if (count > (1ULL << 26) || count > rem / min_elem_bytes) return false;

            if (elem_type == GGUFMetaType::STRING && out_val) {
                std::vector<std::string> arr;
                arr.reserve(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    std::string s;
                    if (!cur.read_string(s)) return false;
                    arr.push_back(std::move(s));
                }
                *out_val = std::move(arr);
                return true;
            }
            if ((elem_type == GGUFMetaType::FLOAT32 || elem_type == GGUFMetaType::FLOAT64) && out_val) {
                std::vector<float> arr;
                arr.reserve(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    GGUFScalarOrVec item;
                    if (!skip_or_parse_value(cur, elem_type, &item, depth + 1)) return false;
                    arr.push_back(static_cast<float>(std::get<double>(item)));
                }
                *out_val = std::move(arr);
                return true;
            }
            if ((elem_type == GGUFMetaType::INT8   || elem_type == GGUFMetaType::UINT8 ||
                 elem_type == GGUFMetaType::INT16  || elem_type == GGUFMetaType::UINT16 ||
                 elem_type == GGUFMetaType::INT32  || elem_type == GGUFMetaType::UINT32 ||
                 elem_type == GGUFMetaType::INT64  || elem_type == GGUFMetaType::UINT64 ||
                 elem_type == GGUFMetaType::BOOL) && out_val) {
                std::vector<int64_t> arr;
                arr.reserve(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    GGUFScalarOrVec item;
                    if (!skip_or_parse_value(cur, elem_type, &item, depth + 1)) return false;
                    if (auto* u = std::get_if<uint64_t>(&item)) arr.push_back(static_cast<int64_t>(*u));
                    else if (auto* s = std::get_if<int64_t>(&item)) arr.push_back(*s);
                    else if (auto* b = std::get_if<bool>(&item)) arr.push_back(*b ? 1 : 0);
                }
                *out_val = std::move(arr);
                return true;
            }
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_or_parse_value(cur, elem_type, nullptr, depth + 1)) return false;
            }
            return true;
        }
    }
    return false;
}

template <typename T>
void append_pod(std::vector<uint8_t>& buf, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
}

void append_str(std::vector<uint8_t>& buf, const std::string& s) {
    uint64_t len = s.size();
    append_pod(buf, len);
    buf.insert(buf.end(), s.begin(), s.end());
}

} // namespace

GGUFModelFile::~GGUFModelFile() {
    close();
}

void GGUFModelFile::close() noexcept {
    if (mmap_base_ && mmap_size_ > 0) {
        ::munmap(mmap_base_, mmap_size_);
    }
    mmap_base_ = nullptr;
    mmap_size_ = 0;
    tensor_data_base_ = nullptr;
    tensor_data_bytes_ = 0;
    metadata_.clear();
    tensors_.clear();
}

prt_status_t GGUFModelFile::open_mmap(const char* path) {
    close();
    if (!path) return PRT_ERR_INVALID_ARGUMENT;

    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return PRT_ERR_IO_MMAP_FAILED;

    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 24) {
        ::close(fd);
        return PRT_ERR_IO_MMAP_FAILED;
    }

    const size_t fsize = static_cast<size_t>(st.st_size);
    // Use MAP_SHARED on O_RDONLY files: prevents Apple XNU Mach VM from creating a
    // copy-on-write shadow object (charging clean pages to dirty `phys_footprint`!)
    // when Metal GPU `newBufferWithBytesNoCopy` and CPU read the same GGUF/mmproj file.
    void* mapped = ::mmap(nullptr, fsize, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        return PRT_ERR_IO_MMAP_FAILED;
    }
    ::madvise(mapped, fsize, MADV_RANDOM);

    mmap_base_ = mapped;
    mmap_size_ = fsize;

    const auto* base_u8 = static_cast<const uint8_t*>(mapped);
    ByteCursor cur{base_u8, base_u8 + fsize};

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!cur.read(magic) || magic != GGUF_MAGIC_LE ||
        !cur.read(version) || (version != 2 && version != 3) ||
        !cur.read(n_tensors) || !cur.read(n_kv)) {
        close();
        return PRT_ERR_CORRUPT_GGUF;
    }
    const uint64_t header_rem = static_cast<uint64_t>(cur.end - cur.ptr);
    if (n_tensors > 1000000ULL || n_kv > 1000000ULL ||
        n_tensors > header_rem / 16 || n_kv > header_rem / 12) {
        close();
        return PRT_ERR_CORRUPT_GGUF;
    }
    version_ = version;
    alignment_ = 32;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype_raw = 0;
        if (!cur.read_string(key) || !cur.read(vtype_raw)) {
            close();
            return PRT_ERR_CORRUPT_GGUF;
        }
        GGUFScalarOrVec val;
        if (!skip_or_parse_value(cur, static_cast<GGUFMetaType>(vtype_raw), &val, 0)) {
            close();
            return PRT_ERR_CORRUPT_GGUF;
        }
        if (key == "general.alignment") {
            if (auto* u = std::get_if<uint64_t>(&val)) {
                if (*u > 0 && *u <= (1ULL << 20) && ((*u & (*u - 1)) == 0)) alignment_ = *u;
            }
        }
        metadata_.emplace(std::move(key), std::move(val));
    }

    std::vector<TensorView> parsed_tensors;
    parsed_tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorView tv;
        if (!cur.read_string(tv.name) || !cur.read(tv.n_dims) || tv.n_dims == 0 || tv.n_dims > 4) {
            close();
            return PRT_ERR_CORRUPT_GGUF;
        }
        uint64_t ne = 1;
        for (uint32_t d = 0; d < tv.n_dims; ++d) {
            if (!cur.read(tv.dims[d]) || tv.dims[d] == 0) {
                close();
                return PRT_ERR_CORRUPT_GGUF;
            }
            if (tv.dims[d] > UINT64_MAX / ne) {
                close();
                return PRT_ERR_CORRUPT_GGUF;
            }
            ne *= tv.dims[d];
        }
        uint32_t ttype_raw = 0;
        if (!cur.read(ttype_raw) || !cur.read(tv.offset_from_data)) {
            close();
            return PRT_ERR_CORRUPT_GGUF;
        }
        tv.type = static_cast<TensorType>(ttype_raw);
        switch (tv.type) {
            case TensorType::F32:
            case TensorType::F16:
            case TensorType::BF16:
            case TensorType::Q4_0:
            case TensorType::Q4_1:
            case TensorType::Q5_0:
            case TensorType::Q5_1:
            case TensorType::Q8_0:
            case TensorType::Q2_K:
            case TensorType::Q3_K:
            case TensorType::Q4_K:
            case TensorType::Q5_K:
            case TensorType::Q6_K:
            case TensorType::IQ4_NL:
            case TensorType::IQ4_XS:
            case TensorType::I8:
                break;
            default:
                close();
                return PRT_ERR_UNSUPPORTED_QUANT;
        }
        const size_t blk_elems = tensor_type_block_elements(tv.type);
        if (ne == 0 || ne > (1ULL << 40) || (ne % blk_elems) != 0) {
            close();
            return PRT_ERR_CORRUPT_GGUF;
        }
        tv.byte_size = tensor_row_bytes(tv.type, ne);
        parsed_tensors.push_back(std::move(tv));
    }

    const size_t header_end = static_cast<size_t>(cur.ptr - base_u8);
    const size_t align = static_cast<size_t>(alignment_);
    if (header_end > fsize || align == 0 || header_end > fsize - (align - 1)) {
        // Compute aligned offset safely without wraparound
        const size_t rem_align = header_end % align;
        const size_t pad = rem_align == 0 ? 0 : (align - rem_align);
        if (pad > fsize - header_end) {
            close();
            return PRT_ERR_CORRUPT_GGUF;
        }
    }
    const size_t rem_align = header_end % align;
    const size_t data_offset = header_end + (rem_align == 0 ? 0 : (align - rem_align));
    if (data_offset > fsize) {
        close();
        return PRT_ERR_CORRUPT_GGUF;
    }

    tensor_data_base_ = base_u8 + data_offset;
    tensor_data_bytes_ = fsize - data_offset;

    for (auto& tv : parsed_tensors) {
        if (tv.offset_from_data > tensor_data_bytes_ ||
            tv.byte_size > tensor_data_bytes_ - tv.offset_from_data) {
            close();
            return PRT_ERR_CORRUPT_GGUF;
        }
        tv.data = tensor_data_base_ + tv.offset_from_data;
        tensors_.emplace(tv.name, std::move(tv));
    }

    return PRT_OK;
}

bool GGUFModelFile::has_meta(const std::string& key) const {
    return metadata_.find(key) != metadata_.end();
}

std::string GGUFModelFile::get_string(const std::string& key, const std::string& def) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) return def;
    if (const auto* s = std::get_if<std::string>(&it->second)) return *s;
    return def;
}

uint64_t GGUFModelFile::get_u64(const std::string& key, uint64_t def) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) return def;
    if (const auto* u = std::get_if<uint64_t>(&it->second)) return *u;
    if (const auto* i = std::get_if<int64_t>(&it->second)) return static_cast<uint64_t>(*i);
    return def;
}

int64_t GGUFModelFile::get_i64(const std::string& key, int64_t def) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) return def;
    if (const auto* i = std::get_if<int64_t>(&it->second)) return *i;
    if (const auto* u = std::get_if<uint64_t>(&it->second)) return static_cast<int64_t>(*u);
    return def;
}

float GGUFModelFile::get_f32(const std::string& key, float def) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) return def;
    if (const auto* d = std::get_if<double>(&it->second)) return static_cast<float>(*d);
    if (const auto* u = std::get_if<uint64_t>(&it->second)) return static_cast<float>(*u);
    return def;
}

bool GGUFModelFile::get_bool(const std::string& key, bool def) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) return def;
    if (const auto* b = std::get_if<bool>(&it->second)) return *b;
    if (const auto* u = std::get_if<uint64_t>(&it->second)) return *u != 0;
    if (const auto* i = std::get_if<int64_t>(&it->second)) return *i != 0;
    return def;
}

const std::vector<std::string>* GGUFModelFile::get_string_array(const std::string& key) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) return nullptr;
    return std::get_if<std::vector<std::string>>(&it->second);
}

const std::vector<float>* GGUFModelFile::get_float_array(const std::string& key) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) return nullptr;
    return std::get_if<std::vector<float>>(&it->second);
}

const std::vector<int64_t>* GGUFModelFile::get_int_array(const std::string& key) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) return nullptr;
    return std::get_if<std::vector<int64_t>>(&it->second);
}

const TensorView* GGUFModelFile::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it != tensors_.end() ? &it->second : nullptr;
}

void GGUFModelFile::release_tokenizer_metadata() noexcept {
    metadata_.erase("tokenizer.ggml.tokens");
    metadata_.erase("tokenizer.ggml.merges");
    metadata_.erase("tokenizer.ggml.scores");
    metadata_.erase("tokenizer.ggml.token_type");
}

// ── GGUFBuilder ─────────────────────────────────────────────────────────────

void GGUFBuilder::add_string(const std::string& key, const std::string& val) {
    KVEntry e{key, GGUFMetaType::STRING, {}};
    append_str(e.encoded_val, val);
    kvs_.push_back(std::move(e));
}

void GGUFBuilder::add_u32(const std::string& key, uint32_t val) {
    KVEntry e{key, GGUFMetaType::UINT32, {}};
    append_pod(e.encoded_val, val);
    kvs_.push_back(std::move(e));
}

void GGUFBuilder::add_f32(const std::string& key, float val) {
    KVEntry e{key, GGUFMetaType::FLOAT32, {}};
    append_pod(e.encoded_val, val);
    kvs_.push_back(std::move(e));
}

void GGUFBuilder::add_bool(const std::string& key, bool val) {
    KVEntry e{key, GGUFMetaType::BOOL, {}};
    uint8_t b = val ? 1u : 0u;
    append_pod(e.encoded_val, b);
    kvs_.push_back(std::move(e));
}

void GGUFBuilder::add_string_array(const std::string& key, const std::vector<std::string>& vals) {
    KVEntry e{key, GGUFMetaType::ARRAY, {}};
    uint32_t et = static_cast<uint32_t>(GGUFMetaType::STRING);
    uint64_t cnt = vals.size();
    append_pod(e.encoded_val, et);
    append_pod(e.encoded_val, cnt);
    for (const auto& s : vals) append_str(e.encoded_val, s);
    kvs_.push_back(std::move(e));
}

void GGUFBuilder::add_f32_array(const std::string& key, const std::vector<float>& vals) {
    KVEntry e{key, GGUFMetaType::ARRAY, {}};
    uint32_t et = static_cast<uint32_t>(GGUFMetaType::FLOAT32);
    uint64_t cnt = vals.size();
    append_pod(e.encoded_val, et);
    append_pod(e.encoded_val, cnt);
    for (float v : vals) append_pod(e.encoded_val, v);
    kvs_.push_back(std::move(e));
}

void GGUFBuilder::add_i32_array(const std::string& key, const std::vector<int32_t>& vals) {
    KVEntry e{key, GGUFMetaType::ARRAY, {}};
    uint32_t et = static_cast<uint32_t>(GGUFMetaType::INT32);
    uint64_t cnt = vals.size();
    append_pod(e.encoded_val, et);
    append_pod(e.encoded_val, cnt);
    for (int32_t v : vals) append_pod(e.encoded_val, v);
    kvs_.push_back(std::move(e));
}

void GGUFBuilder::add_u64_array(const std::string& key, const std::vector<uint64_t>& vals) {
    KVEntry e{key, GGUFMetaType::ARRAY, {}};
    uint32_t et = static_cast<uint32_t>(GGUFMetaType::UINT64);
    uint64_t cnt = vals.size();
    append_pod(e.encoded_val, et);
    append_pod(e.encoded_val, cnt);
    for (uint64_t v : vals) append_pod(e.encoded_val, v);
    kvs_.push_back(std::move(e));
}

void GGUFBuilder::add_bool_array(const std::string& key, const std::vector<uint8_t>& vals) {
    KVEntry e{key, GGUFMetaType::ARRAY, {}};
    uint32_t et = static_cast<uint32_t>(GGUFMetaType::BOOL);
    uint64_t cnt = vals.size();
    append_pod(e.encoded_val, et);
    append_pod(e.encoded_val, cnt);
    for (uint8_t v : vals) {
        uint8_t b = v ? 1u : 0u;
        append_pod(e.encoded_val, b);
    }
    kvs_.push_back(std::move(e));
}

void GGUFBuilder::add_tensor(
    const std::string& name,
    TensorType type,
    const std::vector<uint64_t>& dims,
    const void* raw_bytes,
    size_t byte_len
) {
    PendingTensor pt;
    pt.name = name;
    pt.type = type;
    pt.dims = dims;
    const auto* p = static_cast<const uint8_t*>(raw_bytes);
    pt.bytes.assign(p, p + byte_len);
    tensors_.push_back(std::move(pt));
}

bool GGUFBuilder::write_to_file(const std::string& path, uint64_t alignment) const {
    std::vector<uint8_t> header;
    header.reserve(65536);

    const uint32_t magic = GGUF_MAGIC_LE;
    const uint32_t version = 3;
    const uint64_t n_tensors = tensors_.size();
    const uint64_t n_kv = kvs_.size() + 1; // +1 for general.alignment

    append_pod(header, magic);
    append_pod(header, version);
    append_pod(header, n_tensors);
    append_pod(header, n_kv);

    // Emit general.alignment first so mmap data section lands on 4KB page boundary
    append_str(header, "general.alignment");
    uint32_t u64_type = static_cast<uint32_t>(GGUFMetaType::UINT64);
    append_pod(header, u64_type);
    append_pod(header, alignment);

    for (const auto& kv : kvs_) {
        append_str(header, kv.key);
        uint32_t vt = static_cast<uint32_t>(kv.type);
        append_pod(header, vt);
        header.insert(header.end(), kv.encoded_val.begin(), kv.encoded_val.end());
    }

    std::vector<uint64_t> offsets;
    offsets.reserve(tensors_.size());
    uint64_t cur_off = 0;
    for (const auto& t : tensors_) {
        cur_off = (cur_off + alignment - 1) & ~(alignment - 1);
        offsets.push_back(cur_off);
        cur_off += t.bytes.size();
    }

    for (size_t i = 0; i < tensors_.size(); ++i) {
        const auto& t = tensors_[i];
        append_str(header, t.name);
        uint32_t nd = static_cast<uint32_t>(t.dims.size());
        append_pod(header, nd);
        for (uint64_t d : t.dims) append_pod(header, d);
        uint32_t tt = static_cast<uint32_t>(t.type);
        append_pod(header, tt);
        append_pod(header, offsets[i]);
    }

    const size_t aligned_header = (header.size() + static_cast<size_t>(alignment) - 1) & ~(static_cast<size_t>(alignment) - 1);
    header.resize(aligned_header, 0);

    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;

    if (std::fwrite(header.data(), 1, header.size(), fp) != header.size()) {
        std::fclose(fp);
        return false;
    }

    uint64_t written_data = 0;
    std::vector<uint8_t> zero_pad;
    for (size_t i = 0; i < tensors_.size(); ++i) {
        if (offsets[i] > written_data) {
            zero_pad.assign(static_cast<size_t>(offsets[i] - written_data), 0);
            if (std::fwrite(zero_pad.data(), 1, zero_pad.size(), fp) != zero_pad.size()) {
                std::fclose(fp);
                return false;
            }
            written_data = offsets[i];
        }
        const auto& b = tensors_[i].bytes;
        if (!b.empty() && std::fwrite(b.data(), 1, b.size(), fp) != b.size()) {
            std::fclose(fp);
            return false;
        }
        written_data += b.size();
    }

    std::fclose(fp);
    return true;
}

} // namespace pocketrt
