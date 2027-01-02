// PocketRT 15-Minute Sustained Thermal Decay & Battery Power (`mAh / 1K tokens`) Benchmark Harness
//
// Addresses the #1 commercial mobile evaluation gap ("10-second cold peak tok/s" vs real sustained
// thermal steady-state & battery drain):
//   - Continuously runs autoregressive LLM prefill + decode over `--duration-sec` (default 900s = 15m),
//     aggregating telemetry into `--window-sec` (default 30s) buckets.
//   - Samples OS hardware sensors with zero external dependencies:
//       * Android / Linux : `/sys/class/power_supply/{battery,Battery,bms}/{current_now,voltage_now,charge_counter,temp}`
//                           + `/sys/class/thermal/thermal_zone<N>/temp` + `/proc/self/smaps_rollup` dirty RAM
//       * Apple macOS     : IOKit `AppleSmartBattery` (`InstantAmperage`, `Voltage`, `Temperature`)
//                           + Mach `task_vm_info.phys_footprint` via `prt_engine_get_memory_stats`
//   - Computes Cold Peak `tok/s`, `5m` / `10m` / `15m` Sustained `tok/s`, Thermal Retention `%`,
//     Battery & SoC Peak degC, Average Power `W`, Coulomb-counted / integrated `mAh / 1K tokens`,
//     and Peak Dirty RAM (`MB`), outputting both Markdown (`--out-md`) and JSON (`--out-json`).
//   - Includes `--self-test` mode (generates a deterministic temporary Q4_0 GGUF and verifies the full
//     multi-window pipeline + Markdown/JSON writers in < 2 seconds for CI).

#include "../core/include/pocket_rt.h"
#include "../core/internal/quant_types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#if defined(__APPLE__)
#  include <TargetConditionals.h>
#  if TARGET_OS_OSX
#    include <CoreFoundation/CoreFoundation.h>
#    include <IOKit/IOKitLib.h>
#  endif
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct HardwarePowerSample {
    bool   has_battery_power = false;
    bool   has_charge_uah    = false;
    bool   has_bat_temp      = false;
    bool   has_soc_temp      = false;
    double current_ma        = 0.0; // discharge magnitude in mA (> 0 when discharging)
    double voltage_v         = 3.85;
    double watts             = 0.0;
    long long charge_uah     = 0;
    double battery_c         = 0.0;
    double soc_peak_c        = 0.0;
};

bool read_first_int64_file(const char* path, long long& out) noexcept {
    FILE* f = std::fopen(path, "r");
    if (!f) return false;
    char buf[64] = {0};
    const bool ok = (std::fgets(buf, sizeof(buf), f) != nullptr);
    std::fclose(f);
    if (!ok) return false;
    char* endp = nullptr;
    const long long val = std::strtoll(buf, &endp, 10);
    if (endp == buf) return false;
    out = val;
    return true;
}

HardwarePowerSample sample_hardware_sensors(bool force_fresh = false) noexcept {
    HardwarePowerSample s {};

#if defined(__linux__) || defined(__ANDROID__)
    static const char* kBatDirs[] = {
        "/sys/class/power_supply/battery",
        "/sys/class/power_supply/Battery",
        "/sys/class/power_supply/bms",
        "/sys/class/power_supply/BAT0",
        "/sys/class/power_supply/BAT1",
    };
    for (const char* dir : kBatDirs) {
        long long cur_raw = 0, vol_raw = 0, chg_raw = 0, tmp_raw = 0;
        const std::string base(dir);
        if (!s.has_battery_power && read_first_int64_file((base + "/current_now").c_str(), cur_raw)) {
            const double abs_c = std::fabs(static_cast<double>(cur_raw));
            // Linux power_supply normally reports uA; some vendor fuel gauges report mA when < 20,000.
            s.current_ma = (abs_c > 25000.0) ? (abs_c / 1000.0) : abs_c;
            if (read_first_int64_file((base + "/voltage_now").c_str(), vol_raw) && vol_raw > 0) {
                const double v = static_cast<double>(vol_raw);
                s.voltage_v = (v > 100000.0) ? (v / 1e6) : ((v > 100.0) ? (v / 1e3) : v);
            }
            s.watts = (s.current_ma * s.voltage_v) / 1000.0;
            s.has_battery_power = (s.current_ma > 0.1);
        }
        if (!s.has_charge_uah && read_first_int64_file((base + "/charge_counter").c_str(), chg_raw) && chg_raw != 0) {
            s.charge_uah = (chg_raw > 0 && chg_raw < 100000LL) ? (chg_raw * 1000LL) : chg_raw;
            s.has_charge_uah = true;
        }
        if (!s.has_bat_temp && read_first_int64_file((base + "/temp").c_str(), tmp_raw) && tmp_raw > 0) {
            const double tc = (tmp_raw > 1000) ? (tmp_raw / 1000.0) : (tmp_raw / 10.0);
            if (tc >= 10.0 && tc <= 95.0) {
                s.battery_c = tc;
                s.has_bat_temp = true;
            }
        }
    }

#  if defined(__ANDROID__)
    // Fallback for Android OEMs (e.g., Honor MagicOS / Android 15+) where SELinux restricts
    // `/sys/class/power_supply/battery/*` for `shell` while `dumpsys battery` remains readable.
    // Rate-limited to <= 0.5 Hz (unless `force_fresh`) so polling never perturbs tok/s timing.
    if (!s.has_charge_uah || !s.has_bat_temp) {
        static bool has_cached_ds = false;
        static Clock::time_point last_ds_tp {};
        static long long ds_charge_uah = 0;
        static double ds_voltage_v = 3.85;
        static double ds_bat_c = 0.0;
        static bool ds_has_chg = false, ds_has_tmp = false;

        const auto now_tp = Clock::now();
        const double since_s = has_cached_ds ? std::chrono::duration<double>(now_tp - last_ds_tp).count() : 1e9;
        if (force_fresh || !has_cached_ds || since_s >= 2.0) {
            if (FILE* fp = ::popen("dumpsys battery 2>/dev/null", "r")) {
                char line[256];
                while (std::fgets(line, sizeof(line), fp)) {
                    const char* p = line;
                    while (*p == ' ' || *p == '\t') ++p;
                    if (std::strncmp(p, "Charge counter:", 15) == 0) {
                        const long long v = std::strtoll(p + 15, nullptr, 10);
                        if (v > 0) {
                            // AOSP reports uAh (> 100,000); Honor MagicOS reports mAh (< 100,000).
                            ds_charge_uah = (v < 100000LL) ? (v * 1000LL) : v;
                            ds_has_chg = true;
                        }
                    } else if (std::strncmp(p, "voltage:", 8) == 0) {
                        const long long v = std::strtoll(p + 8, nullptr, 10);
                        if (v > 0) {
                            const double dv = static_cast<double>(v);
                            ds_voltage_v = (dv > 100000.0) ? (dv / 1e6) : ((dv > 100.0) ? (dv / 1e3) : dv);
                        }
                    } else if (std::strncmp(p, "temperature:", 12) == 0) {
                        const long long v = std::strtoll(p + 12, nullptr, 10);
                        if (v > 0) {
                            const double tc = (v > 1000) ? (v / 1000.0) : (v / 10.0);
                            if (tc >= 10.0 && tc <= 95.0) {
                                ds_bat_c = tc;
                                ds_has_tmp = true;
                            }
                        }
                    }
                }
                ::pclose(fp);
                last_ds_tp = now_tp;
                has_cached_ds = true;
            }
        }
        if (has_cached_ds) {
            if (!s.has_charge_uah && ds_has_chg) {
                s.charge_uah = ds_charge_uah;
                s.has_charge_uah = true;
            }
            if (!s.has_bat_temp && ds_has_tmp) {
                s.battery_c = ds_bat_c;
                s.has_bat_temp = true;
            }
            if (!s.has_battery_power && ds_voltage_v > 2.5 && ds_voltage_v < 5.5) {
                s.voltage_v = ds_voltage_v;
            }
        }
    }
#  else
    (void)force_fresh;
#  endif

    if (DIR* td = ::opendir("/sys/class/thermal")) {
        double peak_c = 0.0;
        while (struct dirent* ent = ::readdir(td)) {
            if (std::strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
            std::string p = std::string("/sys/class/thermal/") + ent->d_name + "/temp";
            long long raw_t = 0;
            if (read_first_int64_file(p.c_str(), raw_t) && raw_t > 0) {
                const double tc = (raw_t > 1000) ? (raw_t / 1000.0) : static_cast<double>(raw_t);
                // Exclude unpopulated Qualcomm/OEM sentinel thermal zones reporting 120-125 C.
                if (tc >= 15.0 && tc < 115.0 && tc > peak_c) {
                    peak_c = tc;
                }
            }
        }
        ::closedir(td);
        if (peak_c > 0.0) {
            s.soc_peak_c = peak_c;
            s.has_soc_temp = true;
        }
    }
#elif defined(__APPLE__) && TARGET_OS_OSX
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSmartBattery"));
    if (svc != IO_OBJECT_NULL) {
        auto get_i64 = [&](CFStringRef key, long long& out) -> bool {
            CFTypeRef ref = IORegistryEntryCreateCFProperty(svc, key, kCFAllocatorDefault, 0);
            if (!ref) return false;
            long long val = 0;
            const bool ok = (CFGetTypeID(ref) == CFNumberGetTypeID()) &&
                            CFNumberGetValue(static_cast<CFNumberRef>(ref), kCFNumberLongLongType, &val);
            CFRelease(ref);
            if (ok) out = val;
            return ok;
        };
        long long amp_ma = 0, mv = 0, temp_raw = 0;
        if (get_i64(CFSTR("Voltage"), mv) && mv > 0) {
            s.voltage_v = static_cast<double>(mv) / 1000.0;
        }
        if (get_i64(CFSTR("InstantAmperage"), amp_ma) && amp_ma < 0) {
            // Negative InstantAmperage on macOS AppleSmartBattery indicates battery discharge in mA
            s.current_ma = static_cast<double>(-amp_ma);
            s.watts = (s.current_ma * s.voltage_v) / 1000.0;
            s.has_battery_power = true;
        }
        if (get_i64(CFSTR("Temperature"), temp_raw) && temp_raw > 0) {
            // AppleSmartBattery reports 0.01 C or 0.1 K (deci-Kelvin ~ 2900..3300)
            double tc = (temp_raw > 2000 && temp_raw < 4000)
                ? (static_cast<double>(temp_raw) / 10.0 - 273.15)
                : (static_cast<double>(temp_raw) / 100.0);
            if (tc >= 10.0 && tc <= 95.0) {
                s.battery_c = tc;
                s.has_bat_temp = true;
            }
        }
        IOObjectRelease(svc);
    }
#endif
    return s;
}

// Minimal deterministic synthetic GGUF v3 generator for `--self-test`
bool build_selftest_gguf(const std::string& path) {
    using pocketrt::BlockQ4_0;
    using pocketrt::QK4_0;
    using pocketrt::TensorType;
    using pocketrt::quantize_row_q4_0;

    struct KV { std::string k; uint32_t t; uint32_t uv; float fv; std::string sv; std::vector<std::string> arr; };
    struct T { std::string name; TensorType type; std::vector<uint64_t> dims; std::vector<uint8_t> bytes; uint64_t off; };
    std::vector<KV> kvs;
    std::vector<T> tensors;

    std::vector<std::string> vocab = {"<pad>", "<bos>", "<eos>"};
    for (int c = 32; c < 127; ++c) vocab.emplace_back(1, static_cast<char>(c));
    while (vocab.size() < 128) vocab.push_back("v" + std::to_string(vocab.size()));

    const uint32_t h = 128, ffn = 256, nh = 4, nkv = 2, hd = 32;
    kvs.push_back({"general.architecture", 8, 0, 0.0f, "qwen3", {}});
    kvs.push_back({"tokenizer.ggml.model", 8, 0, 0.0f, "spm", {}});
    kvs.push_back({"tokenizer.ggml.tokens", 9, 0, 0.0f, "", vocab});
    kvs.push_back({"qwen3.context_length", 4, 2048, 0.0f, "", {}});
    kvs.push_back({"qwen3.block_count", 4, 2, 0.0f, "", {}});
    kvs.push_back({"qwen3.embedding_length", 4, h, 0.0f, "", {}});
    kvs.push_back({"qwen3.feed_forward_length", 4, ffn, 0.0f, "", {}});
    kvs.push_back({"qwen3.attention.head_count", 4, nh, 0.0f, "", {}});
    kvs.push_back({"qwen3.attention.head_count_kv", 4, nkv, 0.0f, "", {}});
    kvs.push_back({"qwen3.attention.key_length", 4, hd, 0.0f, "", {}});
    kvs.push_back({"qwen3.attention.layer_norm_rms_epsilon", 6, 0, 1e-6f, "", {}});
    kvs.push_back({"qwen3.rope.freq_base", 6, 0, 100000.0f, "", {}});

    auto make_q4 = [&](const std::string& nm, uint32_t rows, uint32_t cols, uint32_t seed) {
        std::vector<float> vf(static_cast<size_t>(rows) * cols);
        uint32_t s = seed;
        for (size_t i = 0; i < vf.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            vf[i] = ((static_cast<float>(s >> 8) / static_cast<float>(1 << 24)) * 2.0f - 1.0f) * 0.08f;
        }
        // Prevent early <eos> (id=2) so sustained decode always generates full `gen_tokens`!
        if (nm == "output.weight" && rows > 4) {
            for (uint32_t c = 0; c < cols; ++c) vf[2ULL * cols + c] = -0.5f;
        }
        std::vector<BlockQ4_0> q(static_cast<size_t>(rows) * (cols / QK4_0));
        for (uint32_t r = 0; r < rows; ++r) {
            quantize_row_q4_0(vf.data() + static_cast<size_t>(r) * cols, q.data() + static_cast<size_t>(r) * (cols / QK4_0), cols);
        }
        std::vector<uint8_t> raw(q.size() * sizeof(BlockQ4_0));
        std::memcpy(raw.data(), q.data(), raw.size());
        tensors.push_back({nm, TensorType::Q4_0, {cols, rows}, std::move(raw), 0});
    };
    auto make_f32 = [&](const std::string& nm, uint32_t n) {
        std::vector<float> vf(n, 1.0f);
        std::vector<uint8_t> raw(n * sizeof(float));
        std::memcpy(raw.data(), vf.data(), raw.size());
        tensors.push_back({nm, TensorType::F32, {n}, std::move(raw), 0});
    };

    make_q4("token_embd.weight", static_cast<uint32_t>(vocab.size()), h, 101);
    make_f32("output_norm.weight", h);
    make_q4("output.weight", static_cast<uint32_t>(vocab.size()), h, 102);
    for (uint32_t l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        make_f32(p + "attn_norm.weight", h);
        make_f32(p + "ffn_norm.weight", h);
        make_f32(p + "attn_q_norm.weight", hd);
        make_f32(p + "attn_k_norm.weight", hd);
        make_q4(p + "attn_q.weight", nh * hd, h, 200 + l * 10);
        make_q4(p + "attn_k.weight", nkv * hd, h, 201 + l * 10);
        make_q4(p + "attn_v.weight", nkv * hd, h, 202 + l * 10);
        make_q4(p + "attn_output.weight", h, nh * hd, 203 + l * 10);
        make_q4(p + "ffn_gate.weight", ffn, h, 204 + l * 10);
        make_q4(p + "ffn_up.weight", ffn, h, 205 + l * 10);
        make_q4(p + "ffn_down.weight", h, ffn, 206 + l * 10);
    }

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    auto wu32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto wu64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
    auto wf32 = [&](float v)    { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto wstr = [&](const std::string& s) { wu64(s.size()); f.write(s.data(), s.size()); };

    f.write("GGUF", 4);
    wu32(3);
    wu64(tensors.size());
    wu64(kvs.size());
    for (const auto& kv : kvs) {
        wstr(kv.k); wu32(kv.t);
        if (kv.t == 8) wstr(kv.sv);
        else if (kv.t == 4) wu32(kv.uv);
        else if (kv.t == 6) wf32(kv.fv);
        else if (kv.t == 9) {
            wu32(8); wu64(kv.arr.size());
            for (const auto& s : kv.arr) wstr(s);
        }
    }
    uint64_t off = 0;
    for (auto& t : tensors) {
        t.off = off;
        wstr(t.name);
        wu32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) wu64(d);
        wu32(static_cast<uint32_t>(t.type));
        wu64(t.off);
        off = (off + t.bytes.size() + 31ULL) & ~31ULL;
    }
    const size_t pos = static_cast<size_t>(f.tellp());
    const size_t pad = ((pos + 16383ULL) & ~size_t(16383ULL)) - pos;
    if (pad) { std::vector<uint8_t> z(pad, 0); f.write(reinterpret_cast<const char*>(z.data()), pad); }
    for (const auto& t : tensors) {
        f.write(reinterpret_cast<const char*>(t.bytes.data()), t.bytes.size());
        const size_t tpad = ((t.bytes.size() + 31ULL) & ~size_t(31ULL)) - t.bytes.size();
        if (tpad) { std::vector<uint8_t> z(tpad, 0); f.write(reinterpret_cast<const char*>(z.data()), tpad); }
    }
    return f.good();
}

struct WindowBucket {
    double   elapsed_s   = 0.0;
    uint64_t gen_tokens  = 0;
    double   decode_tps  = 0.0;
    double   prefill_tps = 0.0;
    double   dirty_mb    = 0.0;
    double   bat_c       = 0.0;
    double   soc_c       = 0.0;
    double   avg_watts   = 0.0;
    double   avg_ma      = 0.0;
};

prt_backend_type_t parse_backend(const std::string& s) {
    if (s == "cpu" || s == "neon") return PRT_BACKEND_KLEIDIAI_CPU;
    if (s == "ref")                return PRT_BACKEND_CPU_REF;
    if (s == "metal")              return PRT_BACKEND_METAL;
    if (s == "vulkan")             return PRT_BACKEND_VULKAN;
    return PRT_BACKEND_AUTO;
}

prt_kv_quant_t parse_kv_quant(const std::string& s) {
    if (s == "q8_0" || s == "q8")   return PRT_KV_QUANT_Q8_0;
    if (s == "q4_0" || s == "q4")   return PRT_KV_QUANT_Q4_0;
    if (s == "turbo3" || s == "t3") return PRT_KV_QUANT_TURBO3;
    if (s == "k8v3")                return PRT_KV_QUANT_K8V3;
    if (s == "2zone")               return PRT_KV_QUANT_TURBO3_2ZONE;
    return PRT_KV_QUANT_AUTO;
}

std::string basename_str(const std::string& p) {
    const size_t sl = p.find_last_of("/\\");
    return (sl == std::string::npos) ? p : p.substr(sl + 1);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string backend_str = "auto";
    std::string kv_str      = "auto";
    std::string qnn_plugin;
    std::string out_md;
    std::string out_json;
    double      duration_sec = 900.0;
    double      window_sec   = 30.0;
    uint32_t    ctx_tokens   = 4096;
    uint32_t    gen_tokens   = 96;
    bool        self_test    = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : ""; };
        if (a == "--model")             model_path   = next();
        else if (a == "--backend")      backend_str  = next();
        else if (a == "--kv-quant")     kv_str       = next();
        else if (a == "--qnn-plugin")   qnn_plugin   = next();
        else if (a == "--duration-sec") duration_sec = std::max(0.2, std::atof(next().c_str()));
        else if (a == "--window-sec")   window_sec   = std::max(0.05, std::atof(next().c_str()));
        else if (a == "--context")      ctx_tokens   = static_cast<uint32_t>(std::max(128, std::atoi(next().c_str())));
        else if (a == "--gen-tokens")   gen_tokens   = static_cast<uint32_t>(std::max(8, std::atoi(next().c_str())));
        else if (a == "--out-md")       out_md       = next();
        else if (a == "--out-json")     out_json     = next();
        else if (a == "--self-test")    self_test    = true;
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: bench_sustained_thermal [--model <path.gguf> | --self-test]\n"
                        "       [--duration-sec 900] [--window-sec 30] [--backend auto|cpu|metal|vulkan]\n"
                        "       [--kv-quant auto|q8_0|q4_0|turbo3|k8v3|2zone] [--qnn-plugin <libpocketrt_qnn.so>]\n"
                        "       [--context 4096] [--gen-tokens 96] [--out-md report.md] [--out-json report.json]\n");
            return 0;
        }
    }

    std::string temp_gguf;
    if (self_test) {
        const char* tmp_env = std::getenv("PRT_TMP_DIR");
        const std::string dir = (tmp_env && tmp_env[0] != '\0') ? std::string(tmp_env) : "/tmp";
        temp_gguf    = dir + "/pocketrt_thermal_selftest.gguf";
        if (!build_selftest_gguf(temp_gguf)) {
            std::fprintf(stderr, "Error: Failed to write synthetic self-test GGUF to %s\n", temp_gguf.c_str());
            return 1;
        }
        model_path   = temp_gguf;
        duration_sec = 0.45;
        window_sec   = 0.15;
        ctx_tokens   = 512;
        gen_tokens   = 24;
        if (out_md.empty())   out_md   = dir + "/pocketrt_thermal_selftest.md";
        if (out_json.empty()) out_json = dir + "/pocketrt_thermal_selftest.json";
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Error: Specify --model <path.gguf> or --self-test.\n");
        return 1;
    }

    prt_capabilities_t caps {};
    prt_probe_capabilities(&caps);

    prt_engine_config_t cfg = prt_default_engine_config();
    cfg.backend            = parse_backend(backend_str);
    cfg.kv_quant           = parse_kv_quant(kv_str);
    cfg.max_context_tokens = ctx_tokens;
    if (!qnn_plugin.empty()) {
        cfg.qnn_plugin_lib_path = qnn_plugin.c_str();
    }

    prt_engine_t* engine = nullptr;
    if (prt_engine_create(model_path.c_str(), &cfg, &engine) != PRT_OK || !engine) {
        std::fprintf(stderr, "Error: prt_engine_create failed for %s\n", model_path.c_str());
        if (!temp_gguf.empty()) ::unlink(temp_gguf.c_str());
        return 2;
    }
    prt_session_t* session = nullptr;
    if (prt_session_create(engine, &session) != PRT_OK || !session) {
        std::fprintf(stderr, "Error: prt_session_create failed\n");
        prt_engine_destroy(engine);
        if (!temp_gguf.empty()) ::unlink(temp_gguf.c_str());
        return 3;
    }

    const std::string model_label = self_test ? "Synthetic-Qwen3-Q4_0" : basename_str(model_path);
    std::printf("=== PocketRT v%s Sustained Thermal & Battery Power Benchmark ===\n", prt_version_string());
    std::printf("Device   : %s (%.1f GB RAM, %u cores)\n",
                caps.device_name, caps.total_physical_ram_bytes / (1024.0 * 1024.0 * 1024.0), caps.cpu_logical_cores);
    std::printf("Model    : %s | Backend=%s%s | KV=%s | Ctx=%u\n",
                model_label.c_str(), backend_str.c_str(),
                qnn_plugin.empty() ? "" : "+QNN-HTP", kv_str.c_str(), ctx_tokens);
    std::printf("Protocol : Duration=%.1fs | Bucket=%.1fs | Tokens/Pass=%u\n\n",
                duration_sec, window_sec, gen_tokens);

    const char* kPrompt =
        "Explain how zero-copy memory-mapped weights, randomized Walsh-Hadamard KV cache quantization, "
        "and asynchronous expert prefetching prevent thermal throttling on mobile devices:";

    prt_generation_options_t gen_opts = prt_default_generation_options();
    gen_opts.max_new_tokens            = gen_tokens;
    gen_opts.temperature               = 0.0f;
    gen_opts.enable_speculative_decode = false;

    std::vector<char> out_buf(static_cast<size_t>(gen_tokens) * 16ULL + 256ULL, '\0');
    // 1 quick warmup pass before starting sustained clock
    {
        prt_perf_metrics_t wm {};
        prt_session_reset(session, false);
        prt_session_generate(session, kPrompt, nullptr, &gen_opts, nullptr, nullptr,
                             out_buf.data(), out_buf.size(), nullptr, &wm);
    }

    const HardwarePowerSample start_hw = sample_hardware_sensors(/*force_fresh=*/true);
    const auto t_bench_start = Clock::now();
    auto t_win_start         = t_bench_start;

    std::vector<WindowBucket> buckets;
    uint64_t total_gen_tokens = 0;
    double   integrated_mah   = 0.0;
    double   watts_time_sum   = 0.0;
    double   power_time_s     = 0.0;
    double   voltage_sum      = start_hw.voltage_v;
    uint32_t voltage_cnt      = 1u;
    long long prev_win_chg_uah = start_hw.has_charge_uah ? start_hw.charge_uah : 0LL;
    double   peak_bat_c       = start_hw.has_bat_temp ? start_hw.battery_c : 0.0;
    double   peak_soc_c       = start_hw.has_soc_temp ? start_hw.soc_peak_c : 0.0;
    double   peak_dirty_mb    = 0.0;

    uint64_t win_gen_tok      = 0;
    double   win_dec_ms       = 0.0;
    double   win_pre_tok      = 0.0;
    double   win_pre_ms       = 0.0;
    double   win_watts_sum    = 0.0;
    double   win_ma_sum       = 0.0;
    uint32_t win_hw_cnt       = 0;

    while (true) {
        const auto t_pass0 = Clock::now();
        prt_perf_metrics_t pm {};
        prt_session_reset(session, false);
        const prt_status_t st = prt_session_generate(
            session, kPrompt, nullptr, &gen_opts, nullptr, nullptr,
            out_buf.data(), out_buf.size(), nullptr, &pm
        );
        const auto t_pass1 = Clock::now();
        if (st != PRT_OK) {
            std::fprintf(stderr, "Error: prt_session_generate failed mid-run with status %d\n", int(st));
            prt_session_destroy(session);
            prt_engine_destroy(engine);
            if (!temp_gguf.empty()) ::unlink(temp_gguf.c_str());
            return 4;
        }

        const double pass_dt_s = std::chrono::duration<double>(t_pass1 - t_pass0).count();
        const HardwarePowerSample hw = sample_hardware_sensors();
        prt_memory_stats_t ms {};
        prt_engine_get_memory_stats(engine, &ms);
        const double dirty_mb = ms.os_phys_footprint_bytes / (1024.0 * 1024.0);
        peak_dirty_mb = std::max(peak_dirty_mb, dirty_mb);
        if (hw.has_bat_temp) peak_bat_c = std::max(peak_bat_c, hw.battery_c);
        if (hw.has_soc_temp) peak_soc_c = std::max(peak_soc_c, hw.soc_peak_c);

        if (hw.voltage_v > 2.5 && hw.voltage_v < 5.5) {
            voltage_sum += hw.voltage_v;
            ++voltage_cnt;
        }
        if (hw.has_battery_power) {
            integrated_mah += (hw.current_ma * pass_dt_s) / 3600.0;
            watts_time_sum += hw.watts * pass_dt_s;
            power_time_s   += pass_dt_s;
            win_watts_sum  += hw.watts;
            win_ma_sum     += hw.current_ma;
            ++win_hw_cnt;
        }

        total_gen_tokens += pm.generated_tokens_total;
        win_gen_tok      += pm.generated_tokens_total;
        win_dec_ms       += pm.decode_ms;
        win_pre_tok      += pm.prompt_tokens;
        win_pre_ms       += pm.prefill_ms;

        const double elapsed_s = std::chrono::duration<double>(t_pass1 - t_bench_start).count();
        const double win_s     = std::chrono::duration<double>(t_pass1 - t_win_start).count();
        if (win_s >= window_sec || elapsed_s >= duration_sec) {
            const HardwarePowerSample win_hw = hw.has_battery_power ? hw : sample_hardware_sensors(/*force_fresh=*/true);
            if (win_hw.has_bat_temp) peak_bat_c = std::max(peak_bat_c, win_hw.battery_c);
            if (win_hw.has_soc_temp) peak_soc_c = std::max(peak_soc_c, win_hw.soc_peak_c);
            WindowBucket b {};
            b.elapsed_s   = elapsed_s;
            b.gen_tokens  = win_gen_tok;
            b.decode_tps  = (win_dec_ms > 0.0) ? (win_gen_tok * 1000.0 / win_dec_ms) : 0.0;
            b.prefill_tps = (win_pre_ms > 0.0) ? (win_pre_tok * 1000.0 / win_pre_ms) : 0.0;
            b.dirty_mb    = dirty_mb;
            b.bat_c       = win_hw.has_bat_temp ? win_hw.battery_c : 0.0;
            b.soc_c       = win_hw.has_soc_temp ? win_hw.soc_peak_c : 0.0;
            if (win_hw_cnt > 0) {
                b.avg_watts = win_watts_sum / win_hw_cnt;
                b.avg_ma    = win_ma_sum / win_hw_cnt;
            } else if (win_hw.has_charge_uah && prev_win_chg_uah > 0 && win_s > 0.5) {
                const double w_mah = static_cast<double>(prev_win_chg_uah - win_hw.charge_uah) / 1000.0;
                if (w_mah > 0.0) {
                    b.avg_ma    = w_mah * 3600.0 / win_s;
                    b.avg_watts = (b.avg_ma * win_hw.voltage_v) / 1000.0;
                }
            }
            if (win_hw.has_charge_uah) prev_win_chg_uah = win_hw.charge_uah;
            buckets.push_back(b);

            const double cold_ref = buckets.front().decode_tps > 0.0 ? buckets.front().decode_tps : b.decode_tps;
            const double ret_pct  = (cold_ref > 0.0) ? (100.0 * b.decode_tps / cold_ref) : 100.0;
            std::printf("  [%6.1fs] Decode=%7.2f tok/s (%5.1f%%) | Prefill=%7.1f tok/s | Dirty=%6.1f MB",
                        b.elapsed_s, b.decode_tps, ret_pct, b.prefill_tps, b.dirty_mb);
            if (b.bat_c > 0.0 || b.soc_c > 0.0) std::printf(" | Bat=%.1fC SoC=%.1fC", b.bat_c, b.soc_c);
            if (b.avg_watts > 0.0)              std::printf(" | P=%.2fW", b.avg_watts);
            std::printf("\n");
            std::fflush(stdout);

            t_win_start   = t_pass1;
            win_gen_tok   = 0;
            win_dec_ms    = 0.0;
            win_pre_tok   = 0.0;
            win_pre_ms    = 0.0;
            win_watts_sum = 0.0;
            win_ma_sum    = 0.0;
            win_hw_cnt    = 0;
        }
        if (elapsed_s >= duration_sec) break;
    }

    const HardwarePowerSample end_hw = sample_hardware_sensors(/*force_fresh=*/true);
    if (end_hw.has_bat_temp) peak_bat_c = std::max(peak_bat_c, end_hw.battery_c);
    if (end_hw.has_soc_temp) peak_soc_c = std::max(peak_soc_c, end_hw.soc_peak_c);
    double total_mah = integrated_mah;
    if (start_hw.has_charge_uah && end_hw.has_charge_uah) {
        const double delta_mah = std::fabs(static_cast<double>(start_hw.charge_uah - end_hw.charge_uah)) / 1000.0;
        if (delta_mah > 0.01) total_mah = delta_mah;
    }

    const double cold_peak_tps = buckets.empty() ? 0.0 : buckets.front().decode_tps;
    const double final_tps     = buckets.empty() ? 0.0 : buckets.back().decode_tps;
    auto tps_near = [&](double target_s) -> double {
        if (buckets.empty()) return 0.0;
        const WindowBucket* best = &buckets.back();
        double best_diff = 1e18;
        for (const auto& b : buckets) {
            const double d = std::fabs(b.elapsed_s - target_s);
            if (d < best_diff) { best_diff = d; best = &b; }
        }
        return best->decode_tps;
    };
    const double total_elapsed = buckets.empty() ? duration_sec : buckets.back().elapsed_s;
    const double tps_5m        = tps_near(std::min(300.0, total_elapsed * 0.333));
    const double tps_10m       = tps_near(std::min(600.0, total_elapsed * 0.667));
    const double tps_15m       = final_tps;
    const double retention_pct = (cold_peak_tps > 0.0) ? (100.0 * tps_15m / cold_peak_tps) : 100.0;
    const double mean_voltage  = (voltage_cnt > 0u) ? (voltage_sum / voltage_cnt) : 3.85;
    double avg_watts           = (power_time_s > 0.0) ? (watts_time_sum / power_time_s) : 0.0;
    if (avg_watts <= 0.0 && total_mah > 0.0 && total_elapsed > 1.0) {
        avg_watts = (total_mah * 3.6 / total_elapsed) * mean_voltage;
    }
    const double mah_per_1k    = (total_gen_tokens > 0 && total_mah > 0.0)
        ? (total_mah * 1000.0 / static_cast<double>(total_gen_tokens))
        : 0.0;

    char temp_cell[64];
    if (peak_bat_c > 0.0 || peak_soc_c > 0.0) {
        std::snprintf(temp_cell, sizeof(temp_cell), "%.1f / %.1f °C", peak_bat_c, peak_soc_c);
    } else {
        std::snprintf(temp_cell, sizeof(temp_cell), "AC / Host");
    }
    char watts_cell[32], mah_cell[32];
    if (avg_watts > 0.0) std::snprintf(watts_cell, sizeof(watts_cell), "%.2f W", avg_watts);
    else                 std::snprintf(watts_cell, sizeof(watts_cell), "AC-Powered");
    if (mah_per_1k > 0.0) std::snprintf(mah_cell, sizeof(mah_cell), "%.2f mAh", mah_per_1k);
    else                  std::snprintf(mah_cell, sizeof(mah_cell), "AC-Powered");

    std::printf("\n=== Ready-to-Paste Sustained Thermal & Power Summary Row ===\n");
    std::printf("| **%s** | `%s` | `%s%s` | `%.1f` | `%.1f / %.1f / %.1f` | **`%.1f%%`** | `%s` | `%s` | **`%s`** | **`%.1f MB`** |\n",
                caps.device_name, model_label.c_str(), backend_str.c_str(),
                qnn_plugin.empty() ? "" : "+QNN",
                cold_peak_tps, tps_5m, tps_10m, tps_15m, retention_pct,
                temp_cell, watts_cell, mah_cell, peak_dirty_mb);

    if (!out_md.empty()) {
        std::ofstream mf(out_md);
        if (mf) {
            mf << "# PocketRT Sustained Thermal Decay & Battery Power Report\n\n"
               << "| Device | Model | Backend | Cold Peak (`tok/s`) | 1/3 · 2/3 · End (`tok/s`) | Retention | Bat / SoC Peak | Avg Power | `mAh / 1K tok` | Peak Dirty RAM |\n"
               << "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n";
            char row[1024];
            std::snprintf(row, sizeof(row),
                          "| **%s** | `%s` | `%s%s` | `%.2f` | `%.2f / %.2f / %.2f` | **`%.1f%%`** | `%s` | `%s` | **`%s`** | **`%.1f MB`** |\n\n",
                          caps.device_name, model_label.c_str(), backend_str.c_str(),
                          qnn_plugin.empty() ? "" : "+QNN",
                          cold_peak_tps, tps_5m, tps_10m, tps_15m, retention_pct,
                          temp_cell, watts_cell, mah_cell, peak_dirty_mb);
            mf << row;
            mf << "## Time-Series Telemetry Buckets\n\n"
               << "| Elapsed (`s`) | Decode (`tok/s`) | Retention (`%`) | Prefill (`tok/s`) | Bat (`°C`) | SoC (`°C`) | Power (`W`) | Dirty RAM (`MB`) |\n"
               << "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n";
            for (const auto& b : buckets) {
                const double r = (cold_peak_tps > 0.0) ? (100.0 * b.decode_tps / cold_peak_tps) : 100.0;
                char line[256];
                std::snprintf(line, sizeof(line),
                              "| `%.1f` | `%.2f` | `%.1f%%` | `%.1f` | `%.1f` | `%.1f` | `%.2f` | `%.1f` |\n",
                              b.elapsed_s, b.decode_tps, r, b.prefill_tps, b.bat_c, b.soc_c, b.avg_watts, b.dirty_mb);
                mf << line;
            }
        }
    }

    if (!out_json.empty()) {
        std::ofstream jf(out_json);
        if (jf) {
            jf << "{\n"
               << "  \"device\": \"" << caps.device_name << "\",\n"
               << "  \"model\": \"" << model_label << "\",\n"
               << "  \"backend\": \"" << backend_str << (qnn_plugin.empty() ? "" : "+QNN") << "\",\n"
               << "  \"duration_sec\": " << total_elapsed << ",\n"
               << "  \"total_generated_tokens\": " << total_gen_tokens << ",\n"
               << "  \"cold_peak_tps\": " << cold_peak_tps << ",\n"
               << "  \"sustained_5m_tps\": " << tps_5m << ",\n"
               << "  \"sustained_10m_tps\": " << tps_10m << ",\n"
               << "  \"sustained_15m_tps\": " << tps_15m << ",\n"
               << "  \"decode_tps\": " << tps_15m << ",\n"
               << "  \"retention_pct\": " << retention_pct << ",\n"
               << "  \"peak_battery_temp_c\": " << peak_bat_c << ",\n"
               << "  \"peak_soc_temp_c\": " << peak_soc_c << ",\n"
               << "  \"avg_watts\": " << avg_watts << ",\n"
               << "  \"mah_per_1k_tokens\": " << mah_per_1k << ",\n"
               << "  \"peak_dirty_mb\": " << peak_dirty_mb << ",\n"
               << "  \"tps_series\": [";
            for (size_t i = 0; i < buckets.size(); ++i) {
                if (i > 0) jf << ", ";
                jf << buckets[i].decode_tps;
            }
            jf << "]\n}\n";
        }
    }

    prt_session_destroy(session);
    prt_engine_destroy(engine);

    if (self_test) {
        struct stat sm {}, sj {};
        const bool ok_files = (::stat(out_md.c_str(), &sm) == 0 && sm.st_size > 128) &&
                              (::stat(out_json.c_str(), &sj) == 0 && sj.st_size > 128) &&
                              !buckets.empty() && total_gen_tokens >= gen_tokens && cold_peak_tps > 0.0;
        ::unlink(temp_gguf.c_str());
        ::unlink(out_md.c_str());
        ::unlink(out_json.c_str());
        if (!ok_files) {
            std::fprintf(stderr, "Self-test FAILED validation checks!\n");
            return 5;
        }
        std::printf("\n[PASS] bench_sustained_thermal --self-test verified (%zu buckets, %llu tokens).\n",
                    buckets.size(), static_cast<unsigned long long>(total_gen_tokens));
    }
    return 0;
}
