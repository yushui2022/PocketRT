#ifndef POCKETRT_SHOWCASE_BRIDGE_H
#define POCKETRT_SHOWCASE_BRIDGE_H

#include "pocket_rt.h"
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct prt_roofline_result_s {
    double neon_gemv_ms;
    double neon_gemv_gbps;
    double metal_gemv_ms;
    double metal_gemv_gbps;
    double metal_nv12_ms;
    double dirty_ram_mb;
    uint64_t total_ram_bytes;
    uint32_t logical_cores;
    char machine_id[64];
    char gpu_name[128];
} prt_roofline_result_t;

double prt_showcase_dirty_ram_mb(void);
void prt_showcase_device_info(char* out_machine, size_t m_cap, char* out_gpu, size_t g_cap);
void prt_showcase_run_roofline(prt_roofline_result_t* out_res);

#ifdef __cplusplus
}
#endif

#endif
