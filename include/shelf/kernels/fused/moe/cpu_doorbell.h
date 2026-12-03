#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

// CPU MoE の Doorbell。mapped-pinned (coherent) ホストメモリ上に置き、GPU と CPU が
// 互いにチケットを書き合う。request は GPU だけが、split / done は CPU だけが書く。
// 値はすべてデバイス側で前回値から導くため、HIP Graph の再生ごとに引数を変える必要がない。
struct alignas(64) CpuMoeBell {
    uint32_t request;
    uint32_t job;
    uint32_t tokens;
    uint32_t top_k;
    uint32_t experts;
    uint32_t split_mode;
    // GPU の wall clock（100 MHz）。publish 時刻と、publish→wait 開始（GPU 並列区間）・wait 時間の累積。
    uint64_t publish_clock;
    uint64_t overlap_ticks;
    uint64_t wait_ticks;
    uint64_t wait_clock;
    uint64_t serial_ticks;
    uint32_t split;
    uint32_t pad1[15];
    uint32_t done;
    uint32_t pad2[15];
};

struct CpuMoePublishArgs {
    CpuMoeBell* bell;
    uint32_t* counter;
    uint16_t* input;
    const uint16_t* source;
    uint32_t stride;
    uint32_t hidden;
    uint32_t tokens;
    int32_t* ids;
    const int32_t* source_ids;
    float* weights;
    const float* source_weights;
    uint32_t top_k;
    int32_t* slots;
    const int32_t* source_slots;
    uint32_t experts;
    uint32_t job;
    uint32_t split_mode;
};

// 入力行・ルート・スロット表を mapped 領域へ書き、最後のブロックが request を 1 進める。
hipError_t launch_cpu_moe_publish(const CpuMoePublishArgs& args, hipStream_t stream);

// CPU が split を書くまで待ち、CPU 担当のホスト expert のグループ行数を 0 にする。
// combine 用に CPU 担当だけを負値に残したスロット表を device_slots へ作る。
hipError_t launch_cpu_moe_split(CpuMoeBell* bell, const int32_t* take, const uint32_t* miss_slot,
                                uint32_t* miss_rows, const uint32_t* miss_count, const int32_t* slots,
                                int32_t* device_slots, uint32_t experts, hipStream_t stream);

// CPU が done に最新 request を書くまで待つ。60 秒を超えたら trap する。
hipError_t launch_cpu_moe_wait(CpuMoeBell* bell, hipStream_t stream);

}  // namespace shelf::kernel
