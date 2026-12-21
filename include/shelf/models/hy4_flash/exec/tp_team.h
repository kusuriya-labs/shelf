#pragma once

#include <shelf/models/hy4_flash/kernels/ops.h>
#include <shelf/components/tp/rank_worker_pool.h>

#include <array>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace shelf::hy4 {
class TpTeam {
  public:
    explicit TpTeam(Residency &gpu) : gpu(gpu) {
        if (gpu.tp_size == 1)
            return;
        std::vector<int> devices(gpu.physical.begin(), gpu.physical.begin() + gpu.ranks);
        pool.init(devices, [this] { abort(); }, true);
    }

    ~TpTeam() { pool.shutdown(); }

    void run(const std::function<void(int)> &fn) {
        if (gpu.tp_size == 1) {
            checked(hipSetDevice(gpu.physical[0]));
            fn(0);
            return;
        }
        gpu.reset_collectives();
        gpu.capture_barrier->reset();
        for (auto &error : errors)
            error.message[0] = 0;
        std::exception_ptr rank0_exception;
        bool rank0_aborted = false;
        (void)pool.run([&](std::uint32_t rank) {
            try {
                fn(static_cast<int>(rank));
                return Status::make_ok();
            } catch (const CollectiveAborted &) {
                if (rank == 0u) {
                    rank0_exception = std::current_exception();
                    rank0_aborted = true;
                }
                abort();
                return Status::invalid_state("collective aborted", __FILE__, __LINE__);
            } catch (...) {
                if (rank == 0u) {
                    rank0_exception = std::current_exception();
                } else {
                    errors[rank].capture();
                }
                abort();
                return Status::invalid_state("rank failed", __FILE__, __LINE__);
            }
        });
        if (rank0_exception) {
            if (rank0_aborted) report_worker_error();
            std::rethrow_exception(rank0_exception);
        }
        report_worker_error();
    }

  private:
    Residency &gpu;
    runtime::RankWorkerPool pool;
    std::array<WorkerError, 4> errors;

    void abort() {
        gpu.abort_collectives();
        gpu.capture_barrier->abort();
    }

    void report_worker_error() const {
        for (int rank = 1; rank < gpu.ranks; ++rank)
            if (errors[rank].message[0])
                throw std::runtime_error("rank " + std::to_string(rank) + ": " + errors[rank].message);
    }
};
}
