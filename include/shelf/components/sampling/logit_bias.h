#pragma once

#include <shelf/core/status.h>
#include <shelf/kernels/types/sampling_types.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace shelf::runtime {

struct LogitBiasTables;
using LogitBiasHandle = std::shared_ptr<const LogitBiasTables>;

Status load_logit_bias_file(const std::string& path, std::vector<LogitBiasEntry>& out,
                            std::size_t vocab_size);

Result<LogitBiasHandle> acquire_logit_bias_tables(const std::string& path,
                                                  const std::vector<int>& devices,
                                                  std::size_t vocab_size);
Status release_logit_bias_tables(LogitBiasHandle& tables);
LogitBiasHandle current_logit_bias_tables() noexcept;

class ScopedLogitBiasTables {
public:
    explicit ScopedLogitBiasTables(LogitBiasHandle tables) noexcept;
    ~ScopedLogitBiasTables();
    ScopedLogitBiasTables(const ScopedLogitBiasTables&) = delete;
    ScopedLogitBiasTables& operator=(const ScopedLogitBiasTables&) = delete;

private:
    LogitBiasHandle previous_;
};

bool logit_bias_enabled() noexcept;
bool logit_bias_applies_to_vocab(uint32_t vocab_size) noexcept;
const LogitBiasEntry* logit_bias_device_entries() noexcept;
const LogitBiasEntry* logit_bias_device_entries_for_device(int device_id) noexcept;
uint32_t logit_bias_entry_count() noexcept;

}
