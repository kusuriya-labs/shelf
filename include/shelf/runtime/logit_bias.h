#pragma once

#include <shelf/core/status.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace shelf::runtime {

struct LogitBiasEntry {
    uint32_t token_id = 0;
    float bias = 0.0f;
};

static_assert(sizeof(LogitBiasEntry) == 8);

inline constexpr float kLogitBiasHardBanThreshold = -100.0f;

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
std::span<const LogitBiasEntry> logit_bias_host_entries() noexcept;

}
