#pragma once

#include <shelf/core/status.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace shelf::runtime {

enum class LangMixTokenClass : uint8_t {
    Neutral = 0,
    JisJa = 1,
    NonJisHanzi = 2,
    Hangul = 3,
    CyrillicOther = 4,
};

inline constexpr uint8_t kLangMixGuardActiveBit = 1u << 0;

struct JaLangMixTables;
using JaLangMixHandle = std::shared_ptr<const JaLangMixTables>;
Result<JaLangMixHandle> acquire_ja_langmix_tables(const std::string& model_dir,
                                                  const std::vector<int>& devices);
JaLangMixHandle current_ja_langmix_tables() noexcept;

class ScopedJaLangMixTables {
public:
    explicit ScopedJaLangMixTables(JaLangMixHandle tables) noexcept;
    ~ScopedJaLangMixTables();
    ScopedJaLangMixTables(const ScopedJaLangMixTables&) = delete;
    ScopedJaLangMixTables& operator=(const ScopedJaLangMixTables&) = delete;
private:
    JaLangMixHandle previous_;
};

struct JaLangMixConfig {
    bool enabled = false;
    int32_t open_token = -1;
    int32_t close_token = -1;
    float tau_hanzi = 6.0f;
    float delta_hanzi = 12.0f;
    float tau_other = 8.0f;
    float delta_other = 12.0f;
    std::vector<uint8_t> token_classes;
    std::vector<std::string> token_surfaces;
};

class JaLangMixRequestState {
public:
    void reset(bool start_post_think = false) noexcept;
    void reset_for_prompt(const std::vector<int32_t>& input_ids,
                          int32_t override_close_token = -1,
                          const JaLangMixConfig* cfg = nullptr) noexcept;
    void ingest_text(std::string_view text);
    void ingest_token(int32_t token_id, const JaLangMixConfig* cfg = nullptr);
    uint8_t active_flags(const JaLangMixConfig* cfg = nullptr) const noexcept;

    bool post_think() const noexcept { return post_think_; }
    bool in_fenced_code() const noexcept { return in_fenced_code_; }
    bool in_inline_code() const noexcept { return in_inline_code_; }
    bool in_url() const noexcept { return in_url_; }
    bool in_quote() const noexcept { return in_quote_; }
    bool in_latex() const noexcept { return in_latex_block_; }

private:
    void process_byte(unsigned char b);
    void update_recent(unsigned char b);
    bool ends_with(std::string_view suffix) const noexcept;

    int32_t override_close_token_ = -1;
    bool post_think_ = false;
    bool in_fenced_code_ = false;
    char fence_char_ = 0;
    uint32_t fence_len_ = 0;
    bool at_line_start_ = true;
    bool line_leading_space_only_ = true;
    char pending_fence_char_ = 0;
    uint32_t pending_fence_count_ = 0;

    bool in_inline_code_ = false;
    uint32_t inline_tick_len_ = 0;
    uint32_t current_tick_run_ = 0;
    uint32_t consecutive_newlines_ = 0;

    bool in_url_ = false;
    bool in_quote_ = false;
    bool in_latex_block_ = false;
    bool prev_backslash_ = false;
    bool pending_dollar_ = false;

    std::string recent_tail_;
};

LangMixTokenClass classify_ja_langmix_token_bytes(std::string_view raw_bytes) noexcept;
Status load_ja_langmix_vocab_from_model_dir(const std::string& model_dir,
                                            JaLangMixConfig& out);

struct JaLangMixGuardPlan {
    bool launch = false;
    bool warn_skipped = false;
};

JaLangMixGuardPlan plan_ja_langmix_guard(bool enabled, bool table_ready) noexcept;
bool ja_langmix_guard_enabled() noexcept;
const JaLangMixConfig& ja_langmix_guard_config();
Status init_ja_langmix_guard(const std::string& model_dir, int device_id = 0);
Status init_ja_langmix_guard(const std::string& model_dir,
                             const std::vector<int>& device_ids);
void shutdown_ja_langmix_guard() noexcept;
const uint8_t* ja_langmix_device_classes() noexcept;
const uint8_t* ja_langmix_device_classes_for_device(int device_id) noexcept;
uint32_t ja_langmix_device_vocab_size() noexcept;

}  // namespace shelf::runtime
