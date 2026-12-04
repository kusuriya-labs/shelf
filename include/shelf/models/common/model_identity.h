#pragma once

#include <shelf/core/status.h>

#include <string>
#include <vector>

namespace shelf {
namespace models {

// What config.json declares itself to be. Parsed once at the checkpoint connection layer
// and handed to the gate. It is never used to choose a code path.
struct DeclaredIdentity {
    std::string model_type;
    std::string text_model_type;
    std::vector<std::string> architectures;
    bool declares_routed_experts = false;
};

// The identities this build implements, for diagnostics and tests.
const std::vector<std::string>& supported_model_identities();

// True when either declared identity is one known to carry routed experts. Used only to
// reject a dense reader, never to select one.
bool identity_declares_routed_experts(const std::string& model_type,
                                      const std::string& text_model_type);

// The gate. An identity is a declaration, so it can only reject: what a model is read as
// stays decided by the loaded structure.
Status gate_model_identity(const DeclaredIdentity& identity, const char* who);

// Reads root `model_type` (and the diagnostic text/architecture fields) from config.json
// and applies the gate. A config entry point calls this before any tensor lookup.
Status check_config_identity(const std::string& model_dir);

}  // namespace models
}  // namespace shelf
