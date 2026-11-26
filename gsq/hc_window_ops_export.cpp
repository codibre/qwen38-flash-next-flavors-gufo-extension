// Installs an optional inject-layout policy into the host executor (the seam:
// src/models/qwen38_flash_next/hc_window_ops.hpp in the gufo tree). The
// packaged SDK does not export that private header yet, so the contract is
// mirrored here byte-for-byte: standard layout, same namespace path, same
// field order; abi_size makes a drifted mirror fail closed at install.
//
// Absent the registration — or with GSQ_CANONICAL_PARTS unset — the host
// keeps its current per-pass layouts, byte-identical to before. With the
// variable set, every fused pass (wide capture and narrow verify alike) uses
// the canonical scalar row layout, the single-layout contract the Loom
// reference of this model relies on (gdn_window.loom: one layout shared by
// the private writer, the immutable anchor and the small recurrence).
#include <cstdint>
#include <cstdlib>

namespace gufo::models::qwen38_flash_next {
struct HcWindowOpsV1 {
  std::uint32_t abi_size;
  const char* model_id;
  std::uint32_t (*choose_parts)(std::uint32_t n_tokens,
                                std::uint32_t hidden_size, int fused_inject,
                                std::uint32_t default_parts);
};
void RegisterHcWindowOps(const HcWindowOpsV1* ops);
}  // namespace gufo::models::qwen38_flash_next

namespace {
std::uint32_t Blocks(std::uint32_t values) {
  return (values + 255U) / 256U;
}

std::uint32_t ChooseParts(std::uint32_t n_tokens, std::uint32_t hidden_size,
                          int fused_inject, std::uint32_t default_parts) {
  (void)n_tokens;
  (void)default_parts;
  if (!fused_inject)
    return 0;  // not our call: the pass does not fuse inject partials.
  const char* on = std::getenv("GSQ_CANONICAL_PARTS");
  if (on == nullptr || on[0] == '0')
    return 0;  // host default.
  return Blocks(hidden_size);
}

const gufo::models::qwen38_flash_next::HcWindowOpsV1 kOps = {
    sizeof(gufo::models::qwen38_flash_next::HcWindowOpsV1),
    "qwen38_flash_next", &ChooseParts};
}  // namespace

extern void qwen38_flash_next_flavors_install_window_ops() {
  gufo::models::qwen38_flash_next::RegisterHcWindowOps(&kOps);
}
