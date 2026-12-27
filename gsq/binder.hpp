#ifndef GUFO_EXT_GSQ_BINDER_HPP_
#define GUFO_EXT_GSQ_BINDER_HPP_

// The flavor binding: Flash-Next's trunk/draft descriptors bound from a
// pruned ("GSQ") GGUF or a mixed Q4_K/Q5_0 quantization (Orca). It is the
// runtime's own binder (ModelWeights::Bind) extended with the encodings this
// extension reads: routed expert projections may arrive in the codebook
// quantizations or Q5_0 — in which case all three projections of the expert
// FFN carry a gsq::FlavorState as TensorRef::format_state — dense projections
// in Q4_K/Q5_0, mixers in Q4_K/Q5_0, and the PLE table in Q5_1/Q5_0.
// Dense and mixer payloads are converted to formats the runtime's kernels
// decode when the descriptor is bound. Everything else, including validation
// and the shard location of each payload, is the runtime's.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gufo/ext/families/qwen/models/flash_next/weights.hpp>

#include "gsq/format.hpp"

namespace gufo::ext::gsq {

using ::gufo::models::qwen4exp::Config;
using ::gufo::models::qwen4exp::ModelWeights;
using ::gufo::models::qwen4exp::MtpWeights;

/// The FlavorState objects a binding attached, alive as long as the
/// descriptors that point at them.
class FlavorStates {
public:
  FlavorStates();
  ~FlavorStates();
  FlavorStates(FlavorStates&&) noexcept;
  FlavorStates& operator=(FlavorStates&&) noexcept = default;
  /// Interns one flavor type and returns its stable address.
  [[nodiscard]] const FlavorState* Add(core::GgmlType type);
  /// Owns an F32 buffer synthesized at bind time (an F16 slot the runtime
  /// consumes as F32) and returns its stable address for kHostShard refs.
  [[nodiscard]] std::uint8_t* KeepHost(std::vector<float> values);
  /// Owns a Q8_0 (or any encoded) byte buffer synthesized at bind time and
  /// returns its stable address for kHostShard refs.
  [[nodiscard]] std::uint8_t* KeepHost(std::vector<std::uint8_t> bytes);
  /// Frees the host copies synthesized at bind time once the upload has
  /// consumed them; the FlavorState objects stay alive for the device
  /// tensors' format_state pointers.
  void ReleaseHost();
  void Clear();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Binds and validates the flavor trunk. On success `states` owns every
/// format_state the descriptors reference.
[[nodiscard]] bool BindGsqTrunk(const core::GgufReader& reader,
                                ModelWeights* weights, FlavorStates* states,
                                std::string* error);

/// Binds the MTP draft block from a `shared-*` sidecar (or the artifact's
/// own block), flavor experts included.
[[nodiscard]] bool BindGsqMtp(const core::GgufReader& reader,
                              const Config& trunk, MtpWeights* mtp,
                              FlavorStates* states, std::string* error);

}  // namespace gufo::ext::gsq

#endif  // GUFO_EXT_GSQ_BINDER_HPP_
