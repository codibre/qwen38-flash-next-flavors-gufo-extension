#include "gsq/kernels/rows.hpp"

#include <cstdio>
#include <cstdlib>

namespace gufo::ext::gsq::wmma {

namespace {

/// One block: histogram `ids` into `counts`, scan the 16-row padded bucket
/// bounds, scatter the (token, slot) assignments, then blank the padding so
/// a later narrower pass cannot read stale assignments through it. Mirrors
/// the host kernels RoutedPadBoundsKernel and RoutedScatterKernel exactly
/// (cursor reset included); `k` is the slots per token (routing used).
///
/// `dbg` (nullable) is a NaN-hunt witness: it records the route geometry —
/// max id seen, ids out of the expert range, padded total, the highest row
/// index written and the write counts — so a wild/padding overflow can be
/// named from the host without slowing the production path. Layout:
/// [0]=max id (>=0 only), [1]=#ids >= n_experts, [2]=padded total,
/// [3]=max `at` written by scatter/padding, [4]=scatter writes,
/// [5]=padding writes.
__global__ void DecodeRoutesKernel(const std::int32_t* __restrict__ ids,
                                   std::uint32_t* __restrict__ counts,
                                   std::int32_t* __restrict__ pad_bounds,
                                   std::int32_t* __restrict__ cursors,
                                   std::int32_t* __restrict__ rows_token,
                                   std::int32_t* __restrict__ rows_slot,
                                   std::uint32_t slots, std::uint32_t k,
                                   std::uint32_t n_experts,
                                   std::uint32_t* __restrict__ dbg) {
  if (dbg != nullptr) {
    for (std::uint32_t i = threadIdx.x; i < 8; i += blockDim.x)
      dbg[i] = 0u;
  }
  if (threadIdx.x == 0)
    printf("[MOD-DECODE] tok=%p slot=%p slots=%u k=%u E=%u\n",
           (void*)rows_token, (void*)rows_slot, slots, k, n_experts);
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    counts[e] = 0u;
    cursors[e] = 0;
  }
  __syncthreads();
  for (std::uint32_t s = threadIdx.x; s < slots; s += blockDim.x) {
    const std::int32_t v = ids[s];
    if (v >= 0) {
      atomicAdd(&counts[v], 1u);
    }
    if (dbg != nullptr && v >= 0) {
      atomicMax(&dbg[0], static_cast<std::uint32_t>(v));
      if (static_cast<std::uint32_t>(v) >= n_experts)
        atomicAdd(&dbg[1], 1u);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    std::int32_t running = 0;
    for (std::uint32_t e = 0; e < n_experts; ++e) {
      pad_bounds[e] = running;
      running += (counts[e] + 15u) / 16u * 16u;
    }
    pad_bounds[n_experts] = running;
    if (dbg != nullptr)
      dbg[2] = static_cast<std::uint32_t>(running);
  }
  __syncthreads();
  for (std::uint32_t s = threadIdx.x; s < slots; s += blockDim.x) {
    const std::int32_t e = ids[s];
    if (e < 0) {
      continue;
    }
    const std::int32_t at = pad_bounds[e] + atomicAdd(&cursors[e], 1);
    rows_token[at] = static_cast<std::int32_t>(s / k);
    rows_slot[at] = static_cast<std::int32_t>(s);
    if (dbg != nullptr) {
      atomicMax(&dbg[3], static_cast<std::uint32_t>(at));
      atomicAdd(&dbg[4], 1u);
    }
  }
  __syncthreads();
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    const std::uint32_t padded = (counts[e] + 15u) / 16u * 16u;
    for (std::uint32_t row = counts[e]; row < padded; ++row) {
      const std::int32_t at = pad_bounds[e] + row;
      if (at == 123 && row == counts[e] && threadIdx.x == e)
        printf("[PADW-MOD] e=%u tok=%p slot=%p bounds=%d cnt=%u slots=%u\n",
               e, (void*)rows_token, (void*)rows_slot, pad_bounds[e],
               counts[e], slots);
      rows_token[at] = -1;
      rows_slot[at] = -1;
      if (dbg != nullptr) {
        atomicMax(&dbg[3], static_cast<std::uint32_t>(at));
        atomicAdd(&dbg[5], 1u);
      }
    }
  }
}

}  // namespace

void DecodeRoutes(const std::int32_t* ids, std::uint32_t* counts,
                  std::int32_t* pad_bounds, std::int32_t* cursors,
                  std::int32_t* rows_token, std::int32_t* rows_slot,
                  std::uint32_t slots, std::uint32_t k,
                  std::uint32_t n_experts, hipStream_t stream) {
  static const bool route_dbg = std::getenv("GSQ_ROUTE_DBG") != nullptr;
  static std::uint32_t* dbg = nullptr;
  if (route_dbg && dbg == nullptr)
    (void)hipMalloc(&dbg, 8 * sizeof(std::uint32_t));
  // Never touch the witness buffer around a capture: a D2H in flight while
  // the stream is capturing aborts the whole graph capture (proved by w95,
  // which turned every MTP decode into "graph capture end" failures).
  hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
  (void)hipStreamIsCapturing(stream, &cap);
  const bool dbg_now = route_dbg && dbg != nullptr &&
                       cap == hipStreamCaptureStatusNone;
  hipLaunchKernelGGL(DecodeRoutesKernel, dim3(1), dim3(1024), 0, stream, ids,
                     counts, pad_bounds, cursors, rows_token, rows_slot, slots,
                     k, n_experts, dbg_now ? dbg : nullptr);
  if (route_dbg && !dbg_now) {
    // Unconditional args print for captured launches (host-side only): the
    // witness readback can never describe a captured call, so args are all
    // we get. Cheap and capture-safe.
    std::fprintf(stderr,
                 "[gsq-route] ARGS(capturing) slots=%u k=%u E=%u tok=%p "
                 "slot=%p ids=%p bnd=%p\n",
                 slots, k, n_experts, static_cast<void*>(rows_token),
                 static_cast<void*>(rows_slot),
                 static_cast<const void*>(ids),
                 static_cast<const void*>(pad_bounds));
    std::fflush(stderr);
  }
  if (route_dbg && !dbg_now && slots >= 40000u) {
    // Fat geometry (only verify/draft passes get this big) inside a capture:
    // args-only print, witness buffer must stay untouched.
    std::fprintf(stderr,
                 "[gsq-route] FAT-ARGS(capturing) slots=%u k=%u E=%u "
                 "tok=%p slot=%p ids=%p\n",
                 slots, k, n_experts, static_cast<void*>(rows_token),
                 static_cast<void*>(rows_slot),
                 static_cast<const void*>(ids));
    std::fflush(stderr);
  }
  if (dbg_now) {
    static unsigned calls = 0;
    std::uint32_t h[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    const bool sync_ok = hipMemcpy(h, dbg, sizeof h, hipMemcpyDeviceToHost) ==
                         hipSuccess;
    // Print every call for the first 24, any call whose geometry can reach
    // the gamma VA past the main scratch end, when out-of-range ids appear,
    // plus a heartbeat every 512 calls.
    if (sync_ok &&
        (calls < 24 || h[1] != 0u || h[2] >= 1000u || h[3] >= 49000u ||
         (calls & 511u) == 0u)) {
      std::fprintf(stderr,
                   "[gsq-route] slot=%p tok=%p cnt=%p bnd=%p cur=%p ids=%p "
                   "slots=%u k=%u E=%u max_id=%u bad_ids=%u pad_total=%u "
                   "max_at=%u scatter=%u pad_writes=%u\n",
                   static_cast<void*>(rows_slot),
                   static_cast<void*>(rows_token),
                   static_cast<void*>(counts), static_cast<void*>(pad_bounds),
                   static_cast<const void*>(cursors),
                   static_cast<const void*>(ids), slots,
                   k, n_experts, h[0], h[1], h[2], h[3], h[4], h[5]);
      std::fflush(stderr);
    }
    ++calls;
  }
}

}  // namespace gufo::ext::gsq::wmma
