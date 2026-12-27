// Differential test for the routed Q5_0 WMMA path.
//
// Q5_0 dequantizes as Q5_1 with m = -16 * d. The kernel stages each 22-byte
// Q5_0 block as a 24-byte Q5_1-shaped block, so two properties are checked:
//   1. Q5_0 output is bit-identical to Q5_1 over paired blocks;
//   2. F16 output is bit-identical to rounding the F32 output;
//   3. both agree with a CPU F32 reference (relative RMS error).
//
// Covers narrow (16-row) and wide (48-row) tiles, F32/F16 outputs, and the
// Orca gate/up (m=640, k=2560) and down (m=2560, k=640) projection shapes.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gsq/kernels/routed_wmma.hpp"
#include "gsq/kernels/rows.hpp"

namespace w = gufo::ext::gsq::wmma;

namespace {

std::uint32_t g_rng = 1234567U;

std::uint32_t Next() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return g_rng;
}

float Uniform(float scale) {
  return scale * (static_cast<int>(Next() & 0xFFFFU) - 32768) / 32768.0F;
}

void Check(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(err));
    std::exit(1);
  }
}

std::uint16_t HalfBits(__half v) {
  return __builtin_bit_cast(std::uint16_t, v);
}

int RunCase(int experts, int m, int k, int tokens, int used) {
  std::printf("case experts=%d m=%d k=%d tokens=%d used=%d\n", experts, m, k,
              tokens, used);
  g_rng = 1234567U + static_cast<std::uint32_t>(experts * 7 + m * 13 + k * 3 +
                                                tokens);
  const std::size_t blocks =
      static_cast<std::size_t>(experts) * m * (k / 32);
  std::vector<std::uint8_t> q50(blocks * 22);
  std::vector<std::uint8_t> q51(blocks * 24);
  std::vector<float> wref(static_cast<std::size_t>(experts) * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* b0 = q50.data() + b * 22;
    std::uint8_t* b1 = q51.data() + b * 24;
    const float dv = 0.01F + std::fabs(Uniform(0.02F));
    const __half dh = __float2half(dv);
    std::memcpy(b0, &dh, 2);
    const std::uint32_t qh = Next();
    std::memcpy(b0 + 2, &qh, 4);
    std::uint8_t qs[16];
    for (int i = 0; i < 16; ++i) {
      qs[i] = static_cast<std::uint8_t>(Next() & 0xFF);
    }
    std::memcpy(b0 + 6, qs, 16);
    // Equivalent Q5_1 block: d, m = -16 * d, qh, qs.
    const __half mh = __float2half_rn(-16.0F * __half2float(dh));
    std::memcpy(b1, &dh, 2);
    std::memcpy(b1 + 2, &mh, 2);
    std::memcpy(b1 + 4, &qh, 4);
    std::memcpy(b1 + 8, qs, 16);
    const float d = __half2float(dh);
    for (int j = 0; j < 16; ++j) {
      const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10U);
      const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10U);
      wref[b * 32 + j] = static_cast<float>(((qs[j] & 0x0F) | xh0) - 16) * d;
      wref[b * 32 + j + 16] =
          static_cast<float>(((qs[j] >> 4) | xh1) - 16) * d;
    }
  }

  std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) * used);
  for (int t = 0; t < tokens; ++t) {
    for (int u = 0; u < used; ++u) {
      ids[static_cast<std::size_t>(t) * used + u] = (t + u) % experts;
    }
  }
  std::vector<__half> x(static_cast<std::size_t>(tokens) * k);
  for (auto& v : x) {
    v = __float2half_rn(Uniform(1.0F));
  }

  const std::size_t out_n = static_cast<std::size_t>(tokens) * used * m;
  std::vector<float> ref(out_n, 0.0F);
  for (int t = 0; t < tokens; ++t) {
    for (int u = 0; u < used; ++u) {
      const int e = ids[static_cast<std::size_t>(t) * used + u];
      for (int r = 0; r < m; ++r) {
        float acc = 0.0F;
        for (int c = 0; c < k; ++c) {
          acc += wref[(static_cast<std::size_t>(e) * m + r) * k + c] *
                 __half2float(x[static_cast<std::size_t>(t) * k + c]);
        }
        ref[(static_cast<std::size_t>(t) * used + u) * m + r] = acc;
      }
    }
  }

  void* dq50 = nullptr;
  void* dq51 = nullptr;
  __half* dx = nullptr;
  Check(hipMalloc(&dq50, q50.size() + 4096), "malloc q50");
  Check(hipMalloc(&dq51, q51.size() + 4096), "malloc q51");
  Check(hipMalloc(&dx, x.size() * sizeof(__half)), "malloc x");
  Check(hipMemcpy(dq50, q50.data(), q50.size(), hipMemcpyHostToDevice),
        "copy q50");
  Check(hipMemcpy(dq51, q51.data(), q51.size(), hipMemcpyHostToDevice),
        "copy q51");
  Check(hipMemcpy(dx, x.data(), x.size() * sizeof(__half),
                  hipMemcpyHostToDevice),
        "copy x");

  const std::uint32_t rows = static_cast<std::uint32_t>(tokens * used);
  const std::uint32_t tile_rows = w::RoutedTileRows(rows, experts);
  const std::uint32_t cap = static_cast<std::uint32_t>(
      w::RoutedTileCapacity(rows, experts, tile_rows));

  std::uint32_t* counts = nullptr;
  std::int32_t* bounds = nullptr;
  std::int32_t* cursors = nullptr;
  std::int32_t* rows_token = nullptr;
  std::int32_t* rows_slot = nullptr;
  std::int32_t* tiles = nullptr;
  std::int32_t* dids = nullptr;
  Check(hipMalloc(&counts, experts * sizeof(std::uint32_t)), "malloc counts");
  Check(hipMalloc(&bounds, (experts + 1) * sizeof(std::int32_t)),
        "malloc bounds");
  Check(hipMalloc(&cursors, experts * sizeof(std::int32_t)), "malloc cursors");
  Check(hipMalloc(&rows_token, rows * sizeof(std::int32_t)), "malloc rt");
  Check(hipMalloc(&rows_slot, rows * sizeof(std::int32_t)), "malloc rs");
  Check(hipMalloc(&tiles, cap * sizeof(std::int32_t)), "malloc tiles");
  Check(hipMalloc(&dids, ids.size() * sizeof(std::int32_t)), "malloc ids");
  Check(hipMemcpy(dids, ids.data(), ids.size() * sizeof(std::int32_t),
                  hipMemcpyHostToDevice),
        "copy ids");
  w::DecodeRoutes(dids, counts, bounds, cursors, rows_token, rows_slot, rows,
                  used, experts, 0);
  w::RoutedTiles(counts, tiles, experts, tile_rows, cap, 0);
  Check(hipGetLastError(), "routes");

  float* out50 = nullptr;
  float* out51 = nullptr;
  __half* out50h = nullptr;
  Check(hipMalloc(&out50, out_n * sizeof(float)), "malloc out50");
  Check(hipMalloc(&out51, out_n * sizeof(float)), "malloc out51");
  Check(hipMalloc(&out50h, out_n * sizeof(__half)), "malloc out50h");
  const bool ok50 = w::RoutedF16Gemm(
      dq50, w::WeightType::kQ5_0, dx, tiles, cap, tile_rows, bounds, rows_token,
      rows_token, rows_slot, used, nullptr, out50, nullptr, m, k, 0);
  const bool ok51 = w::RoutedF16Gemm(
      dq51, w::WeightType::kQ5_1, dx, tiles, cap, tile_rows, bounds, rows_token,
      rows_token, rows_slot, used, nullptr, out51, nullptr, m, k, 0);
  const bool ok50h = w::RoutedF16Gemm(
      dq50, w::WeightType::kQ5_0, dx, tiles, cap, tile_rows, bounds, rows_token,
      rows_token, rows_slot, used, nullptr, nullptr, out50h, m, k, 0);
  Check(hipGetLastError(), "gemm half");
  Check(hipDeviceSynchronize(), "sync");
  std::printf("  launches ok50=%d ok51=%d ok50h=%d tile_rows=%u cap=%u\n",
              ok50, ok51, ok50h, tile_rows, cap);
  if (!ok50 || !ok51 || !ok50h) {
    return 2;
  }

  std::vector<float> h50(out_n);
  std::vector<float> h51(out_n);
  std::vector<__half> h50h(out_n);
  Check(hipMemcpy(h50.data(), out50, out_n * sizeof(float),
                  hipMemcpyDeviceToHost),
        "d2h50");
  Check(hipMemcpy(h51.data(), out51, out_n * sizeof(float),
                  hipMemcpyDeviceToHost),
        "d2h51");
  Check(hipMemcpy(h50h.data(), out50h, out_n * sizeof(__half),
                  hipMemcpyDeviceToHost),
        "d2h50h");

  int q51_bitdiff = 0;
  int half_bitdiff = 0;
  double maxabs = 0.0;
  double sum_err2 = 0.0;
  double sum_ref2 = 0.0;
  for (std::size_t i = 0; i < out_n; ++i) {
    if (std::memcmp(&h50[i], &h51[i], 4) != 0) {
      ++q51_bitdiff;
    }
    if (HalfBits(__float2half_rn(h50[i])) != HalfBits(h50h[i])) {
      ++half_bitdiff;
    }
    const double e = static_cast<double>(h50[i]) - static_cast<double>(ref[i]);
    maxabs = std::max(maxabs, std::fabs(e));
    sum_err2 += e * e;
    sum_ref2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  const double rel_rms = std::sqrt(sum_err2 / std::max(sum_ref2, 1e-30));
  std::printf(
      "  q50_vs_q51_bitdiff=%d half_bitdiff=%d cpu_maxabs=%g cpu_rel_rms=%g\n",
      q51_bitdiff, half_bitdiff, maxabs, rel_rms);

  Check(hipFree(dq50), "free q50");
  Check(hipFree(dq51), "free q51");
  Check(hipFree(dx), "free x");
  Check(hipFree(counts), "free counts");
  Check(hipFree(bounds), "free bounds");
  Check(hipFree(cursors), "free cursors");
  Check(hipFree(rows_token), "free rt");
  Check(hipFree(rows_slot), "free rs");
  Check(hipFree(tiles), "free tiles");
  Check(hipFree(dids), "free ids");
  Check(hipFree(out50), "free out50");
  Check(hipFree(out51), "free out51");
  Check(hipFree(out50h), "free out50h");

  if (q51_bitdiff != 0 || half_bitdiff != 0 || rel_rms > 5e-3) {
    return 3;
  }
  return 0;
}

}  // namespace

int main() {
  int rc = 0;
  rc |= RunCase(2, 64, 640, 4, 1);
  rc |= RunCase(2, 640, 2560, 5, 1);
  rc |= RunCase(2, 2560, 640, 4, 1);
  rc |= RunCase(2, 640, 2560, 32, 2);
  rc |= RunCase(2, 2560, 640, 32, 2);
  std::printf("rc=%d\n", rc);
  return rc;
}
