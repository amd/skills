// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Per-block histogram in LDS. Each wave keeps its own copy of the bins,
// laid out so that a wave's copies are 32 floats apart.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

constexpr int BINS = 32;
constexpr int BLOCK = 256;
constexpr int N = 1 << 20;

__global__ void histogram_lds(const unsigned* keys, unsigned* bins, int n) {
  __shared__ unsigned local[(BLOCK / 64) * 64 * BINS];  // one copy of the bins per lane
  int lane = threadIdx.x % 64;
  int wave = threadIdx.x / 64;
  unsigned* mine = local + wave * 64 * BINS;
  for (int b = 0; b < BINS; ++b) mine[lane * BINS + b] = 0;
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    unsigned k = keys[i] % BINS;
    mine[lane * BINS + k] += 1;  // stride BINS (32) words between lanes
  }
  __syncthreads();
  if (threadIdx.x < BINS) {
    unsigned sum = 0;
    for (int w = 0; w < BLOCK / 64; ++w)
      for (int l = 0; l < 64; ++l) sum += local[w * 64 * BINS + l * BINS + threadIdx.x];
    atomicAdd(&bins[threadIdx.x], sum);
  }
}

int main() {
  std::vector<unsigned> h(N);
  for (int i = 0; i < N; ++i) h[i] = static_cast<unsigned>(i * 2654435761u >> 7);
  unsigned *d_keys, *d_bins;
  (void)hipMalloc(&d_keys, N * sizeof(unsigned));
  (void)hipMalloc(&d_bins, BINS * sizeof(unsigned));
  (void)hipMemcpy(d_keys, h.data(), N * sizeof(unsigned), hipMemcpyHostToDevice);
  (void)hipMemset(d_bins, 0, BINS * sizeof(unsigned));
  histogram_lds<<<64, BLOCK>>>(d_keys, d_bins, N);
  std::vector<unsigned> got(BINS), want(BINS, 0);
  (void)hipMemcpy(got.data(), d_bins, BINS * sizeof(unsigned), hipMemcpyDeviceToHost);
  for (int i = 0; i < N; ++i) want[h[i] % BINS] += 1;
  bool ok = got == want;
  std::printf("histogram: %s\n", ok ? "PASS" : "FAIL");
  (void)hipFree(d_keys);
  (void)hipFree(d_bins);
  return ok ? 0 : 1;
}
