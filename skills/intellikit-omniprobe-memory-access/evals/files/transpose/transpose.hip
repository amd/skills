// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Naive matrix transpose: the read of in[] is coalesced, the write of out[] is not.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

constexpr int N = 1024;

__global__ void transpose_naive(const float* in, float* out, int n) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < n && y < n) {
    out[x * n + y] = in[y * n + x];
  }
}

int main() {
  std::vector<float> h(N * N);
  for (int i = 0; i < N * N; ++i) h[i] = static_cast<float>(i);
  float *d_in, *d_out;
  (void)hipMalloc(&d_in, N * N * sizeof(float));
  (void)hipMalloc(&d_out, N * N * sizeof(float));
  (void)hipMemcpy(d_in, h.data(), N * N * sizeof(float), hipMemcpyHostToDevice);
  dim3 block(64, 4);
  dim3 grid(N / 64, N / 4);
  transpose_naive<<<grid, block>>>(d_in, d_out, N);
  (void)hipMemcpy(h.data(), d_out, N * N * sizeof(float), hipMemcpyDeviceToHost);
  // out[x][y] == in[y][x] == y * N + x
  int bad = 0;
  for (int x = 0; x < N; ++x)
    for (int y = 0; y < N; ++y)
      if (h[x * N + y] != static_cast<float>(y * N + x)) ++bad;
  std::printf("transpose: %s\n", bad ? "FAIL" : "PASS");
  (void)hipFree(d_in);
  (void)hipFree(d_out);
  return bad ? 1 : 0;
}
