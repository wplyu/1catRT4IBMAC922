// Stage-B verification: exercise the non-power-of-two DCP block map on the GPU and compare
// against an explicit modulo reference. Regression-covers the power-of-two sizes too.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include "kernels/attention/dcp_hmma_common.cuh"

#define CK(x)                                                              \
  do {                                                                     \
    cudaError_t e_ = (x);                                                   \
    if (e_ != cudaSuccess) {                                               \
      printf("CUDA ERR %s (line %d): %s\n", #x, __LINE__,                   \
             cudaGetErrorString(e_));                                      \
      return 2;                                                            \
    }                                                                      \
  } while (0)

__global__ void map_kernel(const int32_t* vb, int32_t* got, int32_t* ref, int32_t n,
                           int32_t dcp_size, int32_t rank, int32_t vdummy, int32_t pdummy) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int32_t v = vb[i];
  const int32_t mask = dcp_size - 1;
  const int32_t code = onecat::dcp_detail::dcp_shift_code(dcp_size);
  got[i] = onecat::dcp_detail::dcp_filter_block(v, mask, code, rank, vdummy, pdummy);
  int32_t r;
  if (v < 0) {
    r = -1;
  } else if (vdummy >= 0 && v == vdummy) {
    r = pdummy;
  } else if (v % dcp_size == rank) {
    r = v / dcp_size;
  } else {
    r = -1;
  }
  ref[i] = r;
}

int main() {
  int ndev = 0;
  CK(cudaGetDeviceCount(&ndev));
  printf("devices=%d\n", ndev);
  CK(cudaSetDevice(0));
  const int N = 40;
  int32_t h_vb[N];
  h_vb[0] = -1;
  for (int i = 1; i < N; ++i) h_vb[i] = i - 1;  // 0..38
  int32_t *d_vb = nullptr, *d_got = nullptr, *d_ref = nullptr;
  CK(cudaMalloc(&d_vb, sizeof(h_vb)));
  CK(cudaMalloc(&d_got, sizeof(h_vb)));
  CK(cudaMalloc(&d_ref, sizeof(h_vb)));
  CK(cudaMemcpy(d_vb, h_vb, sizeof(h_vb), cudaMemcpyHostToDevice));
  CK(cudaMemset(d_got, 0x5a, sizeof(h_vb)));
  CK(cudaMemset(d_ref, 0x5a, sizeof(h_vb)));
  int32_t h_got[N], h_ref[N];
  bool all_ok = true;
  const int sizes[] = {2, 3, 4, 5, 8};
  for (int s = 0; s < 5; ++s) {
    const int dcp = sizes[s];
    if ((dcp & (dcp - 1)) == 0) {
      if (onecat::dcp_detail::dcp_shift_code(dcp) < 0) {
        printf("HOST FAIL dcp_shift_code(%d) should be >=0\n", dcp);
        all_ok = false;
      }
    } else if (onecat::dcp_detail::dcp_shift_code(dcp) != -1) {
      printf("HOST FAIL dcp_shift_code(%d) should be the -1 sentinel\n", dcp);
      all_ok = false;
    }
    for (int rank = 0; rank < dcp; ++rank) {
      CK(cudaMemset(d_got, 0x5a, sizeof(h_vb)));
      CK(cudaMemset(d_ref, 0x5a, sizeof(h_vb)));
      map_kernel<<<1, 64>>>(d_vb, d_got, d_ref, N, dcp, rank, -1, -1);
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h_got, d_got, sizeof(h_got), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(h_ref, d_ref, sizeof(h_ref), cudaMemcpyDeviceToHost));
      for (int i = 0; i < N; ++i) {
        if (h_got[i] != h_ref[i]) {
          printf("MISMATCH dcp=%d rank=%d vb=%d got=%d ref=%d\n", dcp, rank, h_vb[i],
                 h_got[i], h_ref[i]);
          all_ok = false;
        }
      }
      // spot-check the semantics explicitly for the non-pow2 case
      if (dcp == 3) {
        for (int i = 1; i < N; ++i) {
          const int32_t vb = h_vb[i];
          const int32_t want = (vb % 3 == rank) ? (vb / 3) : -1;
          if (h_got[i] != want) {
            printf("SEMANTIC dcp=3 rank=%d vb=%d got=%d want=%d\n", rank, vb, h_got[i], want);
            all_ok = false;
          }
        }
      }
    }
    if (dcp == 3) {
      int owned[39];
      for (int i = 0; i < 39; ++i) owned[i] = 0;
      for (int rank = 0; rank < dcp; ++rank) {
        map_kernel<<<1, 64>>>(d_vb, d_got, d_ref, N, dcp, rank, -1, -1);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_got, d_got, sizeof(h_got), cudaMemcpyDeviceToHost));
        for (int i = 1; i < N; ++i)
          if (h_got[i] >= 0) owned[h_vb[i]]++;
      }
      for (int i = 0; i < 39; ++i)
        if (owned[i] != 1) {
          printf("OWNERSHIP ERROR block %d owned %d times\n", i, owned[i]);
          all_ok = false;
        }
      printf("dcp=3: 39 blocks, each owned exactly once -> %s\n", all_ok ? "OK" : "BAD");
    }
  }
  printf("dcp_filter_block (pow2 mask/shift + non-pow2 modulo): %s\n",
         all_ok ? "ALL PASS" : "FAILED");
  return all_ok ? 0 : 1;
}

