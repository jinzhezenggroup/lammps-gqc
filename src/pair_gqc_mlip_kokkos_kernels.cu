// SPDX-License-Identifier: MIT
// Native CUDA implementation of PairGQCMLIPKokkos GPU kernels.

#include "pair_gqc_mlip_kokkos_kernels.h"

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace LAMMPS_NS {
namespace {

__global__ void pack_reverse_comm_f64_kernel(int n, int first, const double* __restrict__ d_f,
                                             double* __restrict__ d_buf) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int src = first + i;
  d_buf[3 * i + 0] = d_f[3 * src + 0];
  d_buf[3 * i + 1] = d_f[3 * src + 1];
  d_buf[3 * i + 2] = d_f[3 * src + 2];
}

__global__ void unpack_reverse_comm_f64_kernel(int n, const int* __restrict__ d_sendlist,
                                               const double* __restrict__ d_buf,
                                               double* __restrict__ d_f) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int j = d_sendlist[i];
  // Atomic add guarantees correctness when periodic self-images map to the same local atom.
  atomicAdd(d_f + 3 * j + 0, d_buf[3 * i + 0]);
  atomicAdd(d_f + 3 * j + 1, d_buf[3 * i + 1]);
  atomicAdd(d_f + 3 * j + 2, d_buf[3 * i + 2]);
}

// Monotonic float <-> ordered int32 mapping for lock-free atomicMin/atomicMax on floats.
__device__ __forceinline__ int32_t float_to_ordered_int(float f) {
  int32_t i = __float_as_int(f);
  return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float ordered_int_to_float(int32_t i) {
  return __int_as_float((i >= 0) ? i : (i ^ 0x7FFFFFFF));
}

__global__ void init_bbox_kernel(int32_t* d_bbox_i) {
  if (threadIdx.x == 0) {
    d_bbox_i[0] = float_to_ordered_int(1e30f);
    d_bbox_i[1] = float_to_ordered_int(1e30f);
    d_bbox_i[2] = float_to_ordered_int(1e30f);
    d_bbox_i[3] = float_to_ordered_int(-1e30f);
    d_bbox_i[4] = float_to_ordered_int(-1e30f);
    d_bbox_i[5] = float_to_ordered_int(-1e30f);
  }
}

__global__ void finalize_bbox_kernel(int32_t* d_bbox_i, float* d_bbox_f) {
  if (threadIdx.x < 6) {
    d_bbox_f[threadIdx.x] = ordered_int_to_float(d_bbox_i[threadIdx.x]);
  }
}

__device__ __forceinline__ float3 load_pos_f3(const void* d_x, int32_t x_is_f32, int32_t idx) {
  if (x_is_f32) {
    const float* p = static_cast<const float*>(d_x) + static_cast<size_t>(idx) * 3;
    return make_float3(p[0], p[1], p[2]);
  } else {
    const double* p = static_cast<const double*>(d_x) + static_cast<size_t>(idx) * 3;
    return make_float3(static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]));
  }
}

// Load coordinates shifted by the bounding-box origin in FP64 (when d_x is FP64) before narrowing
// to FP32 so shifted boxes (e.g. coordinates near 1e5 A) preserve sub-1e-4 A neighbor accuracy.
__device__ __forceinline__ float3 load_rel_pos_f3(const void* d_x, int32_t x_is_f32, int32_t idx,
                                                  double ox, double oy, double oz) {
  if (x_is_f32) {
    const float* p = static_cast<const float*>(d_x) + static_cast<size_t>(idx) * 3;
    return make_float3(p[0] - static_cast<float>(ox), p[1] - static_cast<float>(oy),
                       p[2] - static_cast<float>(oz));
  } else {
    const double* p = static_cast<const double*>(d_x) + static_cast<size_t>(idx) * 3;
    return make_float3(static_cast<float>(p[0] - ox), static_cast<float>(p[1] - oy),
                       static_cast<float>(p[2] - oz));
  }
}

// Compute tight GPU bounding box of all nall atoms (handles orthogonal, triclinic, and MPI domains).
__global__ void compute_bbox_kernel(int32_t nall, const void* __restrict__ d_x, int32_t x_is_f32,
                                    int32_t* __restrict__ d_bbox_i) {
  float lo_x = 1e30f, lo_y = 1e30f, lo_z = 1e30f;
  float hi_x = -1e30f, hi_y = -1e30f, hi_z = -1e30f;
  const int32_t stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  for (int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x; a < nall;
       a += stride) {
    const float3 p = load_pos_f3(d_x, x_is_f32, a);
    lo_x = fminf(lo_x, p.x);
    lo_y = fminf(lo_y, p.y);
    lo_z = fminf(lo_z, p.z);
    hi_x = fmaxf(hi_x, p.x);
    hi_y = fmaxf(hi_y, p.y);
    hi_z = fmaxf(hi_z, p.z);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lo_x = fminf(lo_x, __shfl_down_sync(0xFFFFFFFFu, lo_x, off));
    lo_y = fminf(lo_y, __shfl_down_sync(0xFFFFFFFFu, lo_y, off));
    lo_z = fminf(lo_z, __shfl_down_sync(0xFFFFFFFFu, lo_z, off));
    hi_x = fmaxf(hi_x, __shfl_down_sync(0xFFFFFFFFu, hi_x, off));
    hi_y = fmaxf(hi_y, __shfl_down_sync(0xFFFFFFFFu, hi_y, off));
    hi_z = fmaxf(hi_z, __shfl_down_sync(0xFFFFFFFFu, hi_z, off));
  }
  if ((threadIdx.x & 31) == 0) {
    atomicMin(d_bbox_i + 0, float_to_ordered_int(lo_x));
    atomicMin(d_bbox_i + 1, float_to_ordered_int(lo_y));
    atomicMin(d_bbox_i + 2, float_to_ordered_int(lo_z));
    atomicMax(d_bbox_i + 3, float_to_ordered_int(hi_x));
    atomicMax(d_bbox_i + 4, float_to_ordered_int(hi_y));
    atomicMax(d_bbox_i + 5, float_to_ordered_int(hi_z));
  }
}

__global__ void count_cells_kernel(int32_t nall, double ox, double oy, double oz, float inv_hx,
                                   float inv_hy, float inv_hz, int32_t ncx, int32_t ncy,
                                   int32_t ncz, const void* __restrict__ d_x, int32_t x_is_f32,
                                   int32_t* __restrict__ d_atom_cell,
                                   int32_t* __restrict__ d_cell_counts) {
  const int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (a >= nall) return;
  const float3 p = load_rel_pos_f3(d_x, x_is_f32, a, ox, oy, oz);
  int32_t cx = static_cast<int32_t>(floorf(p.x * inv_hx));
  int32_t cy = static_cast<int32_t>(floorf(p.y * inv_hy));
  int32_t cz = static_cast<int32_t>(floorf(p.z * inv_hz));
  cx = max(0, min(ncx - 1, cx));
  cy = max(0, min(ncy - 1, cy));
  cz = max(0, min(ncz - 1, cz));
  const int32_t cid = (cz * ncy + cy) * ncx + cx;
  d_atom_cell[a] = cid;
  atomicAdd(d_cell_counts + cid, 1);
}

__global__ void scatter_cells_kernel(int32_t nall, double ox, double oy, double oz,
                                     const void* __restrict__ d_x, int32_t x_is_f32,
                                     const int32_t* __restrict__ d_atom_cell,
                                     int32_t* __restrict__ d_cell_write,
                                     float4* __restrict__ d_cell_x4) {
  const int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (a >= nall) return;
  const int32_t cid = d_atom_cell[a];
  const int32_t pos = atomicAdd(d_cell_write + cid, 1);
  const float3 p = load_rel_pos_f3(d_x, x_is_f32, a, ox, oy, oz);
  d_cell_x4[pos] = make_float4(p.x, p.y, p.z, __int_as_float(a));
}

template <int kWarpsPerBlk>
__global__ void __launch_bounds__(kWarpsPerBlk * 32) count_nlist_warp_kernel(
    int32_t nlocal, double ox, double oy, double oz, int32_t ncx, int32_t ncy, int32_t ncz,
    float r_list_sq_f, const void* __restrict__ d_x, int32_t x_is_f32,
    const int32_t* __restrict__ d_atom_cell, const int32_t* __restrict__ d_cell_start,
    const float4* __restrict__ d_cell_x4, int32_t* __restrict__ d_counts) {
  const int lane = threadIdx.x & 31;
  const int warp_in_blk = (kWarpsPerBlk == 1) ? 0 : (threadIdx.x >> 5);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * kWarpsPerBlk + warp_in_blk;
  if (i >= nlocal) return;

  const float3 pi = load_rel_pos_f3(d_x, x_is_f32, i, ox, oy, oz);
  const int32_t cid = d_atom_cell[i];
  const int32_t cx0 = cid % ncx;
  const int32_t tmp = cid / ncx;
  const int32_t cy0 = tmp % ncy;
  const int32_t cz0 = tmp / ncy;

  const int32_t xlo = max(0, cx0 - 1), xhi = min(ncx - 1, cx0 + 1);
  const int32_t ylo = max(0, cy0 - 1), yhi = min(ncy - 1, cy0 + 1);
  const int32_t zlo = max(0, cz0 - 1), zhi = min(ncz - 1, cz0 + 1);

  int32_t cnt = 0;
  for (int32_t cz = zlo; cz <= zhi; ++cz) {
    for (int32_t cy = ylo; cy <= yhi; ++cy) {
      const int32_t base = (cz * ncy + cy) * ncx;
      const int32_t beg = d_cell_start[base + xlo];
      const int32_t end = d_cell_start[base + xhi + 1];
      for (int32_t k = beg + lane; k < end; k += 32) {
        const float4 p = __ldg(d_cell_x4 + k);
        const int32_t j = __float_as_int(p.w);
        const float dx = p.x - pi.x;
        const float dy = p.y - pi.y;
        const float dz = p.z - pi.z;
        const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        if (j != i && r2 < r_list_sq_f) ++cnt;
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    cnt += __shfl_down_sync(0xFFFFFFFFu, cnt, off);
  }
  if (lane == 0) d_counts[i] = cnt;
}

template <int kWarpsPerBlk>
__global__ void __launch_bounds__(kWarpsPerBlk * 32) fill_nlist_warp_kernel(
    int32_t nlocal, double ox, double oy, double oz, int32_t ncx, int32_t ncy, int32_t ncz,
    float r_list_sq_f, const void* __restrict__ d_x, int32_t x_is_f32,
    const int32_t* __restrict__ d_atom_cell, const int32_t* __restrict__ d_cell_start,
    const float4* __restrict__ d_cell_x4, const int32_t* __restrict__ d_row_ptr,
    int32_t* __restrict__ d_col_idx) {
  const int lane = threadIdx.x & 31;
  const int warp_in_blk = (kWarpsPerBlk == 1) ? 0 : (threadIdx.x >> 5);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * kWarpsPerBlk + warp_in_blk;
  if (i >= nlocal) return;

  const float3 pi = load_rel_pos_f3(d_x, x_is_f32, i, ox, oy, oz);
  const int32_t cid = d_atom_cell[i];
  const int32_t cx0 = cid % ncx;
  const int32_t tmp = cid / ncx;
  const int32_t cy0 = tmp % ncy;
  const int32_t cz0 = tmp / ncy;

  const int32_t xlo = max(0, cx0 - 1), xhi = min(ncx - 1, cx0 + 1);
  const int32_t ylo = max(0, cy0 - 1), yhi = min(ncy - 1, cy0 + 1);
  const int32_t zlo = max(0, cz0 - 1), zhi = min(ncz - 1, cz0 + 1);

  int32_t write_pos = d_row_ptr[i];
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  for (int32_t cz = zlo; cz <= zhi; ++cz) {
    for (int32_t cy = ylo; cy <= yhi; ++cy) {
      const int32_t base = (cz * ncy + cy) * ncx;
      const int32_t beg = d_cell_start[base + xlo];
      const int32_t end = d_cell_start[base + xhi + 1];
      for (int32_t k0 = beg; k0 < end; k0 += 32) {
        const int32_t k = k0 + lane;
        int32_t j = -1;
        bool hit = false;
        if (k < end) {
          const float4 p = __ldg(d_cell_x4 + k);
          j = __float_as_int(p.w);
          const float dx = p.x - pi.x;
          const float dy = p.y - pi.y;
          const float dz = p.z - pi.z;
          const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
          hit = (j != i && r2 < r_list_sq_f);
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
        if (hit) d_col_idx[write_pos + __popc(mask & lane_mask_lt)] = j;
        write_pos += __popc(mask);
      }
    }
  }
}

}  // namespace

void gqc_kk_pack_reverse_comm_f64(int n, int first, const double* d_f, double* d_buf,
                                  void* cuda_stream) {
  if (n <= 0) return;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  const int blk = (n + 255) / 256;
  pack_reverse_comm_f64_kernel<<<blk, 256, 0, stream>>>(n, first, d_f, d_buf);
}

void gqc_kk_unpack_reverse_comm_f64(int n, const int* d_sendlist, const double* d_buf, double* d_f,
                                    void* cuda_stream) {
  if (n <= 0) return;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  const int blk = (n + 255) / 256;
  unpack_reverse_comm_f64_kernel<<<blk, 256, 0, stream>>>(n, d_sendlist, d_buf, d_f);
}

GqcCellListCsrBuilder::GqcCellListCsrBuilder() = default;

GqcCellListCsrBuilder::~GqcCellListCsrBuilder() {
  if (d_atom_cell_) cudaFree(d_atom_cell_);
  if (d_cell_x4_) cudaFree(d_cell_x4_);
  if (d_cell_counts_) cudaFree(d_cell_counts_);
  if (d_cell_start_) cudaFree(d_cell_start_);
  if (d_cell_write_) cudaFree(d_cell_write_);
  if (d_nlist_cnt_) cudaFree(d_nlist_cnt_);
  if (d_row_ptr_) cudaFree(d_row_ptr_);
  if (d_col_idx_) cudaFree(d_col_idx_);
  if (d_cub_tmp_) cudaFree(d_cub_tmp_);
  if (d_bbox_) cudaFree(d_bbox_);
  if (h_bbox_) cudaFreeHost(h_bbox_);
  if (h_edges_) cudaFreeHost(h_edges_);
}

int32_t GqcCellListCsrBuilder::build(int32_t nlocal, int32_t nall, const void* d_x,
                                     int32_t x_is_f32, double r_list, void* cuda_stream) {
  if (nlocal <= 0 || nall <= 0) {
    total_edges_ = 0;
    return 0;
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

  if (!d_bbox_) {
    if (cudaMalloc(&d_bbox_, 12 * sizeof(float)) != cudaSuccess) {
      d_bbox_ = nullptr;
      return -1;
    }
  }
  if (!h_bbox_) {
    if (cudaHostAlloc(&h_bbox_, 6 * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
      h_bbox_ = nullptr;
      return -1;
    }
  }
  if (!h_edges_) {
    if (cudaHostAlloc(&h_edges_, sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
      h_edges_ = nullptr;
      return -1;
    }
  }
  if (nlocal > cap_nlocal_) {
    if (d_nlist_cnt_) {
      cudaFree(d_nlist_cnt_);
      d_nlist_cnt_ = nullptr;
    }
    if (d_row_ptr_) {
      cudaFree(d_row_ptr_);
      d_row_ptr_ = nullptr;
    }
    cap_nlocal_ = 0;
    const int32_t next_cap = nlocal + nlocal / 4 + 256;
    if (cudaMalloc(&d_nlist_cnt_, static_cast<size_t>(next_cap + 1) * sizeof(int32_t)) !=
            cudaSuccess ||
        cudaMalloc(&d_row_ptr_, static_cast<size_t>(next_cap + 1) * sizeof(int32_t)) !=
            cudaSuccess) {
      return -2;
    }
    cap_nlocal_ = next_cap;
  }
  if (nall > cap_nall_) {
    if (d_atom_cell_) {
      cudaFree(d_atom_cell_);
      d_atom_cell_ = nullptr;
    }
    if (d_cell_x4_) {
      cudaFree(d_cell_x4_);
      d_cell_x4_ = nullptr;
    }
    cap_nall_ = 0;
    const int32_t next_cap = nall + nall / 4 + 256;
    if (cudaMalloc(&d_atom_cell_, static_cast<size_t>(next_cap) * sizeof(int32_t)) !=
            cudaSuccess ||
        cudaMalloc(&d_cell_x4_, static_cast<size_t>(next_cap) * sizeof(float4)) != cudaSuccess) {
      return -3;
    }
    cap_nall_ = next_cap;
  }

  // 1. Tight GPU bounding box of all nall atoms.
  int32_t* d_bbox_i = reinterpret_cast<int32_t*>(d_bbox_ + 6);
  init_bbox_kernel<<<1, 1, 0, stream>>>(d_bbox_i);
  const int blk_bb = std::min(256, (nall + 255) / 256);
  compute_bbox_kernel<<<blk_bb, 256, 0, stream>>>(nall, d_x, x_is_f32, d_bbox_i);
  finalize_bbox_kernel<<<1, 32, 0, stream>>>(d_bbox_i, d_bbox_);
  if (cudaMemcpyAsync(h_bbox_, d_bbox_, 6 * sizeof(float), cudaMemcpyDeviceToHost, stream) !=
          cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    return -4;
  }

  const float rl_f = static_cast<float>(r_list) + 2e-3f;
  const float pad = 1e-2f;
  double origin[3];
  float inv_h[3];
  int32_t nc[3];
  for (int a = 0; a < 3; ++a) {
    origin[a] = static_cast<double>(h_bbox_[a]) - static_cast<double>(pad);
    const float span = std::max(h_bbox_[3 + a] - h_bbox_[a] + 2.0f * pad, rl_f);
    // Cap per-axis cell count to 64 (<=262k cells) to remain safe on sparse/vacuum boxes.
    nc[a] = std::max(1, std::min(64, static_cast<int32_t>(std::floor(span / std::max(rl_f, 1e-3f)))));
    inv_h[a] = static_cast<float>(nc[a]) / span;
  }
  const int32_t ncells = nc[0] * nc[1] * nc[2];

  if (ncells > cap_cells_) {
    if (d_cell_counts_) {
      cudaFree(d_cell_counts_);
      d_cell_counts_ = nullptr;
    }
    if (d_cell_start_) {
      cudaFree(d_cell_start_);
      d_cell_start_ = nullptr;
    }
    if (d_cell_write_) {
      cudaFree(d_cell_write_);
      d_cell_write_ = nullptr;
    }
    cap_cells_ = 0;
    const int32_t next_cap = ncells + 64;
    if (cudaMalloc(&d_cell_counts_, static_cast<size_t>(next_cap + 1) * sizeof(int32_t)) !=
            cudaSuccess ||
        cudaMalloc(&d_cell_start_, static_cast<size_t>(next_cap + 1) * sizeof(int32_t)) !=
            cudaSuccess ||
        cudaMalloc(&d_cell_write_, static_cast<size_t>(next_cap + 1) * sizeof(int32_t)) !=
            cudaSuccess) {
      return -5;
    }
    cap_cells_ = next_cap;
  }

  const int32_t max_scan = std::max(nlocal + 1, ncells + 1);
  size_t need_cub = 0;
  cub::DeviceScan::ExclusiveSum(nullptr, need_cub, static_cast<int32_t*>(nullptr),
                                static_cast<int32_t*>(nullptr), max_scan);
  if (need_cub > cub_tmp_bytes_) {
    if (d_cub_tmp_) {
      cudaFree(d_cub_tmp_);
      d_cub_tmp_ = nullptr;
    }
    cub_tmp_bytes_ = 0;
    const size_t next_bytes = std::max<size_t>(need_cub, 4096);
    if (cudaMalloc(&d_cub_tmp_, next_bytes) != cudaSuccess) return -6;
    cub_tmp_bytes_ = next_bytes;
  }

  // 2. O(N) counting-sort 3D cell list.
  const int blk_all = (nall + 255) / 256;
  auto* cell_x4 = static_cast<float4*>(d_cell_x4_);
  cudaMemsetAsync(d_cell_counts_, 0, static_cast<size_t>(ncells + 1) * sizeof(int32_t), stream);
  count_cells_kernel<<<blk_all, 256, 0, stream>>>(nall, origin[0], origin[1], origin[2], inv_h[0],
                                                  inv_h[1], inv_h[2], nc[0], nc[1], nc[2], d_x,
                                                  x_is_f32, d_atom_cell_, d_cell_counts_);

  size_t tmp_bytes = cub_tmp_bytes_;
  cub::DeviceScan::ExclusiveSum(d_cub_tmp_, tmp_bytes, d_cell_counts_, d_cell_start_, ncells + 1,
                                stream);
  cudaMemcpyAsync(d_cell_write_, d_cell_start_, static_cast<size_t>(ncells) * sizeof(int32_t),
                  cudaMemcpyDeviceToDevice, stream);
  scatter_cells_kernel<<<blk_all, 256, 0, stream>>>(nall, origin[0], origin[1], origin[2], d_x,
                                                    x_is_f32, d_atom_cell_, d_cell_write_, cell_x4);

  // 3. 1-warp-per-atom two-pass CSR neighbor list build.
  const float rl_sq_f = rl_f * rl_f;
  cudaMemsetAsync(d_nlist_cnt_ + nlocal, 0, sizeof(int32_t), stream);
  if (nlocal <= 512) {
    count_nlist_warp_kernel<1><<<nlocal, 32, 0, stream>>>(
        nlocal, origin[0], origin[1], origin[2], nc[0], nc[1], nc[2], rl_sq_f, d_x, x_is_f32,
        d_atom_cell_, d_cell_start_, cell_x4, d_nlist_cnt_);
  } else {
    const int blk_w = (nlocal + 3) / 4;
    count_nlist_warp_kernel<4><<<blk_w, 128, 0, stream>>>(
        nlocal, origin[0], origin[1], origin[2], nc[0], nc[1], nc[2], rl_sq_f, d_x, x_is_f32,
        d_atom_cell_, d_cell_start_, cell_x4, d_nlist_cnt_);
  }

  tmp_bytes = cub_tmp_bytes_;
  if (cub::DeviceScan::ExclusiveSum(d_cub_tmp_, tmp_bytes, d_nlist_cnt_, d_row_ptr_, nlocal + 1,
                                    stream) != cudaSuccess ||
      cudaMemcpyAsync(h_edges_, d_row_ptr_ + nlocal, sizeof(int32_t), cudaMemcpyDeviceToHost,
                      stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    return -7;
  }

  total_edges_ = *h_edges_;
  if (total_edges_ > cap_edges_) {
    if (d_col_idx_) {
      cudaFree(d_col_idx_);
      d_col_idx_ = nullptr;
    }
    cap_edges_ = 0;
    const int32_t next_cap = total_edges_ + total_edges_ / 4 + 1024;
    if (cudaMalloc(&d_col_idx_, static_cast<size_t>(next_cap) * sizeof(int32_t)) != cudaSuccess) {
      return -8;
    }
    cap_edges_ = next_cap;
  }
  if (total_edges_ > 0) {
    if (nlocal <= 512) {
      fill_nlist_warp_kernel<1><<<nlocal, 32, 0, stream>>>(
          nlocal, origin[0], origin[1], origin[2], nc[0], nc[1], nc[2], rl_sq_f, d_x, x_is_f32,
          d_atom_cell_, d_cell_start_, cell_x4, d_row_ptr_, d_col_idx_);
    } else {
      const int blk_w = (nlocal + 3) / 4;
      fill_nlist_warp_kernel<4><<<blk_w, 128, 0, stream>>>(
          nlocal, origin[0], origin[1], origin[2], nc[0], nc[1], nc[2], rl_sq_f, d_x, x_is_f32,
          d_atom_cell_, d_cell_start_, cell_x4, d_row_ptr_, d_col_idx_);
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -9;
}

}  // namespace LAMMPS_NS
