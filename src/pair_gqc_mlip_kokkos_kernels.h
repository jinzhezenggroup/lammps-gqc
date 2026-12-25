// SPDX-License-Identifier: MIT
// Native CUDA kernels for PairGQCMLIPKokkos:
//   1. GPU-resident reverse_comm pack/unpack (eliminates Host F_MASK syncs on multi-rank runs)
//   2. O(N) GPU Cell-List CSR neighbor builder (bypasses Kokkos BinSort/full-bin rebuilds)

#ifndef LMP_PAIR_GQC_MLIP_KOKKOS_KERNELS_H
#define LMP_PAIR_GQC_MLIP_KOKKOS_KERNELS_H

#include <cstdint>

namespace LAMMPS_NS {

// Pack ghost forces f[first .. first+n)[0..2] into contiguous device comm buffer [3*n].
void gqc_kk_pack_reverse_comm_f64(int n, int first, const double* d_f, double* d_buf,
                                  void* cuda_stream);

// Atomically accumulate device comm buffer [3*n] onto local forces f[sendlist[i]][0..2].
void gqc_kk_unpack_reverse_comm_f64(int n, const int* d_sendlist, const double* d_buf, double* d_f,
                                    void* cuda_stream);

// Reusable GPU-resident 3D cell-list CSR neighbor builder for arbitrary LAMMPS geometries
// (orthogonal, triclinic, NPT, non-periodic, and multi-rank MPI domains).
class GqcCellListCsrBuilder {
 public:
  GqcCellListCsrBuilder();
  ~GqcCellListCsrBuilder();

  GqcCellListCsrBuilder(const GqcCellListCsrBuilder&) = delete;
  GqcCellListCsrBuilder& operator=(const GqcCellListCsrBuilder&) = delete;

  // Build CSR neighbor list for local atoms [0..nlocal) against all atoms [0..nall) within r_list.
  // Returns 0 on success, non-zero on CUDA allocation/execution failure.
  int32_t build(int32_t nlocal, int32_t nall, const void* d_x, int32_t x_is_f32, double r_list,
                void* cuda_stream);

  const int32_t* d_row_ptr() const { return d_row_ptr_; }
  const int32_t* d_col_idx() const { return d_col_idx_; }
  int32_t total_edges() const { return total_edges_; }

 private:
  int32_t cap_nlocal_ = 0;
  int32_t cap_nall_ = 0;
  int32_t cap_cells_ = 0;
  int32_t cap_edges_ = 0;
  int32_t total_edges_ = 0;

  int32_t* d_atom_cell_ = nullptr;
  void* d_cell_x4_ = nullptr;  // float4*
  int32_t* d_cell_counts_ = nullptr;
  int32_t* d_cell_start_ = nullptr;
  int32_t* d_cell_write_ = nullptr;
  int32_t* d_nlist_cnt_ = nullptr;
  int32_t* d_row_ptr_ = nullptr;
  int32_t* d_col_idx_ = nullptr;
  void* d_cub_tmp_ = nullptr;
  size_t cub_tmp_bytes_ = 0;

  // Device + pinned host staging for bounding box [6] and scalar total_edges [1].
  float* d_bbox_ = nullptr;
  float* h_bbox_ = nullptr;
  int32_t* h_edges_ = nullptr;
};

}  // namespace LAMMPS_NS

#endif  // LMP_PAIR_GQC_MLIP_KOKKOS_KERNELS_H
