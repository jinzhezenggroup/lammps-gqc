// SPDX-License-Identifier: MIT
// LAMMPS pair_style gqc/mlip — model-agnostic zero-LibTorch GenerativeQC MLIP pair style.
// Consumes GenerativeQC's public <generativeqc/c_api/mlip_cuda.h> C ABI via dlopen.

#ifndef LMP_PAIR_GQC_MLIP_H
#define LMP_PAIR_GQC_MLIP_H

#include <generativeqc/c_api/mlip_cuda.h>
#include "pair.h"

#include <string>
#include <vector>

namespace LAMMPS_NS {

class PairGQCMLIP : public Pair {
 public:
  PairGQCMLIP(class LAMMPS* lmp);
  ~PairGQCMLIP() override;

  void compute(int eflag, int vflag) override;
  void settings(int narg, char** arg) override;
  void coeff(int narg, char** arg) override;
  void init_style() override;
  double init_one(int i, int j) override;
  int pack_reverse_comm(int n, int first, double* buf) override;
  void unpack_reverse_comm(int n, int* list_idx, double* buf) override;

 protected:
  void allocate();
  void unload_model();

  std::string model_so_path_;
  std::string weights_path_;

  void* dl_handle_ = nullptr;
  gqc_mlip_cuda_get_info_fn get_info_fn_ = nullptr;
  gqc_mlip_cuda_create_fn create_fn_ = nullptr;
  gqc_mlip_cuda_destroy_fn destroy_fn_ = nullptr;
  gqc_mlip_cuda_eval_device_fn eval_device_fn_ = nullptr;
  gqc_mlip_cuda_eval_host_fn eval_host_fn_ = nullptr;
  gqc_mlip_cuda_last_error_fn last_error_fn_ = nullptr;
  const gqc_mlip_cuda_info_t* model_info_ = nullptr;
  gqc_mlip_cuda_handle_t model_handle_ = nullptr;

  double rcut_lmp_ = 0.0;
  double coord_to_angstrom_ = 1.0;
  double energy_from_ev_ = 1.0;
  double force_from_ev_ang_ = 1.0;
  double virial_from_ev_ = 1.0;

  // 1-based LAMMPS atom type -> model type index [0..n_types-1] or -1 (NULL).
  std::vector<int32_t> lmp_type_to_model_;
  // Optional direct GPU cell-list CSR builder in Kokkos backend (bypasses Kokkos full-bin rebuild).
  bool use_cell_list_ = false;
};

}  // namespace LAMMPS_NS

#endif  // LMP_PAIR_GQC_MLIP_H
