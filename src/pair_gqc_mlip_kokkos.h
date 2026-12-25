// SPDX-License-Identifier: MIT
// LAMMPS pair_style gqc/mlip/kk — Kokkos GPU-resident GenerativeQC MLIP pair style.

#ifndef LMP_PAIR_GQC_MLIP_KOKKOS_H
#define LMP_PAIR_GQC_MLIP_KOKKOS_H

#ifdef LMP_KOKKOS

#include "kokkos_base.h"
#include "kokkos_type.h"
#include "pair_gqc_mlip.h"

#include <memory>

namespace LAMMPS_NS {

class GqcCellListCsrBuilder;

template <class DeviceType>
class PairGQCMLIPKokkos : public PairGQCMLIP, public KokkosBase {
 public:
  using device_type = DeviceType;
  using AT = ArrayTypes<DeviceType>;

  PairGQCMLIPKokkos(class LAMMPS* lmp);
  ~PairGQCMLIPKokkos() override;

  void init_style() override;
  void compute(int eflag, int vflag) override;
  int pack_reverse_comm(int n, int first, double* buf) override;
  void unpack_reverse_comm(int n, int* list_idx, double* buf) override;

  // GPU-resident reverse comm overrides invoked directly by CommKokkos (zero Host F_MASK sync).
  int pack_reverse_comm_kokkos(int n, int first, DAT::tdual_xfloat_1d& buf) override;
  void unpack_reverse_comm_kokkos(int n, DAT::tdual_int_1d k_sendlist,
                                  DAT::tdual_xfloat_1d& buf) override;

 private:
  typename AT::t_int_1d d_type_remap_;
  Kokkos::View<double*, DeviceType> d_atom_energy_;
  bool multi_rank_ = false;

  // Optional direct GPU Cell-List CSR builder (active when `cell_list on` is set).
  std::unique_ptr<GqcCellListCsrBuilder> cell_list_builder_;
  bool cell_list_valid_ = false;
  int cell_list_nlocal_ = 0;
  int cell_list_nall_ = 0;
};

}  // namespace LAMMPS_NS

#endif  // LMP_KOKKOS
#endif  // LMP_PAIR_GQC_MLIP_KOKKOS_H
