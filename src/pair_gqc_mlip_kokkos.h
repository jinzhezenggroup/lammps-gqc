// SPDX-License-Identifier: MIT
// LAMMPS pair_style gqc/mlip/kk — Kokkos GPU-resident GenerativeQC MLIP pair style.

#ifndef LMP_PAIR_GQC_MLIP_KOKKOS_H
#define LMP_PAIR_GQC_MLIP_KOKKOS_H

#ifdef LMP_KOKKOS

#include "kokkos_type.h"
#include "pair_gqc_mlip.h"

namespace LAMMPS_NS {

template <class DeviceType>
class PairGQCMLIPKokkos : public PairGQCMLIP {
 public:
  using device_type = DeviceType;
  using AT = ArrayTypes<DeviceType>;

  PairGQCMLIPKokkos(class LAMMPS* lmp);
  ~PairGQCMLIPKokkos() override;

  void init_style() override;
  void compute(int eflag, int vflag) override;
  int pack_reverse_comm(int n, int first, double* buf) override;
  void unpack_reverse_comm(int n, int* list_idx, double* buf) override;

 private:
  typename AT::t_int_1d d_type_remap_;
  Kokkos::View<double*, DeviceType> d_atom_energy_;
  bool multi_rank_ = false;
};

}  // namespace LAMMPS_NS

#endif  // LMP_KOKKOS
#endif  // LMP_PAIR_GQC_MLIP_KOKKOS_H
