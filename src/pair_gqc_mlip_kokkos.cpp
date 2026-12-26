// SPDX-License-Identifier: MIT
#ifdef LMP_KOKKOS
#include "pair_gqc_mlip_kokkos.h"
#include "pair_gqc_mlip_kokkos_kernels.h"

#include "atom.h"
#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "kokkos.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <string>
#include <type_traits>

using namespace LAMMPS_NS;

namespace {

template <class ExecSpace>
void* get_cuda_stream(const ExecSpace& space) {
#if defined(KOKKOS_ENABLE_CUDA)
  if constexpr (std::is_same<ExecSpace, Kokkos::Cuda>::value) {
    return static_cast<void*>(space.cuda_stream());
  }
#endif
  (void)space;
  return nullptr;
}

}  // namespace

template <class DeviceType>
PairGQCMLIPKokkos<DeviceType>::PairGQCMLIPKokkos(LAMMPS* lmp)
    : PairGQCMLIP(lmp) {
  respa_enable = 0;
  kokkosable = 1;
  atomKK = reinterpret_cast<AtomKokkos*>(atom);
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  // Manage Kokkos sync/modified explicitly in compute() for zero spurious transfers.
  datamask_read = EMPTY_MASK;
  datamask_modify = EMPTY_MASK;
  comm_reverse = 3;
  comm_reverse_off = 3;
}

template <class DeviceType>
PairGQCMLIPKokkos<DeviceType>::~PairGQCMLIPKokkos() = default;

template <class DeviceType>
void PairGQCMLIPKokkos<DeviceType>::init_style() {
  if constexpr (std::is_same<DeviceType, LMPHostType>::value) {
    error->all(FLERR, "pair_style gqc/mlip/kk requires the Kokkos CUDA device backend (-k on g 1 -sf kk)");
  }

  if (use_cell_list_) {
    // Request an occasional Kokkos device neighbor list so NeighborKokkos keeps
    // device_flag=1 (GPU xhold + GPU check_distance + GPU comm->borders) while
    // skipping the expensive perpetual NeighFullBinKokkos 2D list rebuild.
    auto* req = neighbor->add_request(this, NeighConst::REQ_FULL | NeighConst::REQ_OCCASIONAL);
    req->set_kokkos_host(false);
    req->set_kokkos_device(true);
    if (!cell_list_builder_) {
      cell_list_builder_ = std::make_unique<GqcCellListCsrBuilder>();
    }
    cell_list_valid_ = false;
  } else {
    PairGQCMLIP::init_style();
    auto* req = neighbor->find_request(this);
    if (req) {
      req->set_kokkos_host(std::is_same<DeviceType, LMPHostType>::value &&
                           !std::is_same<DeviceType, LMPDeviceType>::value);
      req->set_kokkos_device(std::is_same<DeviceType, LMPDeviceType>::value);
    }
  }

  multi_rank_ = (comm->nprocs > 1);
  if (!multi_rank_ && atom->map_style != Atom::MAP_ARRAY) {
    error->all(FLERR,
               "pair_style gqc/mlip/kk on single rank requires `atom_modify map array` (or `map yes`) "
               "to fold periodic ghost forces onto local owners under Kokkos newton off.");
  }

  // Upload 1-based LAMMPS atom type -> model type remap table once.
  d_type_remap_ = typename AT::t_int_1d("gqc/mlip:type_remap", lmp_type_to_model_.size());
  auto h_map = Kokkos::create_mirror_view(d_type_remap_);
  for (size_t i = 0; i < lmp_type_to_model_.size(); ++i) {
    h_map(i) = lmp_type_to_model_[i];
  }
  Kokkos::deep_copy(d_type_remap_, h_map);
}

template <class DeviceType>
int PairGQCMLIPKokkos<DeviceType>::pack_reverse_comm(int n, int first, double* buf) {
  atomKK->sync(Host, F_MASK);
  double** f = atom->f;
  int m = 0;
  for (int i = first; i < first + n; ++i) {
    buf[m++] = f[i][0];
    buf[m++] = f[i][1];
    buf[m++] = f[i][2];
  }
  return m;
}

template <class DeviceType>
void PairGQCMLIPKokkos<DeviceType>::unpack_reverse_comm(int n, int* list_idx, double* buf) {
  atomKK->sync(Host, F_MASK);
  double** f = atom->f;
  int m = 0;
  for (int i = 0; i < n; ++i) {
    const int j = list_idx[i];
    f[j][0] += buf[m++];
    f[j][1] += buf[m++];
    f[j][2] += buf[m++];
  }
  atomKK->modified(Host, F_MASK);
}

template <class DeviceType>
int PairGQCMLIPKokkos<DeviceType>::pack_reverse_comm_kokkos(int n, int first,
                                                            DAT::tdual_xfloat_1d& buf) {
  if constexpr (std::is_same<DeviceType, LMPDeviceType>::value) {
    atomKK->sync(execution_space, F_MASK);
    auto f = atomKK->k_f.template view<DeviceType>();
    auto v_buf = buf.template view<DeviceType>();
    void* cuda_stream = get_cuda_stream(typename DeviceType::execution_space());
    gqc_kk_pack_reverse_comm_f64(n, first, f.data(), v_buf.data(), cuda_stream);
    buf.template modify<DeviceType>();
    return n * 3;
  } else {
    buf.template sync<LMPHostType>();
    const int m = pack_reverse_comm(n, first, buf.h_view.data());
    buf.template modify<LMPHostType>();
    return m;
  }
}

template <class DeviceType>
void PairGQCMLIPKokkos<DeviceType>::unpack_reverse_comm_kokkos(int n,
                                                               DAT::tdual_int_1d k_sendlist,
                                                               DAT::tdual_xfloat_1d& buf) {
  if constexpr (std::is_same<DeviceType, LMPDeviceType>::value) {
    atomKK->sync(execution_space, F_MASK);
    k_sendlist.template sync<DeviceType>();
    buf.template sync<DeviceType>();
    auto f = atomKK->k_f.template view<DeviceType>();
    auto d_sendlist = k_sendlist.template view<DeviceType>();
    auto v_buf = buf.template view<DeviceType>();
    void* cuda_stream = get_cuda_stream(typename DeviceType::execution_space());
    gqc_kk_unpack_reverse_comm_f64(n, d_sendlist.data(), v_buf.data(), f.data(), cuda_stream);
    atomKK->modified(execution_space, F_MASK);
  } else {
    k_sendlist.template sync<LMPHostType>();
    buf.template sync<LMPHostType>();
    unpack_reverse_comm(n, k_sendlist.h_view.data(), buf.h_view.data());
  }
}

template <class DeviceType>
void PairGQCMLIPKokkos<DeviceType>::compute(int eflag, int vflag) {
  ev_init(eflag, vflag);
  if (vflag_atom || cvflag_atom) {
    error->all(FLERR, "pair_style gqc/mlip/kk does not support per-atom virial or centroid stress");
  }
  if (eflag_atom && !(model_info_->capabilities & GQC_MLIP_CUDA_CAP_ATOM_ENERGY)) {
    error->all(FLERR, "pair_style gqc/mlip/kk: compiled model does not export per-atom energy");
  }

  const int nlocal = atom->nlocal;
  const int nall = atom->nlocal + atom->nghost;
  double etotal = 0.0;
  double vir6[6] = {};

  if (nlocal > 0) {
    atomKK->sync(execution_space, X_MASK | TYPE_MASK | F_MASK | TAG_MASK);
    auto x = atomKK->k_x.template view<DeviceType>();
    auto f = atomKK->k_f.template view<DeviceType>();
    auto type = atomKK->k_type.template view<DeviceType>();
    auto tag = atomKK->k_tag.template view<DeviceType>();

    static_assert(
        std::is_same<typename decltype(x)::array_layout, Kokkos::LayoutRight>::value,
        "PairGQCMLIPKokkos requires LayoutRight for atom coordinates (k_x)");
    static_assert(
        std::is_same<typename decltype(f)::array_layout, Kokkos::LayoutRight>::value,
        "PairGQCMLIPKokkos requires LayoutRight for atom forces (k_f)");
    static_assert(
        std::is_same<typename decltype(x)::non_const_value_type, double>::value ||
            std::is_same<typename decltype(x)::non_const_value_type, float>::value,
        "PairGQCMLIPKokkos requires double or float coordinate storage");
    static_assert(
        std::is_same<typename decltype(f)::non_const_value_type, double>::value,
        "PairGQCMLIPKokkos requires double force storage");

    const int32_t* d_map_ptr = nullptr;
    const void* d_tag_ptr = nullptr;
    int32_t map_tag_max = 0;
    if (!multi_rank_ && atom->map_style == Atom::MAP_ARRAY) {
      atomKK->k_map_array.sync_device();
      auto map_arr = atomKK->k_map_array.template view<DeviceType>();
      d_map_ptr = map_arr.data();
      d_tag_ptr = static_cast<const void*>(tag.data());
      map_tag_max = static_cast<int32_t>(map_arr.extent(0)) - 1;
    }

    double* d_eatom_ptr = nullptr;
    if (eflag_atom) {
      if (static_cast<int>(d_atom_energy_.extent(0)) < nlocal) {
        d_atom_energy_ = Kokkos::View<double*, DeviceType>("gqc/mlip:eatom", nlocal);
      }
      d_eatom_ptr = d_atom_energy_.data();
    }

    void* cuda_stream = get_cuda_stream(typename DeviceType::execution_space());
    constexpr int32_t x_is_f32 =
        std::is_same<typename decltype(x)::non_const_value_type, float>::value ? 1 : 0;

    gqc_mlip_cuda_nlist_view_t nv{};
    nv.nlocal = nlocal;
    nv.nall = nall;

    if (use_cell_list_) {
      // Prefer one-shot GQC runtime CELL_AUTO (d_x -> 32-bucket radial CSR directly inside .so)
      // when advertised by the model ABI, falling back to local GqcCellListCsrBuilder otherwise.
#ifdef GQC_MLIP_CUDA_CAP_CELL_AUTO
      constexpr uint32_t kCapCellAuto = GQC_MLIP_CUDA_CAP_CELL_AUTO;
#else
      constexpr uint32_t kCapCellAuto = 1u << 6;
#endif
#ifdef GQC_MLIP_NLIST_LAYOUT_CELL_AUTO
      constexpr int32_t kLayoutCellAuto = GQC_MLIP_NLIST_LAYOUT_CELL_AUTO;
#else
      constexpr int32_t kLayoutCellAuto = 3;
#endif
      if ((model_info_->capabilities & kCapCellAuto) != 0u) {
        nv.inum = nlocal;
        nv.d_ilist = nullptr;
        nv.d_numneigh = nullptr;
        nv.d_neighbors = nullptr;
        nv.d_row_ptr = nullptr;
        const double skin_ang = neighbor->skin * coord_to_angstrom_;
        nv.neigh_stride = static_cast<int32_t>(std::llround(skin_ang > 0.0 ? skin_ang * 1000.0 : 0.0));
        nv.neigh_layout = kLayoutCellAuto;
        nv.neigh_mask = 0;
      } else {
        if (neighbor->ago == 0 || !cell_list_valid_ || cell_list_nlocal_ != nlocal ||
            cell_list_nall_ != nall) {
          const double r_list = rcut_lmp_ + neighbor->skin;
          const int32_t brc =
              cell_list_builder_->build(nlocal, nall, x.data(), x_is_f32, r_list, cuda_stream);
          if (brc != 0) {
            error->one(FLERR, "pair_style gqc/mlip/kk GPU cell-list CSR build failed");
          }
          cell_list_valid_ = true;
          cell_list_nlocal_ = nlocal;
          cell_list_nall_ = nall;
        }
        nv.inum = nlocal;
        nv.d_ilist = nullptr;
        nv.d_numneigh = nullptr;
        nv.d_neighbors = cell_list_builder_->d_col_idx();
        nv.d_row_ptr = cell_list_builder_->d_row_ptr();
        nv.neigh_stride = cell_list_builder_->total_edges();
        nv.neigh_layout = GQC_MLIP_NLIST_LAYOUT_CSR;
        nv.neigh_mask = 0;
      }
    } else {
      auto* k_list = static_cast<NeighListKokkos<DeviceType>*>(list);
      constexpr bool is_layout_left =
          std::is_same<typename decltype(k_list->d_neighbors)::array_layout,
                       Kokkos::LayoutLeft>::value;
      const int32_t neigh_stride = is_layout_left
                                       ? static_cast<int32_t>(k_list->d_neighbors.stride(1))
                                       : static_cast<int32_t>(k_list->d_neighbors.stride(0));
      nv.inum = k_list->inum;
      nv.d_ilist = k_list->d_ilist.data();
      nv.d_numneigh = k_list->d_numneigh.data();
      nv.d_neighbors = k_list->d_neighbors.data();
      nv.d_row_ptr = nullptr;
      nv.neigh_stride = neigh_stride;
      nv.neigh_layout =
          is_layout_left ? GQC_MLIP_NLIST_LAYOUT_COL_MAJOR : GQC_MLIP_NLIST_LAYOUT_ROW_MAJOR;
      nv.neigh_mask = NEIGHMASK;
    }

    nv.d_x = x.data();
    nv.x_is_f32 = x_is_f32;
    nv.d_type = type.data();
    nv.d_type_remap = d_type_remap_.data();
    nv.type_remap_len = static_cast<int32_t>(lmp_type_to_model_.size());
    nv.d_tag = d_tag_ptr;
    nv.d_map_array = d_map_ptr;
    nv.tag_size = static_cast<int32_t>(sizeof(tagint));
    nv.map_tag_max = map_tag_max;
    nv.coord_to_angstrom = coord_to_angstrom_;
    nv.energy_from_ev = energy_from_ev_;
    nv.force_from_ev_ang = force_from_ev_ang_;
    nv.virial_from_ev = virial_from_ev_;
    nv.ago = neighbor->ago;
    nv.compute_energy = (eflag_global || eflag_atom) ? 1 : 0;
    nv.compute_virial = vflag_global ? 1 : 0;
    nv.newton_pair = force->newton_pair;

    const int32_t rc = eval_device_fn_(
        model_handle_,
        &nv,
        f.data(),
        d_eatom_ptr,
        eflag_global ? &etotal : nullptr,
        vflag_global ? vir6 : nullptr,
        cuda_stream);
    if (rc != 0) {
      const char* diag = last_error_fn_ ? last_error_fn_(model_handle_) : "unknown error";
      error->one(FLERR, (std::string("pair_style gqc/mlip/kk eval_device failed: ") + (diag ? diag : "")).c_str());
    }

    atomKK->modified(execution_space, F_MASK);
    if (eflag_atom && eatom != nullptr) {
      cudaMemcpyAsync(eatom, d_atom_energy_.data(), static_cast<size_t>(nlocal) * sizeof(double),
                      cudaMemcpyDeviceToHost, reinterpret_cast<cudaStream_t>(cuda_stream));
      cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(cuda_stream));
    }
  }

  // On multi-rank runs with `newton off`, LAMMPS skips automatic reverse_comm after pair->compute;
  // invoke reverse_comm collectively across all ranks (including nlocal == 0). Under `newton on`,
  // VerletKokkos performs reverse_comm automatically once, so do not double-count ghost forces.
  if (multi_rank_ && !force->newton_pair) {
    comm->reverse_comm(this);
  }
  if (nlocal > 0) {
    if (eflag_global) {
      eng_vdwl += etotal;
    }
    if (vflag_global) {
      for (int i = 0; i < 6; ++i) virial[i] += vir6[i];
    }
  }
}

namespace LAMMPS_NS {
template class PairGQCMLIPKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class PairGQCMLIPKokkos<LMPHostType>;
#endif
}  // namespace LAMMPS_NS
#endif  // LMP_KOKKOS
