// SPDX-License-Identifier: MIT
#include "pair_gqc_mlip.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"

#include <dlfcn.h>

#include <cstring>
#include <string>
#include <vector>

using namespace LAMMPS_NS;

namespace {
// CODATA 2018 eV -> kcal/mol conversion (matching LAMMPS / DeePMD-kit)
constexpr double kEvToKcalMol = 23.06054783061903;
}  // namespace

PairGQCMLIP::PairGQCMLIP(LAMMPS* lmp) : Pair(lmp) {
  single_enable = 0;
  restartinfo = 0;
  one_coeff = 1;
  manybody_flag = 1;
  no_virial_fdotr_compute = 1;
  centroidstressflag = CENTROID_NOTAVAIL;
  comm_reverse = 3;
  comm_reverse_off = 3;
}

PairGQCMLIP::~PairGQCMLIP() {
  unload_model();
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

void PairGQCMLIP::unload_model() {
  if (model_handle_ && destroy_fn_) {
    destroy_fn_(model_handle_);
    model_handle_ = nullptr;
  }
  if (dl_handle_) {
    dlclose(dl_handle_);
    dl_handle_ = nullptr;
  }
  get_info_fn_ = nullptr;
  create_fn_ = nullptr;
  destroy_fn_ = nullptr;
  eval_device_fn_ = nullptr;
  eval_host_fn_ = nullptr;
  last_error_fn_ = nullptr;
  model_info_ = nullptr;
}

void PairGQCMLIP::allocate() {
  allocated = 1;
  const int n = atom->ntypes;
  memory->create(setflag, n + 1, n + 1, "pair:setflag");
  memory->create(cutsq, n + 1, n + 1, "pair:cutsq");
  for (int i = 1; i <= n; ++i) {
    for (int j = i; j <= n; ++j) {
      setflag[i][j] = 0;
      cutsq[i][j] = 0.0;
    }
  }
  lmp_type_to_model_.assign(static_cast<size_t>(n + 1), -1);
}

void PairGQCMLIP::settings(int narg, char** arg) {
  if (narg < 1) {
    error->all(FLERR,
               "Illegal pair_style gqc/mlip command: expected <model.so> [model.weights.bin] "
               "[cell_list on|off]");
  }
  unload_model();

  model_so_path_ = arg[0];
  weights_path_.clear();
  use_cell_list_ = false;

  int iarg = 1;
  if (iarg < narg && std::strcmp(arg[iarg], "cell_list") != 0) {
    weights_path_ = arg[iarg++];
  }
  while (iarg < narg) {
    if (std::strcmp(arg[iarg], "cell_list") == 0) {
      if (iarg + 1 >= narg) {
        error->all(FLERR, "Illegal pair_style gqc/mlip command: cell_list expects on|off");
      }
      if (std::strcmp(arg[iarg + 1], "on") == 0 || std::strcmp(arg[iarg + 1], "yes") == 0) {
        use_cell_list_ = true;
      } else if (std::strcmp(arg[iarg + 1], "off") == 0 || std::strcmp(arg[iarg + 1], "no") == 0) {
        use_cell_list_ = false;
      } else {
        error->all(FLERR, "Illegal pair_style gqc/mlip command: cell_list expects on|off");
      }
      iarg += 2;
    } else {
      error->all(FLERR,
                 "Illegal pair_style gqc/mlip command: expected <model.so> [model.weights.bin] "
                 "[cell_list on|off]");
    }
  }

  // Resolve unit conversion factors (GenerativeQC MLIP C ABI uses eV and Angstrom).
  const std::string unit_style(update->unit_style ? update->unit_style : "metal");
  if (unit_style == "metal") {
    coord_to_angstrom_ = 1.0;
    energy_from_ev_ = 1.0;
    force_from_ev_ang_ = 1.0;
    virial_from_ev_ = 1.0;
  } else if (unit_style == "real") {
    coord_to_angstrom_ = 1.0;
    energy_from_ev_ = kEvToKcalMol;
    force_from_ev_ang_ = kEvToKcalMol;
    virial_from_ev_ = kEvToKcalMol;
  } else {
    error->all(FLERR, ("pair_style gqc/mlip supports units metal or real, got: " + unit_style).c_str());
  }

  dl_handle_ = dlopen(model_so_path_.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!dl_handle_) {
    error->all(FLERR, (std::string("pair_style gqc/mlip failed to dlopen ") + model_so_path_ +
                       ": " + (dlerror() ? dlerror() : "unknown error")).c_str());
  }

  get_info_fn_ = reinterpret_cast<gqc_mlip_cuda_get_info_fn>(dlsym(dl_handle_, "gqc_mlip_cuda_get_info"));
  create_fn_ = reinterpret_cast<gqc_mlip_cuda_create_fn>(dlsym(dl_handle_, "gqc_mlip_cuda_create"));
  destroy_fn_ = reinterpret_cast<gqc_mlip_cuda_destroy_fn>(dlsym(dl_handle_, "gqc_mlip_cuda_destroy"));
  eval_device_fn_ = reinterpret_cast<gqc_mlip_cuda_eval_device_fn>(dlsym(dl_handle_, "gqc_mlip_cuda_eval_device"));
  eval_host_fn_ = reinterpret_cast<gqc_mlip_cuda_eval_host_fn>(dlsym(dl_handle_, "gqc_mlip_cuda_eval_host"));
  last_error_fn_ = reinterpret_cast<gqc_mlip_cuda_last_error_fn>(dlsym(dl_handle_, "gqc_mlip_cuda_last_error"));
  if (!get_info_fn_ || !create_fn_ || !destroy_fn_ || !eval_device_fn_ || !eval_host_fn_) {
    error->all(FLERR, "pair_style gqc/mlip: model .so is missing required gqc_mlip_cuda_* ABI symbols");
  }

  model_info_ = get_info_fn_();
  if (!model_info_ || model_info_->abi_version != GQC_MLIP_CUDA_ABI_VERSION) {
    error->all(FLERR, "pair_style gqc/mlip: incompatible GenerativeQC MLIP CUDA ABI version");
  }

  const char* wpath = weights_path_.empty() ? nullptr : weights_path_.c_str();
  const int32_t rc = create_fn_(wpath, &model_handle_);
  if (rc != 0 || !model_handle_) {
    const char* diag = last_error_fn_ ? last_error_fn_(nullptr) : "unknown error";
    error->all(FLERR, (std::string("pair_style gqc/mlip failed to load model: ") + (diag ? diag : "")).c_str());
  }

  rcut_lmp_ = model_info_->rcut_angstrom / coord_to_angstrom_;
}

void PairGQCMLIP::coeff(int narg, char** arg) {
  if (!allocated) allocate();
  if (!model_info_) {
    error->all(FLERR, "pair_coeff called before pair_style gqc/mlip");
  }
  const int ntypes = atom->ntypes;
  if (narg != 2 && narg != 2 + ntypes) {
    error->all(FLERR, "pair_coeff for gqc/mlip expects '* *' or '* * <elem1> ... <elemN>'");
  }
  if (std::strcmp(arg[0], "*") != 0 || std::strcmp(arg[1], "*") != 0) {
    error->all(FLERR, "pair_coeff for gqc/mlip requires '* *'");
  }

  lmp_type_to_model_.assign(static_cast<size_t>(ntypes + 1), -1);
  if (narg == 2) {
    if (ntypes > model_info_->n_types) {
      error->all(FLERR, "pair_style gqc/mlip: ntypes exceeds model type table; specify elements in pair_coeff");
    }
    for (int t = 1; t <= ntypes; ++t) {
      lmp_type_to_model_[t] = t - 1;
    }
  } else {
    for (int t = 1; t <= ntypes; ++t) {
      const std::string sym(arg[1 + t]);
      if (sym == "NULL") {
        error->all(FLERR, "pair_style gqc/mlip does not support NULL species mappings");
      }
      int found = -1;
      for (int a = 0; a < model_info_->n_types; ++a) {
        if (sym == model_info_->type_names[a]) {
          found = a;
          break;
        }
      }
      if (found < 0) {
        error->all(FLERR, ("pair_style gqc/mlip: element '" + sym +
                           "' is not supported by this compiled model").c_str());
      }
      lmp_type_to_model_[t] = found;
    }
  }

  for (int i = 1; i <= ntypes; ++i) {
    for (int j = i; j <= ntypes; ++j) {
      setflag[i][j] = 1;
      cutsq[i][j] = rcut_lmp_ * rcut_lmp_;
    }
  }
}

void PairGQCMLIP::init_style() {
  neighbor->add_request(this, NeighConst::REQ_FULL);
}

double PairGQCMLIP::init_one(int /*i*/, int /*j*/) {
  return rcut_lmp_;
}

void PairGQCMLIP::compute(int eflag, int vflag) {
  ev_init(eflag, vflag);
  if (vflag_atom || cvflag_atom) {
    error->all(FLERR, "pair_style gqc/mlip does not support per-atom virial or centroid stress");
  }
  if (eflag_atom && !(model_info_->capabilities & GQC_MLIP_CUDA_CAP_ATOM_ENERGY)) {
    error->all(FLERR, "pair_style gqc/mlip: compiled model does not export per-atom energy");
  }

  const int nlocal = atom->nlocal;
  const int nall = atom->nlocal + atom->nghost;
  double etotal = 0.0;
  double vir6[6] = {};

  if (nlocal > 0) {
    // Map 1-based LAMMPS atom types -> 0-based model type indices.
    std::vector<int32_t> mapped_types(static_cast<size_t>(nall), 0);
    const int* raw_type = atom->type;
    const int ntypes = atom->ntypes;
    for (int i = 0; i < nall; ++i) {
      const int t = raw_type[i];
      const int32_t m = (t >= 1 && t <= ntypes) ? lmp_type_to_model_[t] : -1;
      mapped_types[static_cast<size_t>(i)] = (m >= 0) ? m : 0;
    }

    gqc_mlip_cuda_host_view_t hv{};
    hv.nlocal = nlocal;
    hv.nall = nall;
    hv.inum = list->inum;
    hv.ilist = list->ilist;
    hv.numneigh = list->numneigh;
    hv.firstneigh = list->firstneigh;
    hv.neigh_mask = NEIGHMASK;
    hv.x = &atom->x[0][0];
    hv.type = mapped_types.data();
    hv.ghost_owner = nullptr;
    hv.coord_to_angstrom = coord_to_angstrom_;
    hv.energy_from_ev = energy_from_ev_;
    hv.force_from_ev_ang = force_from_ev_ang_;
    hv.virial_from_ev = virial_from_ev_;
    hv.compute_energy = (eflag_global || eflag_atom) ? 1 : 0;
    hv.compute_virial = vflag_global ? 1 : 0;
    hv.newton_pair = force->newton_pair;

    const int32_t rc = eval_host_fn_(
        model_handle_, &hv, &atom->f[0][0], eflag_atom ? eatom : nullptr, &etotal, vir6);
    if (rc != 0) {
      const char* diag = last_error_fn_ ? last_error_fn_(model_handle_) : "unknown error";
      error->one(FLERR, (std::string("pair_style gqc/mlip eval_host failed: ") + (diag ? diag : "")).c_str());
    }
  }

  // Under `newton off`, LAMMPS skips automatic reverse communication after pair->compute;
  // fold ghost source forces back onto their owning atoms collectively across all ranks
  // (including ranks with nlocal == 0 to avoid MPI deadlock).
  if (!force->newton_pair) {
    comm->reverse_comm(this);
  }

  if (nlocal > 0) {
    if (eflag_global) eng_vdwl += etotal;
    if (vflag_global) {
      for (int i = 0; i < 6; ++i) virial[i] += vir6[i];
    }
  }
}

int PairGQCMLIP::pack_reverse_comm(int n, int first, double* buf) {
  double** f = atom->f;
  int m = 0;
  for (int i = first; i < first + n; ++i) {
    buf[m++] = f[i][0];
    buf[m++] = f[i][1];
    buf[m++] = f[i][2];
  }
  return m;
}

void PairGQCMLIP::unpack_reverse_comm(int n, int* list_idx, double* buf) {
  double** f = atom->f;
  int m = 0;
  for (int i = 0; i < n; ++i) {
    const int j = list_idx[i];
    f[j][0] += buf[m++];
    f[j][1] += buf[m++];
    f[j][2] += buf[m++];
  }
}
