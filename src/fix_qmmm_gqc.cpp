#include "fix_qmmm_gqc.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "gqc_adapter.h"
#include "group.h"
#include "kspace.h"
#include "math_const.h"
#include "memory.h"
#include "modify.h"
#include "pair.h"
#include "pair_hybrid_overlay.h"
#include "pppm_gqc.h"
#include "pppm_tip4p_gqc.h"
#include "qmmm_gqc_ewald.h"
#include "update.h"
#include "utils.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <numeric>
#include <string>

using namespace LAMMPS_NS;
using namespace FixConst;
using namespace MathConst;

namespace {

constexpr double BOHR_TO_ANGSTROM = 0.529177210903;
const char *ELEMENT_SYMBOLS[] = {
    "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",
    "S",  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh",
    "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re",
    "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db",
    "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"};

int atomic_number(const char *symbol)
{
  if (std::strcmp(symbol, "X") == 0 || std::strcmp(symbol, "NULL") == 0) return 0;
  for (int i = 0; i < static_cast<int>(sizeof(ELEMENT_SYMBOLS) / sizeof(const char *)); ++i)
    if (std::strcmp(symbol, ELEMENT_SYMBOLS[i]) == 0) return i + 1;
  return -1;
}

std::string to_lower_copy(std::string s)
{
  for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

}  // namespace

FixQMMMGQC::FixQMMMGQC(LAMMPS *lmp, int narg, char **arg) :
    Fix(lmp, narg, arg), method_name_("pbe"), basis_name_("def2-svp"), aux_basis_name_(),
    df_mode_name_("none"), precision_name_("fp64"), guess_name_("core"), repr_name_("spherical"), backend_name_("cpu"),
    device_id_(0), qm_charge_(0), qm_multiplicity_(1), maxiter_(128), energy_tol_(1.0e-9),
    density_tol_(1.0e-8), df_memory_mb_(0), dispersion_budget_mb_(256), cutoff_(-1.0), periodic_mode_(-1), periodic_active_(false), image_alpha_(-1.0),
    image_kmax_({8, 8, 8}), image_ksqmax_(64), link_auto_enabled_(false), link_use_scale_(false),
    link_distance_(1.09), link_scale_(0.0), link_atomic_number_(1), pair_long_(nullptr),
    pair_coulomb_mm_only_(false), tip4p_qm_group_validated_(false), nqm_(0), pair_mm_energy_(0.0),
    pair_full_energy_(0.0), mm_kspace_energy_(0.0), qm_energy_(0.0), energy_correction_(0.0),
    pppm_gqc_(nullptr), pppm_tip4p_gqc_(nullptr), image_ewald_(new QMMMGQCEwald)
{
  if (!atom->tag_enable) error->all(FLERR, "Fix qmmm/gqc requires atom IDs");
  if (atom->map_style == Atom::MAP_NONE) error->all(FLERR, "Fix qmmm/gqc requires an atom map");

  elements_.assign(atom->ntypes + 1, 0);
  bool have_elements = false;
  bool have_image_alpha = false;

  int iarg = 3;
  while (iarg < narg) {
    if (std::strcmp(arg[iarg], "elements") == 0) {
      if (iarg + atom->ntypes >= narg)
        utils::missing_cmd_args(FLERR, "fix qmmm/gqc elements", error);
      for (int itype = 1; itype <= atom->ntypes; ++itype) {
        elements_[itype] = atomic_number(arg[iarg + itype]);
        if (elements_[itype] < 0)
          error->all(FLERR, "Invalid chemical element {} in fix qmmm/gqc", arg[iarg + itype]);
      }
      have_elements = true;
      iarg += atom->ntypes + 1;
    } else if (std::strcmp(arg[iarg], "method") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc method", error);
      method_name_ = arg[iarg + 1];
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "basis") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc basis", error);
      basis_name_ = arg[iarg + 1];
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "aux") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc aux", error);
      aux_basis_name_ = arg[iarg + 1];
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "df") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc df", error);
      df_mode_name_ = to_lower_copy(arg[iarg + 1]);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "precision") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc precision", error);
      precision_name_ = to_lower_copy(arg[iarg + 1]);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "guess") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc guess", error);
      guess_name_ = to_lower_copy(arg[iarg + 1]);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "df_memory_mb") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc df_memory_mb", error);
      const bigint mb = utils::bnumeric(FLERR, arg[iarg + 1], false, lmp);
      if (mb < 0) error->all(FLERR, "Invalid df_memory_mb {} in fix qmmm/gqc", mb);
      df_memory_mb_ = static_cast<std::uint64_t>(mb);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "dispersion_budget_mb") == 0) {
      if (iarg + 1 >= narg)
        utils::missing_cmd_args(FLERR, "fix qmmm/gqc dispersion_budget_mb", error);
      const bigint mb = utils::bnumeric(FLERR, arg[iarg + 1], false, lmp);
      if (mb <= 0) error->all(FLERR, "Invalid dispersion_budget_mb {} in fix qmmm/gqc", mb);
      dispersion_budget_mb_ = static_cast<std::uint64_t>(mb);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "representation") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc representation", error);
      repr_name_ = to_lower_copy(arg[iarg + 1]);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "backend") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc backend", error);
      backend_name_ = to_lower_copy(arg[iarg + 1]);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "device") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc device", error);
      device_id_ = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "charge") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc charge", error);
      qm_charge_ = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "multiplicity") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc multiplicity", error);
      qm_multiplicity_ = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "uhf") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc uhf", error);
      const int uhf = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      if (uhf < 0) error->all(FLERR, "Invalid uhf {} in fix qmmm/gqc", uhf);
      qm_multiplicity_ = uhf + 1;
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "maxiter") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc maxiter", error);
      maxiter_ = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "etol") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc etol", error);
      energy_tol_ = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "dtol") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc dtol", error);
      density_tol_ = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "cutoff") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc cutoff", error);
      cutoff_ = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "periodic") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc periodic", error);
      const std::string val = to_lower_copy(arg[iarg + 1]);
      if (val == "yes" || val == "true" || val == "1")
        periodic_mode_ = 1;
      else if (val == "no" || val == "false" || val == "0")
        periodic_mode_ = 0;
      else
        error->all(FLERR, "Invalid periodic value {} in fix qmmm/gqc", arg[iarg + 1]);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "ewald_alpha") == 0 ||
               std::strcmp(arg[iarg], "image_alpha") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc ewald_alpha", error);
      image_alpha_ = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      have_image_alpha = true;
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "kmax") == 0 || std::strcmp(arg[iarg], "image_kmax") == 0) {
      if (iarg + 3 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc kmax", error);
      for (int dim = 0; dim < 3; ++dim)
        image_kmax_[dim] = utils::inumeric(FLERR, arg[iarg + 1 + dim], false, lmp);
      iarg += 4;
    } else if (std::strcmp(arg[iarg], "ksqmax") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc ksqmax", error);
      image_ksqmax_ = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "link_auto") == 0) {
      link_auto_enabled_ = true;
      iarg += 1;
    } else if (std::strcmp(arg[iarg], "link") == 0) {
      if (iarg + 2 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc link", error);
      const tagint qm_tag = utils::tnumeric(FLERR, arg[iarg + 1], false, lmp);
      const tagint mm_tag = utils::tnumeric(FLERR, arg[iarg + 2], false, lmp);
      explicit_link_specs_.emplace_back(qm_tag, mm_tag);
      iarg += 3;
    } else if (std::strcmp(arg[iarg], "link_distance") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc link_distance", error);
      link_distance_ = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      link_use_scale_ = false;
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "link_scale") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc link_scale", error);
      link_scale_ = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      link_use_scale_ = true;
      iarg += 2;
    } else if (std::strcmp(arg[iarg], "link_element") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "fix qmmm/gqc link_element", error);
      link_atomic_number_ = atomic_number(arg[iarg + 1]);
      if (link_atomic_number_ <= 0)
        error->all(FLERR, "Invalid link_element {} in fix qmmm/gqc", arg[iarg + 1]);
      iarg += 2;
    } else {
      error->all(FLERR, "Unknown fix qmmm/gqc keyword {}", arg[iarg]);
    }
  }

  if (!have_elements) error->all(FLERR, "Fix qmmm/gqc requires the elements keyword");
  if (qm_multiplicity_ <= 0 || maxiter_ <= 0 || energy_tol_ <= 0.0 || density_tol_ <= 0.0 ||
      device_id_ < 0 || (have_image_alpha && image_alpha_ <= 0.0) || image_ksqmax_ <= 0 ||
      std::any_of(image_kmax_.begin(), image_kmax_.end(), [](int v) { return v < 0; }) ||
      std::all_of(image_kmax_.begin(), image_kmax_.end(), [](int v) { return v == 0; }))
    error->all(FLERR, "Invalid numeric parameter in fix qmmm/gqc");
  if ((!link_use_scale_ && link_distance_ <= 0.0) ||
      (link_use_scale_ && (link_scale_ <= 0.0 || link_scale_ >= 1.0)))
    error->all(FLERR, "Invalid link_distance or link_scale in fix qmmm/gqc");
  if (repr_name_ != "spherical" && repr_name_ != "cartesian")
    error->all(FLERR, "Invalid representation {} in fix qmmm/gqc (use spherical or cartesian)",
               repr_name_);
  if (backend_name_ != "cpu" && backend_name_ != "cuda")
    error->all(FLERR, "Invalid backend {} in fix qmmm/gqc (use cpu or cuda)", backend_name_);
  if (df_mode_name_ != "none" && df_mode_name_ != "cpu" && df_mode_name_ != "cuda" &&
      df_mode_name_ != "auto")
    error->all(FLERR, "Invalid df mode {} in fix qmmm/gqc (use none, cpu, cuda, or auto)",
               df_mode_name_);
  if (precision_name_ != "fp64" && precision_name_ != "auto")
    error->all(FLERR, "Invalid precision {} in fix qmmm/gqc (use fp64 or auto)", precision_name_);
  if (guess_name_ != "core" && guess_name_ != "huckel" && guess_name_ != "minao")
    error->all(FLERR, "Invalid guess {} in fix qmmm/gqc (use core, huckel, or minao)", guess_name_);

  scalar_flag = 1;
  global_freq = 1;
  extscalar = 1;
  energy_global_flag = 1;
  virial_global_flag = 1;
  thermo_energy = thermo_virial = 1;
  centroidstressflag = CENTROID_NOTAVAIL;
  comm_forward = 1;

  pair_mm_virial_.fill(0.0);
  pair_full_virial_.fill(0.0);
  qmqm_kspace_virial_.fill(0.0);
}

FixQMMMGQC::~FixQMMMGQC() = default;

int FixQMMMGQC::setmask()
{
  int mask = 0;
  mask |= PRE_FORCE;
  mask |= POST_FORCE;
  mask |= MIN_PRE_FORCE;
  mask |= MIN_POST_FORCE;
  return mask;
}

FixQMMMGQC::PairCoulombMapping FixQMMMGQC::classify_pair_coulomb_mapping(char *substyle)
{
  auto *hybrid = dynamic_cast<PairHybridOverlay *>(force->pair);
  if (!hybrid) return PairCoulombMapping::FULL;

  std::vector<int> local_qm_type(atom->ntypes + 1, 0);
  std::vector<int> local_mm_type(atom->ntypes + 1, 0);
  for (int i = 0; i < atom->nlocal; ++i) {
    if (atom->mask[i] & groupbit)
      local_qm_type[atom->type[i]] = 1;
    else
      local_mm_type[atom->type[i]] = 1;
  }

  std::vector<int> qm_type(atom->ntypes + 1, 0);
  std::vector<int> mm_type(atom->ntypes + 1, 0);
  MPI_Allreduce(local_qm_type.data(), qm_type.data(), atom->ntypes + 1, MPI_INT, MPI_MAX, world);
  MPI_Allreduce(local_mm_type.data(), mm_type.data(), atom->ntypes + 1, MPI_INT, MPI_MAX, world);

  bool full_mapping = true;
  bool mm_only_mapping = true;
  for (int itype = 1; itype <= atom->ntypes; ++itype) {
    if (qm_type[itype] && mm_type[itype]) mm_only_mapping = false;
    if (!qm_type[itype] && !mm_type[itype]) continue;
    for (int jtype = itype; jtype <= atom->ntypes; ++jtype) {
      if (!qm_type[jtype] && !mm_type[jtype]) continue;
      const bool mapped = hybrid->check_ijtype(itype, jtype, substyle);
      full_mapping &= mapped;
      const bool should_map_mm_only = mm_type[itype] && mm_type[jtype];
      mm_only_mapping &= mapped == should_map_mm_only;
    }
  }

  if (full_mapping) return PairCoulombMapping::FULL;
  const bool coulomb_only_style = std::strcmp(substyle, "coul/long") == 0 ||
      std::strcmp(substyle, "coul/long/omp") == 0 || std::strcmp(substyle, "coul/cut") == 0 ||
      std::strcmp(substyle, "tip4p/long") == 0 || std::strcmp(substyle, "tip4p/long/omp") == 0;
  if (coulomb_only_style && mm_only_mapping) return PairCoulombMapping::MM_ONLY;
  return PairCoulombMapping::INVALID;
}

void FixQMMMGQC::init()
{
  pair_long_ = nullptr;
  pair_coulomb_mm_only_ = false;
  tip4p_qm_group_validated_ = false;
  pppm_gqc_ = nullptr;
  pppm_tip4p_gqc_ = nullptr;

  if (modify->get_fix_by_style("^qmmm/gqc$").size() > 1)
    error->all(FLERR, "Only one instance of fix qmmm/gqc is supported");
  if (update->integrate_style && utils::strmatch(update->integrate_style, "^respa"))
    error->all(FLERR, "Fix qmmm/gqc does not yet support r-RESPA");
  if (update->whichflag == 2 && !thermo_energy)
    error->all(FLERR, "Fix qmmm/gqc requires fix_modify energy yes during minimization");
  if (!atom->q_flag) error->all(FLERR, "Fix qmmm/gqc requires per-atom charge");
  if (std::strcmp(update->unit_style, "real") != 0 && std::strcmp(update->unit_style, "metal") != 0)
    error->all(FLERR, "Fix qmmm/gqc currently supports real and metal units");
  if (std::fabs(force->dielectric - 1.0) > 1.0e-12)
    error->all(FLERR, "Fix qmmm/gqc requires dielectric 1.0");

  periodic_active_ = (periodic_mode_ == 1) || (periodic_mode_ == -1 && force->kspace != nullptr);

  if (periodic_active_) {
    if (!modify->get_fix_by_style("(npt|nph|press/|deform)").empty() ||
        !modify->get_fix_by_style("^box/relax").empty())
      error->all(FLERR, "Periodic fix qmmm/gqc does not yet support a changing simulation box");
    if (domain->dimension != 3 || !domain->xperiodic || !domain->yperiodic || !domain->zperiodic)
      error->all(FLERR, "Periodic fix qmmm/gqc requires 3-D periodic boundaries");
    if (!force->kspace || !force->kspace->pppmflag || force->kspace->dispersionflag)
      error->all(FLERR, "Periodic fix qmmm/gqc requires kspace style pppm/gqc or pppm/tip4p/gqc");
    if (force->kspace->tip4pflag) {
      pppm_tip4p_gqc_ = dynamic_cast<PPPMTIP4PGQC *>(force->kspace);
      if (!pppm_tip4p_gqc_)
        error->all(FLERR, "Periodic fix qmmm/gqc requires kspace style pppm/tip4p/gqc");
    } else {
      pppm_gqc_ = dynamic_cast<PPPMGQC *>(force->kspace);
      if (!pppm_gqc_)
        error->all(FLERR, "Periodic fix qmmm/gqc requires kspace style pppm/gqc");
    }

    if (force->kspace->tip4pflag) {
      pair_long_ = force->pair_match("tip4p/long", 0, 0);
    } else {
      pair_long_ = force->pair_match("coul/long", 0, 0);
    }
    if (!pair_long_)
      error->all(FLERR, "Periodic fix qmmm/gqc requires a compatible long-range Coulomb pair style");
    char *pair_long_style = force->pair_match_ptr(pair_long_);
    if (!pair_long_style)
      error->all(FLERR, "Fix qmmm/gqc could not identify the long-range Coulomb pair style");
    int cut_dim = 0;
    auto *coulomb_cutoff = static_cast<double *>(pair_long_->extract("cut_coul", cut_dim));
    if (!coulomb_cutoff)
      error->all(FLERR, "Fix qmmm/gqc could not query cut_coul from pair style");
    if (cutoff_ <= 0.0) cutoff_ = *coulomb_cutoff;
    if (std::fabs(*coulomb_cutoff - cutoff_) > 1.0e-8 * std::max(1.0, cutoff_))
      error->all(FLERR, "Periodic fix qmmm/gqc cutoff must equal the Coulomb pair-style cutoff");

    gather_qm_atoms(true);
    if (nqm_ == 0) error->all(FLERR, "Fix qmmm/gqc QM group is empty");
    const PairCoulombMapping pair_mapping = classify_pair_coulomb_mapping(pair_long_style);
    if (pair_mapping == PairCoulombMapping::INVALID)
      error->all(FLERR, "Fix qmmm/gqc Coulomb pair sub-style must cover all or MM-only type pairs");
    pair_coulomb_mm_only_ = (pair_mapping == PairCoulombMapping::MM_ONLY);
  } else {
    // Non-periodic open-boundary QM/MM. If a Coulomb pair style (e.g. coul/cut
    // or lj/cut/coul/cut) is active, cancel QM-QM and QM-MM pair Coulomb via
    // pair_mm - pair_full. Use exact=0 (regex/substring match) so combined
    // LJ+Coulomb pair styles are matched reliably.
    if (force->kspace)
      error->all(FLERR, "Non-periodic fix qmmm/gqc (periodic no) cannot be combined with kspace");
    pair_long_ = force->pair_match("coul/", 0, 0);
    gather_qm_atoms(true);
    if (nqm_ == 0) error->all(FLERR, "Fix qmmm/gqc QM group is empty");
    if (pair_long_) {
      char *style = force->pair_match_ptr(pair_long_);
      if (style) {
        const auto mapping = classify_pair_coulomb_mapping(style);
        if (mapping == PairCoulombMapping::INVALID)
          error->all(FLERR, "Fix qmmm/gqc Coulomb pair mapping must cover all or MM-only pairs");
        pair_coulomb_mm_only_ = (mapping == PairCoulombMapping::MM_ONLY);
      }
    } else {
      pair_coulomb_mm_only_ = true;
    }
  }

  init_link_atoms();

  if (comm->me == 0) {
    lammps_gqc::AdapterConfig cfg;
    cfg.method = method_name_;
    cfg.basis = basis_name_;
    cfg.aux_basis = aux_basis_name_;
    if (df_mode_name_ == "cpu")
      cfg.df_mode = lammps_gqc::DensityFittingKind::Cpu;
    else if (df_mode_name_ == "cuda")
      cfg.df_mode = lammps_gqc::DensityFittingKind::Cuda;
    else if (df_mode_name_ == "auto")
      cfg.df_mode = lammps_gqc::DensityFittingKind::Auto;
    else
      cfg.df_mode = lammps_gqc::DensityFittingKind::None;
    cfg.precision = (precision_name_ == "auto") ? lammps_gqc::PrecisionKind::Auto
                                                : lammps_gqc::PrecisionKind::Fp64;
    if (guess_name_ == "huckel")
      cfg.initial_guess = lammps_gqc::InitialGuessKind::Huckel;
    else if (guess_name_ == "minao")
      cfg.initial_guess = lammps_gqc::InitialGuessKind::Minao;
    else
      cfg.initial_guess = lammps_gqc::InitialGuessKind::Core;
    cfg.df_memory_budget_bytes = df_memory_mb_ << 20;
    cfg.dispersion_budget_bytes = dispersion_budget_mb_ << 20;
    cfg.representation = (repr_name_ == "cartesian") ? lammps_gqc::BasisRepr::Cartesian
                                                      : lammps_gqc::BasisRepr::Spherical;
    cfg.backend = (backend_name_ == "cuda") ? lammps_gqc::BackendKind::Cuda
                                            : lammps_gqc::BackendKind::Cpu;
    cfg.device_id = device_id_;
    cfg.charge = qm_charge_;
    cfg.multiplicity = static_cast<unsigned>(qm_multiplicity_);
    cfg.max_iterations = static_cast<unsigned>(maxiter_);
    cfg.energy_tolerance = energy_tol_;
    cfg.density_tolerance = density_tol_;
    try {
      adapter_ = std::make_unique<lammps_gqc::GqcAdapter>(cfg);
    } catch (const std::exception &ex) {
      error->one(FLERR, "Fix qmmm/gqc failed to initialize GenerativeQC: {}", ex.what());
    }
  }
}

void FixQMMMGQC::setup_pre_force(int vflag)
{
  // Verlet and Min invoke setup_pre_force() before the first KSpace::setup().
  // Initialize volume-dependent PPPM data and TIP4P ghost-validated checks
  // before the initial QM/MM reference solve.
  if (periodic_active_) {
    if (force->kspace) force->kspace->setup();
    if (!tip4p_qm_group_validated_) {
      validate_tip4p_qm_group();
      tip4p_qm_group_validated_ = true;
    }
  }
  pre_force(vflag);
}

void FixQMMMGQC::setup(int vflag)
{
  if (periodic_active_ && !tip4p_qm_group_validated_) {
    validate_tip4p_qm_group();
    tip4p_qm_group_validated_ = true;
  }
  post_force(vflag);
}

void FixQMMMGQC::min_setup(int vflag)
{
  if (periodic_active_ && !tip4p_qm_group_validated_) {
    validate_tip4p_qm_group();
    tip4p_qm_group_validated_ = true;
  }
  post_force(vflag);
}

void FixQMMMGQC::min_pre_force(int vflag) { pre_force(vflag); }

void FixQMMMGQC::min_post_force(int vflag) { post_force(vflag); }

void FixQMMMGQC::save_entry_forces()
{
  const int nall = atom->nlocal + atom->nghost;
  entry_force_.resize(static_cast<std::size_t>(3) * nall);
  for (int i = 0; i < nall; ++i)
    for (int dim = 0; dim < 3; ++dim) entry_force_[3 * i + dim] = atom->f[i][dim];
}

void FixQMMMGQC::restore_entry_forces()
{
  const int nall = atom->nlocal + atom->nghost;
  for (int i = 0; i < nall; ++i)
    for (int dim = 0; dim < 3; ++dim) atom->f[i][dim] = entry_force_[3 * i + dim];
}

void FixQMMMGQC::clear_forces()
{
  const int nall = atom->nlocal + atom->nghost;
  for (int i = 0; i < nall; ++i) atom->f[i][0] = atom->f[i][1] = atom->f[i][2] = 0.0;
}

void FixQMMMGQC::set_qm_charges(double value)
{
  for (int i = 0; i < atom->nlocal; ++i)
    if (atom->mask[i] & groupbit) atom->q[i] = value;
  comm->forward_comm(this);
  if (periodic_active_ && force->kspace) force->kspace->qsum_qsq(0);
}

void FixQMMMGQC::restore_qm_charges()
{
  for (int i = 0; i < atom->nlocal; ++i) {
    if (!(atom->mask[i] & groupbit)) continue;
    const auto iter = qm_index_.find(atom->tag[i]);
    if (iter == qm_index_.end()) error->one(FLERR, "Fix qmmm/gqc lost a QM atom ID");
    atom->q[i] = qm_charge_scf_[iter->second];
  }
  comm->forward_comm(this);
  if (periodic_active_ && force->kspace) {
    if (!link_atoms_.empty()) {
      std::vector<double> link_coords(3 * link_atoms_.size());
      std::vector<double> link_charges(link_atoms_.size());
      for (std::size_t l = 0; l < link_atoms_.size(); ++l) {
        for (int dim = 0; dim < 3; ++dim) link_coords[3 * l + dim] = link_atoms_[l].x_wrapped[dim];
        link_charges[l] = qm_charge_scf_[static_cast<std::size_t>(nqm_) + l];
      }
      set_extra_qm_sites(static_cast<int>(link_atoms_.size()), link_coords.data(),
                         link_charges.data());
    } else {
      clear_extra_qm_sites();
    }
    force->kspace->qsum_qsq(0);
  }
}

int FixQMMMGQC::pack_forward_comm(int n, int *list, double *buffer, int, int *)
{
  for (int i = 0; i < n; ++i) buffer[i] = atom->q[list[i]];
  return n;
}

void FixQMMMGQC::unpack_forward_comm(int n, int first, double *buffer)
{
  for (int i = 0; i < n; ++i) atom->q[first + i] = buffer[i];
}

int FixQMMMGQC::get_charge_site(int i, double *site, int *indices, double *weights)
{
  if (pppm_tip4p_gqc_) return pppm_tip4p_gqc_->get_charge_site(i, site, indices, weights);
  if (pppm_gqc_) return pppm_gqc_->get_charge_site(i, site, indices, weights);
  for (int dim = 0; dim < 3; ++dim) site[dim] = atom->x[i][dim];
  indices[0] = i;
  weights[0] = 1.0;
  return 1;
}

void FixQMMMGQC::project_mm_potential_and_links(double *potential,
                                                std::vector<double> &link_potential,
                                                std::vector<double> &link_efield)
{
  const int nlink = static_cast<int>(link_atoms_.size());
  std::vector<double> link_coords(static_cast<std::size_t>(3) * nlink, 0.0);
  for (int l = 0; l < nlink; ++l) {
    for (int dim = 0; dim < 3; ++dim) link_coords[3 * l + dim] = link_atoms_[l].x_wrapped[dim];
  }
  link_potential.assign(nlink, 0.0);
  link_efield.assign(static_cast<std::size_t>(3) * nlink, 0.0);
  if (pppm_tip4p_gqc_) {
    pppm_tip4p_gqc_->project_last_solve_potential_and_sites(
        potential, groupbit, nlink, nlink ? link_coords.data() : nullptr,
        nlink ? link_potential.data() : nullptr, nlink ? link_efield.data() : nullptr);
  } else {
    pppm_gqc_->project_last_solve_potential_and_sites(
        potential, groupbit, nlink, nlink ? link_coords.data() : nullptr,
        nlink ? link_potential.data() : nullptr, nlink ? link_efield.data() : nullptr);
  }
}

void FixQMMMGQC::set_extra_qm_sites(int n_sites, const double *coords, const double *charges)
{
  if (pppm_tip4p_gqc_) pppm_tip4p_gqc_->set_extra_qm_sites(n_sites, coords, charges);
  if (pppm_gqc_) pppm_gqc_->set_extra_qm_sites(n_sites, coords, charges);
}

void FixQMMMGQC::clear_extra_qm_sites() noexcept
{
  if (pppm_tip4p_gqc_) pppm_tip4p_gqc_->clear_extra_qm_sites();
  if (pppm_gqc_) pppm_gqc_->clear_extra_qm_sites();
}

void FixQMMMGQC::gather_qm_atoms(bool initialize)
{
  int nlocal_qm = 0;
  for (int i = 0; i < atom->nlocal; ++i)
    if (atom->mask[i] & groupbit) ++nlocal_qm;

  std::vector<int> counts(comm->nprocs), displs(comm->nprocs, 0);
  MPI_Allgather(&nlocal_qm, 1, MPI_INT, counts.data(), 1, MPI_INT, world);
  for (int iproc = 1; iproc < comm->nprocs; ++iproc)
    displs[iproc] = displs[iproc - 1] + counts[iproc - 1];
  const int total = std::accumulate(counts.begin(), counts.end(), 0);

  std::vector<tagint> local_tags(nlocal_qm), tags(total);
  std::vector<int> local_types(nlocal_qm), types(total);
  std::vector<double> local_x(3 * nlocal_qm), local_xu(3 * nlocal_qm);
  std::vector<double> all_x(3 * total), all_xu(3 * total);
  int offset = 0;
  for (int i = 0; i < atom->nlocal; ++i) {
    if (!(atom->mask[i] & groupbit)) continue;
    local_tags[offset] = atom->tag[i];
    local_types[offset] = atom->type[i];
    double xu[3];
    domain->unmap(atom->x[i], atom->image[i], xu);
    for (int dim = 0; dim < 3; ++dim) {
      local_x[3 * offset + dim] = atom->x[i][dim];
      local_xu[3 * offset + dim] = xu[dim];
    }
    ++offset;
  }

  std::vector<int> counts3(comm->nprocs), displs3(comm->nprocs);
  for (int iproc = 0; iproc < comm->nprocs; ++iproc) {
    counts3[iproc] = 3 * counts[iproc];
    displs3[iproc] = 3 * displs[iproc];
  }
  MPI_Allgatherv(local_tags.data(), nlocal_qm, MPI_LMP_TAGINT, tags.data(), counts.data(),
                 displs.data(), MPI_LMP_TAGINT, world);
  MPI_Allgatherv(local_types.data(), nlocal_qm, MPI_INT, types.data(), counts.data(), displs.data(),
                 MPI_INT, world);
  MPI_Allgatherv(local_x.data(), 3 * nlocal_qm, MPI_DOUBLE, all_x.data(), counts3.data(),
                 displs3.data(), MPI_DOUBLE, world);
  MPI_Allgatherv(local_xu.data(), 3 * nlocal_qm, MPI_DOUBLE, all_xu.data(), counts3.data(),
                 displs3.data(), MPI_DOUBLE, world);

  std::vector<int> order(total);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int i, int j) { return tags[i] < tags[j]; });

  if (initialize) {
    nqm_ = total;
    qm_tags_.resize(nqm_);
    qm_atomic_numbers_.resize(nqm_);
    qm_index_.clear();
    for (int iqm = 0; iqm < nqm_; ++iqm) {
      const int source = order[iqm];
      qm_tags_[iqm] = tags[source];
      qm_atomic_numbers_[iqm] = elements_[types[source]];
      if (qm_atomic_numbers_[iqm] == 0)
        error->all(FLERR, "Fix qmmm/gqc does not allow an extra point site in the QM group");
      qm_index_[qm_tags_[iqm]] = iqm;
    }
  } else if (total != nqm_) {
    error->all(FLERR, "Fix qmmm/gqc does not support a dynamic QM group");
  }

  qm_x_.resize(3 * nqm_);
  qm_x_wrapped_.resize(3 * nqm_);
  const int anchor_source = order[0];
  const double anchor_unwrapped[3] = {all_xu[3 * anchor_source], all_xu[3 * anchor_source + 1],
                                      all_xu[3 * anchor_source + 2]};
  const double anchor_wrapped[3] = {all_x[3 * anchor_source], all_x[3 * anchor_source + 1],
                                    all_x[3 * anchor_source + 2]};
  for (int iqm = 0; iqm < nqm_; ++iqm) {
    const int source = order[iqm];
    if (tags[source] != qm_tags_[iqm])
      error->all(FLERR, "Fix qmmm/gqc does not support changing QM atom IDs");
    double dx = all_x[3 * source] - anchor_wrapped[0];
    double dy = all_x[3 * source + 1] - anchor_wrapped[1];
    double dz = all_x[3 * source + 2] - anchor_wrapped[2];
    domain->minimum_image(FLERR, dx, dy, dz);
    qm_x_[3 * iqm + 0] = anchor_unwrapped[0] + dx;
    qm_x_[3 * iqm + 1] = anchor_unwrapped[1] + dy;
    qm_x_[3 * iqm + 2] = anchor_unwrapped[2] + dz;
    for (int dim = 0; dim < 3; ++dim) qm_x_wrapped_[3 * iqm + dim] = all_x[3 * source + dim];
  }
}

void FixQMMMGQC::init_link_atoms()
{
  link_atoms_.clear();
  link_mm_host_tags_.clear();

  std::vector<std::pair<tagint, tagint>> specs = explicit_link_specs_;
  if (link_auto_enabled_) {
    if (atom->molecular == Atom::ATOMIC)
      error->all(FLERR, "Fix qmmm/gqc link_auto requires molecular bond topology");
    std::vector<tagint> local_pairs;
    for (int i = 0; i < atom->nlocal; ++i) {
      const bool i_qm = !!(atom->mask[i] & groupbit);
      for (int m = 0; m < atom->num_bond[i]; ++m) {
        const tagint jtag = atom->bond_atom[i][m];
        const bool j_qm = (qm_index_.find(jtag) != qm_index_.end());
        if (i_qm && !j_qm) {
          local_pairs.push_back(atom->tag[i]);
          local_pairs.push_back(jtag);
        } else if (!i_qm && j_qm) {
          local_pairs.push_back(jtag);
          local_pairs.push_back(atom->tag[i]);
        }
      }
    }
    int nlocal = static_cast<int>(local_pairs.size());
    std::vector<int> counts(comm->nprocs), displs(comm->nprocs, 0);
    MPI_Allgather(&nlocal, 1, MPI_INT, counts.data(), 1, MPI_INT, world);
    for (int p = 1; p < comm->nprocs; ++p) displs[p] = displs[p - 1] + counts[p - 1];
    const int ntot = std::accumulate(counts.begin(), counts.end(), 0);
    std::vector<tagint> all_pairs(ntot);
    MPI_Allgatherv(local_pairs.data(), nlocal, MPI_LMP_TAGINT, all_pairs.data(), counts.data(),
                   displs.data(), MPI_LMP_TAGINT, world);
    for (int k = 0; k < ntot; k += 2) specs.emplace_back(all_pairs[k], all_pairs[k + 1]);
  }

  std::sort(specs.begin(), specs.end());
  specs.erase(std::unique(specs.begin(), specs.end()), specs.end());

  for (const auto &spec : specs) {
    const tagint qm_tag = spec.first;
    const tagint mm_tag = spec.second;
    const auto qiter = qm_index_.find(qm_tag);
    if (qiter == qm_index_.end())
      error->all(FLERR, "Fix qmmm/gqc link QM atom {} is not in the QM group", qm_tag);
    if (qm_index_.find(mm_tag) != qm_index_.end())
      error->all(FLERR, "Fix qmmm/gqc link MM host atom {} must not be in the QM group", mm_tag);
    if (!link_mm_host_tags_.insert(mm_tag).second)
      error->all(FLERR, "Fix qmmm/gqc duplicate MM link host atom {}", mm_tag);

    LinkAtom link{};
    link.qm_tag = qm_tag;
    link.mm_tag = mm_tag;
    link.qm_idx = qiter->second;
    link.atomic_number = link_atomic_number_;
    link_atoms_.push_back(link);
  }

  qm_all_atomic_numbers_ = qm_atomic_numbers_;
  for (const auto &link : link_atoms_) qm_all_atomic_numbers_.push_back(link.atomic_number);
  qm_charge_scf_.assign(qm_all_atomic_numbers_.size(), 0.0);
}

void FixQMMMGQC::gather_link_atoms()
{
  const int nlink = static_cast<int>(link_atoms_.size());
  qm_all_x_ = qm_x_;
  qm_all_x_wrapped_ = qm_x_wrapped_;
  if (nlink == 0) return;

  std::vector<double> local_xyz(3 * nlink, 0.0);
  std::vector<double> local_q(nlink, 0.0);
  std::vector<int> local_found(nlink, 0);
  for (int l = 0; l < nlink; ++l) {
    const int idx = atom->map(link_atoms_[l].mm_tag);
    if (idx >= 0 && idx < atom->nlocal) {
      local_found[l] = 1;
      local_q[l] = atom->q[idx];
      for (int dim = 0; dim < 3; ++dim) local_xyz[3 * l + dim] = atom->x[idx][dim];
    }
  }
  std::vector<double> all_xyz(3 * nlink, 0.0);
  std::vector<double> all_q(nlink, 0.0);
  std::vector<int> all_found(nlink, 0);
  MPI_Allreduce(local_xyz.data(), all_xyz.data(), 3 * nlink, MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(local_q.data(), all_q.data(), nlink, MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(local_found.data(), all_found.data(), nlink, MPI_INT, MPI_SUM, world);

  qm_all_x_.resize(3 * (nqm_ + nlink));
  qm_all_x_wrapped_.resize(3 * (nqm_ + nlink));
  for (int l = 0; l < nlink; ++l) {
    if (all_found[l] != 1)
      error->all(FLERR, "Fix qmmm/gqc could not uniquely locate MM link host atom {}",
                 link_atoms_[l].mm_tag);
    if (std::fabs(all_q[l]) > 1.0e-12)
      error->all(FLERR,
                 "Fix qmmm/gqc requires zero charge on MM link host atom {} (found q={:.6g})",
                 link_atoms_[l].mm_tag, all_q[l]);
    auto &link = link_atoms_[l];
    const int qi = link.qm_idx;
    double dx = all_xyz[3 * l + 0] - qm_x_wrapped_[3 * qi + 0];
    double dy = all_xyz[3 * l + 1] - qm_x_wrapped_[3 * qi + 1];
    double dz = all_xyz[3 * l + 2] - qm_x_wrapped_[3 * qi + 2];
    domain->minimum_image(FLERR, dx, dy, dz);
    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (r <= 1.0e-8)
      error->all(FLERR, "Fix qmmm/gqc coincident QM-MM link pair ({}, {})", link.qm_tag,
                 link.mm_tag);
    link.u_vec[0] = dx;
    link.u_vec[1] = dy;
    link.u_vec[2] = dz;
    link.r_qm_mm = r;
    link.alpha = link_use_scale_ ? link_scale_ : (link_distance_ / r);

    for (int dim = 0; dim < 3; ++dim) {
      link.x[dim] = qm_x_[3 * qi + dim] + link.alpha * link.u_vec[dim];
      link.x_wrapped[dim] = qm_x_wrapped_[3 * qi + dim] + link.alpha * link.u_vec[dim];
    }
    domain->remap(link.x_wrapped);

    const int dst = nqm_ + l;
    for (int dim = 0; dim < 3; ++dim) {
      qm_all_x_[3 * dst + dim] = link.x[dim];
      qm_all_x_wrapped_[3 * dst + dim] = link.x_wrapped[dim];
    }
  }
}

void FixQMMMGQC::gather_mm_points()
{
  std::vector<MMPoint> local;
  const bool use_cutoff = (cutoff_ > 0.0);
  const double cutsq = cutoff_ * cutoff_;
  const int nqm_total = nqm_ + static_cast<int>(link_atoms_.size());

  for (int i = 0; i < atom->nlocal; ++i) {
    if (atom->mask[i] & groupbit) continue;
    if (link_mm_host_tags_.find(atom->tag[i]) != link_mm_host_tags_.end()) continue;
    // Strictly zero-charge MM atoms contribute nothing to electrostatic embedding
    // or QM-MM real-space erf subtraction.
    if (atom->q[i] == 0.0) continue;

    double site[3], force_weights[3];
    int force_indices[3];
    const int nforce = get_charge_site(i, site, force_indices, force_weights);
    if (nforce < 1 || nforce > 3)
      error->one(FLERR, "Invalid charge-site force mapping for fix qmmm/gqc");

    bool selected = !use_cutoff;
    for (int iqm = 0; iqm < nqm_total && !selected; ++iqm) {
      double dx = site[0] - qm_all_x_wrapped_[3 * iqm + 0];
      double dy = site[1] - qm_all_x_wrapped_[3 * iqm + 1];
      double dz = site[2] - qm_all_x_wrapped_[3 * iqm + 2];
      domain->minimum_image(FLERR, dx, dy, dz);
      selected = (dx * dx + dy * dy + dz * dz < cutsq);
    }
    if (!selected) continue;

    MMPoint point;
    point.tag = atom->tag[i];
    point.atomic_number = (nforce == 1) ? elements_[atom->type[i]] : 0;
    double dx = site[0] - qm_x_wrapped_[0];
    double dy = site[1] - qm_x_wrapped_[1];
    double dz = site[2] - qm_x_wrapped_[2];
    domain->minimum_image(FLERR, dx, dy, dz);
    point.x[0] = qm_x_[0] + dx;
    point.x[1] = qm_x_[1] + dy;
    point.x[2] = qm_x_[2] + dz;
    point.charge = atom->q[i];
    point.nforce = nforce;
    for (int p = 0; p < 3; ++p) {
      point.force_tags[p] = 0;
      point.force_weights[p] = 0.0;
    }
    for (int p = 0; p < nforce; ++p) {
      point.force_tags[p] = atom->tag[force_indices[p]];
      point.force_weights[p] = force_weights[p];
    }
    local.push_back(point);
  }

  int nlocal_mm = static_cast<int>(local.size());
  std::vector<int> counts(comm->nprocs), displs(comm->nprocs, 0);
  MPI_Allgather(&nlocal_mm, 1, MPI_INT, counts.data(), 1, MPI_INT, world);
  for (int iproc = 1; iproc < comm->nprocs; ++iproc)
    displs[iproc] = displs[iproc - 1] + counts[iproc - 1];
  const int total = std::accumulate(counts.begin(), counts.end(), 0);

  std::vector<tagint> local_tags(nlocal_mm), tags(total);
  std::vector<int> local_z(nlocal_mm), z_all(total);
  std::vector<int> local_nf(nlocal_mm), nf_all(total);
  std::vector<double> local_data(4 * nlocal_mm), data(4 * total);
  std::vector<tagint> local_ftags(3 * nlocal_mm), ftags(3 * total);
  std::vector<double> local_fw(3 * nlocal_mm), fw(3 * total);
  for (int i = 0; i < nlocal_mm; ++i) {
    local_tags[i] = local[i].tag;
    local_z[i] = local[i].atomic_number;
    local_nf[i] = local[i].nforce;
    local_data[4 * i + 0] = local[i].x[0];
    local_data[4 * i + 1] = local[i].x[1];
    local_data[4 * i + 2] = local[i].x[2];
    local_data[4 * i + 3] = local[i].charge;
    for (int p = 0; p < 3; ++p) {
      local_ftags[3 * i + p] = local[i].force_tags[p];
      local_fw[3 * i + p] = local[i].force_weights[p];
    }
  }
  std::vector<int> counts3(comm->nprocs), displs3(comm->nprocs);
  std::vector<int> counts4(comm->nprocs), displs4(comm->nprocs);
  for (int iproc = 0; iproc < comm->nprocs; ++iproc) {
    counts3[iproc] = 3 * counts[iproc];
    displs3[iproc] = 3 * displs[iproc];
    counts4[iproc] = 4 * counts[iproc];
    displs4[iproc] = 4 * displs[iproc];
  }
  MPI_Allgatherv(local_tags.data(), nlocal_mm, MPI_LMP_TAGINT, tags.data(), counts.data(),
                 displs.data(), MPI_LMP_TAGINT, world);
  MPI_Allgatherv(local_z.data(), nlocal_mm, MPI_INT, z_all.data(), counts.data(), displs.data(),
                 MPI_INT, world);
  MPI_Allgatherv(local_nf.data(), nlocal_mm, MPI_INT, nf_all.data(), counts.data(), displs.data(),
                 MPI_INT, world);
  MPI_Allgatherv(local_data.data(), 4 * nlocal_mm, MPI_DOUBLE, data.data(), counts4.data(),
                 displs4.data(), MPI_DOUBLE, world);
  MPI_Allgatherv(local_ftags.data(), 3 * nlocal_mm, MPI_LMP_TAGINT, ftags.data(), counts3.data(),
                 displs3.data(), MPI_LMP_TAGINT, world);
  MPI_Allgatherv(local_fw.data(), 3 * nlocal_mm, MPI_DOUBLE, fw.data(), counts3.data(),
                 displs3.data(), MPI_DOUBLE, world);

  std::vector<int> order(total);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int i, int j) { return tags[i] < tags[j]; });
  mm_points_.resize(total);
  for (int imm = 0; imm < total; ++imm) {
    const int src = order[imm];
    mm_points_[imm].tag = tags[src];
    mm_points_[imm].atomic_number = z_all[src];
    for (int dim = 0; dim < 3; ++dim) mm_points_[imm].x[dim] = data[4 * src + dim];
    mm_points_[imm].charge = data[4 * src + 3];
    mm_points_[imm].nforce = nf_all[src];
    for (int p = 0; p < 3; ++p) {
      mm_points_[imm].force_tags[p] = ftags[3 * src + p];
      mm_points_[imm].force_weights[p] = fw[3 * src + p];
    }
  }
}

void FixQMMMGQC::validate_tip4p_qm_group()
{
  if (!force->kspace || !force->kspace->tip4pflag) return;
  int local_invalid = 0;
  for (int i = 0; i < atom->nlocal && !local_invalid; ++i) {
    double site[3], weights[3];
    int indices[3];
    const int nforce = get_charge_site(i, site, indices, weights);
    if (nforce == 1) continue;
    for (int p = 0; p < nforce; ++p)
      if (atom->mask[indices[p]] & groupbit) local_invalid = 1;
  }
  int invalid = 0;
  MPI_Allreduce(&local_invalid, &invalid, 1, MPI_INT, MPI_MAX, world);
  if (invalid)
    error->all(FLERR, "Fix qmmm/gqc does not allow an implicit TIP4P molecule in the QM group");
}

void FixQMMMGQC::capture_pair(std::vector<double> &captured_force, double &captured_energy,
                              std::array<double, 6> &captured_virial)
{
  clear_forces();
  pair_long_->compute(1, 1);
  if (force->newton_pair) comm->reverse_comm();
  captured_force.resize(static_cast<std::size_t>(3) * atom->nlocal);
  for (int i = 0; i < atom->nlocal; ++i)
    for (int dim = 0; dim < 3; ++dim) captured_force[3 * i + dim] = atom->f[i][dim];
  double local_energy = pair_long_->eng_coul + pair_long_->eng_vdwl;
  MPI_Allreduce(&local_energy, &captured_energy, 1, MPI_DOUBLE, MPI_SUM, world);
  for (int i = 0; i < 6; ++i) captured_virial[i] = pair_long_->virial[i];
}

void FixQMMMGQC::capture_kspace(std::vector<double> &captured_force, double &captured_energy,
                                std::array<double, 6> &captured_virial)
{
  clear_forces();
  force->kspace->qsum_qsq(0);
  force->kspace->compute(1, 1);
  captured_force.resize(static_cast<std::size_t>(3) * atom->nlocal);
  for (int i = 0; i < atom->nlocal; ++i)
    for (int dim = 0; dim < 3; ++dim) captured_force[3 * i + dim] = atom->f[i][dim];
  captured_energy = force->kspace->energy;
  for (int i = 0; i < 6; ++i) captured_virial[i] = force->kspace->virial[i];
}

void FixQMMMGQC::compute_mm_shift(std::vector<double> &shift)
{
  const int nlink = static_cast<int>(link_atoms_.size());
  const int nqm_total = nqm_ + nlink;
  std::vector<double> potential(atom->nmax, 0.0);
  std::vector<double> link_potential;
  project_mm_potential_and_links(potential.data(), link_potential, link_mm_efield_);

  shift.assign(nqm_total, 0.0);
  for (int i = 0; i < atom->nlocal; ++i) {
    if (!(atom->mask[i] & groupbit)) continue;
    shift[qm_index_.at(atom->tag[i])] = potential[i];
  }
  MPI_Allreduce(MPI_IN_PLACE, shift.data(), nqm_, MPI_DOUBLE, MPI_SUM, world);
  for (int l = 0; l < nlink; ++l) shift[nqm_ + l] = link_potential[l];

  double local_mm_charge = 0.0;
  for (int i = 0; i < atom->nlocal; ++i)
    if (!(atom->mask[i] & groupbit)) local_mm_charge += atom->q[i];
  double total_mm_charge = 0.0;
  MPI_Allreduce(&local_mm_charge, &total_mm_charge, 1, MPI_DOUBLE, MPI_SUM, world);

  const double alpha = force->kspace->g_ewald;
  const double volume = domain->xprd * domain->yprd * domain->zprd;
  const double background = -MY_PI * total_mm_charge / (alpha * alpha * volume);
  for (int iqm = 0; iqm < nqm_total; ++iqm) {
    shift[iqm] += background;
    for (const auto &point : mm_points_) {
      const double dx = qm_all_x_[3 * iqm + 0] - point.x[0];
      const double dy = qm_all_x_[3 * iqm + 1] - point.x[1];
      const double dz = qm_all_x_[3 * iqm + 2] - point.x[2];
      const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
      shift[iqm] -= point.charge * std::erf(alpha * r) / r;
    }
    shift[iqm] *= BOHR_TO_ANGSTROM;
  }
}

void FixQMMMGQC::run_gqc(const std::vector<double> &mm_shift,
                         const std::vector<double> &image_response)
{
  const int nqm_total = static_cast<int>(qm_all_atomic_numbers_.size());
  const int nmm = static_cast<int>(mm_points_.size());
  int status = 0;
  std::string err_msg;
  double energy_hartree = 0.0;
  qm_gradient_.assign(static_cast<std::size_t>(3) * nqm_total, 0.0);
  qm_charge_scf_.assign(nqm_total, 0.0);
  mm_gradient_.assign(static_cast<std::size_t>(3) * nmm, 0.0);

  if (comm->me == 0) {
    try {
      lammps_gqc::QmmmCalculationInput in;
      in.qm_atomic_numbers = qm_all_atomic_numbers_;
      in.qm_xyz_bohr.resize(static_cast<std::size_t>(3) * nqm_total);
      for (int k = 0; k < 3 * nqm_total; ++k) in.qm_xyz_bohr[k] = qm_all_x_[k] / BOHR_TO_ANGSTROM;
      in.mm_xyz_bohr.resize(static_cast<std::size_t>(3) * nmm);
      in.mm_charges.resize(nmm);
      for (int imm = 0; imm < nmm; ++imm) {
        for (int dim = 0; dim < 3; ++dim)
          in.mm_xyz_bohr[3 * imm + dim] = mm_points_[imm].x[dim] / BOHR_TO_ANGSTROM;
        in.mm_charges[imm] = mm_points_[imm].charge;
      }
      in.mm_shift_hartree = mm_shift;
      in.image_response_hartree = image_response;
      in.compute_forces = true;

      const auto out = adapter_->calculate(in);
      energy_hartree = out.energy_hartree;
      qm_gradient_ = out.qm_gradient_hartree_bohr;
      mm_gradient_ = out.mm_gradient_hartree_bohr;
      qm_charge_scf_ = out.mulliken_charges;
    } catch (const std::exception &ex) {
      status = 1;
      err_msg = ex.what();
    }
  }

  MPI_Bcast(&status, 1, MPI_INT, 0, world);
  if (status) {
    if (comm->me == 0)
      error->one(FLERR, "GenerativeQC calculation failed in fix qmmm/gqc: {}", err_msg);
    error->all(FLERR, "GenerativeQC calculation failed in fix qmmm/gqc");
  }
  MPI_Bcast(&energy_hartree, 1, MPI_DOUBLE, 0, world);
  MPI_Bcast(qm_gradient_.data(), 3 * nqm_total, MPI_DOUBLE, 0, world);
  MPI_Bcast(qm_charge_scf_.data(), nqm_total, MPI_DOUBLE, 0, world);
  if (nmm > 0) MPI_Bcast(mm_gradient_.data(), 3 * nmm, MPI_DOUBLE, 0, world);

  qm_energy_ = energy_hartree * force->qqrd2e / BOHR_TO_ANGSTROM;
}

void FixQMMMGQC::build_forces()
{
  const int nqm_total = static_cast<int>(qm_all_atomic_numbers_.size());
  const double force_to_lmp = force->qqrd2e / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM);

  qm_force_correction_.resize(static_cast<std::size_t>(3) * nqm_total);
  for (int i = 0; i < 3 * nqm_total; ++i) qm_force_correction_[i] = -qm_gradient_[i] * force_to_lmp;

  mm_force_correction_.resize(static_cast<std::size_t>(3) * mm_points_.size());
  for (std::size_t i = 0; i < mm_force_correction_.size(); ++i)
    mm_force_correction_[i] = -mm_gradient_[i] * force_to_lmp;

  if (!periodic_active_) return;

  // 1. Direct-Ewald periodic QM-image force.
  std::vector<double> image_force(static_cast<std::size_t>(3) * nqm_total, 0.0);
  try {
    image_ewald_->add_force(qm_all_x_, qm_charge_scf_, image_force);
  } catch (const std::exception &ex) {
    error->all(FLERR, "Fix qmmm/gqc direct-Ewald force failed: {}", ex.what());
  }
  for (int i = 0; i < 3 * nqm_total; ++i) qm_force_correction_[i] += force->qqrd2e * image_force[i];

  // 2. Subtracted real-space erf(alpha*r)/r QM-MM pair force.
  const double alpha = force->kspace->g_ewald;
  for (int iqm = 0; iqm < nqm_total; ++iqm) {
    for (std::size_t imm = 0; imm < mm_points_.size(); ++imm) {
      double fqm[3] = {0.0, 0.0, 0.0};
      double fmm[3] = {0.0, 0.0, 0.0};
      QMMMGQCEwald::add_erf_pair_force(&qm_all_x_[3 * iqm], mm_points_[imm].x, qm_charge_scf_[iqm],
                                       mm_points_[imm].charge, alpha, fqm, fmm);
      for (int dim = 0; dim < 3; ++dim) {
        qm_force_correction_[3 * iqm + dim] += force->qqrd2e * fqm[dim];
        mm_force_correction_[3 * imm + dim] += force->qqrd2e * fmm[dim];
      }
    }
  }

  // 3. PPPM MM-on-link-atom reciprocal force (virtual link atoms are not
  //    real LAMMPS atoms, so production PPPM does not apply force to them).
  for (std::size_t l = 0; l < link_atoms_.size(); ++l) {
    const int idx = nqm_ + static_cast<int>(l);
    const double ql = qm_charge_scf_[idx];
    for (int dim = 0; dim < 3; ++dim) {
      qm_force_correction_[3 * idx + dim] += force->qqrd2e * ql * link_mm_efield_[3 * l + dim];
    }
  }
}

void FixQMMMGQC::pre_force(int vflag)
{
  v_init(vflag);
  save_entry_forces();
  gather_qm_atoms(false);
  gather_link_atoms();

  if (periodic_active_) {
    clear_extra_qm_sites();
    set_qm_charges(0.0);
    gather_mm_points();
    if (!pair_coulomb_mm_only_) capture_pair(pair_mm_force_, pair_mm_energy_, pair_mm_virial_);

    // MM-only PPPM solve retains Green(rho_MM)/N in work1 and -grad(phi_MM) in
    // vdx/vdy/vdz_brick, which compute_mm_shift projects to QM + link sites.
    std::vector<double> unused_force;
    std::array<double, 6> unused_virial;
    capture_kspace(unused_force, mm_kspace_energy_, unused_virial);

    std::vector<double> mm_shift;
    compute_mm_shift(mm_shift);

    const double alpha = image_alpha_ > 0.0
        ? image_alpha_
        : 10.0 / std::cbrt(domain->xprd * domain->yprd * domain->zprd);
    std::vector<double> image_response;
    try {
      const QMMMGQCEwald::CellMatrix cell = {domain->h[0],
                                             domain->triclinic ? domain->h[5] : 0.0,
                                             domain->triclinic ? domain->h[4] : 0.0,
                                             0.0,
                                             domain->h[1],
                                             domain->triclinic ? domain->h[3] : 0.0,
                                             0.0,
                                             0.0,
                                             domain->h[2]};
      image_ewald_->setup(cell, alpha, image_kmax_, image_ksqmax_);
      image_ewald_->response(qm_all_x_, image_response);
    } catch (const std::exception &ex) {
      error->all(FLERR, "Fix qmmm/gqc direct-Ewald response failed: {}", ex.what());
    }
    for (double &val : image_response) val *= BOHR_TO_ANGSTROM;

    run_gqc(mm_shift, image_response);
    restore_qm_charges();
    if (!pair_coulomb_mm_only_)
      capture_pair(pair_full_force_, pair_full_energy_, pair_full_virial_);

    // Subtract QM-QM reciprocal PPPM force (already in direct-Ewald image term).
    const int nall = atom->nlocal + atom->nghost;
    std::vector<double> saved_charge(nall);
    for (int i = 0; i < nall; ++i) saved_charge[i] = atom->q[i];
    for (int i = 0; i < atom->nlocal; ++i)
      if (!(atom->mask[i] & groupbit)) atom->q[i] = 0.0;
    comm->forward_comm(this);
    capture_kspace(qmqm_kspace_force_, energy_correction_, qmqm_kspace_virial_);
    for (int i = 0; i < nall; ++i) atom->q[i] = saved_charge[i];
    comm->forward_comm(this);
    // Reset extra_qm_qsum_applied_ for the upcoming production PPPM::compute().
    restore_qm_charges();
  } else {
    set_qm_charges(0.0);
    gather_mm_points();
    if (!pair_coulomb_mm_only_) capture_pair(pair_mm_force_, pair_mm_energy_, pair_mm_virial_);
    mm_kspace_energy_ = 0.0;
    qmqm_kspace_force_.assign(static_cast<std::size_t>(3) * atom->nlocal, 0.0);
    qmqm_kspace_virial_.fill(0.0);

    run_gqc({}, {});
    restore_qm_charges();
    if (!pair_coulomb_mm_only_)
      capture_pair(pair_full_force_, pair_full_energy_, pair_full_virial_);
  }

  build_forces();
  restore_entry_forces();
}

void FixQMMMGQC::post_force(int /*vflag*/)
{
  energy_correction_ = qm_energy_;
  if (periodic_active_) energy_correction_ += mm_kspace_energy_ - force->kspace->energy;
  if (!pair_coulomb_mm_only_) energy_correction_ += pair_mm_energy_ - pair_full_energy_;

  std::vector<double> gqc_local(static_cast<std::size_t>(3) * atom->nlocal, 0.0);
  // Real QM atoms.
  for (int iqm = 0; iqm < nqm_; ++iqm) {
    const int ilocal = atom->map(qm_tags_[iqm]);
    if (ilocal < 0 || ilocal >= atom->nlocal) continue;
    for (int dim = 0; dim < 3; ++dim)
      gqc_local[3 * ilocal + dim] += qm_force_correction_[3 * iqm + dim];
  }
  // Virtual link atoms projected via exact analytic Jacobian onto Q and M.
  for (std::size_t l = 0; l < link_atoms_.size(); ++l) {
    const auto &link = link_atoms_[l];
    const double *fl = &qm_force_correction_[3 * (nqm_ + l)];
    double fm[3], fq[3];
    if (link_use_scale_) {
      for (int dim = 0; dim < 3; ++dim) {
        fm[dim] = link.alpha * fl[dim];
        fq[dim] = fl[dim] - fm[dim];
      }
    } else {
      const double inv_r = 1.0 / link.r_qm_mm;
      const double uhat[3] = {link.u_vec[0] * inv_r, link.u_vec[1] * inv_r, link.u_vec[2] * inv_r};
      const double fl_dot_u = fl[0] * uhat[0] + fl[1] * uhat[1] + fl[2] * uhat[2];
      for (int dim = 0; dim < 3; ++dim) {
        fm[dim] = link.alpha * (fl[dim] - fl_dot_u * uhat[dim]);
        fq[dim] = fl[dim] - fm[dim];
      }
    }
    const int iq_local = atom->map(link.qm_tag);
    if (iq_local >= 0 && iq_local < atom->nlocal) {
      for (int dim = 0; dim < 3; ++dim) gqc_local[3 * iq_local + dim] += fq[dim];
    }
    const int im_local = atom->map(link.mm_tag);
    if (im_local >= 0 && im_local < atom->nlocal) {
      for (int dim = 0; dim < 3; ++dim) gqc_local[3 * im_local + dim] += fm[dim];
    }
  }
  // MM point-charge forces (including TIP4P virtual-site redistribution).
  for (std::size_t imm = 0; imm < mm_points_.size(); ++imm) {
    for (int p = 0; p < mm_points_[imm].nforce; ++p) {
      const int ilocal = atom->map(mm_points_[imm].force_tags[p]);
      if (ilocal < 0 || ilocal >= atom->nlocal) continue;
      for (int dim = 0; dim < 3; ++dim)
        gqc_local[3 * ilocal + dim] +=
            mm_points_[imm].force_weights[p] * mm_force_correction_[3 * imm + dim];
    }
  }

  for (int i = 0; i < atom->nlocal; ++i) {
    for (int dim = 0; dim < 3; ++dim) {
      atom->f[i][dim] += gqc_local[3 * i + dim];
      if (periodic_active_) atom->f[i][dim] -= qmqm_kspace_force_[3 * i + dim];
      if (!pair_coulomb_mm_only_)
        atom->f[i][dim] += pair_mm_force_[3 * i + dim] - pair_full_force_[3 * i + dim];
    }
  }

  if (vflag_global) {
    virial[0] = virial[1] = virial[2] = virial[3] = virial[4] = virial[5] = 0.0;
    if (periodic_active_) {
      for (int i = 0; i < 6; ++i) virial[i] -= qmqm_kspace_virial_[i] / comm->nprocs;
    }
    if (!pair_coulomb_mm_only_) {
      for (int i = 0; i < 6; ++i) virial[i] += pair_mm_virial_[i] - pair_full_virial_[i];
    }
    for (int i = 0; i < atom->nlocal; ++i) {
      virial[0] += gqc_local[3 * i + 0] * atom->x[i][0];
      virial[1] += gqc_local[3 * i + 1] * atom->x[i][1];
      virial[2] += gqc_local[3 * i + 2] * atom->x[i][2];
      virial[3] += gqc_local[3 * i + 1] * atom->x[i][0];
      virial[4] += gqc_local[3 * i + 2] * atom->x[i][0];
      virial[5] += gqc_local[3 * i + 2] * atom->x[i][1];
    }
  }
}

double FixQMMMGQC::compute_scalar() { return energy_correction_; }

double FixQMMMGQC::memory_usage()
{
  return sizeof(double) *
      (qm_x_.capacity() + qm_all_x_.capacity() + qm_charge_scf_.capacity() +
       qm_gradient_.capacity() + qm_force_correction_.capacity() + mm_gradient_.capacity() +
       mm_force_correction_.capacity() + entry_force_.capacity() + pair_mm_force_.capacity() +
       pair_full_force_.capacity() + qmqm_kspace_force_.capacity()) +
      sizeof(MMPoint) * mm_points_.capacity();
}
