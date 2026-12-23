#include "gqc_adapter.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bse_basis_loader.h"
#include "generativeqc/generativeqc.h"

namespace lammps_gqc {
namespace {

std::string to_lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

struct ResolvedMethod {
  generativeqc_method carrier{GENERATIVEQC_METHOD_PBE_RKS};
  bool is_named_ks{false};
  std::string named_ks_name;
};

ResolvedMethod resolve_method(const std::string& raw_name, unsigned multiplicity) {
  const std::string lower = to_lower(raw_name);
  const bool open_shell = multiplicity > 1;
  if (lower == "rhf") return {GENERATIVEQC_METHOD_RHF, false, {}};
  if (lower == "uhf") return {GENERATIVEQC_METHOD_UHF, false, {}};
  if (lower == "hf") return {open_shell ? GENERATIVEQC_METHOD_UHF : GENERATIVEQC_METHOD_RHF, false, {}};
  if (lower == "lda" || lower == "lda-rks")
    return {open_shell ? GENERATIVEQC_METHOD_LDA_UKS : GENERATIVEQC_METHOD_LDA_RKS, false, {}};
  if (lower == "lda-uks") return {GENERATIVEQC_METHOD_LDA_UKS, false, {}};
  if (lower == "pbe" || lower == "pbe-rks")
    return {open_shell ? GENERATIVEQC_METHOD_PBE_UKS : GENERATIVEQC_METHOD_PBE_RKS, false, {}};
  if (lower == "pbe-uks") return {GENERATIVEQC_METHOD_PBE_UKS, false, {}};
  if (lower == "r2scan" || lower == "r2scan-rks")
    return {open_shell ? GENERATIVEQC_METHOD_R2SCAN_UKS : GENERATIVEQC_METHOD_R2SCAN_RKS, false, {}};
  if (lower == "r2scan-uks") return {GENERATIVEQC_METHOD_R2SCAN_UKS, false, {}};
  if (lower == "pbe-d4" || lower == "pbe-d4-rks")
    return {GENERATIVEQC_METHOD_PBE_D4_RKS, false, {}};

  // Delegate other functionals (e.g. pbe0, b3lyp, pbe0-d4, wb97m-v, r2scan-3c)
  // to the GenerativeQC named-KS catalog. Catalog entries are lowercase and
  // suffixed with "-rks" (closed-shell) or "-uks" (open-shell).
  std::string named = lower;
  bool named_open_shell = open_shell;
  if (named.size() >= 4 && named.compare(named.size() - 4, 4, "-uks") == 0) {
    named_open_shell = true;
  } else if (named.size() >= 4 && named.compare(named.size() - 4, 4, "-rks") == 0) {
    named_open_shell = false;
  } else {
    named += (open_shell ? "-uks" : "-rks");
  }
  return {named_open_shell ? GENERATIVEQC_METHOD_PBE_UKS : GENERATIVEQC_METHOD_PBE_RKS, true, named};
}

generativeqc_density_fitting_mode to_df_mode(DensityFittingKind kind) {
  switch (kind) {
    case DensityFittingKind::None:
      return GENERATIVEQC_DENSITY_FITTING_NONE;
    case DensityFittingKind::Cpu:
      return GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
    case DensityFittingKind::Cuda:
      return GENERATIVEQC_DENSITY_FITTING_CUDA;
    case DensityFittingKind::Auto:
      return GENERATIVEQC_DENSITY_FITTING_AUTO;
  }
  return GENERATIVEQC_DENSITY_FITTING_NONE;
}

std::string format_error(const char* what, generativeqc_status status, generativeqc_context* ctx) {
  std::ostringstream oss;
  oss << "GenerativeQC " << what << " failed (status=" << status << ")";
  if (ctx) {
    const char* detail = generativeqc_context_get_last_detail(ctx);
    if (detail && detail[0] != '\0') oss << ": " << detail;
  }
  return oss.str();
}

}  // namespace

struct GqcAdapter::Impl {
  AdapterConfig config;
  ResolvedMethod resolved;
  std::optional<BseBasisSet> custom_basis;
  std::optional<BseBasisSet> custom_aux_basis;
  generativeqc_context* ctx{nullptr};

  explicit Impl(const AdapterConfig& cfg)
      : config(cfg), resolved(resolve_method(cfg.method, cfg.multiplicity)) {
    if (is_bse_basis_path(cfg.basis)) {
      custom_basis = BseBasisSet::load_file(cfg.basis);
    }
    if (is_bse_basis_path(cfg.aux_basis)) {
      custom_aux_basis = BseBasisSet::load_file(cfg.aux_basis);
    }
    generativeqc_context_descriptor cdesc{};
    cdesc.struct_size = sizeof(cdesc);
    cdesc.abi_version = GENERATIVEQC_ABI_VERSION;
    cdesc.backend = (cfg.backend == BackendKind::Cuda) ? GENERATIVEQC_BACKEND_CUDA
                                                       : GENERATIVEQC_BACKEND_CPU_REFERENCE;
    cdesc.device_id = cfg.device_id;
    const auto status = generativeqc_context_create(&cdesc, &ctx);
    if (status != GENERATIVEQC_STATUS_SUCCESS || !ctx) {
      throw std::runtime_error(format_error("context_create", status, ctx));
    }
  }

  ~Impl() {
    if (ctx) generativeqc_context_destroy(ctx);
  }
};

GqcAdapter::GqcAdapter(const AdapterConfig& config) : impl_(std::make_unique<Impl>(config)) {}

GqcAdapter::~GqcAdapter() = default;

QmmmCalculationOutput GqcAdapter::calculate(const QmmmCalculationInput& input) {
  const std::size_t nqm = input.qm_atomic_numbers.size();
  const std::size_t nmm = input.mm_charges.size();
  if (nqm == 0 || input.qm_xyz_bohr.size() != 3 * nqm) {
    throw std::invalid_argument("GqcAdapter: invalid QM atom count or coordinates");
  }
  if (input.mm_xyz_bohr.size() != 3 * nmm) {
    throw std::invalid_argument("GqcAdapter: invalid MM point-charge coordinates");
  }
  if (!input.mm_shift_hartree.empty() && input.mm_shift_hartree.size() != nqm) {
    throw std::invalid_argument("GqcAdapter: mm_shift_hartree size must match nqm");
  }
  if (!input.image_response_hartree.empty() &&
      input.image_response_hartree.size() != nqm * nqm) {
    throw std::invalid_argument("GqcAdapter: image_response_hartree size must match nqm^2");
  }

  std::vector<generativeqc_atom> atoms(nqm);
  for (std::size_t i = 0; i < nqm; ++i) {
    atoms[i].atomic_number = input.qm_atomic_numbers[i];
    atoms[i].x = input.qm_xyz_bohr[3 * i + 0];
    atoms[i].y = input.qm_xyz_bohr[3 * i + 1];
    atoms[i].z = input.qm_xyz_bohr[3 * i + 2];
  }

  const auto repr = (impl_->config.representation == BasisRepr::Cartesian)
                        ? GENERATIVEQC_BASIS_CARTESIAN
                        : GENERATIVEQC_BASIS_SPHERICAL;

  generativeqc_builtin_basis_descriptor_v1 bdesc{};
  bdesc.struct_size = sizeof(bdesc);
  bdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  bdesc.name = impl_->config.basis.c_str();
  bdesc.name_count = impl_->config.basis.size();
  bdesc.atoms = atoms.data();
  bdesc.atom_count = atoms.size();
  bdesc.representation = repr;
  bdesc.charge = impl_->config.charge;
  bdesc.multiplicity = impl_->config.multiplicity;

  generativeqc_system* sys = nullptr;
  generativeqc_system* aux_sys = nullptr;
  generativeqc_calculation* calc = nullptr;

  struct Guard {
    generativeqc_calculation** c;
    generativeqc_system** a;
    generativeqc_system** s;
    ~Guard() {
      if (*c) generativeqc_calculation_destroy(*c);
      if (*a) generativeqc_system_destroy(*a);
      if (*s) generativeqc_system_destroy(*s);
    }
  } guard{&calc, &aux_sys, &sys};

  const std::string basis_lower = to_lower(impl_->config.basis);
  const bool use_bound_basis = !impl_->custom_basis.has_value() && impl_->resolved.is_named_ks &&
                               (basis_lower.empty() || basis_lower == "auto" ||
                                basis_lower == "bound" || basis_lower == "default");

  generativeqc_status status = GENERATIVEQC_STATUS_SUCCESS;
  if (impl_->custom_basis.has_value()) {
    generativeqc_system_descriptor sdesc{};
    sdesc.struct_size = sizeof(sdesc);
    sdesc.abi_version = GENERATIVEQC_ABI_VERSION;
    sdesc.atoms = atoms.data();
    sdesc.atom_count = static_cast<uint32_t>(atoms.size());
    sdesc.basis_representation = repr;
    sdesc.charge = impl_->config.charge;
    sdesc.multiplicity = impl_->config.multiplicity;
    const auto tpl = impl_->custom_basis->build_template(input.qm_atomic_numbers);
    const auto tdesc = tpl.descriptor();
    status = generativeqc_system_create_basis_template_v1(impl_->ctx, &sdesc, &tdesc, &sys);
    if (status != GENERATIVEQC_STATUS_SUCCESS || !sys) {
      throw std::runtime_error(format_error("system_create_basis_template_v1", status, impl_->ctx));
    }
  } else if (use_bound_basis) {
    generativeqc_system_descriptor sdesc{};
    sdesc.struct_size = sizeof(sdesc);
    sdesc.abi_version = GENERATIVEQC_ABI_VERSION;
    sdesc.atoms = atoms.data();
    sdesc.atom_count = atoms.size();
    sdesc.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
    sdesc.charge = impl_->config.charge;
    sdesc.multiplicity = impl_->config.multiplicity;
    generativeqc_named_ks_descriptor ndesc{};
    ndesc.struct_size = sizeof(ndesc);
    ndesc.abi_version = GENERATIVEQC_ABI_VERSION;
    ndesc.name = impl_->resolved.named_ks_name.c_str();
    ndesc.dispersion_maximum_bytes = impl_->config.dispersion_budget_bytes;
    status = generativeqc_system_create_named_ks_v1(impl_->ctx, &sdesc, &ndesc, &sys);
    if (status != GENERATIVEQC_STATUS_SUCCESS || !sys) {
      throw std::runtime_error(format_error("system_create_named_ks_v1", status, impl_->ctx));
    }
  } else {
    status = generativeqc_system_create_builtin_basis_v1(impl_->ctx, &bdesc, &sys);
    if (status != GENERATIVEQC_STATUS_SUCCESS || !sys) {
      throw std::runtime_error(format_error("system_create_builtin_basis_v1", status, impl_->ctx));
    }
  }

  const bool has_ext =
      (nmm > 0) || !input.mm_shift_hartree.empty() || !input.image_response_hartree.empty();
  if (has_ext) {
    generativeqc_external_electrostatics_descriptor_v1 edesc{};
    edesc.struct_size = sizeof(edesc);
    edesc.abi_version = GENERATIVEQC_ABI_VERSION;
    edesc.point_count = nmm;
    edesc.point_xyz_bohr = (nmm > 0) ? input.mm_xyz_bohr.data() : nullptr;
    edesc.point_charges = (nmm > 0) ? input.mm_charges.data() : nullptr;
    edesc.periodic_mm_shift_hartree =
        input.mm_shift_hartree.empty() ? nullptr : input.mm_shift_hartree.data();
    edesc.periodic_image_response_hartree =
        input.image_response_hartree.empty() ? nullptr : input.image_response_hartree.data();
    status = generativeqc_system_set_external_electrostatics_v1(impl_->ctx, sys, &edesc);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      throw std::runtime_error(
          format_error("system_set_external_electrostatics_v1", status, impl_->ctx));
    }
  }

  if (!impl_->config.aux_basis.empty()) {
    // Role-tagged SCF auxiliary handles are valid on CUDA DF for Hartree-Fock
    // and named-KS methods (which populate ks_options); enum DFT methods without
    // ks_options use a standard auxiliary system handle.
    const bool is_hf = (impl_->resolved.carrier == GENERATIVEQC_METHOD_RHF ||
                        impl_->resolved.carrier == GENERATIVEQC_METHOD_UHF);
    const bool use_cuda_aux_role =
        impl_->config.backend == BackendKind::Cuda &&
        (impl_->config.df_mode == DensityFittingKind::Cuda ||
         impl_->config.df_mode == DensityFittingKind::Auto) &&
        (is_hf || impl_->resolved.is_named_ks);
    if (impl_->custom_aux_basis.has_value()) {
      generativeqc_system_descriptor asdesc{};
      asdesc.struct_size = sizeof(asdesc);
      asdesc.abi_version = GENERATIVEQC_ABI_VERSION;
      asdesc.atoms = atoms.data();
      asdesc.atom_count = static_cast<uint32_t>(atoms.size());
      asdesc.basis_representation = repr;
      asdesc.charge = impl_->config.charge;
      asdesc.multiplicity = impl_->config.multiplicity;
      const auto atpl = impl_->custom_aux_basis->build_template(input.qm_atomic_numbers);
      const auto atdesc = atpl.descriptor();
      if (use_cuda_aux_role) {
        status = generativeqc_system_create_basis_template_auxiliary_v1(
            impl_->ctx, &asdesc, &atdesc, GENERATIVEQC_AUXILIARY_ROLE_SCF, &aux_sys);
      } else {
        status =
            generativeqc_system_create_basis_template_v1(impl_->ctx, &asdesc, &atdesc, &aux_sys);
      }
    } else {
      generativeqc_builtin_basis_descriptor_v1 adesc = bdesc;
      adesc.name = impl_->config.aux_basis.c_str();
      adesc.name_count = impl_->config.aux_basis.size();
      if (use_cuda_aux_role) {
        status = generativeqc_system_create_builtin_auxiliary_v1(
            impl_->ctx, &adesc, GENERATIVEQC_AUXILIARY_ROLE_SCF, &aux_sys);
      } else {
        status = generativeqc_system_create_builtin_basis_v1(impl_->ctx, &adesc, &aux_sys);
      }
    }
    if (status != GENERATIVEQC_STATUS_SUCCESS || !aux_sys) {
      throw std::runtime_error(format_error("auxiliary basis creation", status, impl_->ctx));
    }
  }

  generativeqc_method_descriptor mdesc{};
  mdesc.struct_size = sizeof(mdesc);
  mdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  mdesc.method = impl_->resolved.carrier;
  mdesc.max_iterations = impl_->config.max_iterations;
  mdesc.diis_history = impl_->config.diis_history;
  mdesc.energy_tolerance = impl_->config.energy_tolerance;
  mdesc.density_tolerance = impl_->config.density_tolerance;
  mdesc.screening_tolerance = impl_->config.screening_tolerance;
  mdesc.density_fitting_memory_budget_bytes = impl_->config.df_memory_budget_bytes;
  mdesc.precision_mode = (impl_->config.precision == PrecisionKind::Auto)
                             ? GENERATIVEQC_PRECISION_AUTO
                             : GENERATIVEQC_PRECISION_FP64;
  generativeqc_initial_guess_options igdesc{};
  if (impl_->config.initial_guess != InitialGuessKind::Core) {
    igdesc.struct_size = sizeof(igdesc);
    igdesc.abi_version = GENERATIVEQC_ABI_VERSION;
    igdesc.kind = (impl_->config.initial_guess == InitialGuessKind::Huckel)
                      ? GENERATIVEQC_INITIAL_GUESS_HUCKEL
                      : GENERATIVEQC_INITIAL_GUESS_MINAO;
    mdesc.initial_guess = &igdesc;
  }
  if (aux_sys) {
    mdesc.density_fitting_auxiliary_basis = aux_sys;
    mdesc.density_fitting_relative_threshold = impl_->config.df_relative_threshold;
    mdesc.density_fitting_mode = (impl_->config.df_mode == DensityFittingKind::None)
                                     ? GENERATIVEQC_DENSITY_FITTING_AUTO
                                     : to_df_mode(impl_->config.df_mode);
  } else {
    mdesc.density_fitting_mode = to_df_mode(impl_->config.df_mode);
  }

  if (impl_->resolved.is_named_ks) {
    generativeqc_named_ks_descriptor ndesc{};
    ndesc.struct_size = sizeof(ndesc);
    ndesc.abi_version = GENERATIVEQC_ABI_VERSION;
    ndesc.name = impl_->resolved.named_ks_name.c_str();
    ndesc.dispersion_maximum_bytes = impl_->config.dispersion_budget_bytes;
    status = generativeqc_calculation_prepare_named_ks_v1(impl_->ctx, sys, &mdesc, &ndesc, &calc);
  } else {
    status = generativeqc_calculation_prepare(impl_->ctx, sys, &mdesc, &calc);
  }
  if (status != GENERATIVEQC_STATUS_SUCCESS || !calc) {
    throw std::runtime_error(format_error("calculation_prepare", status, impl_->ctx));
  }

  std::vector<double> forces_qm;
  if (input.compute_forces) forces_qm.assign(3 * nqm, 0.0);

  generativeqc_result_descriptor rdesc{};
  rdesc.struct_size = sizeof(rdesc);
  rdesc.abi_version = GENERATIVEQC_ABI_VERSION;
  rdesc.forces = input.compute_forces ? forces_qm.data() : nullptr;
  rdesc.force_count = input.compute_forces ? forces_qm.size() : 0;

  status = generativeqc_calculation_execute(calc, &rdesc);
  if (status != GENERATIVEQC_STATUS_SUCCESS || rdesc.converged == 0) {
    throw std::runtime_error(format_error("calculation_execute", status, impl_->ctx));
  }

  QmmmCalculationOutput out;
  out.energy_hartree = rdesc.energy;
  out.iterations = rdesc.iterations;
  out.converged = (rdesc.converged != 0);
  if (input.compute_forces) {
    out.qm_gradient_hartree_bohr.resize(3 * nqm);
    for (std::size_t k = 0; k < 3 * nqm; ++k) out.qm_gradient_hartree_bohr[k] = -forces_qm[k];
  }

  out.mulliken_charges.assign(nqm, 0.0);
  if (input.compute_forces) out.mm_gradient_hartree_bohr.assign(3 * nmm, 0.0);

  if (has_ext) {
    std::vector<double> forces_mm;
    generativeqc_qmmm_result_descriptor_v1 qdesc{};
    qdesc.struct_size = sizeof(qdesc);
    qdesc.abi_version = GENERATIVEQC_ABI_VERSION;
    if (input.compute_forces && nmm > 0) {
      forces_mm.assign(3 * nmm, 0.0);
      qdesc.point_forces_hartree_bohr = forces_mm.data();
      qdesc.point_force_capacity = forces_mm.size();
    }
    qdesc.mulliken_charges = out.mulliken_charges.data();
    qdesc.mulliken_charge_capacity = out.mulliken_charges.size();
    status = generativeqc_calculation_get_qmmm_result_v1(calc, &qdesc);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      throw std::runtime_error(format_error("calculation_get_qmmm_result_v1", status, impl_->ctx));
    }
    if (input.compute_forces && nmm > 0) {
      for (std::size_t k = 0; k < 3 * nmm; ++k) out.mm_gradient_hartree_bohr[k] = -forces_mm[k];
    }
  }
  return out;
}

std::string GqcAdapter::library_info() {
  std::ostringstream oss;
  const uint32_t nbases = generativeqc_builtin_basis_count_v1();
  oss << "lammps-gqc plugin: GenerativeQC C ABI v" << GENERATIVEQC_ABI_VERSION
      << ", built-in bases=" << nbases;
  if (nbases > 0) {
    oss << " (e.g.";
    const uint32_t show = std::min<uint32_t>(nbases, 6u);
    for (uint32_t i = 0; i < show; ++i) {
      const char* name = generativeqc_builtin_basis_name_v1(i);
      if (name) oss << (i == 0 ? " " : ", ") << name;
    }
    oss << ")";
  }
  return oss.str();
}

}  // namespace lammps_gqc
