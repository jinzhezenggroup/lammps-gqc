#ifndef LAMMPS_GQC_ADAPTER_H
#define LAMMPS_GQC_ADAPTER_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lammps_gqc {

enum class BackendKind { Cpu, Cuda };

enum class BasisRepr { Spherical, Cartesian };

enum class DensityFittingKind { None, Cpu, Cuda, Auto };

enum class PrecisionKind { Fp64, Auto };

enum class InitialGuessKind { Core, Huckel, Minao };

struct AdapterConfig {
  std::string method{"pbe"};
  std::string basis{"def2-svp"};
  std::string aux_basis{};
  DensityFittingKind df_mode{DensityFittingKind::None};
  PrecisionKind precision{PrecisionKind::Fp64};
  InitialGuessKind initial_guess{InitialGuessKind::Core};
  BasisRepr representation{BasisRepr::Spherical};
  BackendKind backend{BackendKind::Cpu};
  int device_id{0};
  int charge{0};
  unsigned multiplicity{1};
  unsigned max_iterations{128};
  unsigned diis_history{8};
  double energy_tolerance{1.0e-9};
  double density_tolerance{1.0e-8};
  double screening_tolerance{0.0};
  double df_relative_threshold{1.0e-10};
  std::uint64_t df_memory_budget_bytes{0};
  std::uint64_t dispersion_budget_bytes{256ULL << 20};
};

struct QmmmCalculationInput {
  std::vector<int> qm_atomic_numbers;
  std::vector<double> qm_xyz_bohr;          // length 3 * nqm
  std::vector<double> mm_xyz_bohr;          // length 3 * nmm
  std::vector<double> mm_charges;           // length nmm
  std::vector<double> mm_shift_hartree;     // length nqm, or empty (non-periodic)
  std::vector<double> image_response_hartree;  // length nqm * nqm, or empty (non-periodic)
  bool compute_forces{true};
};

struct QmmmCalculationOutput {
  double energy_hartree{};
  std::vector<double> qm_gradient_hartree_bohr;  // +dE/dR_qm, length 3 * nqm
  std::vector<double> mm_gradient_hartree_bohr;  // +dE/dR_mm, length 3 * nmm
  std::vector<double> mulliken_charges;          // length nqm
  unsigned iterations{};
  bool converged{false};
};

/** Thin RAII wrapper over the GenerativeQC public C API for QM/MM evaluations.
 *
 * Keeps a single generativeqc_context alive across MD steps and translates
 * LAMMPS QM/MM coordinates, point charges, and optional periodic Mulliken
 * embedding arrays into GenerativeQC single-point energy/force calls.
 */
class GqcAdapter {
 public:
  explicit GqcAdapter(const AdapterConfig& config);
  ~GqcAdapter();

  GqcAdapter(const GqcAdapter&) = delete;
  GqcAdapter& operator=(const GqcAdapter&) = delete;

  QmmmCalculationOutput calculate(const QmmmCalculationInput& input);

  /** Query human-readable diagnostic summary of the loaded GenerativeQC library. */
  static std::string library_info();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace lammps_gqc

#endif  // LAMMPS_GQC_ADAPTER_H
