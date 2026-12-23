#include "gqc_adapter.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

// Minimal MolSSI BSE v0.1 JSON containing STO-3G for H (s shell) and O (s + combined SP shell).
const char* kTestBseSto3gJson = R"JSON(
{
  "molssi_bse_schema": { "schema_type": "complete", "schema_version": "0.1" },
  "name": "sto-3g-test",
  "elements": {
    "1": {
      "electron_shells": [
        {
          "function_type": "gto",
          "angular_momentum": [0],
          "exponents": ["3.425250914", "0.6239137298", "0.1688554040"],
          "coefficients": [["0.1543289673", "0.5353281423", "0.4446345422"]]
        }
      ]
    },
    "8": {
      "electron_shells": [
        {
          "function_type": "gto",
          "angular_momentum": [0],
          "exponents": ["130.7093214", "23.80886605", "6.443608313"],
          "coefficients": [["0.1543289673", "0.5353281423", "0.4446345422"]]
        },
        {
          "function_type": "gto",
          "angular_momentum": [0, 1],
          "exponents": ["5.033151319", "1.169596125", "0.3803889600"],
          "coefficients": [
            ["-0.09996722919", "0.3995128261", "0.7001154689"],
            ["0.1559162750", "0.6076837186", "0.3919573931"]
          ]
        }
      ]
    }
  }
}
)JSON";

int test_bse_json_basis(const lammps_gqc::QmmmCalculationInput& in) {
  const auto tmp_path =
      std::filesystem::temp_directory_path() / "lammps_gqc_test_sto3g_bse.json";
  {
    std::ofstream ofs(tmp_path);
    ofs << kTestBseSto3gJson;
  }

  // Compare custom MolSSI BSE JSON basis (with Huckel initial guess) against built-in sto-3g.
  lammps_gqc::AdapterConfig cfg_bse;
  cfg_bse.method = "pbe";
  cfg_bse.basis = tmp_path.string();
  cfg_bse.precision = lammps_gqc::PrecisionKind::Fp64;
  cfg_bse.initial_guess = lammps_gqc::InitialGuessKind::Huckel;
  cfg_bse.representation = lammps_gqc::BasisRepr::Spherical;
  cfg_bse.backend = lammps_gqc::BackendKind::Cpu;
  cfg_bse.energy_tolerance = 1e-11;
  cfg_bse.density_tolerance = 1e-10;

  lammps_gqc::GqcAdapter adapter_bse(cfg_bse);
  const auto out_bse = adapter_bse.calculate(in);

  lammps_gqc::AdapterConfig cfg_ref = cfg_bse;
  cfg_ref.basis = "sto-3g";
  lammps_gqc::GqcAdapter adapter_ref(cfg_ref);
  const auto out_ref = adapter_ref.calculate(in);

  std::error_code ec;
  std::filesystem::remove(tmp_path, ec);

  const double dE = std::abs(out_bse.energy_hartree - out_ref.energy_hartree);
  double max_dF = 0.0;
  for (std::size_t k = 0; k < out_bse.qm_gradient_hartree_bohr.size(); ++k) {
    max_dF = std::max(
        max_dF, std::abs(out_bse.qm_gradient_hartree_bohr[k] - out_ref.qm_gradient_hartree_bohr[k]));
  }
  for (std::size_t k = 0; k < out_bse.mm_gradient_hartree_bohr.size(); ++k) {
    max_dF = std::max(
        max_dF, std::abs(out_bse.mm_gradient_hartree_bohr[k] - out_ref.mm_gradient_hartree_bohr[k]));
  }

  std::printf("[PASS] GqcAdapter BSE JSON (SP shell) vs builtin sto-3g: "
              "dE=%.3e max_dG=%.3e\n",
              dE, max_dF);
  if (!out_bse.converged || dE > 1e-9 || max_dF > 1e-8) {
    std::cerr << "FAIL: BSE JSON basis mismatch against built-in sto-3g\n";
    return 1;
  }
  return 0;
}

}  // namespace

int main() {
  std::cout << lammps_gqc::GqcAdapter::library_info() << "\n";

  lammps_gqc::AdapterConfig cfg;
  cfg.method = "pbe";
  cfg.basis = "def2-svp";
  cfg.representation = lammps_gqc::BasisRepr::Spherical;
  cfg.backend = lammps_gqc::BackendKind::Cpu;
  cfg.charge = 0;
  cfg.multiplicity = 1;
  cfg.energy_tolerance = 1e-11;
  cfg.density_tolerance = 1e-10;

  lammps_gqc::GqcAdapter adapter(cfg);

  lammps_gqc::QmmmCalculationInput in;
  in.qm_atomic_numbers = {8, 1, 1};
  in.qm_xyz_bohr = {0.0, 0.0, 0.2217, 0.0, 1.4309, -0.8867, 0.0, -1.4309, -0.8867};
  in.mm_xyz_bohr = {5.2, 0.6, -0.4, 6.1, 1.9, -0.9, 4.5, -0.5, -1.7};
  in.mm_charges = {-0.834, 0.417, 0.417};
  in.mm_shift_hartree = {-0.035, 0.021, -0.014};
  in.image_response_hartree = {
      -0.075, -0.071, -0.072,
      -0.071, -0.074, -0.070,
      -0.072, -0.070, -0.073,
  };
  in.compute_forces = true;

  const auto ref = adapter.calculate(in);
  if (!ref.converged || ref.qm_gradient_hartree_bohr.size() != 9 ||
      ref.mm_gradient_hartree_bohr.size() != 9 || ref.mulliken_charges.size() != 3) {
    std::cerr << "FAIL: invalid GqcAdapter output\n";
    return 1;
  }

  // Spot-check QM and MM finite-difference gradient via GqcAdapter.
  constexpr double h = 1e-4;
  auto in_p = in;
  auto in_m = in;
  in_p.compute_forces = false;
  in_m.compute_forces = false;
  in_p.qm_xyz_bohr[2] += h;
  in_m.qm_xyz_bohr[2] -= h;
  const double fd_qm = (adapter.calculate(in_p).energy_hartree -
                        adapter.calculate(in_m).energy_hartree) /
                       (2.0 * h);
  const double err_qm = std::abs(ref.qm_gradient_hartree_bohr[2] - fd_qm);

  in_p = in;
  in_m = in;
  in_p.compute_forces = false;
  in_m.compute_forces = false;
  in_p.mm_xyz_bohr[0] += h;
  in_m.mm_xyz_bohr[0] -= h;
  const double fd_mm = (adapter.calculate(in_p).energy_hartree -
                        adapter.calculate(in_m).energy_hartree) /
                       (2.0 * h);
  const double err_mm = std::abs(ref.mm_gradient_hartree_bohr[0] - fd_mm);

  std::printf("[PASS] GqcAdapter PBE/def2-svp E=%.10f err_qm=%.3e err_mm=%.3e\n",
              ref.energy_hartree, err_qm, err_mm);
  if (err_qm > 1e-6 || err_mm > 1e-6) {
    std::cerr << "FAIL: GqcAdapter FD mismatch\n";
    return 1;
  }
  return test_bse_json_basis(in);
}
