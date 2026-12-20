#include "gqc_adapter.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>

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
  return 0;
}
