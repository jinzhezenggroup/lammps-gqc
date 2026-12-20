#ifndef LMP_PPPM_GQC_H
#define LMP_PPPM_GQC_H

#include "pppm.h"

#include <vector>

namespace LAMMPS_NS {

template <class> class QMMMGQCPPPMHelper;

/** PPPM KSpace style for periodic GenerativeQC QM/MM electrostatic embedding.
 *
 * Extends LAMMPS PPPM with:
 * - source/sensor group potential projection (`project_last_solve_potential_and_sites`)
 * - optional virtual link-atom charge density deposit in `make_rho()` and `qsum/qsqsum`
 *   bookkeeping without extra FFTs.
 */
class PPPMGQC : public PPPM {
  friend class QMMMGQCPPPMHelper<PPPMGQC>;

 public:
  explicit PPPMGQC(class LAMMPS *);
  void compute(int, int) override;
  void compute_group_potential(double *, int, int, bool);
  void project_last_solve_potential_and_sites(double *potential, int sensor_groupbit, int n_sites,
                                              const double *site_coords, double *site_potential,
                                              double *site_efield);
  void set_extra_qm_sites(int n_sites, const double *coords, const double *charges);
  void clear_extra_qm_sites() noexcept;
  int get_charge_site(int, double *, int *, double *);

 protected:
  void make_rho() override;

 private:
  std::vector<double> extra_qm_coords_;
  std::vector<double> extra_qm_charges_;
  bool extra_qm_qsum_applied_{false};
};

}  // namespace LAMMPS_NS

#endif  // LMP_PPPM_GQC_H
