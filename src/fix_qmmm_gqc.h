#ifndef LMP_FIX_QMMM_GQC_H
#define LMP_FIX_QMMM_GQC_H

#include "fix.h"

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lammps_gqc {
class GqcAdapter;
}

namespace LAMMPS_NS {

class PPPMGQC;
class PPPMTIP4PGQC;
class QMMMGQCEwald;

/** Electrostatic-embedding QM/MM fix powered by GenerativeQC.
 *
 * Supports:
 * - Self-consistent periodic PPPM/Ewald embedding (`periodic yes` with
 *   `pppm/gqc` or `pppm/tip4p/gqc`)
 * - Open-boundary non-periodic electrostatic embedding (`periodic no`)
 * - Covalent QM/MM link atoms (`link`, `link_auto`, `link_distance`,
 *   `link_scale`, `link_element`) with exact analytic Jacobian projection
 * - TIP4P / TIP4P-Ew virtual site force redistribution
 * - MD (`run`), geometry optimization (`minimize`), and trajectory `rerun`.
 */
class FixQMMMGQC final : public Fix {
 public:
  FixQMMMGQC(class LAMMPS *, int, char **);
  ~FixQMMMGQC() override;

  int setmask() override;
  void init() override;
  void setup_pre_force(int) override;
  void setup(int) override;
  void pre_force(int) override;
  void post_force(int) override;
  void min_setup(int) override;
  void min_pre_force(int) override;
  void min_post_force(int) override;
  double compute_scalar() override;
  double memory_usage() override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;

 private:
  enum class PairCoulombMapping { FULL, MM_ONLY, INVALID };

  struct MMPoint {
    tagint tag;
    int atomic_number;
    double x[3];
    double charge;
    int nforce;
    tagint force_tags[3];
    double force_weights[3];
  };

  struct LinkAtom {
    tagint qm_tag;
    tagint mm_tag;
    int qm_idx;
    int atomic_number;
    double u_vec[3];   // minimum-image vector r_M - r_Q (Angstrom)
    double r_qm_mm;    // |r_M - r_Q| (Angstrom)
    double alpha;      // effective scale factor r_L = r_Q + alpha * u_vec
    double x[3];       // unwrapped link position relative to QM anchor (Angstrom)
    double x_wrapped[3];
  };

  // Adapter configuration parsed from fix arguments.
  std::string method_name_;
  std::string basis_name_;
  std::string aux_basis_name_;
  std::string df_mode_name_;
  std::string precision_name_;
  std::string guess_name_;
  std::string repr_name_;
  std::string backend_name_;
  int device_id_;
  int qm_charge_;
  int qm_multiplicity_;
  int maxiter_;
  double energy_tol_;
  double density_tol_;
  std::uint64_t df_memory_mb_;
  std::uint64_t dispersion_budget_mb_;
  double cutoff_;
  int periodic_mode_;  // -1=auto, 0=no, 1=yes
  bool periodic_active_;

  double image_alpha_;
  std::array<int, 3> image_kmax_;
  int image_ksqmax_;

  // Covalent link-atom configuration.
  bool link_auto_enabled_;
  bool link_use_scale_;
  double link_distance_;
  double link_scale_;
  int link_atomic_number_;
  std::vector<std::pair<tagint, tagint>> explicit_link_specs_;
  std::vector<LinkAtom> link_atoms_;
  std::unordered_set<tagint> link_mm_host_tags_;

  std::vector<int> elements_;

  class Pair *pair_long_;
  bool pair_coulomb_mm_only_;
  bool tip4p_qm_group_validated_;

  int nqm_;
  std::vector<tagint> qm_tags_;
  std::unordered_map<tagint, int> qm_index_;
  std::vector<int> qm_atomic_numbers_;
  std::vector<int> qm_all_atomic_numbers_;
  std::vector<double> qm_x_, qm_x_wrapped_;
  std::vector<double> qm_all_x_, qm_all_x_wrapped_;
  std::vector<double> qm_charge_scf_;
  std::vector<double> qm_gradient_, qm_force_correction_;
  std::vector<double> link_mm_efield_;

  std::vector<MMPoint> mm_points_;
  std::vector<double> mm_gradient_, mm_force_correction_;

  std::vector<double> entry_force_;
  std::vector<double> pair_mm_force_, pair_full_force_, qmqm_kspace_force_;
  std::array<double, 6> pair_mm_virial_, pair_full_virial_, qmqm_kspace_virial_;
  double pair_mm_energy_, pair_full_energy_, mm_kspace_energy_;
  double qm_energy_, energy_correction_;

  PPPMGQC *pppm_gqc_;
  PPPMTIP4PGQC *pppm_tip4p_gqc_;
  std::unique_ptr<QMMMGQCEwald> image_ewald_;
  std::unique_ptr<lammps_gqc::GqcAdapter> adapter_;

  void gather_qm_atoms(bool initialize);
  void init_link_atoms();
  void gather_link_atoms();
  void gather_mm_points();
  int get_charge_site(int i, double *site, int *indices, double *weights);
  void project_mm_potential_and_links(double *potential, std::vector<double> &link_potential,
                                      std::vector<double> &link_efield);
  void set_extra_qm_sites(int n_sites, const double *coords, const double *charges);
  void clear_extra_qm_sites() noexcept;
  void validate_tip4p_qm_group();
  PairCoulombMapping classify_pair_coulomb_mapping(char *substyle);
  void set_qm_charges(double value);
  void restore_qm_charges();
  void save_entry_forces();
  void restore_entry_forces();
  void clear_forces();
  void capture_pair(std::vector<double> &captured_force, double &captured_energy,
                    std::array<double, 6> &captured_virial);
  void capture_kspace(std::vector<double> &captured_force, double &captured_energy,
                      std::array<double, 6> &captured_virial);
  void compute_mm_shift(std::vector<double> &shift);
  void run_gqc(const std::vector<double> &mm_shift, const std::vector<double> &image_response);
  void build_forces();
};

}  // namespace LAMMPS_NS

#endif  // LMP_FIX_QMMM_GQC_H
