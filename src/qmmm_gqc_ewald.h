#ifndef LMP_QMMM_GQC_EWALD_H
#define LMP_QMMM_GQC_EWALD_H

#include <array>
#include <vector>

namespace LAMMPS_NS {

/** Direct-Ewald periodic QM image operator (half-reciprocal-space convention).
 *
 * Computes the symmetric QM-QM periodic image interaction matrix A_IJ in
 * O(N_k * N_QM) trigonometric evaluations via cos(k.(r_i - r_j)) factorization,
 * together with analytic QM-image forces and primary-cell erf(alpha*r)/r pair
 * force corrections.
 */
class QMMMGQCEwald {
 public:
  using CellMatrix = std::array<double, 9>;

  void setup(const CellMatrix &cell, double alpha, const std::array<int, 3> &kmax, int ksqmax);
  void response(const std::vector<double> &x, std::vector<double> &matrix) const;
  double energy(const std::vector<double> &x, const std::vector<double> &q) const;
  void add_force(const std::vector<double> &x, const std::vector<double> &q,
                 std::vector<double> &force) const;

  static void add_erf_pair_force(const double *xi, const double *xj, double qi, double qj,
                                 double alpha, double *fi, double *fj);

 private:
  struct KTerm {
    double k[3];
    double coefficient;
  };

  double alpha_ = 0.0;
  double volume_ = 0.0;
  std::vector<KTerm> kterms_;
};

}  // namespace LAMMPS_NS

#endif  // LMP_QMMM_GQC_EWALD_H
