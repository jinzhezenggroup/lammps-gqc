#include "pppm_gqc.h"
#include "pppm_tip4p_gqc.h"

#include "atom.h"
#include "domain.h"
#include "error.h"
#include "fft3d_wrap.h"
#include "grid3d.h"
#include "memory.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

using namespace LAMMPS_NS;

static constexpr FFT_SCALAR ZEROF = 0.0;
static constexpr int GRID_OFFSET = 16384;

namespace LAMMPS_NS {

template <class Solver> class QMMMGQCPPPMHelper {
 public:
  static void compute_group_potential(Solver &, double *, int, int, bool);
  static void project_last_solve_potential_and_sites(Solver &, double *, int, int, const double *,
                                                     double *, double *);
  static void add_extra_qm_density(Solver &);

 private:
  using MeshSites = std::vector<std::array<double, 3>>;

  static void build_mesh_sites(Solver &, MeshSites &);
  static void map_mesh_sites(Solver &, const MeshSites &);
  static void make_rho_group(Solver &, const MeshSites &, int, bool);
  static void project_group_potential(Solver &, const MeshSites &, double *, int, double);
};

}  // namespace LAMMPS_NS

template <class Solver>
void QMMMGQCPPPMHelper<Solver>::compute_group_potential(Solver &solver, double *potential,
                                                        int sensor_groupbit, int source_groupbit,
                                                        bool invert_source)
{
  solver.boxlo = solver.triclinic ? solver.domain->boxlo_lamda : solver.domain->boxlo;
  if (solver.atom->nmax > solver.nmax) {
    solver.memory->destroy(solver.part2grid);
    solver.nmax = solver.atom->nmax;
    solver.memory->create(solver.part2grid, solver.nmax, 3, "pppm/gqc:part2grid");
  }

  const bool temporary_u_brick = (solver.u_brick == nullptr);
  if (temporary_u_brick)
    solver.memory->create3d_offset(solver.u_brick, solver.nzlo_out, solver.nzhi_out,
                                   solver.nylo_out, solver.nyhi_out, solver.nxlo_out,
                                   solver.nxhi_out, "pppm/gqc:u_brick");

  MeshSites mesh_sites;
  build_mesh_sites(solver, mesh_sites);
  map_mesh_sites(solver, mesh_sites);
  make_rho_group(solver, mesh_sites, source_groupbit, invert_source);
  solver.gc->reverse_comm(Grid3d::KSPACE, &solver, KSpace::REVERSE_RHO, 1, sizeof(FFT_SCALAR),
                          solver.gc_buf1, solver.gc_buf2, MPI_FFT_SCALAR);
  solver.brick2fft();

  for (int i = 0, n = 0; i < solver.nfft; ++i) {
    solver.work1[n++] = solver.density_fft[i];
    solver.work1[n++] = ZEROF;
  }
  solver.fft1->compute(solver.work1, solver.work1, FFT3d::FORWARD);

  for (int i = 0, n = 0; i < solver.nfft; ++i) {
    solver.work2[n] = solver.work1[n] * solver.greensfn[i];
    ++n;
    solver.work2[n] = solver.work1[n] * solver.greensfn[i];
    ++n;
  }
  solver.fft2->compute(solver.work2, solver.work2, FFT3d::BACKWARD);
  for (int k = solver.nzlo_in, n = 0; k <= solver.nzhi_in; ++k)
    for (int j = solver.nylo_in; j <= solver.nyhi_in; ++j)
      for (int i = solver.nxlo_in; i <= solver.nxhi_in; ++i) {
        solver.u_brick[k][j][i] = solver.work2[n];
        n += 2;
      }

  solver.gc->forward_comm(Grid3d::KSPACE, &solver, KSpace::FORWARD_AD, 1, sizeof(FFT_SCALAR),
                          solver.gc_buf1, solver.gc_buf2, MPI_FFT_SCALAR);
  const bigint ngridtotal = static_cast<bigint>(solver.nx_pppm) * solver.ny_pppm * solver.nz_pppm;
  project_group_potential(solver, mesh_sites, potential, sensor_groupbit, 1.0 / ngridtotal);

  if (temporary_u_brick)
    solver.memory->destroy3d_offset(solver.u_brick, solver.nzlo_out, solver.nylo_out,
                                    solver.nxlo_out);
}

template <class Solver>
void QMMMGQCPPPMHelper<Solver>::project_last_solve_potential_and_sites(
    Solver &solver, double *potential, int sensor_groupbit, int n_sites, const double *site_coords,
    double *site_potential, double *site_efield)
{
  if (solver.differentiation_flag != 0)
    solver.error->all(FLERR, "fix qmmm/gqc potential projection requires ik PPPM differentiation");

  solver.boxlo = solver.triclinic ? solver.domain->boxlo_lamda : solver.domain->boxlo;
  if (solver.atom->nmax > solver.nmax) {
    solver.memory->destroy(solver.part2grid);
    solver.nmax = solver.atom->nmax;
    solver.memory->create(solver.part2grid, solver.nmax, 3, "pppm/gqc:part2grid");
  }

  const bool temporary_u_brick = (solver.u_brick == nullptr);
  if (temporary_u_brick)
    solver.memory->create3d_offset(solver.u_brick, solver.nzlo_out, solver.nzhi_out,
                                   solver.nylo_out, solver.nyhi_out, solver.nxlo_out,
                                   solver.nxhi_out, "pppm/gqc:u_brick");

  MeshSites mesh_sites;
  build_mesh_sites(solver, mesh_sites);
  map_mesh_sites(solver, mesh_sites);

  std::copy(solver.work1, solver.work1 + 2 * solver.nfft, solver.work2);
  solver.fft2->compute(solver.work2, solver.work2, FFT3d::BACKWARD);
  for (int k = solver.nzlo_in, n = 0; k <= solver.nzhi_in; ++k)
    for (int j = solver.nylo_in; j <= solver.nyhi_in; ++j)
      for (int i = solver.nxlo_in; i <= solver.nxhi_in; ++i) {
        solver.u_brick[k][j][i] = solver.work2[n];
        n += 2;
      }

  solver.gc->forward_comm(Grid3d::KSPACE, &solver, KSpace::FORWARD_AD, 1, sizeof(FFT_SCALAR),
                          solver.gc_buf1, solver.gc_buf2, MPI_FFT_SCALAR);
  // work1 already includes PPPM's 1/N reciprocal-grid normalization.
  project_group_potential(solver, mesh_sites, potential, sensor_groupbit, 1.0);

  if (n_sites > 0) {
    std::vector<double> local_pot(static_cast<std::size_t>(n_sites), 0.0);
    std::vector<double> local_efield(static_cast<std::size_t>(3) * n_sites, 0.0);
    int ng[3] = {solver.nx_pppm, solver.ny_pppm, solver.nz_pppm};
    for (int isite = 0; isite < n_sites; ++isite) {
      double wrapped[3] = {site_coords[3 * isite], site_coords[3 * isite + 1],
                           site_coords[3 * isite + 2]};
      solver.domain->remap(wrapped);
      double site[3];
      if (solver.triclinic)
        solver.domain->x2lamda(wrapped, site);
      else
        for (int dim = 0; dim < 3; ++dim) site[dim] = wrapped[dim];

      double scaled[3] = {(site[0] - solver.boxlo[0]) * solver.delxinv,
                          (site[1] - solver.boxlo[1]) * solver.delyinv,
                          (site[2] - solver.boxlo[2]) * solver.delzinv};
      int idx[3];
      for (int dim = 0; dim < 3; ++dim) {
        idx[dim] = static_cast<int>(scaled[dim] + solver.shift) - GRID_OFFSET;
        while (idx[dim] >= ng[dim]) {
          idx[dim] -= ng[dim];
          scaled[dim] -= ng[dim];
        }
        while (idx[dim] < 0) {
          idx[dim] += ng[dim];
          scaled[dim] += ng[dim];
        }
      }
      if (idx[0] < solver.nxlo_in || idx[0] > solver.nxhi_in || idx[1] < solver.nylo_in ||
          idx[1] > solver.nyhi_in || idx[2] < solver.nzlo_in || idx[2] > solver.nzhi_in)
        continue;

      const FFT_SCALAR dx = idx[0] + solver.shiftone - scaled[0];
      const FFT_SCALAR dy = idx[1] + solver.shiftone - scaled[1];
      const FFT_SCALAR dz = idx[2] + solver.shiftone - scaled[2];
      solver.compute_rho1d(dx, dy, dz);

      double pot_val = 0.0;
      double ekx = 0.0, eky = 0.0, ekz = 0.0;
      for (int ni = solver.nlower; ni <= solver.nupper; ++ni) {
        const double iz0 = solver.rho1d[2][ni];
        const int miz = ni + idx[2];
        for (int mi = solver.nlower; mi <= solver.nupper; ++mi) {
          const double iy0 = iz0 * solver.rho1d[1][mi];
          const int miy = mi + idx[1];
          for (int li = solver.nlower; li <= solver.nupper; ++li) {
            const int mix = li + idx[0];
            const double w = iy0 * solver.rho1d[0][li];
            pot_val += w * solver.u_brick[miz][miy][mix];
            ekx -= w * solver.vdx_brick[miz][miy][mix];
            eky -= w * solver.vdy_brick[miz][miy][mix];
            ekz -= w * solver.vdz_brick[miz][miy][mix];
          }
        }
      }
      local_pot[isite] = pot_val;
      local_efield[3 * isite + 0] = ekx;
      local_efield[3 * isite + 1] = eky;
      local_efield[3 * isite + 2] = ekz;
    }
    if (site_potential)
      MPI_Allreduce(local_pot.data(), site_potential, n_sites, MPI_DOUBLE, MPI_SUM, solver.world);
    if (site_efield)
      MPI_Allreduce(local_efield.data(), site_efield, 3 * n_sites, MPI_DOUBLE, MPI_SUM,
                    solver.world);
  }

  if (temporary_u_brick)
    solver.memory->destroy3d_offset(solver.u_brick, solver.nzlo_out, solver.nylo_out,
                                    solver.nxlo_out);
}

template <class Solver> void QMMMGQCPPPMHelper<Solver>::add_extra_qm_density(Solver &solver)
{
  const int n_sites = static_cast<int>(solver.extra_qm_charges_.size());
  if (n_sites == 0) return;

  solver.boxlo = solver.triclinic ? solver.domain->boxlo_lamda : solver.domain->boxlo;
  int ng[3] = {solver.nx_pppm, solver.ny_pppm, solver.nz_pppm};
  for (int isite = 0; isite < n_sites; ++isite) {
    const double q = solver.extra_qm_charges_[isite];
    if (q == 0.0) continue;
    double wrapped[3] = {solver.extra_qm_coords_[3 * isite],
                         solver.extra_qm_coords_[3 * isite + 1],
                         solver.extra_qm_coords_[3 * isite + 2]};
    solver.domain->remap(wrapped);
    double site[3];
    if (solver.triclinic)
      solver.domain->x2lamda(wrapped, site);
    else
      for (int dim = 0; dim < 3; ++dim) site[dim] = wrapped[dim];

    double scaled[3] = {(site[0] - solver.boxlo[0]) * solver.delxinv,
                        (site[1] - solver.boxlo[1]) * solver.delyinv,
                        (site[2] - solver.boxlo[2]) * solver.delzinv};
    int idx[3];
    for (int dim = 0; dim < 3; ++dim) {
      idx[dim] = static_cast<int>(scaled[dim] + solver.shift) - GRID_OFFSET;
      while (idx[dim] >= ng[dim]) {
        idx[dim] -= ng[dim];
        scaled[dim] -= ng[dim];
      }
      while (idx[dim] < 0) {
        idx[dim] += ng[dim];
        scaled[dim] += ng[dim];
      }
    }
    if (idx[0] < solver.nxlo_in || idx[0] > solver.nxhi_in || idx[1] < solver.nylo_in ||
        idx[1] > solver.nyhi_in || idx[2] < solver.nzlo_in || idx[2] > solver.nzhi_in)
      continue;

    const FFT_SCALAR dx = idx[0] + solver.shiftone - scaled[0];
    const FFT_SCALAR dy = idx[1] + solver.shiftone - scaled[1];
    const FFT_SCALAR dz = idx[2] + solver.shiftone - scaled[2];
    solver.compute_rho1d(dx, dy, dz);
    const FFT_SCALAR z0 = solver.delvolinv * q;
    for (int n = solver.nlower; n <= solver.nupper; ++n) {
      const int mz = n + idx[2];
      const FFT_SCALAR y0 = z0 * solver.rho1d[2][n];
      for (int m = solver.nlower; m <= solver.nupper; ++m) {
        const int my = m + idx[1];
        const FFT_SCALAR x0 = y0 * solver.rho1d[1][m];
        for (int l = solver.nlower; l <= solver.nupper; ++l) {
          const int mx = l + idx[0];
          solver.density_brick[mz][my][mx] += x0 * solver.rho1d[0][l];
        }
      }
    }
  }
}

template <class Solver>
void QMMMGQCPPPMHelper<Solver>::build_mesh_sites(Solver &solver, MeshSites &mesh_sites)
{
  mesh_sites.resize(solver.atom->nlocal);
  for (int i = 0; i < solver.atom->nlocal; ++i) {
    double site[3], weights[3];
    int indices[3];
    solver.get_charge_site(i, site, indices, weights);
    if (solver.triclinic)
      solver.domain->x2lamda(site, mesh_sites[i].data());
    else
      for (int dim = 0; dim < 3; ++dim) mesh_sites[i][dim] = site[dim];
  }
}

template <class Solver>
void QMMMGQCPPPMHelper<Solver>::map_mesh_sites(Solver &solver, const MeshSites &mesh_sites)
{
  if (!std::isfinite(solver.boxlo[0]) || !std::isfinite(solver.boxlo[1]) ||
      !std::isfinite(solver.boxlo[2]))
    solver.error->one(FLERR, "Non-numeric box dimensions - simulation unstable");

  int out_of_range = 0;
  for (int i = 0; i < solver.atom->nlocal; ++i) {
    const auto &site = mesh_sites[i];
    const int nx =
        static_cast<int>((site[0] - solver.boxlo[0]) * solver.delxinv + solver.shift) - GRID_OFFSET;
    const int ny =
        static_cast<int>((site[1] - solver.boxlo[1]) * solver.delyinv + solver.shift) - GRID_OFFSET;
    const int nz =
        static_cast<int>((site[2] - solver.boxlo[2]) * solver.delzinv + solver.shift) - GRID_OFFSET;

    solver.part2grid[i][0] = nx;
    solver.part2grid[i][1] = ny;
    solver.part2grid[i][2] = nz;
    if (nx + solver.nlower < solver.nxlo_out || nx + solver.nupper > solver.nxhi_out ||
        ny + solver.nlower < solver.nylo_out || ny + solver.nupper > solver.nyhi_out ||
        nz + solver.nlower < solver.nzlo_out || nz + solver.nupper > solver.nzhi_out)
      out_of_range = 1;
  }

  if (out_of_range) solver.error->one(FLERR, "Out of range atoms - cannot compute PPPM");
}

template <class Solver>
void QMMMGQCPPPMHelper<Solver>::make_rho_group(Solver &solver, const MeshSites &mesh_sites,
                                               int source_groupbit, bool invert_source)
{
  std::memset(&(solver.density_brick[solver.nzlo_out][solver.nylo_out][solver.nxlo_out]), 0,
              solver.ngrid * sizeof(FFT_SCALAR));

  for (int i = 0; i < solver.atom->nlocal; ++i) {
    const bool in_source = !!(solver.atom->mask[i] & source_groupbit) != invert_source;
    if (!in_source) continue;

    const auto &site = mesh_sites[i];
    const int nx = solver.part2grid[i][0];
    const int ny = solver.part2grid[i][1];
    const int nz = solver.part2grid[i][2];
    const FFT_SCALAR dx = nx + solver.shiftone - (site[0] - solver.boxlo[0]) * solver.delxinv;
    const FFT_SCALAR dy = ny + solver.shiftone - (site[1] - solver.boxlo[1]) * solver.delyinv;
    const FFT_SCALAR dz = nz + solver.shiftone - (site[2] - solver.boxlo[2]) * solver.delzinv;

    solver.compute_rho1d(dx, dy, dz);
    const FFT_SCALAR z0 = solver.delvolinv * solver.atom->q[i];
    for (int n = solver.nlower; n <= solver.nupper; ++n) {
      const int mz = n + nz;
      const FFT_SCALAR y0 = z0 * solver.rho1d[2][n];
      for (int m = solver.nlower; m <= solver.nupper; ++m) {
        const int my = m + ny;
        const FFT_SCALAR x0 = y0 * solver.rho1d[1][m];
        for (int l = solver.nlower; l <= solver.nupper; ++l) {
          const int mx = l + nx;
          solver.density_brick[mz][my][mx] += x0 * solver.rho1d[0][l];
        }
      }
    }
  }
}

template <class Solver>
void QMMMGQCPPPMHelper<Solver>::project_group_potential(Solver &solver, const MeshSites &mesh_sites,
                                                        double *potential, int sensor_groupbit,
                                                        double scaleinv)
{
  for (int i = 0; i < solver.atom->nlocal; ++i) {
    if (!(solver.atom->mask[i] & sensor_groupbit)) continue;

    const auto &site = mesh_sites[i];
    const int nix = solver.part2grid[i][0];
    const int niy = solver.part2grid[i][1];
    const int niz = solver.part2grid[i][2];
    const FFT_SCALAR dix = nix + solver.shiftone - (site[0] - solver.boxlo[0]) * solver.delxinv;
    const FFT_SCALAR diy = niy + solver.shiftone - (site[1] - solver.boxlo[1]) * solver.delyinv;
    const FFT_SCALAR diz = niz + solver.shiftone - (site[2] - solver.boxlo[2]) * solver.delzinv;
    solver.compute_rho1d(dix, diy, diz);

    double value = 0.0;
    for (int ni = solver.nlower; ni <= solver.nupper; ++ni) {
      const double iz0 = solver.rho1d[2][ni];
      const int miz = ni + niz;
      for (int mi = solver.nlower; mi <= solver.nupper; ++mi) {
        const double iy0 = iz0 * solver.rho1d[1][mi];
        const int miy = mi + niy;
        for (int li = solver.nlower; li <= solver.nupper; ++li) {
          const int mix = li + nix;
          value += iy0 * solver.rho1d[0][li] * solver.u_brick[miz][miy][mix];
        }
      }
    }
    potential[i] = value * scaleinv;
  }
}

PPPMGQC::PPPMGQC(LAMMPS *lmp) : PPPM(lmp) {}

void PPPMGQC::compute(int eflag, int vflag)
{
  if (!extra_qm_charges_.empty() && !extra_qm_qsum_applied_) {
    for (const double q : extra_qm_charges_) {
      qsum += q;
      qsqsum += q * q;
    }
    extra_qm_qsum_applied_ = true;
  }
  PPPM::compute(eflag, vflag);
}

void PPPMGQC::make_rho()
{
  PPPM::make_rho();
  QMMMGQCPPPMHelper<PPPMGQC>::add_extra_qm_density(*this);
}

void PPPMGQC::compute_group_potential(double *potential, int sensor_groupbit, int source_groupbit,
                                      bool invert_source)
{
  QMMMGQCPPPMHelper<PPPMGQC>::compute_group_potential(*this, potential, sensor_groupbit,
                                                      source_groupbit, invert_source);
}

void PPPMGQC::project_last_solve_potential_and_sites(double *potential, int sensor_groupbit,
                                                     int n_sites, const double *site_coords,
                                                     double *site_potential, double *site_efield)
{
  QMMMGQCPPPMHelper<PPPMGQC>::project_last_solve_potential_and_sites(
      *this, potential, sensor_groupbit, n_sites, site_coords, site_potential, site_efield);
}

void PPPMGQC::set_extra_qm_sites(int n_sites, const double *coords, const double *charges)
{
  if (n_sites <= 0) {
    clear_extra_qm_sites();
    return;
  }
  extra_qm_coords_.assign(coords, coords + static_cast<std::size_t>(3) * n_sites);
  extra_qm_charges_.assign(charges, charges + static_cast<std::size_t>(n_sites));
  extra_qm_qsum_applied_ = false;
}

void PPPMGQC::clear_extra_qm_sites() noexcept
{
  extra_qm_coords_.clear();
  extra_qm_charges_.clear();
  extra_qm_qsum_applied_ = false;
}

int PPPMGQC::get_charge_site(int i, double *site, int *indices, double *weights)
{
  for (int dim = 0; dim < 3; ++dim) site[dim] = atom->x[i][dim];
  indices[0] = i;
  weights[0] = 1.0;
  return 1;
}

PPPMTIP4PGQC::PPPMTIP4PGQC(LAMMPS *lmp) : PPPMTIP4P(lmp) {}

void PPPMTIP4PGQC::compute(int eflag, int vflag)
{
  if (!extra_qm_charges_.empty() && !extra_qm_qsum_applied_) {
    for (const double q : extra_qm_charges_) {
      qsum += q;
      qsqsum += q * q;
    }
    extra_qm_qsum_applied_ = true;
  }
  PPPMTIP4P::compute(eflag, vflag);
}

void PPPMTIP4PGQC::make_rho()
{
  PPPMTIP4P::make_rho();
  QMMMGQCPPPMHelper<PPPMTIP4PGQC>::add_extra_qm_density(*this);
}

void PPPMTIP4PGQC::compute_group_potential(double *potential, int sensor_groupbit,
                                           int source_groupbit, bool invert_source)
{
  QMMMGQCPPPMHelper<PPPMTIP4PGQC>::compute_group_potential(*this, potential, sensor_groupbit,
                                                           source_groupbit, invert_source);
}

void PPPMTIP4PGQC::project_last_solve_potential_and_sites(double *potential, int sensor_groupbit,
                                                          int n_sites, const double *site_coords,
                                                          double *site_potential,
                                                          double *site_efield)
{
  QMMMGQCPPPMHelper<PPPMTIP4PGQC>::project_last_solve_potential_and_sites(
      *this, potential, sensor_groupbit, n_sites, site_coords, site_potential, site_efield);
}

void PPPMTIP4PGQC::set_extra_qm_sites(int n_sites, const double *coords, const double *charges)
{
  if (n_sites <= 0) {
    clear_extra_qm_sites();
    return;
  }
  extra_qm_coords_.assign(coords, coords + static_cast<std::size_t>(3) * n_sites);
  extra_qm_charges_.assign(charges, charges + static_cast<std::size_t>(n_sites));
  extra_qm_qsum_applied_ = false;
}

void PPPMTIP4PGQC::clear_extra_qm_sites() noexcept
{
  extra_qm_coords_.clear();
  extra_qm_charges_.clear();
  extra_qm_qsum_applied_ = false;
}

int PPPMTIP4PGQC::get_charge_site(int i, double *site, int *indices, double *weights)
{
  if (atom->type[i] != typeO) {
    for (int dim = 0; dim < 3; ++dim) site[dim] = atom->x[i][dim];
    indices[0] = i;
    weights[0] = 1.0;
    return 1;
  }

  int iH1 = atom->map(atom->tag[i] + 1);
  int iH2 = atom->map(atom->tag[i] + 2);
  if (iH1 == -1 || iH2 == -1) error->one(FLERR, "TIP4P hydrogen is missing");
  if (atom->type[iH1] != typeH || atom->type[iH2] != typeH)
    error->one(FLERR, "TIP4P hydrogen has incorrect atom type");

  iH1 = domain->closest_image(i, iH1);
  iH2 = domain->closest_image(i, iH2);
  for (int dim = 0; dim < 3; ++dim) {
    const double midpoint_delta =
        0.5 * (atom->x[iH1][dim] + atom->x[iH2][dim] - 2.0 * atom->x[i][dim]);
    site[dim] = atom->x[i][dim] + alpha * midpoint_delta;
  }

  indices[0] = i;
  indices[1] = iH1;
  indices[2] = iH2;
  weights[0] = 1.0 - alpha;
  weights[1] = 0.5 * alpha;
  weights[2] = 0.5 * alpha;
  return 3;
}
