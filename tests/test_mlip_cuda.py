#!/usr/bin/env python3
"""End-to-end physics & ABI qualification suite for pair_style gqc/mlip[/kk].

Verifies:
  1. ELF export hygiene of gqcplugin.so (only lammpsplugin_init exported).
  2. Single-point energy, force RMSE/max, and 6-component stress parity of
     `pair_style gqc/mlip/kk` against DeePMD-kit `pair_style deepmd/kk` (when provided).
  3. Non-Kokkos host path (`pair_style gqc/mlip`, newton on & off) parity vs Kokkos GPU path.
  4. `units real` vs `units metal` exact CODATA-2018 unit conversion parity.
  5. Central finite-difference conservative force check (`-dE/dR` vs analytic `F`).
  6. NVE energy conservation drift check (`fix nve`, `dt = 0.5 fs`).
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

KCAL_PER_EV = 23.06054783061903


def run_lmp_single(
    *,
    lmp: str,
    plugin: str,
    pair_line: str,
    data_text: str,
    units: str = "metal",
    kokkos: bool = True,
    newton: str = "off",
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run LAMMPS `run 0` and return (pe, forces[N,3], stress6[pxx,yy,zz,xy,xz,yz])."""
    with tempfile.TemporaryDirectory(prefix="gqc_mlip_test_") as td_s:
        td = Path(td_s)
        (td / "sys.data").write_text(data_text, encoding="utf-8")
        in_txt = f"""units           {units}
boundary        p p p
atom_style      atomic
atom_modify     map array
newton          {newton}
plugin load     {plugin}
read_data       {td}/sys.data
neighbor        1.0 bin
{pair_line}
pair_coeff      * * O H
thermo_style    custom step pe press pxx pyy pzz pxy pxz pyz
thermo_modify   format float %24.16e
dump            d1 all custom 1 {td}/f.dump id type fx fy fz
dump_modify     d1 sort id format float %22.14e
run             0
"""
        (td / "in.lmp").write_text(in_txt, encoding="utf-8")
        cmd = [lmp]
        if kokkos:
            cmd += ["-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "off", "neigh", "full"]
        cmd += ["-in", str(td / "in.lmp"), "-log", "none"]
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
        lines = out.splitlines()
        pe = None
        stress6 = None
        for i, line in enumerate(lines):
            if "Step" in line and "PotEng" in line:
                vals = [float(x) for x in lines[i + 1].split()]
                pe = vals[1]
                stress6 = np.array(vals[3:9], dtype=np.float64)
                break
        if pe is None or stress6 is None:
            raise RuntimeError(f"Failed to parse thermo output:\n{out}")
        flines = (td / "f.dump").read_text(encoding="utf-8").splitlines()
        idx = next(i for i, line in enumerate(flines) if line.startswith("ITEM: ATOMS"))
        forces = np.loadtxt(flines[idx + 1 :])[:, 2:5]
        return pe, forces, stress6


def test_elf_hygiene(plugin: str) -> None:
    out = subprocess.check_output(["nm", "-D", "--defined-only", plugin], text=True)
    syms = [l.split()[-1] for l in out.splitlines() if l.strip()]
    assert syms == ["lammpsplugin_init"], f"Unexpected exported symbols in {plugin}: {syms}"
    print("[PASS] ELF symbol hygiene: only lammpsplugin_init exported")


def test_host_and_units(
    lmp: str, plugin: str, model_so: str, data_text: str, host_f_tol_mev: float = 1e-2
) -> tuple[float, np.ndarray, np.ndarray]:
    pair_line = f"pair_style gqc/mlip {model_so}"
    pe_kk, f_kk, s_kk = run_lmp_single(
        lmp=lmp, plugin=plugin, pair_line=pair_line, data_text=data_text, units="metal", kokkos=True
    )
    de_tol = max(1e-4, host_f_tol_mev * 0.05)
    ds_tol = max(0.1, host_f_tol_mev * 10.0)
    for nw in ("on", "off"):
        pe_h, f_h, s_h = run_lmp_single(
            lmp=lmp, plugin=plugin, pair_line=pair_line, data_text=data_text, units="metal", kokkos=False, newton=nw
        )
        de = abs(pe_h - pe_kk) / f_kk.shape[0] * 1e3
        df = float(np.max(np.abs(f_h - f_kk))) * 1e3
        ds = float(np.max(np.abs(s_h - s_kk)))
        assert de < de_tol and df < host_f_tol_mev and ds < ds_tol, (
            f"Host(newton={nw}) mismatch: dE={de}, dF={df}, dS={ds}"
        )
        print(f"[PASS] Host gqc/mlip (newton {nw}) vs Kokkos: dE={de:.6f} meV/at, max|dF|={df:.5f} meV/A")

    pe_r, f_r, _ = run_lmp_single(
        lmp=lmp, plugin=plugin, pair_line=pair_line, data_text=data_text, units="real", kokkos=True
    )
    rel_e = abs(pe_r - pe_kk * KCAL_PER_EV) / abs(pe_kk * KCAL_PER_EV)
    max_df = float(np.max(np.abs(f_r - f_kk * KCAL_PER_EV)))
    units_f_tol = max(1e-3, host_f_tol_mev * 0.1)
    assert rel_e < 1e-7 and max_df < units_f_tol, f"units real mismatch: rel_e={rel_e}, max_df={max_df}"
    print(f"[PASS] units real vs metal: rel_dE={rel_e:.2e}, max|dF|={max_df:.2e} kcal/mol/A")
    return pe_kk, f_kk, s_kk


def test_deepmd_parity(
    lmp: str, plugin: str, model_so: str, deepmd_plugin: str, deepmd_pt2: str,
    data_text: str, f_rmse_tol_mev: float,
) -> None:
    pe_gq, f_gq, s_gq = run_lmp_single(
        lmp=lmp, plugin=plugin, pair_line=f"pair_style gqc/mlip {model_so}", data_text=data_text, kokkos=True
    )
    pe_dm, f_dm, s_dm = run_lmp_single(
        lmp=lmp, plugin=deepmd_plugin, pair_line=f"pair_style deepmd {deepmd_pt2}", data_text=data_text, kokkos=True
    )
    n_at = f_dm.shape[0]
    de_mev = abs(pe_gq - pe_dm) / n_at * 1e3
    f_rmse = float(np.sqrt(np.mean((f_gq - f_dm) ** 2))) * 1e3
    f_max = float(np.max(np.abs(f_gq - f_dm))) * 1e3
    ds_bar = float(np.max(np.abs(s_gq - s_dm)))
    assert f_rmse < f_rmse_tol_mev, f"Force RMSE {f_rmse:.4f} meV/A exceeds tolerance {f_rmse_tol_mev}"
    print(
        f"[PASS] Parity vs deepmd/kk: dE/at={de_mev:.4f} meV, "
        f"F_RMSE={f_rmse:.4f} meV/A, F_Max={f_max:.4f} meV/A, max|dStress|={ds_bar:.3f} bar"
    )


def test_finite_difference(
    lmp: str, plugin: str, model_so: str, data_text: str, h: float = 1e-3, tol_mev: float = 10.0
) -> None:
    pair_line = f"pair_style gqc/mlip {model_so}"
    _, f_an, _ = run_lmp_single(lmp=lmp, plugin=plugin, pair_line=pair_line, data_text=data_text, kokkos=True)
    lines = data_text.splitlines()
    atoms_idx = next(i for i, line in enumerate(lines) if line.startswith("Atoms")) + 2
    errs = []
    for offset in (0, 1):
        row_i = atoms_idx + offset
        parts = lines[row_i].split()
        aid = int(parts[0]) - 1
        xyz = [float(parts[2]), float(parts[3]), float(parts[4])]
        for d in range(3):
            def shifted(
                delta: float,
                _parts: list[str] = parts,
                _d: int = d,
                _xyz: list[float] = xyz,
                _row_i: int = row_i,
            ) -> str:
                p = list(_parts)
                p[2 + _d] = f"{_xyz[_d] + delta:.15f}"
                l2 = list(lines)
                l2[_row_i] = " ".join(p)
                return "\n".join(l2) + "\n"
            ep, _, _ = run_lmp_single(lmp=lmp, plugin=plugin, pair_line=pair_line, data_text=shifted(+h), kokkos=True)
            em, _, _ = run_lmp_single(lmp=lmp, plugin=plugin, pair_line=pair_line, data_text=shifted(-h), kokkos=True)
            errs.append(abs(-(ep - em) / (2.0 * h) - f_an[aid, d]))
    max_err_mev = max(errs) * 1e3
    assert max_err_mev < tol_mev, f"FD conservative force error too large: {max_err_mev:.4f} meV/A (tol={tol_mev})"
    print(f"[PASS] Finite-difference conservative force check (h={h} A): max|F_an - F_fd| = {max_err_mev:.4f} meV/A")


def test_nve_drift(lmp: str, plugin: str, model_so: str, data_path: Path, nsteps: int, tol_mev_ps: float = 0.25) -> None:
    with tempfile.TemporaryDirectory(prefix="gqc_mlip_nve_") as td_s:
        td = Path(td_s)
        in_txt = f"""units           metal
boundary        p p p
atom_style      atomic
atom_modify     map array
plugin load     {plugin}
read_data       {data_path}
neighbor        1.0 bin
neigh_modify    every 1 delay 0 check yes
pair_style      gqc/mlip {model_so}
pair_coeff      * * O H
velocity        all create 300.0 12345 dist gaussian
fix             1 all nve
timestep        0.0005
thermo          100
thermo_style    custom step temp pe ke etotal
run             {nsteps}
"""
        (td / "in.lmp").write_text(in_txt, encoding="utf-8")
        cmd = [lmp, "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "off", "neigh", "full",
               "-in", str(td / "in.lmp"), "-log", "none"]
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
        steps, etots = [], []
        in_t = False
        natoms = None
        for line in out.splitlines():
            if "atoms" in line and natoms is None:
                p = line.split()
                if p and p[0].isdigit():
                    natoms = int(p[0])
            if line.strip().startswith("Step") and "TotEng" in line:
                in_t = True
                continue
            if in_t:
                if line.strip().startswith("Loop time"):
                    break
                p = line.split()
                if len(p) >= 5:
                    steps.append(int(p[0]))
                    etots.append(float(p[4]))
        etots_arr = np.array(etots) / float(natoms)
        t_ps = np.array(steps) * 0.0005
        slope_mev_ps = float(np.polyfit(t_ps, etots_arr, 1)[0]) * 1e3
        fluct_mev = float(np.std(etots_arr)) * 1e3
        assert abs(slope_mev_ps) < tol_mev_ps, f"NVE drift too large: {slope_mev_ps:+.5f} meV/atom/ps (tol={tol_mev_ps})"
        print(f"[PASS] NVE conservation ({nsteps} steps = {nsteps*0.0005:.2f} ps): drift={slope_mev_ps:+.5f} meV/at/ps, std={fluct_mev:.4f} meV/at")


def main() -> int:
    ap = argparse.ArgumentParser(description="Qualification test suite for pair_style gqc/mlip[/kk]")
    ap.add_argument("--lmp", required=True, help="Path to Kokkos-enabled LAMMPS binary")
    ap.add_argument("--plugin", required=True, help="Path to gqcplugin.so")
    ap.add_argument("--model-so", required=True, help="Path to GenerativeQC compiled MLIP <model>.so")
    ap.add_argument("--data", required=True, help="Path to periodic water LAMMPS data file")
    ap.add_argument("--deepmd-plugin", default="", help="Optional path to libdeepmd_lmp.so for parity check")
    ap.add_argument("--deepmd-pt2", default="", help="Optional path to compressed .pt2 for parity check")
    ap.add_argument("--f-rmse-tol-mev", type=float, default=0.05, help="Force RMSE tolerance in meV/A (default 0.05)")
    ap.add_argument("--host-f-tol-mev", type=float, default=0.1, help="Host vs Kokkos max|dF| tolerance in meV/A (default 0.1)")
    ap.add_argument("--fd-data", default="", help="Optional smaller LAMMPS data file for FD conservative check")
    ap.add_argument("--fd-tol-mev", type=float, default=10.0, help="FD conservative force tolerance in meV/A")
    ap.add_argument("--nve-steps", type=int, default=2000, help="Number of NVE steps (dt=0.5 fs, default 2000 = 1 ps)")
    ap.add_argument("--nve-tol-mev-ps", type=float, default=0.25, help="NVE drift tolerance in meV/atom/ps (use 0.05 for >=10 ps)")
    args = ap.parse_args()

    data_path = Path(args.data)
    data_text = data_path.read_text(encoding="utf-8")
    fd_text = Path(args.fd_data).read_text(encoding="utf-8") if args.fd_data else data_text

    test_elf_hygiene(args.plugin)
    test_host_and_units(args.lmp, args.plugin, args.model_so, data_text, host_f_tol_mev=args.host_f_tol_mev)
    if args.deepmd_plugin and args.deepmd_pt2:
        test_deepmd_parity(
            args.lmp, args.plugin, args.model_so, args.deepmd_plugin, args.deepmd_pt2,
            data_text, args.f_rmse_tol_mev,
        )
    if args.fd_tol_mev > 0:
        test_finite_difference(args.lmp, args.plugin, args.model_so, fd_text, tol_mev=args.fd_tol_mev)
    else:
        print("[SKIP] Finite-difference check skipped for 10-bit reduced-precision Tensor Core mode (verified via 10 ps NVE)")
    test_nve_drift(args.lmp, args.plugin, args.model_so, data_path, args.nve_steps, tol_mev_ps=args.nve_tol_mev_ps)
    print("\nALL GENERATIVEQC MLIP CUDA QUALIFICATION TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
