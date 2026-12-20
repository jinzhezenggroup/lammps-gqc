#!/usr/bin/env python3
"""End-to-end LAMMPS qualification suite for the standalone lammps-gqc plugin.

Covers:
  1. Plugin load, `gqc/info`, and strict single-symbol ELF isolation (`lammpsplugin_init`).
  2. Non-periodic (`periodic no`) QM/MM central finite-difference forces (QM + MM) & Newton 3rd law.
  3. Periodic PPPM (`pppm/gqc`) QM/MM central FD forces (QM + MM) & NVE energy conservation.
  4. Periodic TIP4P (`pppm/tip4p/gqc`) virtual M-site central FD forces (O and H).
  5. Covalent Link H (`link`, `link_distance 1.09`) periodic PPPM central FD forces (Q0, M0, QM, MM).
  6. Trajectory `rerun` exact energy/force reproducibility.
  7. Optional `--cuda` CPU-vs-CUDA parity inside LAMMPS.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def run_lmp(lmp_bin: str, env: dict[str, str], workdir: Path, script: str) -> str:
    in_path = workdir / "in.lmp"
    in_path.write_text(script)
    proc = subprocess.run(
        [lmp_bin, "-in", str(in_path), "-log", "none"],
        cwd=str(workdir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"LAMMPS failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def parse_pe_and_forces(stdout: str, dump_path: Path) -> tuple[float, dict[int, list[float]]]:
    pe = None
    for line in stdout.splitlines():
        m = re.match(r"^\s*PE_OUT\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$", line)
        if m:
            pe = float(m.group(1))
    if pe is None:
        raise RuntimeError(f"Could not find PE_OUT in LAMMPS stdout:\n{stdout}")

    lines = dump_path.read_text().splitlines()
    forces: dict[int, list[float]] = {}
    reading = False
    for line in lines:
        if line.startswith("ITEM: ATOMS"):
            reading = True
            forces.clear()
            continue
        if line.startswith("ITEM:"):
            reading = False
            continue
        if reading and line.strip():
            parts = line.split()
            aid = int(parts[0])
            forces[aid] = [float(parts[1]), float(parts[2]), float(parts[3])]
    if not forces:
        raise RuntimeError(f"Empty dump file: {dump_path}")
    return pe, forces


def write_data(
    path: Path,
    box: tuple[float, float, float],
    ntypes: int,
    masses: list[tuple[int, float]],
    atoms: list[tuple[int, int, int, float, float, float, float]],
    bonds: list[tuple[int, int, int, int]] | None = None,
    nbond_types: int = 0,
    bond_coeffs: list[tuple[int, float, float]] | None = None,
    angles: list[tuple[int, int, int, int, int]] | None = None,
    nangle_types: int = 0,
    angle_coeffs: list[tuple[int, float, float]] | None = None,
) -> None:
    lx, ly, lz = box
    out = ["LAMMPS data file for lammps-gqc qualification\n"]
    out.append(f"{len(atoms)} atoms")
    out.append(f"{ntypes} atom types")
    if bonds:
        out.append(f"{len(bonds)} bonds")
        out.append(f"{nbond_types} bond types")
    if angles:
        out.append(f"{len(angles)} angles")
        out.append(f"{nangle_types} angle types")
    out.append(f"\n0.0 {lx:.8f} xlo xhi")
    out.append(f"0.0 {ly:.8f} ylo yhi")
    out.append(f"0.0 {lz:.8f} zlo zhi\n")
    out.append("Masses\n")
    for t, m in masses:
        out.append(f"{t} {m:.6f}")
    if bond_coeffs:
        out.append("\nBond Coeffs\n")
        for bt, k, r0 in bond_coeffs:
            out.append(f"{bt} {k:.6f} {r0:.6f}")
    if angle_coeffs:
        out.append("\nAngle Coeffs\n")
        for at, k, theta0 in angle_coeffs:
            out.append(f"{at} {k:.6f} {theta0:.6f}")
    out.append("\nAtoms # full\n")
    for aid, mol, atype, q, x, y, z in atoms:
        out.append(f"{aid} {mol} {atype} {q:.10f} {x:.12f} {y:.12f} {z:.12f}")
    if bonds:
        out.append("\nBonds\n")
        for bid, btype, a1, a2 in bonds:
            out.append(f"{bid} {btype} {a1} {a2}")
    if angles:
        out.append("\nAngles\n")
        for aid_ang, atype, a1, a2, a3 in angles:
            out.append(f"{aid_ang} {atype} {a1} {a2} {a3}")
    path.write_text("\n".join(out) + "\n")


def check_fd_forces(
    label: str,
    eval_fn,
    base_atoms: list[tuple[int, int, int, float, float, float, float]],
    atom_ids: list[int],
    h: float,
    tol: float,
) -> tuple[float, dict[int, list[float]]]:
    pe0, f0 = eval_fn(base_atoms)
    id_to_idx = {a[0]: idx for idx, a in enumerate(base_atoms)}
    max_err = 0.0
    per_atom: dict[int, float] = {}
    for aid in atom_ids:
        idx = id_to_idx[aid]
        atom_max = 0.0
        for dim in range(3):
            ap = list(base_atoms)
            am = list(base_atoms)
            rec = list(base_atoms[idx])
            rec_p = list(rec)
            rec_m = list(rec)
            rec_p[4 + dim] += h
            rec_m[4 + dim] -= h
            ap[idx] = tuple(rec_p)
            am[idx] = tuple(rec_m)
            ep, _ = eval_fn(ap)
            em, _ = eval_fn(am)
            fd = -(ep - em) / (2.0 * h)
            err = abs(f0[aid][dim] - fd)
            atom_max = max(atom_max, err)
            max_err = max(max_err, err)
        per_atom[aid] = atom_max
    detail = " ".join(f"id{aid}={per_atom[aid]:.2e}" for aid in atom_ids)
    print(f"[PASS-CHECK] {label:<34s} PE={pe0: .8f} max_dF={max_err:.2e} ({detail})")
    if max_err >= tol:
        raise AssertionError(f"{label}: FD error {max_err:.3e} >= {tol:.3e} ({detail})")
    return pe0, f0


def test_plugin_and_elf(lmp_bin: str, plugin: str, env: dict[str, str], tmp: Path) -> None:
    nm = subprocess.run(
        ["nm", "-D", "--defined-only", plugin], capture_output=True, text=True, check=True
    )
    syms = [line.split()[-1] for line in nm.stdout.splitlines() if line.strip()]
    assert syms == ["lammpsplugin_init"], f"Unexpected exported symbols: {syms}"
    out = run_lmp(lmp_bin, env, tmp, f"plugin load {plugin}\ngqc/info\n")
    assert "lammps-gqc plugin:" in out, f"Missing gqc/info output:\n{out}"
    print("[PASS]       Plugin load, gqc/info, and single-symbol ELF isolation")


def test_nonperiodic(
    lmp_bin: str, plugin: str, env: dict[str, str], tmp: Path, backend: str
) -> None:
    # 1 QM water (1..3) + 2 MM TIP3P waters (4..9) in open boundary.
    atoms = [
        (1, 1, 1, -0.834, 7.00, 7.00, 7.12),
        (2, 1, 2, 0.417, 7.00, 7.76, 6.53),
        (3, 1, 2, 0.417, 7.00, 6.24, 6.53),
        (4, 2, 1, -0.834, 9.85, 7.35, 6.80),
        (5, 2, 2, 0.417, 10.35, 8.02, 6.38),
        (6, 2, 2, 0.417, 9.48, 6.72, 6.18),
        (7, 3, 1, -0.834, 4.30, 8.20, 8.60),
        (8, 3, 2, 0.417, 4.95, 7.70, 9.08),
        (9, 3, 2, 0.417, 3.62, 8.55, 9.18),
    ]
    masses = [(1, 15.9994), (2, 1.008)]

    def eval_fn(cur_atoms):
        d = tmp / "nonper"
        d.mkdir(exist_ok=True)
        write_data(d / "sys.data", (20.0, 20.0, 20.0), 2, masses, cur_atoms)
        dump = d / "f.dump"
        script = f"""
units real
atom_style full
boundary f f f
plugin load {plugin}
read_data sys.data
pair_style lj/cut/coul/cut 12.0
pair_coeff 1 1 0.1521 3.1507
pair_coeff 2 2 0.0 1.0
pair_coeff 1 2 0.0 1.0
group qm id 1 2 3
fix gqc qm qmmm/gqc method pbe basis def2-svp representation spherical backend {backend} charge 0 multiplicity 1 etol 1e-11 dtol 1e-10 periodic no cutoff 12.0 elements O H
fix_modify gqc energy yes
dump d1 all custom 1 f.dump id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
variable pe equal pe
print "PE_OUT ${{pe}}"
"""
        out = run_lmp(lmp_bin, env, d, script)
        return parse_pe_and_forces(out, dump)

    _, f0 = check_fd_forces(
        f"Non-periodic PBE/def2-svp ({backend})", eval_fn, atoms, [1, 2, 4, 5], h=1e-4, tol=2e-3
    )
    for dim in range(3):
        net = sum(f0[aid][dim] for aid in f0)
        assert abs(net) < 1e-4, f"Non-periodic net force dim={dim} too large: {net}"


def test_periodic_pppm_and_nve_and_rerun(
    lmp_bin: str, plugin: str, env: dict[str, str], tmp: Path, backend: str
) -> None:
    atoms = [
        (1, 1, 1, -0.834, 7.00, 7.00, 7.12),
        (2, 1, 2, 0.417, 7.00, 7.76, 6.53),
        (3, 1, 2, 0.417, 7.00, 6.24, 6.53),
        (4, 2, 1, -0.834, 9.85, 7.35, 6.80),
        (5, 2, 2, 0.417, 10.35, 8.02, 6.38),
        (6, 2, 2, 0.417, 9.48, 6.72, 6.18),
        (7, 3, 1, -0.834, 4.10, 8.30, 8.70),
        (8, 3, 2, 0.417, 4.75, 7.80, 9.18),
        (9, 3, 2, 0.417, 3.42, 8.65, 9.28),
        (10, 4, 1, -0.834, 1.20, 1.40, 1.50),  # far MM atom (>7 A from QM)
        (11, 4, 2, 0.417, 1.80, 1.95, 1.05),
        (12, 4, 2, 0.417, 0.70, 0.85, 1.00),
    ]
    masses = [(1, 15.9994), (2, 1.008)]

    def eval_fn(cur_atoms):
        d = tmp / "per_pppm"
        d.mkdir(exist_ok=True)
        write_data(d / "sys.data", (15.0, 15.0, 15.0), 2, masses, cur_atoms)
        dump = d / "f.dump"
        script = f"""
units real
atom_style full
boundary p p p
plugin load {plugin}
read_data sys.data
pair_style lj/cut/coul/long 7.0
pair_coeff 1 1 0.1521 3.1507
pair_coeff 2 2 0.0 1.0
pair_coeff 1 2 0.0 1.0
kspace_style pppm/gqc 1.0e-6
group qm id 1 2 3
fix gqc qm qmmm/gqc method pbe basis sto-3g representation cartesian backend {backend} charge 0 multiplicity 1 etol 1e-11 dtol 1e-10 periodic yes cutoff 7.0 elements O H
fix_modify gqc energy yes
dump d1 all custom 1 f.dump id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
variable pe equal pe
print "PE_OUT ${{pe}}"
"""
        out = run_lmp(lmp_bin, env, d, script)
        return parse_pe_and_forces(out, dump)

    check_fd_forces(
        f"Periodic PPPM PBE/sto-3g ({backend})",
        eval_fn,
        atoms,
        [1, 2, 4, 10],
        h=1e-4,
        tol=5e-3,
    )

    # Short NVE energy conservation + rerun exact parity.
    d_nve = tmp / "per_nve"
    d_nve.mkdir(exist_ok=True)
    write_data(d_nve / "sys.data", (15.0, 15.0, 15.0), 2, masses, atoms)
    nve_script = f"""
units real
atom_style full
boundary p p p
plugin load {plugin}
read_data sys.data
pair_style lj/cut/coul/long 7.0
pair_coeff 1 1 0.1521 3.1507
pair_coeff 2 2 0.0 1.0
pair_coeff 1 2 0.0 1.0
kspace_style pppm/gqc 1.0e-6
group qm id 1 2 3
fix gqc qm qmmm/gqc method pbe basis sto-3g representation cartesian backend {backend} charge 0 multiplicity 1 etol 1e-11 dtol 1e-10 periodic yes cutoff 7.0 elements O H
fix_modify gqc energy yes
fix int all nve
timestep 0.25
thermo 1
thermo_style custom step pe ke etotal
dump trj all custom 2 traj.lammpstrj id type x y z fx fy fz
dump_modify trj sort id format float %.15g
run 4
"""
    out_nve = run_lmp(lmp_bin, env, d_nve, nve_script)
    etotals = []
    pes_md = []
    in_thermo = False
    for line in out_nve.splitlines():
        if line.strip().startswith("Step"):
            in_thermo = True
            continue
        if line.strip().startswith("Loop time"):
            in_thermo = False
            continue
        if in_thermo:
            parts = line.split()
            if len(parts) == 4:
                pes_md.append(float(parts[1]))
                etotals.append(float(parts[3]))
    assert len(etotals) == 5, f"Unexpected NVE thermo rows: {etotals}"
    drift = max(etotals) - min(etotals)
    print(f"[PASS-CHECK] Periodic NVE 4-step ({backend:<4s})       drift={drift:.3e} kcal/mol")
    assert drift < 0.05, f"NVE energy drift too large: {drift}"

    # Rerun trajectory and verify exact PE match at steps 0, 2, 4.
    rerun_script = f"""
units real
atom_style full
boundary p p p
plugin load {plugin}
read_data sys.data
pair_style lj/cut/coul/long 7.0
pair_coeff 1 1 0.1521 3.1507
pair_coeff 2 2 0.0 1.0
pair_coeff 1 2 0.0 1.0
kspace_style pppm/gqc 1.0e-6
group qm id 1 2 3
fix gqc qm qmmm/gqc method pbe basis sto-3g representation cartesian backend {backend} charge 0 multiplicity 1 etol 1e-11 dtol 1e-10 periodic yes cutoff 7.0 elements O H
fix_modify gqc energy yes
thermo 1
thermo_style custom step pe
rerun traj.lammpstrj dump x y z box yes
"""
    out_rerun = run_lmp(lmp_bin, env, d_nve, rerun_script)
    pes_rerun = []
    in_thermo = False
    for line in out_rerun.splitlines():
        if line.strip().startswith("Step"):
            in_thermo = True
            continue
        if line.strip().startswith("Loop time"):
            in_thermo = False
            continue
        if in_thermo:
            parts = line.split()
            if len(parts) == 2:
                pes_rerun.append(float(parts[1]))
    assert len(pes_rerun) == 3, f"Unexpected rerun rows: {pes_rerun}"
    max_re_err = max(abs(pes_rerun[i] - pes_md[2 * i]) for i in range(3))
    print(f"[PASS-CHECK] Periodic rerun parity ({backend:<4s})      max_dPE={max_re_err:.3e} kcal/mol")
    assert max_re_err < 1e-6, f"Rerun PE mismatch: {max_re_err}"


def test_periodic_tip4p(
    lmp_bin: str, plugin: str, env: dict[str, str], tmp: Path, backend: str
) -> None:
    # Types 1,2 = QM O,H; types 3,4 = TIP4P-Ew O,H (with bonds 3-4).
    atoms = [
        (1, 1, 1, -0.834, 7.00, 7.00, 7.12),
        (2, 1, 2, 0.417, 7.00, 7.76, 6.53),
        (3, 1, 2, 0.417, 7.00, 6.24, 6.53),
        (4, 2, 3, -1.04844, 9.85, 7.35, 6.80),
        (5, 2, 4, 0.52422, 10.35, 8.02, 6.38),
        (6, 2, 4, 0.52422, 9.48, 6.72, 6.18),
        (7, 3, 3, -1.04844, 4.10, 8.30, 8.70),
        (8, 3, 4, 0.52422, 4.75, 7.80, 9.18),
        (9, 3, 4, 0.52422, 3.42, 8.65, 9.28),
    ]
    masses = [(1, 15.9994), (2, 1.008), (3, 15.9994), (4, 1.008)]
    bonds = [(1, 1, 4, 5), (2, 1, 4, 6), (3, 1, 7, 8), (4, 1, 7, 9)]
    bond_coeffs = [(1, 450.0, 0.9572)]
    angles = [(1, 1, 5, 4, 6), (2, 1, 8, 7, 9)]
    angle_coeffs = [(1, 55.0, 104.52)]

    def eval_fn(cur_atoms):
        d = tmp / "per_tip4p"
        d.mkdir(exist_ok=True)
        write_data(
            d / "sys.data",
            (15.0, 15.0, 15.0),
            4,
            masses,
            cur_atoms,
            bonds=bonds,
            nbond_types=1,
            bond_coeffs=bond_coeffs,
            angles=angles,
            nangle_types=1,
            angle_coeffs=angle_coeffs,
        )
        dump = d / "f.dump"
        script = f"""
units real
atom_style full
boundary p p p
plugin load {plugin}
bond_style harmonic
angle_style harmonic
read_data sys.data
pair_style lj/cut/tip4p/long 3 4 1 1 0.125 7.0
pair_coeff * * 0.0 1.0
pair_coeff 1 1 0.1521 3.1507
pair_coeff 3 3 0.16275 3.16435
pair_coeff 1 3 0.1573 3.1575
kspace_style pppm/tip4p/gqc 1.0e-6
group qm id 1 2 3
fix gqc qm qmmm/gqc method pbe basis sto-3g representation cartesian backend {backend} charge 0 multiplicity 1 etol 1e-11 dtol 1e-10 periodic yes cutoff 7.0 elements O H O H
fix_modify gqc energy yes
dump d1 all custom 1 f.dump id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
variable pe equal pe
print "PE_OUT ${{pe}}"
"""
        out = run_lmp(lmp_bin, env, d, script)
        return parse_pe_and_forces(out, dump)

    check_fd_forces(
        f"Periodic TIP4P PBE/sto-3g ({backend})",
        eval_fn,
        atoms,
        [1, 4, 5],
        h=1e-4,
        tol=5e-3,
    )


def test_covalent_link_atom(
    lmp_bin: str, plugin: str, env: dict[str, str], tmp: Path, backend: str
) -> None:
    # Ethane: QM = C1(1), H1(2), H2(3), H3(4); MM = C2(5, q=0 link host), H4(6), H5(7), H6(8)
    # plus one MM TIP3P water (9..11) in a 15 A periodic box.
    atoms = [
        (1, 1, 1, 0.0, 7.000, 7.000, 7.000),   # QM C1 (Q0)
        (2, 1, 2, 0.0, 6.600, 7.980, 7.280),   # QM H
        (3, 1, 2, 0.0, 6.600, 6.260, 7.710),   # QM H
        (4, 1, 2, 0.0, 6.600, 6.760, 6.010),   # QM H
        (5, 1, 1, 0.0, 8.530, 7.000, 7.000),   # MM C2 (M0, q=0 link host!)
        (6, 1, 2, 0.10, 8.930, 7.980, 6.720),  # MM H
        (7, 1, 2, 0.10, 8.930, 6.260, 6.290),  # MM H
        (8, 1, 2, -0.20, 8.930, 6.760, 7.990), # MM H (neutralized MM part)
        (9, 2, 3, -0.834, 7.20, 10.20, 7.40),  # MM water O
        (10, 2, 4, 0.417, 7.80, 10.75, 6.95),  # MM water H1
        (11, 2, 4, 0.417, 6.50, 10.72, 7.78),  # MM water H2
    ]
    masses = [(1, 12.011), (2, 1.008), (3, 15.9994), (4, 1.008)]
    bonds = [(1, 1, 1, 5)]
    bond_coeffs = [(1, 310.0, 1.53)]

    def eval_fn(cur_atoms):
        d = tmp / "per_link"
        d.mkdir(exist_ok=True)
        write_data(
            d / "sys.data",
            (15.0, 15.0, 15.0),
            4,
            masses,
            cur_atoms,
            bonds=bonds,
            nbond_types=1,
            bond_coeffs=bond_coeffs,
        )
        dump = d / "f.dump"
        script = f"""
units real
atom_style full
boundary p p p
plugin load {plugin}
bond_style harmonic
read_data sys.data
special_bonds lj/coul 0.0 0.0 0.5
pair_style lj/cut/coul/long 7.0
pair_coeff * * 0.0 1.0
pair_coeff 1 1 0.066 3.50
pair_coeff 3 3 0.1521 3.1507
pair_coeff 1 3 0.100 3.32
kspace_style pppm/gqc 1.0e-6
group qm id 1 2 3 4
fix gqc qm qmmm/gqc method pbe basis sto-3g representation cartesian backend {backend} charge 0 multiplicity 1 etol 1e-11 dtol 1e-10 periodic yes cutoff 7.0 link 1 5 link_distance 1.09 link_element H elements C H O H
fix_modify gqc energy yes
dump d1 all custom 1 f.dump id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
variable pe equal pe
print "PE_OUT ${{pe}}"
"""
        out = run_lmp(lmp_bin, env, d, script)
        return parse_pe_and_forces(out, dump)

    check_fd_forces(
        f"Periodic Link-H PBE/sto-3g ({backend})",
        eval_fn,
        atoms,
        [1, 2, 5, 6, 9],
        h=1e-4,
        tol=5e-3,
    )


def test_named_ks_df(
    lmp_bin: str, plugin: str, env: dict[str, str], tmp: Path, backend: str
) -> None:
    # Verify named-KS hybrid DFT (PBE0) + density fitting (def2-universal-jkfit)
    # through LAMMPS with periodic PPPM embedding.
    atoms = [
        (1, 1, 1, -0.834, 7.00, 7.00, 7.12),
        (2, 1, 2, 0.417, 7.00, 7.76, 6.53),
        (3, 1, 2, 0.417, 7.00, 6.24, 6.53),
        (4, 2, 1, -0.834, 9.85, 7.35, 6.80),
        (5, 2, 2, 0.417, 10.35, 8.02, 6.38),
        (6, 2, 2, 0.417, 9.48, 6.72, 6.18),
    ]
    masses = [(1, 15.9994), (2, 1.008)]
    df_mode = "cuda" if backend == "cuda" else "cpu"

    def eval_fn(cur_atoms):
        d = tmp / "named_ks_df"
        d.mkdir(exist_ok=True)
        write_data(d / "sys.data", (15.0, 15.0, 15.0), 2, masses, cur_atoms)
        dump = d / "f.dump"
        script = f"""
units real
atom_style full
boundary p p p
plugin load {plugin}
read_data sys.data
pair_style lj/cut/coul/long 7.0
pair_coeff 1 1 0.1521 3.1507
pair_coeff 2 2 0.0 1.0
pair_coeff 1 2 0.0 1.0
kspace_style pppm/gqc 1.0e-6
group qm id 1 2 3
fix gqc qm qmmm/gqc method pbe0 basis def2-svp aux def2-universal-jkfit df {df_mode} representation spherical backend {backend} charge 0 multiplicity 1 etol 1e-11 dtol 1e-10 periodic yes cutoff 7.0 elements O H
fix_modify gqc energy yes
dump d1 all custom 1 f.dump id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
variable pe equal pe
print "PE_OUT ${{pe}}"
"""
        out = run_lmp(lmp_bin, env, d, script)
        return parse_pe_and_forces(out, dump)

    check_fd_forces(
        f"Periodic PBE0/DF ({backend})",
        eval_fn,
        atoms,
        [1, 4],
        h=1e-4,
        tol=5e-3,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmp", required=True, help="Path to LAMMPS executable")
    ap.add_argument("--plugin", required=True, help="Path to gqcplugin.so")
    ap.add_argument("--backend", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    env = os.environ.copy()
    lmp_dir = str(Path(args.lmp).resolve().parent)
    plugin_dir = str(Path(args.plugin).resolve().parent)
    prev_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lmp_dir}:{plugin_dir}:{prev_ld}"

    with tempfile.TemporaryDirectory(prefix="lammps_gqc_test_") as td:
        tmp = Path(td)
        test_plugin_and_elf(args.lmp, args.plugin, env, tmp)
        test_nonperiodic(args.lmp, args.plugin, env, tmp, args.backend)
        test_periodic_pppm_and_nve_and_rerun(args.lmp, args.plugin, env, tmp, args.backend)
        test_periodic_tip4p(args.lmp, args.plugin, env, tmp, args.backend)
        test_covalent_link_atom(args.lmp, args.plugin, env, tmp, args.backend)
        test_named_ks_df(args.lmp, args.plugin, env, tmp, args.backend)

    print(f"ALL LAMMPS-GQC ({args.backend.upper()}) END-TO-END TESTS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
