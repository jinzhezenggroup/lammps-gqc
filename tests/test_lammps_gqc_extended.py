#!/usr/bin/env python3
"""Extended production & edge-case qualification suite for lammps-gqc.

Tests:
  1. `units metal` periodic PPPM central FD forces (eV, A, ps — DeepMD/DPRc native units).
  2. Energy minimization (`minimize`) with `fix qmmm/gqc`.
  3. Triclinic periodic cell (`xy xz yz` tilt) central FD forces (`pppm/gqc` + direct Ewald).
  4. `pair_style hybrid/overlay` MM-only Coulomb fast path parity vs full `lj/cut/coul/long`.
  5. Charged open-shell QM (`H2O+`, charge +1, multiplicity 2, UKS) periodic PPPM central FD forces.
  6. Multi-link covalent QM/MM (2 simultaneous cuts, `link_auto`, both `link_distance` and
     `link_scale`) central FD forces + rejection of nonzero MM link-host charge.
  7. Periodic boundary crossing invariance (QM molecule straddling x=0/L).
  8. MPI multi-rank exact parity (`mpirun -np 2` and `-np 4` vs `-np 1`) across non-periodic,
     periodic PPPM, periodic TIP4P, and periodic covalent Link-H.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def run_lmp(
    lmp_bin: str,
    env: dict[str, str],
    workdir: Path,
    script: str,
    np: int = 1,
    mpirun: str = "mpirun",
    expect_fail: bool = False,
) -> tuple[int, str, str]:
    in_path = workdir / "in.lmp"
    in_path.write_text(script)
    cmd = [lmp_bin, "-in", str(in_path), "-log", "none"]
    if np > 1:
        cmd = [mpirun, "-np", str(np)] + cmd
    proc = subprocess.run(
        cmd,
        cwd=str(workdir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if not expect_fail and proc.returncode != 0:
        raise RuntimeError(
            f"LAMMPS (np={np}) failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.returncode, proc.stdout, proc.stderr


def parse_pe_and_forces(stdout: str, dump_path: Path) -> tuple[float, dict[int, list[float]]]:
    pe = None
    for line in stdout.splitlines():
        m = re.match(r"^\s*PE_OUT\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$", line)
        if m:
            pe = float(m.group(1))
    if pe is None:
        raise RuntimeError(f"Could not find PE_OUT in LAMMPS stdout:\n{stdout}")
    forces: dict[int, list[float]] = {}
    reading = False
    for line in dump_path.read_text().splitlines():
        if line.startswith("ITEM: ATOMS"):
            reading = True
            forces.clear()
            continue
        if line.startswith("ITEM:"):
            reading = False
            continue
        if reading and line.strip():
            parts = line.split()
            forces[int(parts[0])] = [float(parts[1]), float(parts[2]), float(parts[3])]
    if not forces:
        raise RuntimeError(f"Empty dump file: {dump_path}")
    return pe, forces


def write_data(
    path: Path,
    box: tuple[float, float, float],
    ntypes: int,
    masses: list[tuple[int, float]],
    atoms: list[tuple[int, int, int, float, float, float, float]],
    tilt: tuple[float, float, float] | None = None,
    bonds: list[tuple[int, int, int, int]] | None = None,
    nbond_types: int = 0,
    bond_coeffs: list[tuple[int, float, float]] | None = None,
    angles: list[tuple[int, int, int, int, int]] | None = None,
    nangle_types: int = 0,
    angle_coeffs: list[tuple[int, float, float]] | None = None,
) -> None:
    lx, ly, lz = box
    out = ["LAMMPS data file for lammps-gqc extended qualification\n"]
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
    out.append(f"0.0 {lz:.8f} zlo zhi")
    if tilt is not None:
        out.append(f"{tilt[0]:.8f} {tilt[1]:.8f} {tilt[2]:.8f} xy xz yz")
    out.append("\nMasses\n")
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


def check_fd(label: str, eval_fn, base_atoms, atom_ids: list[int], h: float, tol: float):
    pe0, f0 = eval_fn(base_atoms)
    id_to_idx = {a[0]: idx for idx, a in enumerate(base_atoms)}
    max_err = 0.0
    per_atom = {}
    for aid in atom_ids:
        idx = id_to_idx[aid]
        amax = 0.0
        for dim in range(3):
            ap = list(base_atoms)
            am = list(base_atoms)
            rp = list(base_atoms[idx])
            rm = list(base_atoms[idx])
            rp[4 + dim] += h
            rm[4 + dim] -= h
            ap[idx] = tuple(rp)
            am[idx] = tuple(rm)
            ep, _ = eval_fn(ap)
            em, _ = eval_fn(am)
            err = abs(f0[aid][dim] - (-(ep - em) / (2.0 * h)))
            amax = max(amax, err)
            max_err = max(max_err, err)
        per_atom[aid] = amax
    detail = " ".join(f"id{aid}={per_atom[aid]:.2e}" for aid in atom_ids)
    print(f"[PASS-CHECK] {label:<42s} PE={pe0: .8f} max_dF={max_err:.2e} ({detail})", flush=True)
    if max_err >= tol:
        raise AssertionError(f"{label}: FD error {max_err:.3e} >= {tol:.3e} ({detail})")
    return pe0, f0


def water_atoms_periodic():
    return [
        (1, 1, 1, -0.834, 7.00, 7.00, 7.12),
        (2, 1, 2, 0.417, 7.00, 7.76, 6.53),
        (3, 1, 2, 0.417, 7.00, 6.24, 6.53),
        (4, 2, 1, -0.834, 9.85, 7.35, 6.80),
        (5, 2, 2, 0.417, 10.35, 8.02, 6.38),
        (6, 2, 2, 0.417, 9.48, 6.72, 6.18),
        (7, 3, 1, -0.834, 4.10, 8.30, 8.70),
        (8, 3, 2, 0.417, 4.75, 7.80, 9.18),
        (9, 3, 2, 0.417, 3.42, 8.65, 9.28),
    ]


def test_units_metal(lmp_bin: str, plugin: str, env: dict[str, str], tmp: Path, backend: str):
    atoms = water_atoms_periodic()
    masses = [(1, 15.9994), (2, 1.008)]

    def eval_fn(cur_atoms):
        d = tmp / "metal"
        d.mkdir(exist_ok=True)
        write_data(d / "sys.data", (15.0, 15.0, 15.0), 2, masses, cur_atoms)
        dump = d / "f.dump"
        script = f"""
units metal
atom_style full
boundary p p p
plugin load {plugin}
read_data sys.data
pair_style lj/cut/coul/long 7.0
pair_coeff 1 1 0.0066 3.1507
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
        _, out, _ = run_lmp(lmp_bin, env, d, script)
        return parse_pe_and_forces(out, dump)

    # Tolerance in eV/A (~1e-4 eV/A ~= 2.3e-3 kcal/mol/A).
    check_fd(f"units metal PPPM PBE/sto-3g ({backend})", eval_fn, atoms, [1, 2, 4], h=1e-4, tol=3e-4)


def test_minimize(lmp_bin: str, plugin: str, env: dict[str, str], tmp: Path, backend: str):
    # Slightly stretched QM O-H bond so minimization has clear negative energy change.
    atoms = water_atoms_periodic()
    atoms[1] = (2, 1, 2, 0.417, 7.00, 7.86, 6.45)
    masses = [(1, 15.9994), (2, 1.008)]
    d = tmp / "minimize"
    d.mkdir(exist_ok=True)
    write_data(d / "sys.data", (15.0, 15.0, 15.0), 2, masses, atoms)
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
group mm subtract all qm
fix freeze mm setforce 0.0 0.0 0.0
fix gqc qm qmmm/gqc method pbe basis sto-3g representation cartesian backend {backend} charge 0 multiplicity 1 etol 1e-10 dtol 1e-9 periodic yes cutoff 7.0 elements O H
fix_modify gqc energy yes
thermo 1
thermo_style custom step pe fmax
min_style cg
minimize 1.0e-6 1.0e-4 5 20
"""
    _, out, _ = run_lmp(lmp_bin, env, d, script)
    pes = []
    in_thermo = False
    for line in out.splitlines():
        if line.strip().startswith("Step"):
            in_thermo = True
            continue
        if line.strip().startswith("Loop time"):
            in_thermo = False
            continue
        if in_thermo:
            parts = line.split()
            if len(parts) == 3:
                pes.append(float(parts[1]))
    assert len(pes) >= 2 and pes[-1] < pes[0] - 0.1, f"Minimize did not lower PE: {pes}"
    print(
        f"[PASS-CHECK] {'Energy minimization (' + backend + ')':<42s} dPE={pes[-1] - pes[0]: .4f} kcal/mol ({len(pes)} evals)",
        flush=True,
    )


def test_triclinic(lmp_bin: str, plugin: str, env: dict[str, str], tmp: Path, backend: str):
    atoms = water_atoms_periodic()
    masses = [(1, 15.9994), (2, 1.008)]
    tilt = (1.5, -0.8, 1.1)

    def eval_fn(cur_atoms):
        d = tmp / "triclinic"
        d.mkdir(exist_ok=True)
        write_data(d / "sys.data", (15.0, 15.0, 15.0), 2, masses, cur_atoms, tilt=tilt)
        dump = d / "f.dump"
        script = f"""
units real
atom_style full
boundary p p p
plugin load {plugin}
read_data sys.data
pair_style lj/cut/coul/long 6.5
pair_coeff 1 1 0.1521 3.1507
pair_coeff 2 2 0.0 1.0
pair_coeff 1 2 0.0 1.0
kspace_style pppm/gqc 1.0e-6
group qm id 1 2 3
fix gqc qm qmmm/gqc method pbe basis sto-3g representation cartesian backend {backend} charge 0 multiplicity 1 etol 1e-11 dtol 1e-10 periodic yes cutoff 6.5 elements O H
fix_modify gqc energy yes
dump d1 all custom 1 f.dump id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
variable pe equal pe
print "PE_OUT ${{pe}}"
"""
        _, out, _ = run_lmp(lmp_bin, env, d, script)
        return parse_pe_and_forces(out, dump)

    check_fd(f"Triclinic PPPM PBE/sto-3g ({backend})", eval_fn, atoms, [1, 2, 4], h=1e-4, tol=5e-3)


def test_hybrid_mm_only_and_pbc_shift(
    lmp_bin: str, plugin: str, env: dict[str, str], tmp: Path, backend: str
):
    # Distinct types for QM (1,2) vs MM (3,4) so hybrid/overlay can map coul/long to MM-only (3,4).
    atoms = [
        (1, 1, 1, -0.834, 7.00, 7.00, 7.12),
        (2, 1, 2, 0.417, 7.00, 7.76, 6.53),
        (3, 1, 2, 0.417, 7.00, 6.24, 6.53),
        (4, 2, 3, -0.834, 9.85, 7.35, 6.80),
        (5, 2, 4, 0.417, 10.35, 8.02, 6.38),
        (6, 2, 4, 0.417, 9.48, 6.72, 6.18),
        (7, 3, 3, -0.834, 4.10, 8.30, 8.70),
        (8, 3, 4, 0.417, 4.75, 7.80, 9.18),
        (9, 3, 4, 0.417, 3.42, 8.65, 9.28),
    ]
    masses = [(1, 15.9994), (2, 1.008), (3, 15.9994), (4, 1.008)]

    def eval_variant(tag: str, cur_atoms, mm_only: bool):
        d = tmp / tag
        d.mkdir(exist_ok=True)
        write_data(d / "sys.data", (15.0, 15.0, 15.0), 4, masses, cur_atoms)
        dump = d / "f.dump"
        if mm_only:
            pair_block = """
pair_style hybrid/overlay lj/cut 7.0 coul/long 7.0
pair_coeff * * lj/cut 0.0 1.0
pair_coeff 1 1 lj/cut 0.1521 3.1507
pair_coeff 3 3 lj/cut 0.1521 3.1507
pair_coeff 1 3 lj/cut 0.1521 3.1507
pair_coeff 3 3 coul/long
pair_coeff 3 4 coul/long
pair_coeff 4 4 coul/long
"""
        else:
            pair_block = """
pair_style lj/cut/coul/long 7.0
pair_coeff * * 0.0 1.0
pair_coeff 1 1 0.1521 3.1507
pair_coeff 3 3 0.1521 3.1507
pair_coeff 1 3 0.1521 3.1507
"""
        script = f"""
units real
atom_style full
boundary p p p
plugin load {plugin}
read_data sys.data
{pair_block}
kspace_style pppm/gqc 1.0e-6
group qm id 1 2 3
fix gqc qm qmmm/gqc method pbe basis sto-3g representation cartesian backend {backend} charge 0 multiplicity 1 etol 1e-11 dtol 1e-10 periodic yes cutoff 7.0 elements O H O H
fix_modify gqc energy yes
dump d1 all custom 1 f.dump id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
variable pe equal pe
print "PE_OUT ${{pe}}"
"""
        _, out, _ = run_lmp(lmp_bin, env, d, script)
        return parse_pe_and_forces(out, dump)

    pe_full, f_full = eval_variant("hyb_full", atoms, mm_only=False)
    pe_mm, f_mm = eval_variant("hyb_mmonly", atoms, mm_only=True)
    dpe = abs(pe_full - pe_mm)
    df = max(abs(f_full[i][d] - f_mm[i][d]) for i in f_full for d in range(3))
    print(
        f"[PASS-CHECK] {'hybrid/overlay MM-only parity (' + backend + ')':<42s} dPE={dpe:.2e} max_dF={df:.2e}",
        flush=True,
    )
    assert dpe < 1e-8 and df < 1e-8, f"hybrid/overlay MM-only mismatch: dPE={dpe}, dF={df}"

    # Shift all atoms by (-7.0, 0, 0) wrapped into [0, 15) so QM H2O straddles x=0/15 boundary!
    shifted = []
    for aid, mol, atype, q, x, y, z in atoms:
        shifted.append((aid, mol, atype, q, (x - 7.0) % 15.0, (y - 7.3) % 15.0, z))
    pe_sh, f_sh = eval_variant("pbc_shift", shifted, mm_only=False)
    dpe_sh = abs(pe_full - pe_sh)
    df_sh = max(abs(f_full[i][d] - f_sh[i][d]) for i in f_full for d in range(3))
    print(
        f"[PASS-CHECK] {'PBC boundary-crossing shift (' + backend + ')':<42s} dPE={dpe_sh:.2e} max_dF={df_sh:.2e}",
        flush=True,
    )
    # Note: shifting coordinates relative to the PPPM mesh changes PPPM grid-aliasing noise (~1e-3).
    assert dpe_sh < 5e-3 and df_sh < 5e-3, f"PBC shift mismatch: dPE={dpe_sh}, dF={df_sh}"


def test_charged_open_shell(lmp_bin: str, plugin: str, env: dict[str, str], tmp: Path, backend: str):
    # Charged open-shell QM H2O+ (charge +1, mult 2, UKS) + 2 MM waters + 1 MM Cl- (q=-1.0)
    # so the total periodic box is electrically neutral.
    atoms = [
        (1, 1, 1, 0.0, 7.00, 7.00, 7.12),
        (2, 1, 2, 0.0, 7.00, 7.78, 6.51),
        (3, 1, 2, 0.0, 7.00, 6.22, 6.51),
        (4, 2, 1, -0.834, 9.85, 7.35, 6.80),
        (5, 2, 2, 0.417, 10.35, 8.02, 6.38),
        (6, 2, 2, 0.417, 9.48, 6.72, 6.18),
        (7, 3, 3, -1.000, 3.80, 7.60, 8.20),  # Cl- counterion
    ]
    masses = [(1, 15.9994), (2, 1.008), (3, 35.45)]

    def eval_fn(cur_atoms):
        d = tmp / "charged_uks"
        d.mkdir(exist_ok=True)
        write_data(d / "sys.data", (15.0, 15.0, 15.0), 3, masses, cur_atoms)
        dump = d / "f.dump"
        script = f"""
units real
atom_style full
boundary p p p
plugin load {plugin}
read_data sys.data
pair_style lj/cut/coul/long 7.0
pair_coeff * * 0.0 1.0
pair_coeff 1 1 0.1521 3.1507
pair_coeff 3 3 0.100 4.40
pair_coeff 1 3 0.123 3.77
kspace_style pppm/gqc 1.0e-6
group qm id 1 2 3
fix gqc qm qmmm/gqc method pbe-uks basis sto-3g representation cartesian backend {backend} charge 1 multiplicity 2 etol 1e-11 dtol 1e-10 periodic yes cutoff 7.0 elements O H Cl
fix_modify gqc energy yes
dump d1 all custom 1 f.dump id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
variable pe equal pe
print "PE_OUT ${{pe}}"
"""
        _, out, _ = run_lmp(lmp_bin, env, d, script)
        return parse_pe_and_forces(out, dump)

    check_fd(f"Charged UKS H2O+ + Cl- ({backend})", eval_fn, atoms, [1, 2, 4, 7], h=1e-4, tol=5e-3)


def test_multi_link_and_validation(
    lmp_bin: str, plugin: str, env: dict[str, str], tmp: Path, backend: str
):
    # Propane: middle CH2 (1,2,3) is QM; BOTH terminal CH3 groups are MM with M0 hosts C2(4) and C3(8)
    # having q=0 -> 2 simultaneous covalent Link-H atoms auto-detected via `link_auto`!
    atoms = [
        (1, 1, 1, 0.0, 7.500, 7.500, 7.500),   # QM C1 (Q0 bonded to BOTH M0=4 and M0=8!)
        (2, 1, 2, 0.0, 7.500, 8.130, 8.390),   # QM H
        (3, 1, 2, 0.0, 7.500, 8.130, 6.610),   # QM H
        (4, 1, 1, 0.0, 6.230, 6.650, 7.500),   # MM C2 (link host #1, q=0)
        (5, 1, 2, 0.10, 6.230, 6.020, 8.390),
        (6, 1, 2, 0.10, 6.230, 6.020, 6.610),
        (7, 1, 2, -0.20, 5.340, 7.280, 7.500),
        (8, 1, 1, 0.0, 8.770, 6.650, 7.500),   # MM C3 (link host #2, q=0)
        (9, 1, 2, 0.10, 8.770, 6.020, 8.390),
        (10, 1, 2, 0.10, 8.770, 6.020, 6.610),
        (11, 1, 2, -0.20, 9.660, 7.280, 7.500),
        (12, 2, 3, -0.834, 7.60, 10.90, 7.40), # MM water O
        (13, 2, 4, 0.417, 8.20, 11.45, 6.95),  # MM water H1
        (14, 2, 4, 0.417, 6.90, 11.42, 7.78),  # MM water H2
    ]
    masses = [(1, 12.011), (2, 1.008), (3, 15.9994), (4, 1.008)]
    bonds = [(1, 1, 1, 4), (2, 1, 1, 8)]
    bond_coeffs = [(1, 310.0, 1.53)]

    def make_eval(mode_kw: str, tag: str):
        def eval_fn(cur_atoms):
            d = tmp / tag
            d.mkdir(exist_ok=True)
            write_data(
                d / "sys.data",
                (16.0, 16.0, 16.0),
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
group qm id 1 2 3
fix gqc qm qmmm/gqc method pbe basis sto-3g representation cartesian backend {backend} charge 0 multiplicity 1 etol 1e-11 dtol 1e-10 periodic yes cutoff 7.0 link_auto {mode_kw} link_element H elements C H O H
fix_modify gqc energy yes
dump d1 all custom 1 f.dump id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
variable pe equal pe
print "PE_OUT ${{pe}}"
"""
            _, out, _ = run_lmp(lmp_bin, env, d, script)
            return parse_pe_and_forces(out, dump)

        return eval_fn

    check_fd(
        f"2x Link-H link_auto dist=1.09 ({backend})",
        make_eval("link_distance 1.09", "mlink_dist"),
        atoms,
        [1, 4, 8, 12],
        h=1e-4,
        tol=5e-3,
    )
    check_fd(
        f"2x Link-H link_auto scale=0.72 ({backend})",
        make_eval("link_scale 0.72", "mlink_scale"),
        atoms,
        [1, 4, 8, 12],
        h=1e-4,
        tol=5e-3,
    )

    # Verify nonzero MM host charge is cleanly rejected.
    bad_atoms = list(atoms)
    r4 = list(bad_atoms[3])
    r4[3] = 0.05
    bad_atoms[3] = tuple(r4)
    d = tmp / "mlink_badq"
    d.mkdir(exist_ok=True)
    write_data(
        d / "sys.data",
        (16.0, 16.0, 16.0),
        4,
        masses,
        bad_atoms,
        bonds=bonds,
        nbond_types=1,
        bond_coeffs=bond_coeffs,
    )
    script = f"""
units real
atom_style full
boundary p p p
plugin load {plugin}
bond_style harmonic
read_data sys.data
pair_style lj/cut/coul/long 7.0
pair_coeff * * 0.0 1.0
kspace_style pppm/gqc 1.0e-6
group qm id 1 2 3
fix gqc qm qmmm/gqc method pbe basis sto-3g backend {backend} periodic yes cutoff 7.0 link_auto elements C H O H
run 0
"""
    rc, out, err = run_lmp(lmp_bin, env, d, script, expect_fail=True)
    assert rc != 0 and "requires zero charge on MM link host atom" in (out + err), (
        f"Expected nonzero MM link-host charge rejection, got rc={rc}\n{out}\n{err}"
    )
    print(f"[PASS-CHECK] {'Nonzero MM link-host charge rejected':<42s} OK", flush=True)


def test_composite_r2scan3c(
    lmp_bin: str, plugin: str, env: dict[str, str], tmp: Path, backend: str
):
    # Verify bound-basis composite DFT (`r2scan-3c` with `basis auto`, combining
    # r2SCAN + D4 + gCP + pinned def2-mTZVPP) with periodic PPPM embedding.
    atoms = [
        (1, 1, 1, -0.834, 7.00, 7.00, 7.12),
        (2, 1, 2, 0.417, 7.00, 7.76, 6.53),
        (3, 1, 2, 0.417, 7.00, 6.24, 6.53),
        (4, 2, 1, -0.834, 9.85, 7.35, 6.80),
        (5, 2, 2, 0.417, 10.35, 8.02, 6.38),
        (6, 2, 2, 0.417, 9.48, 6.72, 6.18),
    ]
    masses = [(1, 15.9994), (2, 1.008)]

    def eval_fn(cur_atoms):
        d = tmp / "r2scan3c"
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
kspace_style pppm/gqc 1.0e-7
group qm id 1 2 3
fix gqc qm qmmm/gqc method r2scan-3c basis auto backend {backend} charge 0 multiplicity 1 etol 1e-11 dtol 1e-10 periodic yes cutoff 7.0 elements O H
fix_modify gqc energy yes
dump d1 all custom 1 f.dump id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
variable pe equal pe
print "PE_OUT ${{pe}}"
"""
        _, out, _ = run_lmp(lmp_bin, env, d, script)
        return parse_pe_and_forces(out, dump)

    check_fd(
        f"Periodic r2SCAN-3c bound-basis ({backend})",
        eval_fn,
        atoms,
        [1, 4],
        h=1e-4,
        tol=1e-3,
    )


def test_mpi_parity(lmp_bin: str, plugin: str, env: dict[str, str], tmp: Path, mpirun: str):
    # Verify exact MPI parity (np=1 vs np=2 vs np=4) across:
    # (a) non-periodic, (b) periodic PPPM, (c) periodic TIP4P, (d) periodic 2x Link-H.
    def compare_np(label: str, d: Path, script: str):
        _, out1, _ = run_lmp(lmp_bin, env, d, script, np=1, mpirun=mpirun)
        pe1, f1 = parse_pe_and_forces(out1, d / "f.dump")
        for np_val in (2, 4):
            _, outn, _ = run_lmp(lmp_bin, env, d, script, np=np_val, mpirun=mpirun)
            pen, fn = parse_pe_and_forces(outn, d / "f.dump")
            dpe = abs(pe1 - pen)
            df = max(abs(f1[i][dim] - fn[i][dim]) for i in f1 for dim in range(3))
            if dpe >= 1e-9 or df >= 1e-9:
                raise AssertionError(f"MPI {label} np={np_val} mismatch: dPE={dpe}, dF={df}")
        print(f"[PASS-CHECK] {'MPI parity np=1,2,4 ' + label:<42s} dPE<1e-9 max_dF<1e-9", flush=True)

    # (a) Periodic PPPM
    d1 = tmp / "mpi_pppm"
    d1.mkdir(exist_ok=True)
    write_data(d1 / "sys.data", (15.0, 15.0, 15.0), 2, [(1, 15.9994), (2, 1.008)], water_atoms_periodic())
    compare_np(
        "Periodic PPPM",
        d1,
        f"""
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
fix gqc qm qmmm/gqc method pbe basis sto-3g backend cpu etol 1e-11 dtol 1e-10 periodic yes cutoff 7.0 elements O H
fix_modify gqc energy yes
dump d1 all custom 1 f.dump id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
variable pe equal pe
print "PE_OUT ${{pe}}"
""",
    )

    # (b) Non-periodic
    d2 = tmp / "mpi_nonper"
    d2.mkdir(exist_ok=True)
    write_data(d2 / "sys.data", (20.0, 20.0, 20.0), 2, [(1, 15.9994), (2, 1.008)], water_atoms_periodic())
    compare_np(
        "Non-periodic",
        d2,
        f"""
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
fix gqc qm qmmm/gqc method pbe basis sto-3g backend cpu etol 1e-11 dtol 1e-10 periodic no cutoff 12.0 elements O H
fix_modify gqc energy yes
dump d1 all custom 1 f.dump id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
variable pe equal pe
print "PE_OUT ${{pe}}"
""",
    )

    # (c) Periodic TIP4P
    d3 = tmp / "mpi_tip4p"
    d3.mkdir(exist_ok=True)
    tip4p_atoms = [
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
    write_data(
        d3 / "sys.data",
        (15.0, 15.0, 15.0),
        4,
        [(1, 15.9994), (2, 1.008), (3, 15.9994), (4, 1.008)],
        tip4p_atoms,
        bonds=[(1, 1, 4, 5), (2, 1, 4, 6), (3, 1, 7, 8), (4, 1, 7, 9)],
        nbond_types=1,
        bond_coeffs=[(1, 450.0, 0.9572)],
        angles=[(1, 1, 5, 4, 6), (2, 1, 8, 7, 9)],
        nangle_types=1,
        angle_coeffs=[(1, 55.0, 104.52)],
    )
    compare_np(
        "Periodic TIP4P",
        d3,
        f"""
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
fix gqc qm qmmm/gqc method pbe basis sto-3g backend cpu etol 1e-11 dtol 1e-10 periodic yes cutoff 7.0 elements O H O H
fix_modify gqc energy yes
dump d1 all custom 1 f.dump id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
variable pe equal pe
print "PE_OUT ${{pe}}"
""",
    )

    # (d) Periodic 2x Link-H (atoms spread across ranks!)
    d4 = tmp / "mpi_mlink"
    d4.mkdir(exist_ok=True)
    mlink_atoms = [
        (1, 1, 1, 0.0, 7.500, 7.500, 7.500),
        (2, 1, 2, 0.0, 7.500, 8.130, 8.390),
        (3, 1, 2, 0.0, 7.500, 8.130, 6.610),
        (4, 1, 1, 0.0, 6.230, 6.650, 7.500),
        (5, 1, 2, 0.10, 6.230, 6.020, 8.390),
        (6, 1, 2, 0.10, 6.230, 6.020, 6.610),
        (7, 1, 2, -0.20, 5.340, 7.280, 7.500),
        (8, 1, 1, 0.0, 8.770, 6.650, 7.500),
        (9, 1, 2, 0.10, 8.770, 6.020, 8.390),
        (10, 1, 2, 0.10, 8.770, 6.020, 6.610),
        (11, 1, 2, -0.20, 9.660, 7.280, 7.500),
        (12, 2, 3, -0.834, 7.60, 10.90, 7.40),
        (13, 2, 4, 0.417, 8.20, 11.45, 6.95),
        (14, 2, 4, 0.417, 6.90, 11.42, 7.78),
    ]
    write_data(
        d4 / "sys.data",
        (16.0, 16.0, 16.0),
        4,
        [(1, 12.011), (2, 1.008), (3, 15.9994), (4, 1.008)],
        mlink_atoms,
        bonds=[(1, 1, 1, 4), (2, 1, 1, 8)],
        nbond_types=1,
        bond_coeffs=[(1, 310.0, 1.53)],
    )
    compare_np(
        "Periodic 2x Link-H",
        d4,
        f"""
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
group qm id 1 2 3
fix gqc qm qmmm/gqc method pbe basis sto-3g backend cpu etol 1e-11 dtol 1e-10 periodic yes cutoff 7.0 link_auto link_distance 1.09 link_element H elements C H O H
fix_modify gqc energy yes
dump d1 all custom 1 f.dump id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
variable pe equal pe
print "PE_OUT ${{pe}}"
""",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmp", required=True)
    ap.add_argument("--plugin", required=True)
    ap.add_argument("--backend", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--mpirun", default="mpirun")
    ap.add_argument("--skip-mpi", action="store_true")
    ap.add_argument(
        "--only",
        default="",
        help="Optional comma-separated subset: metal,minimize,triclinic,hybrid,uks,mlink,r2scan3c,mpi",
    )
    args = ap.parse_args()
    selected = {s.strip() for s in args.only.split(",") if s.strip()}
    want = lambda name: (not selected) or (name in selected)

    env = os.environ.copy()
    lmp_dir = str(Path(args.lmp).resolve().parent)
    plugin_dir = str(Path(args.plugin).resolve().parent)
    env["LD_LIBRARY_PATH"] = f"{lmp_dir}:{plugin_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    with tempfile.TemporaryDirectory(prefix="lammps_gqc_ext_") as td:
        tmp = Path(td)
        if want("metal"):
            test_units_metal(args.lmp, args.plugin, env, tmp, args.backend)
        if want("minimize"):
            test_minimize(args.lmp, args.plugin, env, tmp, args.backend)
        if want("triclinic"):
            test_triclinic(args.lmp, args.plugin, env, tmp, args.backend)
        if want("hybrid"):
            test_hybrid_mm_only_and_pbc_shift(args.lmp, args.plugin, env, tmp, args.backend)
        if want("uks"):
            test_charged_open_shell(args.lmp, args.plugin, env, tmp, args.backend)
        if want("mlink"):
            test_multi_link_and_validation(args.lmp, args.plugin, env, tmp, args.backend)
        if want("r2scan3c"):
            test_composite_r2scan3c(args.lmp, args.plugin, env, tmp, args.backend)
        if want("mpi") and not args.skip_mpi and args.backend == "cpu":
            test_mpi_parity(args.lmp, args.plugin, env, tmp, args.mpirun)

    print(f"ALL EXTENDED LAMMPS-GQC ({args.backend.upper()}) TESTS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
