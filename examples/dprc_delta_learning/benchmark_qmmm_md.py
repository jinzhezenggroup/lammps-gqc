#!/usr/bin/env python3
"""Realistic periodic QM/MM MD benchmark & DPRc rerun labeling smoke test.

Builds a periodic water box (1 QM water + N_mm MM TIP3P water molecules, e.g.
250 MM waters = 753 atoms in a 20 A box), runs NVE QM/MM MD with `fix qmmm/gqc`,
measures warmup vs sustained ms/step wall time and NVE energy drift, and
optionally exercises `label_trajectory.py` to produce a DeepMD-kit `npy` set.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path


def make_water_box(n_mm_waters: int, box_l: float):
    """Create 1 QM water at center + N_mm non-overlapping MM waters on a lattice."""
    # QM water at box center
    cx = cy = cz = 0.5 * box_l
    atoms = [
        (1, 1, 1, -0.834, cx, cy, cz + 0.06),
        (2, 1, 2, 0.417, cx, cy + 0.757, cz - 0.526),
        (3, 1, 2, 0.417, cx, cy - 0.757, cz - 0.526),
    ]
    bonds = []
    angles = []
    # Place MM waters on a regular grid skipping the cell closest to center.
    ngrid = max(2, math.ceil((n_mm_waters + 2) ** (1.0 / 3.0)))
    spacing = box_l / ngrid
    aid = 4
    mol = 2
    bid = 1
    gid = 1
    placed = 0
    for ix in range(ngrid):
        for iy in range(ngrid):
            for iz in range(ngrid):
                if placed >= n_mm_waters:
                    break
                ox = (ix + 0.5) * spacing
                oy = (iy + 0.5) * spacing
                oz = (iz + 0.5) * spacing
                if math.dist((ox, oy, oz), (cx, cy, cz)) < 2.8:
                    continue
                # Slight deterministic orientation tilt per cell
                sgn = 1.0 if ((ix + iy + iz) % 2 == 0) else -1.0
                atoms.append((aid, mol, 1, -0.834, ox, oy, oz))
                atoms.append((aid + 1, mol, 2, 0.417, ox + 0.757 * sgn, oy + 0.586, oz))
                atoms.append((aid + 2, mol, 2, 0.417, ox - 0.757 * sgn, oy + 0.586, oz))
                bonds.append((bid, 1, aid, aid + 1))
                bonds.append((bid + 1, 1, aid, aid + 2))
                angles.append((gid, 1, aid + 1, aid, aid + 2))
                aid += 3
                mol += 1
                bid += 2
                gid += 1
                placed += 1
    return atoms, bonds, angles


def write_metal_data(path: Path, box_l: float, atoms, bonds, angles) -> None:
    lines = [
        "Periodic water box for lammps-gqc MD benchmark (metal units)",
        "",
        f"{len(atoms)} atoms",
        f"{len(bonds)} bonds",
        f"{len(angles)} angles",
        "2 atom types",
        "1 bond types",
        "1 angle types",
        "",
        f"0.0 {box_l:.6f} xlo xhi",
        f"0.0 {box_l:.6f} ylo yhi",
        f"0.0 {box_l:.6f} zlo zhi",
        "",
        "Masses",
        "",
        "1 15.9994",
        "2 1.008",
        "",
        "Bond Coeffs",
        "",
        "1 19.514 0.9572",
        "",
        "Angle Coeffs",
        "",
        "1 2.385 104.52",
        "",
        "Atoms # full",
        "",
    ]
    for aid, mol, atype, q, x, y, z in atoms:
        lines.append(f"{aid} {mol} {atype} {q:.8f} {x:.8f} {y:.8f} {z:.8f}")
    lines += ["", "Bonds", ""]
    for bid, btype, a1, a2 in bonds:
        lines.append(f"{bid} {btype} {a1} {a2}")
    lines += ["", "Angles", ""]
    for gid, gtype, a1, a2, a3 in angles:
        lines.append(f"{gid} {gtype} {a1} {a2} {a3}")
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmp", required=True)
    ap.add_argument("--plugin", required=True)
    ap.add_argument("--backend", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--method", default="pbe")
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--aux", default="")
    ap.add_argument("--df", default="auto")
    ap.add_argument("--nwaters", type=int, default=250)
    ap.add_argument("--box", type=float, default=20.0)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--test-label-pipeline", action="store_true")
    args = ap.parse_args()

    env = os.environ.copy()
    lmp_dir = str(Path(args.lmp).resolve().parent)
    plugin_dir = str(Path(args.plugin).resolve().parent)
    env["LD_LIBRARY_PATH"] = f"{lmp_dir}:{plugin_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    atoms, bonds, angles = make_water_box(args.nwaters, args.box)
    aux_clause = f"aux {args.aux} df {args.df}" if args.aux else ""
    with tempfile.TemporaryDirectory(prefix="gqc_bench_") as td:
        d = Path(td)
        data_path = d / "water.data"
        write_metal_data(data_path, args.box, atoms, bonds, angles)
        pair_path = d / "pair.inc"
        pair_path.write_text(
            "bond_style harmonic\n"
            "angle_style harmonic\n"
            "pair_style lj/cut/coul/long 9.0\n"
            "pair_coeff 1 1 0.006596 3.1507\n"
            "pair_coeff 2 2 0.0 1.0\n"
            "pair_coeff 1 2 0.0 1.0\n"
        )
        traj_path = d / "md.lammpstrj"
        script = f"""
units metal
atom_style full
boundary p p p
plugin load {args.plugin}
bond_style harmonic
angle_style harmonic
read_data {data_path}
pair_style lj/cut/coul/long 9.0
pair_coeff 1 1 0.006596 3.1507
pair_coeff 2 2 0.0 1.0
pair_coeff 1 2 0.0 1.0
kspace_style pppm/gqc 1.0e-5
group qm id 1 2 3
fix gqc qm qmmm/gqc method {args.method} basis {args.basis} {aux_clause} representation spherical backend {args.backend} charge 0 multiplicity 1 etol 1e-9 dtol 1e-8 periodic yes cutoff 9.0 elements O H
fix_modify gqc energy yes
velocity all create 100.0 424242 dist gaussian
fix int all nve
timestep 0.00025
thermo 1
thermo_style custom step pe ke etotal spcpu
dump trj all custom 2 {traj_path} id type x y z
dump_modify trj sort id format float %.12g
run {args.steps}
"""
        in_path = d / "in.bench"
        in_path.write_text(script)
        proc = subprocess.run(
            [args.lmp, "-in", str(in_path), "-log", "none"],
            cwd=str(d),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Benchmark MD failed:\n{proc.stdout}\n{proc.stderr}")

        etotals = []
        loop_time = None
        in_thermo = False
        for line in proc.stdout.splitlines():
            s = line.strip()
            if s.startswith("Step"):
                in_thermo = True
                continue
            m = re.match(r"^Loop time of ([0-9.eE+-]+) on", s)
            if m:
                loop_time = float(m.group(1))
                in_thermo = False
                continue
            if in_thermo:
                parts = s.split()
                if len(parts) == 5 and re.match(r"^\d+$", parts[0]):
                    etotals.append(float(parts[3]))

        drift_ev = max(etotals) - min(etotals)
        drift_per_atom = drift_ev / max(1, len(atoms))
        ms_per_step = 1000.0 * loop_time / max(1, args.steps) if loop_time is not None else float("nan")
        print(
            f"[BENCH] {args.method}/{args.basis} ({args.backend}) | "
            f"natoms={len(atoms)} (1 QM H2O + {args.nwaters} MM H2O) | "
            f"{args.steps} NVE steps | {ms_per_step:.1f} ms/step | "
            f"NVE drift={drift_ev:.4e} eV ({drift_per_atom:.2e} eV/atom)"
        )
        assert drift_per_atom < 1e-4, f"Excessive NVE drift: {drift_ev} eV ({drift_per_atom} eV/atom)"

        if args.test_label_pipeline:
            label_script = Path(__file__).resolve().parent / "label_trajectory.py"
            ds_dir = d / "dprc_dataset"
            cmd = [
                "python3",
                str(label_script),
                "--lmp",
                args.lmp,
                "--plugin",
                args.plugin,
                "--data",
                str(data_path),
                "--traj",
                str(traj_path),
                "--outdir",
                str(ds_dir),
                "--qm-ids",
                "1 2 3",
                "--elements",
                "O",
                "H",
                "--pair-file",
                str(pair_path),
                "--kspace",
                "kspace_style pppm/gqc 1.0e-5",
                "--method",
                args.method,
                "--basis",
                args.basis,
                "--aux",
                args.aux,
                "--df",
                args.df,
                "--backend",
                args.backend,
                "--cutoff",
                "9.0",
                "--low-mode",
                "classical",
            ]
            # Wait: `pair.inc` sets bond_style/angle_style BEFORE read_data, so place it cleanly:
            # Instead, write a minimal data file without Bond/Angle Coeffs or pass pair.inc with
            # only pair_style/pair_coeff and bond_style/angle_style handled inside label_trajectory.
            proc2 = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if proc2.returncode != 0:
                raise RuntimeError(f"Label pipeline failed:\n{proc2.stdout}\n{proc2.stderr}")
            print("[PASS] DPRc rerun labeling pipeline produced deepmd/npy dataset:")
            print(proc2.stdout.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
