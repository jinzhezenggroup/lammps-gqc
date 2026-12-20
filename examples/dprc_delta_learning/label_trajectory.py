#!/usr/bin/env python3
"""Label a LAMMPS trajectory with lammps-gqc for DPRc / DeepMD-kit Delta-learning.

Runs `lmp` `rerun` in `units metal` (eV, Angstrom) with `fix qmmm/gqc` for the
high-level DFT/MM target and (optionally) a low-level baseline, computes
Delta-learning labels (dE = E_high - E_low, dF = F_high - F_low), and writes a
standard DeepMD-kit `deepmd/npy` dataset directory (`set.000/{coord,box,energy,
force}.npy`, `type.raw`, `type_map.raw`, `summary.json`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def parse_lammpstrj(path: Path) -> list[dict]:
    """Parse a sorted LAMMPS custom dump containing `id type x y z [fx fy fz]`."""
    frames: list[dict] = []
    lines = path.read_text().splitlines()
    i = 0
    n = len(lines)
    while i < n:
        if not lines[i].startswith("ITEM: TIMESTEP"):
            i += 1
            continue
        step = int(lines[i + 1].strip())
        assert lines[i + 2].startswith("ITEM: NUMBER OF ATOMS")
        natoms = int(lines[i + 3].strip())
        box_hdr = lines[i + 4]
        assert box_hdr.startswith("ITEM: BOX BOUNDS")
        triclinic = "xy xz yz" in box_hdr
        b0 = [float(v) for v in lines[i + 5].split()]
        b1 = [float(v) for v in lines[i + 6].split()]
        b2 = [float(v) for v in lines[i + 7].split()]
        if triclinic:
            xlo_b, xhi_b, xy = b0[0], b0[1], b0[2]
            ylo_b, yhi_b, xz = b1[0], b1[1], b1[2]
            zlo_b, zhi_b, yz = b2[0], b2[1], b2[2]
            xlo = xlo_b - min(0.0, xy, xz, xy + xz)
            xhi = xhi_b - max(0.0, xy, xz, xy + xz)
            ylo = ylo_b - min(0.0, yz)
            yhi = yhi_b - max(0.0, yz)
            zlo, zhi = zlo_b, zhi_b
            box = np.array(
                [xhi - xlo, 0.0, 0.0, xy, yhi - ylo, 0.0, xz, yz, zhi - zlo], dtype=np.float64
            )
        else:
            box = np.array(
                [b0[1] - b0[0], 0.0, 0.0, 0.0, b1[1] - b1[0], 0.0, 0.0, 0.0, b2[1] - b2[0]],
                dtype=np.float64,
            )
        cols = lines[i + 8].split()[2:]
        col_idx = {name: idx for idx, name in enumerate(cols)}
        ids = np.empty(natoms, dtype=np.int64)
        types = np.empty(natoms, dtype=np.int32)
        coords = np.empty((natoms, 3), dtype=np.float64)
        forces = np.empty((natoms, 3), dtype=np.float64) if "fx" in col_idx else None
        for k in range(natoms):
            parts = lines[i + 9 + k].split()
            ids[k] = int(parts[col_idx["id"]])
            types[k] = int(parts[col_idx["type"]])
            coords[k, 0] = float(parts[col_idx["x"]])
            coords[k, 1] = float(parts[col_idx["y"]])
            coords[k, 2] = float(parts[col_idx["z"]])
            if forces is not None:
                forces[k, 0] = float(parts[col_idx["fx"]])
                forces[k, 1] = float(parts[col_idx["fy"]])
                forces[k, 2] = float(parts[col_idx["fz"]])
        order = np.argsort(ids)
        frames.append(
            {
                "step": step,
                "ids": ids[order],
                "types": types[order],
                "box": box,
                "coords": coords[order],
                "forces": forces[order] if forces is not None else None,
            }
        )
        i += 9 + natoms
    return frames


def parse_thermo_pe(stdout: str) -> list[tuple[int, float]]:
    """Extract (step, pe) rows from LAMMPS thermo output (`thermo_style custom step pe`)."""
    rows: list[tuple[int, float]] = []
    in_thermo = False
    for line in stdout.splitlines():
        s = line.strip()
        if s.startswith("Step") and "PotEng" in s:
            in_thermo = True
            continue
        if s.startswith("Loop time") or s.startswith("WARNING"):
            if s.startswith("Loop time"):
                in_thermo = False
            continue
        if in_thermo:
            parts = s.split()
            if len(parts) == 2 and re.match(r"^-?\d+$", parts[0]):
                rows.append((int(parts[0]), float(parts[1])))
    return rows


def run_rerun(
    lmp_bin: str,
    env: dict[str, str],
    workdir: Path,
    script: str,
    dump_out: Path,
) -> tuple[list[tuple[int, float]], list[dict]]:
    in_path = workdir / "in.rerun"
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
            f"LAMMPS rerun failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    pes = parse_thermo_pe(proc.stdout)
    frames = parse_lammpstrj(dump_out)
    if len(pes) != len(frames):
        raise RuntimeError(f"Frame count mismatch: thermo={len(pes)} vs dump={len(frames)}")
    return pes, frames


def build_rerun_script(
    *,
    plugin: str,
    data_file: Path,
    traj_file: Path,
    dump_out: Path,
    pair_block: str,
    kspace_line: str,
    qm_group_cmd: str,
    fix_gqc_line: str | None,
) -> str:
    pre_read = []
    post_read = []
    for raw in pair_block.splitlines():
        s = raw.strip()
        if s.startswith(("bond_style", "angle_style", "dihedral_style", "improper_style")):
            pre_read.append(raw)
        else:
            post_read.append(raw)
    pre_block = "\n".join(pre_read)
    post_block = "\n".join(post_read)
    fix_section = ""
    if fix_gqc_line:
        fix_section = f"{fix_gqc_line}\nfix_modify gqc energy yes\n"
    return f"""
units metal
atom_style full
boundary p p p
plugin load {plugin}
{pre_block}
read_data {data_file}
{post_block}
{kspace_line}
{qm_group_cmd}
{fix_section}
thermo 1
thermo_style custom step pe
thermo_modify format float %.15g
dump dout all custom 1 {dump_out} id type x y z fx fy fz
dump_modify dout sort id format float %.15g
rerun {traj_file} dump x y z box yes
"""


def export_deepmd_npy(
    outdir: Path,
    frames: list[dict],
    energies: np.ndarray,
    forces: np.ndarray,
    type_map: list[str],
    metadata: dict,
) -> None:
    set_dir = outdir / "set.000"
    set_dir.mkdir(parents=True, exist_ok=True)
    nframes = len(frames)
    natoms = frames[0]["coords"].shape[0]

    coords = np.stack([f["coords"].reshape(-1) for f in frames], axis=0).astype(np.float64)
    boxes = np.stack([f["box"] for f in frames], axis=0).astype(np.float64)
    energies = np.asarray(energies, dtype=np.float64).reshape(nframes)
    forces = np.asarray(forces, dtype=np.float64).reshape(nframes, 3 * natoms)

    # LAMMPS atom types are 1-based; DeepMD-kit `type.raw` is 0-based.
    types0 = frames[0]["types"] - 1
    np.savetxt(outdir / "type.raw", types0, fmt="%d")
    (outdir / "type_map.raw").write_text("\n".join(type_map) + "\n")

    np.save(set_dir / "coord.npy", coords)
    np.save(set_dir / "box.npy", boxes)
    np.save(set_dir / "energy.npy", energies)
    np.save(set_dir / "force.npy", forces)
    (outdir / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Label trajectory with lammps-gqc for DPRc / DeepMD-kit")
    ap.add_argument("--lmp", required=True, help="Path to LAMMPS executable")
    ap.add_argument("--plugin", required=True, help="Path to gqcplugin.so")
    ap.add_argument("--data", required=True, help="LAMMPS data file (metal-unit topology)")
    ap.add_argument("--traj", required=True, help="Input trajectory (.lammpstrj)")
    ap.add_argument("--outdir", required=True, help="Output deepmd/npy dataset directory")
    ap.add_argument("--qm-ids", required=True, help="Space-separated QM atom IDs (e.g. '1 2 3')")
    ap.add_argument("--elements", nargs="+", required=True, help="Element per LAMMPS atom type")
    ap.add_argument("--pair-file", required=True, help="File with pair_style / pair_coeff lines (metal units)")
    ap.add_argument("--kspace", default="kspace_style pppm/gqc 1.0e-6")
    ap.add_argument("--method", default="pbe0")
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--aux", default="def2-universal-jkfit")
    ap.add_argument("--df", default="auto")
    ap.add_argument("--representation", default="spherical")
    ap.add_argument("--backend", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--multiplicity", type=int, default=1)
    ap.add_argument("--cutoff", type=float, default=8.0)
    ap.add_argument("--extra-fix-args", default="", help="Optional extra fix qmmm/gqc args (e.g. link_auto)")
    ap.add_argument(
        "--low-mode",
        default="classical",
        choices=["none", "classical", "gqc"],
        help="Baseline to subtract for Delta-learning (none=total E/F, classical=MM baseline, gqc=low-level QM/MM)",
    )
    ap.add_argument("--low-method", default="pbe")
    ap.add_argument("--low-basis", default="sto-3g")
    ap.add_argument("--low-representation", default="cartesian")
    args = ap.parse_args()

    env = os.environ.copy()
    lmp_dir = str(Path(args.lmp).resolve().parent)
    plugin_dir = str(Path(args.plugin).resolve().parent)
    env["LD_LIBRARY_PATH"] = f"{lmp_dir}:{plugin_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    data_path = Path(args.data).resolve()
    traj_path = Path(args.traj).resolve()
    pair_block = Path(args.pair_file).read_text().strip()
    qm_group_cmd = f"group qm id {args.qm_ids}"
    elem_str = " ".join(args.elements)
    aux_clause = f"aux {args.aux} df {args.df}" if args.aux else ""
    high_fix = (
        f"fix gqc qm qmmm/gqc method {args.method} basis {args.basis} {aux_clause} "
        f"representation {args.representation} backend {args.backend} "
        f"charge {args.charge} multiplicity {args.multiplicity} "
        f"etol 1e-10 dtol 1e-9 periodic yes cutoff {args.cutoff} "
        f"{args.extra_fix_args} elements {elem_str}"
    )

    with tempfile.TemporaryDirectory(prefix="gqc_label_") as td:
        tmp = Path(td)
        high_dump = tmp / "high.lammpstrj"
        high_script = build_rerun_script(
            plugin=str(Path(args.plugin).resolve()),
            data_file=data_path,
            traj_file=traj_path,
            dump_out=high_dump,
            pair_block=pair_block,
            kspace_line=args.kspace,
            qm_group_cmd=qm_group_cmd,
            fix_gqc_line=high_fix,
        )
        high_pes, high_frames = run_rerun(args.lmp, env, tmp / "high" if False else tmp, high_script, high_dump)
        e_high = np.array([e for _, e in high_pes], dtype=np.float64)
        f_high = np.stack([f["forces"] for f in high_frames], axis=0)

        if args.low_mode == "none":
            e_target = e_high
            f_target = f_high
        else:
            low_dump = tmp / "low.lammpstrj"
            if args.low_mode == "classical":
                low_fix = None
            else:
                low_fix = (
                    f"fix gqc qm qmmm/gqc method {args.low_method} basis {args.low_basis} "
                    f"representation {args.low_representation} backend {args.backend} "
                    f"charge {args.charge} multiplicity {args.multiplicity} "
                    f"etol 1e-10 dtol 1e-9 periodic yes cutoff {args.cutoff} "
                    f"{args.extra_fix_args} elements {elem_str}"
                )
            low_script = build_rerun_script(
                plugin=str(Path(args.plugin).resolve()),
                data_file=data_path,
                traj_file=traj_path,
                dump_out=low_dump,
                pair_block=pair_block,
                kspace_line=args.kspace,
                qm_group_cmd=qm_group_cmd,
                fix_gqc_line=low_fix,
            )
            low_pes, low_frames = run_rerun(args.lmp, env, tmp, low_script, low_dump)
            e_low = np.array([e for _, e in low_pes], dtype=np.float64)
            f_low = np.stack([f["forces"] for f in low_frames], axis=0)
            e_target = e_high - e_low
            f_target = f_high - f_low

    if not np.all(np.isfinite(e_target)) or not np.all(np.isfinite(f_target)):
        raise RuntimeError("Non-finite energy or force encountered during labeling")

    max_net_force = float(np.max(np.abs(np.sum(f_target, axis=1))))
    meta = {
        "nframes": len(high_frames),
        "natoms": int(high_frames[0]["coords"].shape[0]),
        "units": "metal (eV, Angstrom)",
        "high_method": args.method,
        "high_basis": args.basis,
        "high_aux": args.aux,
        "backend": args.backend,
        "low_mode": args.low_mode,
        "energy_mean_eV": float(np.mean(e_target)),
        "energy_std_eV": float(np.std(e_target)),
        "force_rms_eV_A": float(np.sqrt(np.mean(f_target**2))),
        "max_net_force_eV_A": max_net_force,
    }
    export_deepmd_npy(Path(args.outdir), high_frames, e_target, f_target, args.elements, meta)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
