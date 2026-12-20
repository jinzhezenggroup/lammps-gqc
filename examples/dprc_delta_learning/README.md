# DPRc / DeepMD-kit Delta-Learning Labeling & QM/MM MD Benchmark

This example demonstrates two production workflows built directly on `lammps-gqc`:

1. **`benchmark_qmmm_md.py`**: Runs periodic electrostatic-embedding QM/MM NVE MD in a realistic solvated water box (`units metal`, `pppm/gqc`), reports sustained `ms/step` and NVE energy conservation, and optionally validates the `rerun` labeling pipeline end-to-end.
2. **`label_trajectory.py`**: Re-evaluates any LAMMPS trajectory (`rerun` in `units metal`, eV / Å) with `fix qmmm/gqc` for high-level DFT/MM (`PBE`, `PBE0/DF`, `r2SCAN`, `r2SCAN-3c`, etc.) and subtracts a low-level baseline (`classical` MM or low-level QM/MM) to export a DeepMD-kit `deepmd/npy` training dataset (`set.000/{coord,box,energy,force}.npy`, `type.raw`, `type_map.raw`, `summary.json`).

## Usage

```bash
# 1. Benchmark 10 NVE steps on 1 QM H2O + 250 MM H2O (753 atoms) and test labeling
python3 examples/dprc_delta_learning/benchmark_qmmm_md.py \
  --lmp /path/to/lmp \
  --plugin build/gqcplugin.so \
  --backend cuda \
  --method pbe0 --basis def2-svp --aux def2-universal-jkfit --df auto \
  --nwaters 250 --steps 10 --test-label-pipeline

# 2. Label an existing trajectory into a DeepMD-kit dataset
python3 examples/dprc_delta_learning/label_trajectory.py \
  --lmp /path/to/lmp \
  --plugin build/gqcplugin.so \
  --data system.data \
  --traj trajectory.lammpstrj \
  --outdir dataset_pbe0_delta \
  --qm-ids "1 2 3" \
  --elements O H \
  --pair-file pair_metal.inc \
  --method pbe0 --basis def2-svp --aux def2-universal-jkfit --df auto \
  --backend cuda --low-mode classical
```
