# lammps-gqc

[![CI](https://github.com/jinzhezenggroup/lammps-gqc/actions/workflows/ci.yml/badge.svg)](https://github.com/jinzhezenggroup/lammps-gqc/actions/workflows/ci.yml)
[![Codecov](https://codecov.io/gh/jinzhezenggroup/lammps-gqc/graph/badge.svg)](https://codecov.io/gh/jinzhezenggroup/lammps-gqc)

Standalone LAMMPS dynamic plugin coupling **LAMMPS** with **GenerativeQC** for electrostatic-embedding QM/MM molecular dynamics, geometry optimization, and trajectory `rerun` energy/force evaluation.

## Provided LAMMPS Styles

- `fix qmmm/gqc`: Electrostatic-embedding QM/MM via GenerativeQC's public C API (`RHF`, `UHF`, `LDA`, `PBE`, `r2SCAN`, `PBE-D4`, and compiled named KS functionals such as `PBE0`, `B3LYP`, `wB97X-D`, `wB97M-V`, `r2SCAN-3c`), supporting:
  - Self-consistent periodic PPPM/Ewald embedding (`periodic yes`, with `pppm/gqc` or `pppm/tip4p/gqc`, orthogonal and triclinic boxes)
  - Non-periodic open-boundary electrostatic embedding (`periodic no`)
  - Covalent QM/MM link atoms (`link <qm_id> <mm_id>`, `link_auto`, `link_distance`, `link_scale`, `link_element`) with exact analytic Jacobian force projection onto QM boundary and MM host atoms
  - TIP4P / TIP4P-Ew virtual site (`M`) force redistribution onto `(O, H1, H2)`
  - Bound-basis composite named KS functionals via `basis auto` (e.g., `method r2scan-3c basis auto`)
  - Custom MolSSI Basis Set Exchange (BSE) v0.1 JSON orbital and auxiliary basis/ECP files via `basis /path/to/basis.json` and `aux /path/to/aux.json`
  - Configurable floating-point precision policy (`precision <fp64|auto>`), SCF initial guess (`guess <core|huckel|minao>`), density-fitting memory budget (`df_memory_mb <MB>`), and dispersion memory budget (`dispersion_budget_mb <MB>`)
  - Both `units real` (kcal/mol, Å, fs) and `units metal` (eV, Å, ps — native DeepMD-kit / DPRc units)
  - CPU and CUDA GenerativeQC backends, with optional density-fitting auxiliary basis (`aux <basis> df <none|cpu|cuda|auto>`), MPI multi-rank decomposition, energy minimization, and trajectory `rerun`
- `kspace_style pppm/gqc` and `pppm/tip4p/gqc`: PPPM KSpace styles with source/sensor group potential projection and virtual link-atom charge/field coupling.
- `command gqc/info`: Reports GenerativeQC C ABI status and built-in basis catalog metadata.
- `pair_style gqc/mlip` and `pair_style gqc/mlip/kk`: Model-agnostic, zero-LibTorch **GenerativeQC MLIP** pair style consuming GenerativeQC's public `<generativeqc/c_api/mlip_cuda.h>` C ABI via `dlopen`. Runs any MLIP compiled through GenerativeQC's Array API → TensorIR → Native Dynamic CUDA pipeline (e.g. `DPA4C`, `DPA4`) on both host (`gqc/mlip`) and GPU-resident Kokkos CUDA (`gqc/mlip/kk`, with 4-bucket radial-binned GPU CSR construction and whole-step CUDA Graph replay). Supports `units metal` and `units real`, periodic ghost-to-local folding (`atom_modify map array`), and arbitrary element subsets.

## Build

Requires:
- A LAMMPS source tree (headers matching your LAMMPS binary, with KSPACE and MOLECULE packages).
- A built `libgenerativeqc.so` and its public `include/generativeqc/` headers (with external electrostatic-embedding C API `generativeqc_system_set_external_electrostatics_v1` and `generativeqc_calculation_get_qmmm_result_v1`).

```bash
cmake -S . -B build -G Ninja \
  -DLAMMPS_SOURCE_DIR=/path/to/lammps/src \
  -DGENERATIVEQC_INCLUDE_DIR=/path/to/generativeqc/include \
  -DGENERATIVEQC_LIBRARY=/path/to/libgenerativeqc.so
cmake --build build
ctest --test-dir build --output-on-failure
```

The resulting `build/gqcplugin.so` uses an ELF version script (`cmake/gqcplugin.map`) so only `lammpsplugin_init` is exported.

### Building with `pair_style gqc/mlip/kk` (Kokkos CUDA)

`pair_style gqc/mlip` and `pair_style gqc/mlip/kk` can be built alongside QM/MM or standalone (`-DLMP_GQC_ENABLE_QMMM=OFF`) against an ABI-matching LAMMPS source tree, Kokkos CUDA installation, and GenerativeQC's public `include/` directory (`generativeqc/c_api/mlip_cuda.h`):

```bash
cmake -S . -B build-mlip-kk \
  -DLAMMPS_SOURCE_DIR=/path/to/lammps/src \
  -DGENERATIVEQC_INCLUDE_DIR=/path/to/generativeqc/include \
  -DLMP_GQC_ENABLE_QMMM=OFF \
  -DLMP_GQC_ENABLE_MLIP=ON \
  -DLMP_GQC_ENABLE_KOKKOS=ON \
  -DKokkos_DIR=/path/to/kokkos/lib/cmake/Kokkos \
  -DCMAKE_CXX_COMPILER=/path/to/c++
cmake --build build-mlip-kk
```

### Compiling a Pretrained MLIP via GenerativeQC (Array API → TensorIR → CUDA)

Compile a DeePMD-kit DPA4C `.pt` checkpoint directly inside GenerativeQC into a standalone zero-LibTorch `<model_id>.so` + `<model_id>.weights.bin` pair:

```bash
python3 -m generativeqc.mlip.cuda_export \
  --checkpoint DPA4C-Air-OMol25-100M-v20260820.pt \
  --out-dir aot/ \
  --model-id dpa4c_air_water_fp16 \
  --species O H \
  --precision fp16 \         # fp32 (exact IEEE-754, default), tf32, or fp16
  --archs 80,86,89,90,120 --include-ptx
```

Run in LAMMPS with Kokkos CUDA:

```lammps
units           metal
boundary        p p p
atom_style      atomic
atom_modify     map array

plugin load     /path/to/build-mlip-kk/gqcplugin.so
read_data       water.data
neighbor        1.0 bin
neigh_modify    every 1 delay 0 check yes

pair_style      gqc/mlip /path/to/aot/dpa4c_air_water_fp16.so
pair_coeff      * * O H
```

```bash
lmp -k on g 1 -sf kk -pk kokkos newton off neigh full -in in.lmp
```

Run the MLIP CUDA physics & ABI qualification suite:

```bash
python3 tests/test_mlip_cuda.py \
  --lmp /path/to/lmp \
  --plugin build-mlip-kk/gqcplugin.so \
  --model-so aot/dpa4c_air_water_fp32.so \
  --data water_384.data \
  --deepmd-plugin /path/to/libdeepmd_lmp.so \
  --deepmd-pt2 DPA4C-Air-OMol25-100M-v20260820_compressed.pt2
```

## End-to-End Qualification

```bash
# Core qualification (plugin/ELF, non-periodic, periodic PPPM/NVE/rerun, TIP4P, Link-H, PBE0/DF)
python3 tests/test_lammps_gqc.py \
  --lmp /path/to/lmp \
  --plugin build/gqcplugin.so \
  --backend cpu   # or cuda

# Extended qualification (units metal, minimize, triclinic, hybrid/overlay MM-only,
# PBC boundary shift, charged UKS, 2x Link-H link_auto, r2SCAN-3c, MPI np=1,2,4)
python3 tests/test_lammps_gqc_extended.py \
  --lmp /path/to/lmp \
  --plugin build/gqcplugin.so \
  --backend cpu   # or cuda (--skip-mpi on single-GPU nodes)
```

## DPRc / DeepMD-kit Delta-Learning Labeling & Benchmark

See [examples/dprc_delta_learning/README.md](examples/dprc_delta_learning/README.md) for:
- `label_trajectory.py`: `rerun`-based DFT/MM labeling in `units metal` exporting DeepMD-kit `deepmd/npy` Delta-learning datasets (`dE = E_high - E_low`, `dF = F_high - F_low`).
- `benchmark_qmmm_md.py`: Periodic solvated water box NVE MD benchmark and labeling pipeline verification.

## Example LAMMPS Input

```lammps
units real
atom_style full
boundary p p p

plugin load /path/to/build/gqcplugin.so
gqc/info

read_data system.data
pair_style lj/cut/coul/long 10.0
kspace_style pppm/gqc 1.0e-5

group qm id 1 2 3
fix gqc qm qmmm/gqc \
    method pbe0 basis def2-svp aux def2-universal-jkfit df auto \
    representation spherical backend cuda \
    charge 0 multiplicity 1 cutoff 10.0 \
    elements O H
fix_modify gqc energy yes
```
