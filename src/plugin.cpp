#ifdef LMP_GQC_ENABLE_QMMM
#include "command_gqc_info.h"
#include "fix_qmmm_gqc.h"
#include "pppm_gqc.h"
#include "pppm_tip4p_gqc.h"
#endif

#ifdef LMP_GQC_ENABLE_MLIP
#include "pair_gqc_mlip.h"
#ifdef LMP_KOKKOS
#include "pair_gqc_mlip_kokkos.h"
#endif
#endif

#include "lammpsplugin.h"
#include "version.h"

using namespace LAMMPS_NS;

namespace {

#ifdef LMP_GQC_ENABLE_QMMM
Command *create_gqc_info(LAMMPS *lmp) { return new CommandGQCInfo(lmp); }

Fix *create_fix_qmmm_gqc(LAMMPS *lmp, int narg, char **arg)
{
  return new FixQMMMGQC(lmp, narg, arg);
}

KSpace *create_pppm_gqc(LAMMPS *lmp) { return new PPPMGQC(lmp); }

KSpace *create_pppm_tip4p_gqc(LAMMPS *lmp) { return new PPPMTIP4PGQC(lmp); }
#endif

#ifdef LMP_GQC_ENABLE_MLIP
Pair *create_pair_gqc_mlip(LAMMPS *lmp) { return new PairGQCMLIP(lmp); }

#ifdef LMP_KOKKOS
Pair *create_pair_gqc_mlip_kk_device(LAMMPS *lmp)
{
  return new PairGQCMLIPKokkos<LMPDeviceType>(lmp);
}
#ifdef LMP_KOKKOS_GPU
Pair *create_pair_gqc_mlip_kk_host(LAMMPS *lmp)
{
  return new PairGQCMLIPKokkos<LMPHostType>(lmp);
}
#endif
#endif
#endif

}  // namespace

#if defined(_WIN32)
#define GQC_PLUGIN_EXPORT extern "C" __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define GQC_PLUGIN_EXPORT extern "C" __attribute__((visibility("default")))
#else
#define GQC_PLUGIN_EXPORT extern "C"
#endif

// Single public dynamic symbol required by LAMMPS plugin loader (RTLD_GLOBAL safe).
GQC_PLUGIN_EXPORT void lammpsplugin_init(void *lmp, void *handle, void *regfunc)
{
  auto register_plugin = reinterpret_cast<lammpsplugin_regfunc>(regfunc);

  lammpsplugin_t plugin{};
  plugin.version = LAMMPS_VERSION;
  plugin.author = "Jinzhe Zeng and contributors";
  plugin.handle = handle;

#ifdef LMP_GQC_ENABLE_QMMM
  plugin.style = "command";
  plugin.name = "gqc/info";
  plugin.info = "GenerativeQC LAMMPS plugin version and basis diagnostic command";
  plugin.creator.v1 = reinterpret_cast<lammpsplugin_factory1 *>(&create_gqc_info);
  register_plugin(&plugin, lmp);

  plugin.style = "fix";
  plugin.name = "qmmm/gqc";
  plugin.info = "GenerativeQC electrostatic-embedding QM/MM fix (periodic and non-periodic)";
  plugin.creator.v2 = reinterpret_cast<lammpsplugin_factory2 *>(&create_fix_qmmm_gqc);
  register_plugin(&plugin, lmp);

  plugin.style = "kspace";
  plugin.name = "pppm/gqc";
  plugin.info = "PPPM KSpace style with GenerativeQC QM/MM potential and link-atom coupling";
  plugin.creator.v1 = reinterpret_cast<lammpsplugin_factory1 *>(&create_pppm_gqc);
  register_plugin(&plugin, lmp);

  plugin.name = "pppm/tip4p/gqc";
  plugin.info = "TIP4P PPPM KSpace style with GenerativeQC QM/MM potential and link-atom coupling";
  plugin.creator.v1 = reinterpret_cast<lammpsplugin_factory1 *>(&create_pppm_tip4p_gqc);
  register_plugin(&plugin, lmp);
#endif

#ifdef LMP_GQC_ENABLE_MLIP
  plugin.style = "pair";
  plugin.name = "gqc/mlip";
  plugin.info = "GenerativeQC model-agnostic AOT compiled MLIP pair style (zero LibTorch)";
  plugin.creator.v1 = reinterpret_cast<lammpsplugin_factory1 *>(&create_pair_gqc_mlip);
  register_plugin(&plugin, lmp);

#ifdef LMP_KOKKOS
  plugin.name = "gqc/mlip/kk";
  plugin.info = "GenerativeQC Kokkos GPU-resident model-agnostic MLIP pair style";
  plugin.creator.v1 = reinterpret_cast<lammpsplugin_factory1 *>(&create_pair_gqc_mlip_kk_device);
  register_plugin(&plugin, lmp);

  plugin.name = "gqc/mlip/kk/device";
  register_plugin(&plugin, lmp);

#ifdef LMP_KOKKOS_GPU
  plugin.name = "gqc/mlip/kk/host";
  plugin.creator.v1 = reinterpret_cast<lammpsplugin_factory1 *>(&create_pair_gqc_mlip_kk_host);
  register_plugin(&plugin, lmp);
#endif
#endif
#endif
}
