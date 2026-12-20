#include "command_gqc_info.h"
#include "fix_qmmm_gqc.h"
#include "pppm_gqc.h"
#include "pppm_tip4p_gqc.h"

#include "lammpsplugin.h"
#include "version.h"

using namespace LAMMPS_NS;

namespace {

Command *create_gqc_info(LAMMPS *lmp) { return new CommandGQCInfo(lmp); }

Fix *create_fix_qmmm_gqc(LAMMPS *lmp, int narg, char **arg)
{
  return new FixQMMMGQC(lmp, narg, arg);
}

KSpace *create_pppm_gqc(LAMMPS *lmp) { return new PPPMGQC(lmp); }

KSpace *create_pppm_tip4p_gqc(LAMMPS *lmp) { return new PPPMTIP4PGQC(lmp); }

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
}
