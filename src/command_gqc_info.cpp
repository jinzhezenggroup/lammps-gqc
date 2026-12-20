#include "command_gqc_info.h"

#include "comm.h"
#include "gqc_adapter.h"
#include "utils.h"

using namespace LAMMPS_NS;

void CommandGQCInfo::command(int /*narg*/, char ** /*arg*/)
{
  if (comm->me == 0) {
    utils::logmesg(lmp, "{}\n", lammps_gqc::GqcAdapter::library_info());
  }
}
