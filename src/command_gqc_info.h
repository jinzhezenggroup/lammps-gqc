#ifndef LMP_COMMAND_GQC_INFO_H
#define LMP_COMMAND_GQC_INFO_H

#include "command.h"

namespace LAMMPS_NS {

class CommandGQCInfo final : public Command {
 public:
  explicit CommandGQCInfo(class LAMMPS *lmp) : Command(lmp) {}
  void command(int narg, char **arg) override;
};

}  // namespace LAMMPS_NS

#endif  // LMP_COMMAND_GQC_INFO_H
