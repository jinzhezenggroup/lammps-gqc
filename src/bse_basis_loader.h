#ifndef LAMMPS_GQC_BSE_BASIS_LOADER_H
#define LAMMPS_GQC_BSE_BASIS_LOADER_H

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "generativeqc/generativeqc.h"

namespace lammps_gqc {

/** Returns true if `basis_spec` should be interpreted as a MolSSI BSE JSON file path. */
bool is_bse_basis_path(const std::string& basis_spec);

/** Contiguous FP64 buffers backing a `generativeqc_basis_template_descriptor_v1`.
 *
 * The descriptor borrows pointers into this struct's vectors, so callers must
 * keep the `MaterializedBasisTemplate` alive across the synchronous C API call.
 */
struct MaterializedBasisTemplate {
  std::vector<generativeqc_basis_element_template_v1> elements;
  std::vector<generativeqc_basis_shell_template_v1> shells;
  std::vector<double> exponents;
  std::vector<double> coefficients;
  std::vector<generativeqc_basis_ecp_template_v1> ecp_terms;

  generativeqc_basis_template_descriptor_v1 descriptor() const;
};

/** Parsed MolSSI Basis Set Exchange (BSE) v0.1 JSON basis/ECP definition.
 *
 * Parses once per `GqcAdapter` instance and materializes element-filtered
 * `generativeqc_basis_template_descriptor_v1` buffers for the exact unique
 * atomic numbers required by each QM/MM evaluation.
 */
class BseBasisSet {
 public:
  struct Shell {
    std::uint32_t angular_momentum{0};
    std::vector<double> exponents;
    std::vector<std::vector<double>> coefficients;  // [contraction][primitive]
  };

  struct EcpTerm {
    std::uint32_t angular_momentum{0};
    std::uint32_t power{0};
    double exponent{0.0};
    double coefficient{0.0};
  };

  struct Element {
    int atomic_number{0};
    int ecp_core_electrons{0};
    std::vector<Shell> shells;
    std::vector<EcpTerm> ecp_terms;
  };

  /** Parse a MolSSI BSE v0.1 JSON file from disk. Throws std::runtime_error on error. */
  static BseBasisSet load_file(const std::string& path);

  /** Parse a MolSSI BSE v0.1 JSON document from a UTF-8 string. */
  static BseBasisSet parse_json(const std::string& json_text,
                                const std::string& source_label = "<memory>");

  /** Build a descriptor containing only the unique elements needed by `atomic_numbers`. */
  MaterializedBasisTemplate build_template(const std::vector<int>& atomic_numbers) const;

  const std::string& name() const { return name_; }
  std::size_t element_count() const { return elements_.size(); }

 private:
  std::string name_;
  std::unordered_map<int, Element> elements_;
};

}  // namespace lammps_gqc

#endif  // LAMMPS_GQC_BSE_BASIS_LOADER_H
