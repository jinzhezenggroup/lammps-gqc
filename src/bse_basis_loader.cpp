#include "bse_basis_loader.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace lammps_gqc {
namespace {

bool ends_with_ci(const std::string& s, const std::string& suffix) {
  if (s.size() < suffix.size()) return false;
  const std::size_t off = s.size() - suffix.size();
  for (std::size_t i = 0; i < suffix.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
        std::tolower(static_cast<unsigned char>(suffix[i]))) {
      return false;
    }
  }
  return true;
}

// Minimal self-contained RFC 8259 JSON parser (no external dependencies).
// Uses unique_ptr for recursive Array/Object storage so JsonValue is strictly
// complete for std::variant under libstdc++ C++17.
struct JsonValue {
  using Array = std::vector<JsonValue>;
  using Object = std::unordered_map<std::string, JsonValue>;
  std::variant<std::nullptr_t, bool, double, std::string, std::unique_ptr<Array>,
               std::unique_ptr<Object>>
      data{nullptr};

  bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
  bool is_number() const { return std::holds_alternative<double>(data); }
  bool is_string() const { return std::holds_alternative<std::string>(data); }
  bool is_array() const { return std::holds_alternative<std::unique_ptr<Array>>(data); }
  bool is_object() const { return std::holds_alternative<std::unique_ptr<Object>>(data); }

  double as_number(const char* ctx) const {
    if (!is_number()) throw std::runtime_error(std::string("BSE JSON expected number for ") + ctx);
    return std::get<double>(data);
  }
  const std::string& as_string(const char* ctx) const {
    if (!is_string()) throw std::runtime_error(std::string("BSE JSON expected string for ") + ctx);
    return std::get<std::string>(data);
  }
  const Array& as_array(const char* ctx) const {
    if (!is_array()) throw std::runtime_error(std::string("BSE JSON expected array for ") + ctx);
    return *std::get<std::unique_ptr<Array>>(data);
  }
  const Object& as_object(const char* ctx) const {
    if (!is_object()) throw std::runtime_error(std::string("BSE JSON expected object for ") + ctx);
    return *std::get<std::unique_ptr<Object>>(data);
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& input) : s_(input) {}

  JsonValue parse() {
    skip_ws();
    JsonValue v = parse_value();
    skip_ws();
    if (pos_ != s_.size()) {
      throw std::runtime_error("BSE JSON unexpected trailing characters at offset " +
                               std::to_string(pos_));
    }
    return v;
  }

 private:
  const std::string& s_;
  std::size_t pos_{0};

  void skip_ws() {
    while (pos_ < s_.size() &&
           (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
      ++pos_;
    }
  }

  char peek() const {
    if (pos_ >= s_.size()) throw std::runtime_error("BSE JSON unexpected end of input");
    return s_[pos_];
  }

  JsonValue parse_value() {
    skip_ws();
    const char c = peek();
    if (c == '{') return parse_object();
    if (c == '[') return parse_array();
    if (c == '"') {
      JsonValue v;
      v.data = parse_string();
      return v;
    }
    if (c == 't' || c == 'f') return parse_bool();
    if (c == 'n') return parse_null();
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
    throw std::runtime_error(std::string("BSE JSON unexpected character '") + c + "' at offset " +
                             std::to_string(pos_));
  }

  JsonValue parse_object() {
    ++pos_;  // '{'
    auto obj = std::make_unique<JsonValue::Object>();
    skip_ws();
    if (peek() == '}') {
      ++pos_;
      JsonValue v;
      v.data = std::move(obj);
      return v;
    }
    while (true) {
      skip_ws();
      if (peek() != '"') throw std::runtime_error("BSE JSON expected object key string");
      std::string key = parse_string();
      skip_ws();
      if (peek() != ':') throw std::runtime_error("BSE JSON expected ':' after object key");
      ++pos_;
      JsonValue val = parse_value();
      obj->emplace(std::move(key), std::move(val));
      skip_ws();
      const char sep = peek();
      if (sep == '}') {
        ++pos_;
        break;
      }
      if (sep != ',') throw std::runtime_error("BSE JSON expected ',' or '}' in object");
      ++pos_;
    }
    JsonValue v;
    v.data = std::move(obj);
    return v;
  }

  JsonValue parse_array() {
    ++pos_;  // '['
    auto arr = std::make_unique<JsonValue::Array>();
    skip_ws();
    if (peek() == ']') {
      ++pos_;
      JsonValue v;
      v.data = std::move(arr);
      return v;
    }
    while (true) {
      arr->push_back(parse_value());
      skip_ws();
      const char sep = peek();
      if (sep == ']') {
        ++pos_;
        break;
      }
      if (sep != ',') throw std::runtime_error("BSE JSON expected ',' or ']' in array");
      ++pos_;
    }
    JsonValue v;
    v.data = std::move(arr);
    return v;
  }

  static void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp <= 0x7Fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  std::uint32_t parse_hex4() {
    if (pos_ + 4 > s_.size()) throw std::runtime_error("BSE JSON truncated \\u escape");
    std::uint32_t val = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = s_[pos_++];
      val <<= 4;
      if (c >= '0' && c <= '9')
        val |= static_cast<std::uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f')
        val |= static_cast<std::uint32_t>(10 + (c - 'a'));
      else if (c >= 'A' && c <= 'F')
        val |= static_cast<std::uint32_t>(10 + (c - 'A'));
      else
        throw std::runtime_error("BSE JSON invalid hex digit in \\u escape");
    }
    return val;
  }

  std::string parse_string() {
    ++pos_;  // opening '"'
    std::string out;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') return out;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= s_.size()) throw std::runtime_error("BSE JSON truncated escape sequence");
      const char esc = s_[pos_++];
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          std::uint32_t cp = parse_hex4();
          if (cp >= 0xD800u && cp <= 0xDBFFu && pos_ + 2 <= s_.size() && s_[pos_] == '\\' &&
              s_[pos_ + 1] == 'u') {
            pos_ += 2;
            const std::uint32_t low = parse_hex4();
            if (low >= 0xDC00u && low <= 0xDFFFu) {
              cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
            }
          }
          append_utf8(out, cp);
          break;
        }
        default:
          throw std::runtime_error("BSE JSON invalid escape character");
      }
    }
    throw std::runtime_error("BSE JSON unterminated string");
  }

  JsonValue parse_bool() {
    if (s_.compare(pos_, 4, "true") == 0) {
      pos_ += 4;
      JsonValue v;
      v.data = true;
      return v;
    }
    if (s_.compare(pos_, 5, "false") == 0) {
      pos_ += 5;
      JsonValue v;
      v.data = false;
      return v;
    }
    throw std::runtime_error("BSE JSON invalid boolean token");
  }

  JsonValue parse_null() {
    if (s_.compare(pos_, 4, "null") == 0) {
      pos_ += 4;
      return JsonValue{};
    }
    throw std::runtime_error("BSE JSON invalid null token");
  }

  JsonValue parse_number() {
    const std::size_t start = pos_;
    if (s_[pos_] == '-') ++pos_;
    if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
      throw std::runtime_error("BSE JSON invalid number");
    }
    while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      ++pos_;
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
        throw std::runtime_error("BSE JSON invalid fractional number");
      }
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
        throw std::runtime_error("BSE JSON invalid exponent");
      }
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }
    const std::string token = s_.substr(start, pos_ - start);
    char* end = nullptr;
    const double val = std::strtod(token.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(val)) {
      throw std::runtime_error("BSE JSON non-finite number: " + token);
    }
    JsonValue v;
    v.data = val;
    return v;
  }
};

double parse_real_value(const JsonValue& v, const char* ctx) {
  if (v.is_number()) return v.as_number(ctx);
  if (v.is_string()) {
    std::string raw = v.as_string(ctx);
    for (char& c : raw) {
      if (c == 'D' || c == 'd') c = 'e';
    }
    char* end = nullptr;
    const double val = std::strtod(raw.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(val)) {
      throw std::runtime_error(std::string("BSE JSON invalid float string for ") + ctx + ": " +
                               raw);
    }
    return val;
  }
  throw std::runtime_error(std::string("BSE JSON expected number or string for ") + ctx);
}

int parse_int_value(const JsonValue& v, const char* ctx) {
  const double d = parse_real_value(v, ctx);
  const double r = std::rint(d);
  if (std::fabs(d - r) > 1.0e-9 || r < -1.0e9 || r > 1.0e9) {
    throw std::runtime_error(std::string("BSE JSON expected integer for ") + ctx);
  }
  return static_cast<int>(r);
}

std::uint32_t checked_u32(std::size_t n, const char* ctx) {
  if (n > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error(std::string("BSE basis template overflow for ") + ctx);
  }
  return static_cast<std::uint32_t>(n);
}

}  // namespace

bool is_bse_basis_path(const std::string& basis_spec) {
  if (basis_spec.empty()) return false;
  return ends_with_ci(basis_spec, ".json") || basis_spec.find('/') != std::string::npos ||
         basis_spec.find('\\') != std::string::npos;
}

generativeqc_basis_template_descriptor_v1 MaterializedBasisTemplate::descriptor() const {
  generativeqc_basis_template_descriptor_v1 desc{};
  desc.struct_size = sizeof(desc);
  desc.abi_version = GENERATIVEQC_ABI_VERSION;
  desc.elements = elements.empty() ? nullptr : elements.data();
  desc.element_count = checked_u32(elements.size(), "element_count");
  desc.shells = shells.empty() ? nullptr : shells.data();
  desc.shell_count = checked_u32(shells.size(), "shell_count");
  desc.exponents = exponents.empty() ? nullptr : exponents.data();
  desc.exponent_count = checked_u32(exponents.size(), "exponent_count");
  desc.coefficients = coefficients.empty() ? nullptr : coefficients.data();
  desc.coefficient_count = checked_u32(coefficients.size(), "coefficient_count");
  desc.ecp_terms = ecp_terms.empty() ? nullptr : ecp_terms.data();
  desc.ecp_term_count = checked_u32(ecp_terms.size(), "ecp_term_count");
  return desc;
}

BseBasisSet BseBasisSet::load_file(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Cannot open MolSSI BSE basis JSON file: " + path);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return parse_json(oss.str(), path);
}

BseBasisSet BseBasisSet::parse_json(const std::string& json_text, const std::string& source_label) {
  JsonParser parser(json_text);
  const JsonValue root = parser.parse();
  const auto& root_obj = root.as_object("root");

  BseBasisSet out;
  if (auto it = root_obj.find("name"); it != root_obj.end() && it->second.is_string()) {
    out.name_ = it->second.as_string("name");
  } else {
    out.name_ = source_label;
  }

  const auto elems_it = root_obj.find("elements");
  if (elems_it == root_obj.end()) {
    throw std::runtime_error("BSE JSON missing 'elements' object in " + source_label);
  }
  const auto& elems_obj = elems_it->second.as_object("elements");

  for (const auto& [z_key, elem_val] : elems_obj) {
    char* end = nullptr;
    const long z_long = std::strtol(z_key.c_str(), &end, 10);
    if (!end || *end != '\0' || z_long < 1 || z_long > 118) {
      throw std::runtime_error("BSE JSON invalid atomic number key '" + z_key + "' in " +
                               source_label);
    }
    const auto& elem_obj = elem_val.as_object("element");
    Element elem;
    elem.atomic_number = static_cast<int>(z_long);

    const auto shells_it = elem_obj.find("electron_shells");
    if (shells_it == elem_obj.end()) {
      throw std::runtime_error("BSE JSON missing 'electron_shells' for Z=" + z_key + " in " +
                               source_label);
    }
    for (const auto& shell_val : shells_it->second.as_array("electron_shells")) {
      const auto& sh_obj = shell_val.as_object("electron_shell");
      const auto am_it = sh_obj.find("angular_momentum");
      const auto exp_it = sh_obj.find("exponents");
      const auto coef_it = sh_obj.find("coefficients");
      if (am_it == sh_obj.end() || exp_it == sh_obj.end() || coef_it == sh_obj.end()) {
        throw std::runtime_error("BSE JSON shell missing angular_momentum/exponents/coefficients");
      }

      const auto& am_arr = am_it->second.as_array("angular_momentum");
      if (am_arr.empty()) throw std::runtime_error("BSE JSON empty angular_momentum array");
      std::vector<std::uint32_t> ams;
      ams.reserve(am_arr.size());
      for (const auto& a : am_arr) {
        const int l = parse_int_value(a, "angular_momentum");
        if (l < 0 || l > 32) throw std::runtime_error("BSE JSON invalid angular_momentum");
        ams.push_back(static_cast<std::uint32_t>(l));
      }

      const auto& exp_arr = exp_it->second.as_array("exponents");
      if (exp_arr.empty()) throw std::runtime_error("BSE JSON empty exponents array");
      std::vector<double> exponents;
      exponents.reserve(exp_arr.size());
      for (const auto& e : exp_arr) {
        const double alpha = parse_real_value(e, "exponent");
        if (alpha <= 0.0) throw std::runtime_error("BSE JSON non-positive exponent");
        exponents.push_back(alpha);
      }

      const auto& coef_rows = coef_it->second.as_array("coefficients");
      if (coef_rows.empty()) throw std::runtime_error("BSE JSON empty coefficients array");
      std::vector<std::vector<double>> rows;
      rows.reserve(coef_rows.size());
      for (const auto& row_val : coef_rows) {
        const auto& row_arr = row_val.as_array("coefficient row");
        if (row_arr.size() != exponents.size()) {
          throw std::runtime_error("BSE JSON coefficient row length does not match exponents");
        }
        std::vector<double> row;
        row.reserve(row_arr.size());
        for (const auto& c : row_arr) row.push_back(parse_real_value(c, "coefficient"));
        rows.push_back(std::move(row));
      }

      if (ams.size() == 1) {
        Shell s;
        s.angular_momentum = ams[0];
        s.exponents = std::move(exponents);
        s.coefficients = std::move(rows);
        elem.shells.push_back(std::move(s));
      } else {
        // Combined SP / SPD shell: one coefficient row per angular momentum.
        if (rows.size() != ams.size()) {
          throw std::runtime_error(
              "BSE JSON combined-AM shell must have one coefficient row per angular_momentum");
        }
        for (std::size_t k = 0; k < ams.size(); ++k) {
          Shell s;
          s.angular_momentum = ams[k];
          s.exponents = exponents;
          s.coefficients.push_back(std::move(rows[k]));
          elem.shells.push_back(std::move(s));
        }
      }
    }

    if (auto ecp_e_it = elem_obj.find("ecp_electrons");
        ecp_e_it != elem_obj.end() && !ecp_e_it->second.is_null()) {
      elem.ecp_core_electrons = parse_int_value(ecp_e_it->second, "ecp_electrons");
    }
    if (auto ecp_p_it = elem_obj.find("ecp_potentials");
        ecp_p_it != elem_obj.end() && !ecp_p_it->second.is_null()) {
      for (const auto& pot_val : ecp_p_it->second.as_array("ecp_potentials")) {
        const auto& pot = pot_val.as_object("ecp_potential");
        if (auto type_it = pot.find("ecp_type"); type_it != pot.end()) {
          const std::string& t = type_it->second.as_string("ecp_type");
          if (t != "scalar_ecp") {
            throw std::runtime_error("BSE JSON unsupported ecp_type: " + t);
          }
        }
        const auto& am_arr = pot.at("angular_momentum").as_array("ecp angular_momentum");
        if (am_arr.size() != 1) {
          throw std::runtime_error("BSE JSON ECP angular_momentum must have length 1");
        }
        const int l = parse_int_value(am_arr[0], "ecp angular_momentum");
        if (l < 0 || l > 32) throw std::runtime_error("BSE JSON invalid ECP angular_momentum");

        const auto& r_exp = pot.at("r_exponents").as_array("r_exponents");
        const auto& g_exp = pot.at("gaussian_exponents").as_array("gaussian_exponents");
        const auto& c_rows = pot.at("coefficients").as_array("ecp coefficients");
        if (c_rows.size() != 1) {
          throw std::runtime_error("BSE JSON scalar ECP requires exactly one coefficient row");
        }
        const auto& c_row = c_rows[0].as_array("ecp coefficient row");
        if (r_exp.size() != g_exp.size() || r_exp.size() != c_row.size()) {
          throw std::runtime_error("BSE JSON mismatched ECP term array lengths");
        }
        for (std::size_t k = 0; k < r_exp.size(); ++k) {
          const int pwr = parse_int_value(r_exp[k], "r_exponent");
          if (pwr < 0 || pwr > 32) throw std::runtime_error("BSE JSON invalid ECP r_exponent");
          EcpTerm term;
          term.angular_momentum = static_cast<std::uint32_t>(l);
          term.power = static_cast<std::uint32_t>(pwr);
          term.exponent = parse_real_value(g_exp[k], "gaussian_exponent");
          term.coefficient = parse_real_value(c_row[k], "ecp coefficient");
          elem.ecp_terms.push_back(term);
        }
      }
    }

    if ((elem.ecp_core_electrons > 0) != (!elem.ecp_terms.empty())) {
      throw std::runtime_error("BSE JSON inconsistent ecp_electrons/ecp_potentials for Z=" + z_key);
    }
    out.elements_.emplace(elem.atomic_number, std::move(elem));
  }

  if (out.elements_.empty()) {
    throw std::runtime_error("BSE JSON contains no elements in " + source_label);
  }
  return out;
}

MaterializedBasisTemplate BseBasisSet::build_template(
    const std::vector<int>& atomic_numbers) const {
  std::vector<int> unique_z = atomic_numbers;
  std::sort(unique_z.begin(), unique_z.end());
  unique_z.erase(std::unique(unique_z.begin(), unique_z.end()), unique_z.end());

  MaterializedBasisTemplate tpl;
  for (const int z : unique_z) {
    const auto it = elements_.find(z);
    if (it == elements_.end()) {
      throw std::runtime_error("BSE basis '" + name_ + "' is missing element Z=" +
                               std::to_string(z));
    }
    const Element& elem = it->second;
    const std::uint32_t shell_offset = checked_u32(tpl.shells.size(), "shell_offset");
    for (const Shell& sh : elem.shells) {
      const std::uint32_t exp_offset = checked_u32(tpl.exponents.size(), "exponent_offset");
      const std::uint32_t coef_offset = checked_u32(tpl.coefficients.size(), "coefficient_offset");
      tpl.exponents.insert(tpl.exponents.end(), sh.exponents.begin(), sh.exponents.end());
      for (const auto& row : sh.coefficients) {
        tpl.coefficients.insert(tpl.coefficients.end(), row.begin(), row.end());
      }
      generativeqc_basis_shell_template_v1 st{};
      st.angular_momentum = sh.angular_momentum;
      st.exponent_offset = exp_offset;
      st.primitive_count = checked_u32(sh.exponents.size(), "primitive_count");
      st.coefficient_offset = coef_offset;
      st.contraction_count = checked_u32(sh.coefficients.size(), "contraction_count");
      tpl.shells.push_back(st);
    }

    const std::uint32_t ecp_offset = checked_u32(tpl.ecp_terms.size(), "ecp_term_offset");
    for (const EcpTerm& term : elem.ecp_terms) {
      generativeqc_basis_ecp_template_v1 et{};
      et.angular_momentum = term.angular_momentum;
      et.power = term.power;
      et.exponent = term.exponent;
      et.coefficient = term.coefficient;
      tpl.ecp_terms.push_back(et);
    }

    generativeqc_basis_element_template_v1 etpl{};
    etpl.atomic_number = elem.atomic_number;
    etpl.ecp_core_electrons = elem.ecp_core_electrons;
    etpl.shell_offset = shell_offset;
    etpl.shell_count = checked_u32(tpl.shells.size() - shell_offset, "shell_count");
    etpl.ecp_term_offset = ecp_offset;
    etpl.ecp_term_count = checked_u32(tpl.ecp_terms.size() - ecp_offset, "ecp_term_count");
    tpl.elements.push_back(etpl);
  }
  return tpl;
}

}  // namespace lammps_gqc
