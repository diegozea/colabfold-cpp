// Helico's contact map (`--contacts=<file>`): a three-state token x token matrix - 0 UNKNOWN, 1 NO CONTACT, 2 CONTACT -
// that the port adds into z_init through Helico's contact table (contact_conditioning/weights). As Helico's own
// inference.py contacts_from_pairs builds it:
//   - an unlisted pair is UNKNOWN, never ABSENT: a top-k list cannot tell "not a contact" from "did not make the cut",
//     and the model was trained on that semantics
//   - a pair closer than 6 in sequence within one chain is DROPPED: pyconfind filters those out of the truth, so the
//     model never saw one asserted
//   - a pair is symmetric, (i, j) and (j, i) the same state
// The file is either
//   - cf-mfold's contacts.json (MarinFold's record: "pairs" ranked, 1-based, highest first), of which the first
//     --contacts-top=<N> pairs are taken as CONTACT - by default L, the polymer residues (the top-L list Helico's
//     benchmark conditions on; the whole ranked list would assert every pair), or
//   - text, a pair a line: `i j` on the first chain, or `A:i B:j` across chains (A the first polymer chain, B the
//     second, ...), optionally followed by `present`/`absent` (or 2/1; default present). Every line is taken unless
//     --contacts-top cuts it. `#` starts a comment.
// Residues are numbered 1.. within their chain. A residue the model atomises (a modified one) takes its first token.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "featurise.h"
#include "json.h"

namespace lf {

constexpr int HELICO_MIN_SEPARATION = 6;   // helico.contacts.MIN_SEQ_SEPARATION

struct ContactPair { int chainA, resA, chainB, resB, state; };

inline std::vector<ContactPair> readContactFile(const std::string& path, const std::string& text) {
  std::vector<ContactPair> out;
  size_t first = text.find_first_not_of(" \t\r\n");
  if (first != std::string::npos && text[first] == '{') {
    Json doc = parseJson(text);
    const Json* pairs = doc.get("pairs");
    if (!pairs || !pairs->isArray()) throw std::runtime_error(path + ": a JSON contact file wants a \"pairs\" list (cf-mfold's contacts.json)");
    for (const Json& p : pairs->a) {
      if (!p.isArray() || p.a.size() < 2 || !p.a[0].isNumber() || !p.a[1].isNumber())
        throw std::runtime_error(path + ": every entry of \"pairs\" is [i, j]");
      out.push_back({0, (int)p.a[0].n, 0, (int)p.a[1].n, 2});
    }
    return out;
  }
  std::istringstream in(text);
  std::string line;
  int lineNo = 0;
  auto residue = [&](const std::string& field, int& chain, int& res) {
    size_t colon = field.find(':');
    std::string number = field;
    chain = 0;
    if (colon != std::string::npos) {
      std::string id = field.substr(0, colon);
      if (id.size() != 1 || id[0] < 'A' || id[0] > 'Z')
        throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": a chain is one letter A.. (the polymer chains in order), not " + id);
      chain = id[0] - 'A';
      number = field.substr(colon + 1);
    }
    char* end = nullptr;
    long v = std::strtol(number.c_str(), &end, 10);
    if (number.empty() || *end) throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": not a residue number: " + field);
    res = (int)v;
  };
  while (std::getline(in, line)) {
    ++lineNo;
    size_t hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    std::istringstream f(line);
    std::vector<std::string> w;
    for (std::string x; f >> x;) w.push_back(x);
    if (w.empty()) continue;
    if (w.size() != 2 && w.size() != 3)
      throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": want `i j [present|absent]`");
    ContactPair c{};
    residue(w[0], c.chainA, c.resA);
    residue(w[1], c.chainB, c.resB);
    c.state = 2;
    if (w.size() == 3) {
      if (w[2] == "present" || w[2] == "2") c.state = 2;
      else if (w[2] == "absent" || w[2] == "1") c.state = 1;
      else throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": a state is present or absent, not " + w[2]);
    }
    out.push_back(c);
  }
  return out;
}

// the batch's contactState (tokens x tokens, as floats) and a one-line account of what was kept
inline std::string helicoContactState(Batch& b, const std::string& path, const std::string& text, const std::string& topArg) {
  std::vector<ContactPair> pairs = readContactFile(path, text);
  // each polymer chain's first global residue (residueOfToken counts polymer residues in chain order)
  std::vector<int> start;
  int residues = 0;
  for (const auto& c : b.chains) { start.push_back(residues); residues += (int)c.size(); }
  std::vector<int> tokenOf(residues, -1);
  for (int t = 0; t < b.tokens; ++t) {
    int r = b.residueOfToken[t];
    if (r >= 0 && r < residues && tokenOf[r] < 0) tokenOf[r] = t;
  }
  size_t top = pairs.size();
  if (!topArg.empty()) {
    char* end = nullptr;
    long v = std::strtol(topArg.c_str(), &end, 10);
    if (*end || v < 0) throw std::runtime_error("--contacts-top=" + topArg + ": want a count of pairs");
    top = std::min(top, (size_t)v);
  } else if (!text.empty() && text[text.find_first_not_of(" \t\r\n")] == '{') {
    top = std::min(top, (size_t)residues);   // a ranked list: its top L
  }
  const size_t T = (size_t)b.tokens;
  b.contactState.assign(T * T, 0.f);
  int kept = 0, close = 0, outside = 0, present = 0;
  for (size_t k = 0; k < top; ++k) {
    const ContactPair& p = pairs[k];
    auto token = [&](int chain, int res) {
      if (chain < 0 || chain >= (int)b.chains.size() || res < 1 || res > (int)b.chains[chain].size()) return -1;
      return tokenOf[start[chain] + res - 1];
    };
    int ti = token(p.chainA, p.resA), tj = token(p.chainB, p.resB);
    if (ti < 0 || tj < 0) { ++outside; continue; }
    if (p.chainA == p.chainB && std::abs(p.resA - p.resB) < HELICO_MIN_SEPARATION) { ++close; continue; }
    b.contactState[(size_t)ti * T + tj] = (float)p.state;
    b.contactState[(size_t)tj * T + ti] = (float)p.state;
    ++kept;
    if (p.state == 2) ++present;
  }
  if (outside) throw std::runtime_error(path + ": " + std::to_string(outside) + " pair(s) name a residue the input does not have");
  std::ostringstream said;
  said << "contacts: " << kept << " pairs from " << path << " (" << present << " present, " << kept - present << " absent";
  if (close) said << "; " << close << " closer than " << HELICO_MIN_SEPARATION << " in sequence dropped";
  said << "), every other pair unknown";
  return said.str();
}

}  // namespace lf
