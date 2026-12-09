// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/rf3_template_centers_test.cpp -ldl -o /tmp/rf3_template_centers_test
#include "templates.h"
#include <cassert>
#include <iostream>
using namespace lf;
void check_rf3_template_centers() {
  // RF3 uses each atomized token's center, including SE/P outside atom37;
  // missing template atoms stay unset and a standard residue is unchanged.
  BuildOptions templ;
  templ.text = R"(data_centers
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
ATOM CA ALA A 1 12 0 0 1
HETATM N MSE A 2 1 0 0 1
HETATM C MSE A 2 3 0 0 1
HETATM SE MSE A 2 7 0 0 1
HETATM N SEP A 3 4 0 0 1
HETATM P SEP A 3 9 0 0 1
#
)";
  templ.query = "AMS"; templ.tokens = 8;
  std::function<int(int)> tokenOf = [](int r) { return r == 0 ? 0 : r == 1 ? 1 : 5; };
  templ.tokenOf = &tokenOf;
  auto standard = buildTemplate(templ).slot;
  std::vector<ModifiedSpan> spans;
  for (auto spec : {std::pair<int, std::vector<std::string>>{1, {"N", "C", "SE", "CE"}}, {5, {"N", "P", "O1P"}}}) {
    ModifiedSpan span; span.from = spec.first; span.count = (int)spec.second.size();
    for (auto name : spec.second) { CompAtom a; a.name = name; span.atoms.push_back(a); }
    spans.push_back(span);
  }
  templ.atomizedCenters = &spans;
  auto centers = buildTemplate(templ).slot;
  for (int a = 0; a < NUM_DENSE; ++a) {
    assert(centers.atomMask[a] == standard.atomMask[a]);
    for (int x = 0; x < 3; ++x) assert(centers.atomPositions[a * 3 + x] == standard.atomPositions[a * 3 + x]);
  }
  for (auto [token, x] : {std::pair<int,int>{1,1}, {2,3}, {3,7}, {5,4}, {6,9}}) {
    assert(centers.atomMask[token * NUM_DENSE + 1] == 1);
    assert(centers.atomPositions[(token * NUM_DENSE + 1) * 3] == x);
  }
  for (int token : {4, 7}) for (int a = 0; a < NUM_DENSE; ++a) assert(centers.atomMask[token * NUM_DENSE + a] == 0);
}

int main() {
  check_rf3_template_centers();
  std::cout << "RF3 atomised template centres passed\n";
}
