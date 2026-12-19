#include <cstdint>
#include <cstring>
#include <cassert>
#include <cstdio>
#include "../src/readalike_prepr/phda9_preprocess.h"

int main() {
  // Padding also makes the legacy lookahead loads stay inside an object.
  char input[128] = "&lt; &gt; &quot;";
  char output[256] = {};
  hent(input, output);
  assert(std::strcmp(output, "&< &> &\"") == 0);
  std::memset(output, 0, sizeof(output));
  std::strcpy(input, "&&lt; &&gt; &&quot;");
  hent2(input, output);
  assert(std::strcmp(output, "&&< &&> &&\"") == 0);
  std::puts("PASS: entity windows wrap explicitly at optimization boundaries");
}
