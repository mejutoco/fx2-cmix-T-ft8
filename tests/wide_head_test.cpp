#include "../cpp_infer/src/opt/qmat_dense.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
  using namespace fx2::opt;
  constexpr int R = 205, C = 192;
  const size_t n = qdense_bytes(R, C) + QMAT_TAIL_SLACK;
  std::vector<unsigned char> memory(n + 64), other(n + 64);
  auto align = [](unsigned char* p) { return reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(p) + 63) & ~uintptr_t(63)); };
  std::vector<int8_t> w(R * C), expanded(R * C);
  float scale[R], fine_scale[R];
  alignas(32) uint8_t a[C];
  float got[208], expected[208];
  uint32_t rng = 123;
  auto next = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
  for (int trial = 0; trial < 200; ++trial) {
    for (int i = 0; i < R * C; ++i)
      w[i] = trial < 2 ? (trial == 0 ? 63 : -63) : int(next() % 127) - 63;
    for (auto& x : a) x = trial < 2 ? 255 : next() % 256;
    for (auto& s : scale) s = 0.0009765625f;
    auto m = qdense_build(align(memory.data()), w.data(), scale, R, C, true, 63);
    qgemv_f32_wide192(m, a, got);
    for (int r = 0; r < R; ++r) {
      int32_t sum = 0;
      for (int i = 0; i < C; ++i) sum += (int(a[i]) - 128) * int(w[r * C + i]);
      assert(got[r] == float(sum) * scale[r]);
    }
    for (int r = R; r < 208; ++r) assert(got[r] == 0.0f);
  }
  // Expanding q4 by exactly eight and dividing BF16 scales by eight must
  // preserve every output bit, including signed zero on padded rows.
  for (int i = 0; i < R * C; ++i) { w[i] = int(next() % 15) - 7; expanded[i] = 8 * w[i]; }
  for (int r = 0; r < R; ++r) { scale[r] = (1 + next() % 128) / 65536.0f; fine_scale[r] = scale[r] / 8; }
  auto m4 = qdense_build(align(memory.data()), w.data(), scale, R, C, true);
  auto m7 = qdense_build(align(other.data()), expanded.data(), fine_scale, R, C, true, 63);
  qgemv_f32(m4, a, expected); qgemv_f32_wide192(m7, a, got);
  assert(std::memcmp(expected, got, sizeof(got)) == 0);
  std::puts("wide head: 200 scalar-oracle cases and exact q4 expansion passed");
}
