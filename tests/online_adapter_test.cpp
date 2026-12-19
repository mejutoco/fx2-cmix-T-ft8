#include "../src/models/online-adapter.h"
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

void Run(bool gated) {
  OnlineAdapter encoder(gated), decoder(gated);
  std::array<float, 192> hidden{};
  std::array<float, 205> base{}, a{}, b{};
  base.fill(1.0f / 205);
  double early = 0, late = 0;
  for (int step = 0; step < 20000; ++step) {
    for (int j = 0; j < 192; ++j)
      hidden[j] = (j % 3 == 0 ? -1.0f : 1.0f);
    a = base; b = base;
    encoder.Apply(hidden.data(), a.data());
    decoder.Apply(hidden.data(), b.data());
    assert(std::memcmp(a.data(), b.data(), sizeof(a)) == 0);
    if (step < 32) assert(std::memcmp(a.data(), base.data(), sizeof(a)) == 0);
    double sum = 0;
    for (float p : a) { assert(p >= 0 && std::isfinite(p)); sum += p; }
    assert(std::abs(sum - 1) < 1e-5);
    if (step < 100) early -= std::log(a[7]);
    if (step >= 19900) late -= std::log(a[7]);
    encoder.Observe(7); decoder.Observe(7);
    assert(encoder.updates() == static_cast<unsigned>(step + 1) / 32);
  }
  assert(encoder.updates() == 625);
  assert(late < early * 0.9);
  const auto before = encoder.updates();
  encoder.ClearPendingPrediction();
  encoder.Observe(42);
  assert(encoder.updates() == before);
  std::printf("PASS: causal initialization, deterministic replay, normalized outputs, "
              "batch boundaries and learning; CE %.6f -> %.6f nats\n", early / 100, late / 100);
}

int main() { Run(false); Run(true); }
