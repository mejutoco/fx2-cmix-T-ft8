#include "online-adapter.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
[[noreturn]] void Invalid(const char* reason) {
  std::fprintf(stderr, "online adapter: %s\n", reason);
  std::exit(1);
}
}

OnlineAdapter::OnlineAdapter(bool safe_mix) : safe_mix_(safe_mix) {
  // Integer PRNG and exact powers-of-two scaling avoid implementation-defined
  // random distributions, seeds from the OS, or hidden decoder dependencies.
  uint32_t state = 0x434d4958u;
  for (int i = 0; i < kDown; ++i) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    weights_[i] = (static_cast<int>(state >> 16) - 32768) / 262144.0f;
  }
}

void OnlineAdapter::Apply(const float* hidden, float* probabilities) {
  if (pending_) Invalid("prediction overwritten before observation");
  double base_sum = 0;
  for (int i = 0; i < kVocab; ++i) {
    if (!(probabilities[i] >= 0) || !std::isfinite(probabilities[i]))
      Invalid("invalid base probabilities");
    base_sum += probabilities[i];
  }
  if (!(base_sum > 0)) Invalid("empty base distribution");
  for (int i = 0; i < kVocab; ++i)
    base_probabilities_[i] = static_cast<float>(probabilities[i] / base_sum);
  std::copy(hidden, hidden + kWidth, hidden_.begin());
  for (int r = 0; r < kRank; ++r) {
    float value = 0;
    for (int j = 0; j < kWidth; ++j)
      value += weights_[r * kWidth + j] * hidden[j];
    features_[r] = std::tanh(value);
  }
  double normalizer = 0;
  if (updates_ == 0) {
    // Preserve the original predictor exactly until a complete causal batch
    // is available. The output projections and bias start at zero.
    for (int i = 0; i < kVocab; ++i) {
      if (!(probabilities[i] >= 0) || !std::isfinite(probabilities[i]))
        Invalid("invalid base probabilities");
      probabilities_[i] = probabilities[i];
      normalizer += probabilities[i];
    }
  } else {
    std::array<float, kVocab> logits;
    float max_logit = -INFINITY;
    for (int i = 0; i < kVocab; ++i) {
      if (!(probabilities[i] >= 0) || !std::isfinite(probabilities[i]))
        Invalid("invalid base probabilities");
      float correction = weights_[kDown + kUp + i];
      for (int r = 0; r < kRank; ++r)
        correction += weights_[kDown + i * kRank + r] * features_[r];
      logits[i] = std::log(std::max(probabilities[i], 1e-6f)) + correction;
      if (!std::isfinite(logits[i])) Invalid("non-finite adapted logits");
      max_logit = std::max(max_logit, logits[i]);
    }
    for (int i = 0; i < kVocab; ++i) {
      probabilities_[i] = std::exp(logits[i] - max_logit);
      normalizer += probabilities_[i];
    }
  }
  if (!(normalizer > 0)) Invalid("empty probability distribution");
  for (int i = 0; i < kVocab; ++i) {
    probabilities_[i] = static_cast<float>(probabilities_[i] / normalizer);
    if (updates_ != 0) {
      probabilities[i] = safe_mix_ ? static_cast<float>(
          mixture_weight_ * probabilities_[i] + (1 - mixture_weight_) * base_probabilities_[i])
          : probabilities_[i];
    }
  }
  pending_ = true;
}

void OnlineAdapter::Observe(int token) {
  if (token < 0 || token >= kVocab) Invalid("target outside vocabulary");
  if (!pending_) return;  // article-first rows come from PPMD, not this head
  pending_ = false;
  ++observations_;
  if (safe_mix_ && updates_ != 0) {
    // Causal two-expert posterior, with vanishing fixed share so a temporarily
    // worse adaptive expert can recover after a distribution change. No target
    // influences the distribution that was used to encode that target.
    const double a = mixture_weight_ * probabilities_[token];
    const double b = (1 - mixture_weight_) * base_probabilities_[token];
    if (!(a + b > 0)) Invalid("empty mixture target probability");
    const double posterior = a / (a + b);
    const double share = 1.0 / (observations_ + 2.0);
    mixture_weight_ = (1 - share) * posterior + 0.5 * share;
  }
  std::array<float, kRank> feature_gradient{};
  for (int i = 0; i < kVocab; ++i) {
    const float g = probabilities_[i] - (i == token ? 1.0f : 0.0f);
    gradient_[kDown + kUp + i] += g;
    for (int r = 0; r < kRank; ++r) {
      const int index = kDown + i * kRank + r;
      gradient_[index] += g * features_[r];
      feature_gradient[r] += g * weights_[index];
    }
  }
  for (int r = 0; r < kRank; ++r) {
    const float g = feature_gradient[r] * (1.0f - features_[r] * features_[r]);
    for (int j = 0; j < kWidth; ++j)
      gradient_[r * kWidth + j] += g * hidden_[j];
  }
  if (++batch_size_ == kBatch) Update();
}

void OnlineAdapter::Update() {
  double norm_squared = 0;
  for (float value : gradient_) {
    const double g = value / kBatch;
    norm_squared += g * g;
  }
  if (!std::isfinite(norm_squared)) Invalid("non-finite gradient");
  const float scale = static_cast<float>(
      std::min(1.0, 0.25 / (std::sqrt(norm_squared) + 1e-6)) / kBatch);
  constexpr float beta2 = 0.9999f;
  beta2_power_ *= beta2;
  const double correction = 1.0 - beta2_power_;
  for (int i = 0; i < kParameters; ++i) {
    const float g = gradient_[i] * scale;
    second_moment_[i] = beta2 * second_moment_[i] + (1 - beta2) * g * g;
    weights_[i] -= static_cast<float>(0.0003 * g /
        (std::sqrt(second_moment_[i] / correction) + 1e-8));
    if (!std::isfinite(weights_[i])) Invalid("non-finite learned weights");
  }
  gradient_.fill(0);
  batch_size_ = 0;
  ++updates_;
}
