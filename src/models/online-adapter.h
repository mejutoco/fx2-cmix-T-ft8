#ifndef FX2T_ONLINE_ADAPTER_H
#define FX2T_ONLINE_ADAPTER_H

#include <array>
#include <cstdint>

// Causal rank-8 residual head. No pretrained adapter state is required: the
// decoder reconstructs every update from already decoded bytes. This is an
// experimental predictor, enabled only by -DFX2T_ONLINE_ADAPTER.
class OnlineAdapter {
 public:
  static constexpr int kWidth = 192, kVocab = 205, kRank = 8, kBatch = 32;
  static constexpr int kDown = kRank * kWidth;
  static constexpr int kUp = kVocab * kRank;
  static constexpr int kParameters = kDown + kUp + kVocab;

  explicit OnlineAdapter(bool safe_mix = false);
  void Observe(int decoded_token);
  void Apply(const float* hidden192, float* probabilities205);
  void ClearPendingPrediction() { pending_ = false; }
  uint64_t updates() const { return updates_; }

 private:
  void Update();
  std::array<float, kParameters> weights_{}, gradient_{}, second_moment_{};
  std::array<float, kWidth> hidden_{};
  std::array<float, kRank> features_{};
  std::array<float, kVocab> probabilities_{};
  std::array<float, kVocab> base_probabilities_{};
  bool safe_mix_;
  double mixture_weight_ = 0.5;
  uint64_t observations_ = 0;
  bool pending_ = false;
  int batch_size_ = 0;
  uint64_t updates_ = 0;
  double beta2_power_ = 1.0;
};
#endif
