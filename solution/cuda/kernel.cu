#include <torch/extension.h>

#include <limits>

namespace {

constexpr int64_t kHiddenSize = 7168;
constexpr int64_t kIntermediateSize = 2048;
constexpr int64_t kNumExpertsGlobal = 256;
constexpr int64_t kNumLocalExperts = 32;
constexpr int64_t kBlockSize = 128;
constexpr int64_t kTopK = 8;
constexpr int64_t kNumGroups = 8;
constexpr int64_t kTopKGroup = 4;
constexpr int64_t kHiddenBlocks = kHiddenSize / kBlockSize;
constexpr int64_t kIntermediateBlocks = kIntermediateSize / kBlockSize;
constexpr int64_t kGemm1OutSize = 2 * kIntermediateSize;
constexpr int64_t kGemm1OutBlocks = kGemm1OutSize / kBlockSize;

void check_tensor_device_and_dtype(const torch::Tensor& tensor, torch::ScalarType dtype, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has incorrect dtype");
}

void validate_inputs(
    const torch::Tensor& routing_logits,
    const torch::Tensor& routing_bias,
    const torch::Tensor& hidden_states,
    const torch::Tensor& hidden_states_scale,
    const torch::Tensor& gemm1_weights,
    const torch::Tensor& gemm1_weights_scale,
    const torch::Tensor& gemm2_weights,
    const torch::Tensor& gemm2_weights_scale) {
  const auto seq_len = routing_logits.size(0);

  TORCH_CHECK(routing_logits.dim() == 2, "routing_logits must have rank 2");
  TORCH_CHECK(routing_bias.dim() == 1, "routing_bias must have rank 1");
  TORCH_CHECK(hidden_states.dim() == 2, "hidden_states must have rank 2");
  TORCH_CHECK(hidden_states_scale.dim() == 2, "hidden_states_scale must have rank 2");
  TORCH_CHECK(gemm1_weights.dim() == 3, "gemm1_weights must have rank 3");
  TORCH_CHECK(gemm1_weights_scale.dim() == 3, "gemm1_weights_scale must have rank 3");
  TORCH_CHECK(gemm2_weights.dim() == 3, "gemm2_weights must have rank 3");
  TORCH_CHECK(gemm2_weights_scale.dim() == 3, "gemm2_weights_scale must have rank 3");

  TORCH_CHECK(routing_logits.size(1) == kNumExpertsGlobal, "routing_logits.shape[1] must be 256");
  TORCH_CHECK(routing_bias.size(0) == kNumExpertsGlobal, "routing_bias.shape[0] must be 256");
  TORCH_CHECK(hidden_states.size(0) == seq_len, "hidden_states.shape[0] must match seq_len");
  TORCH_CHECK(hidden_states.size(1) == kHiddenSize, "hidden_states.shape[1] must be 7168");
  TORCH_CHECK(
      hidden_states_scale.sizes() == torch::IntArrayRef({kHiddenBlocks, seq_len}),
      "hidden_states_scale must have shape [56, seq_len]");
  TORCH_CHECK(
      gemm1_weights.sizes() == torch::IntArrayRef({kNumLocalExperts, kGemm1OutSize, kHiddenSize}),
      "gemm1_weights must have shape [32, 4096, 7168]");
  TORCH_CHECK(
      gemm1_weights_scale.sizes()
          == torch::IntArrayRef({kNumLocalExperts, kGemm1OutBlocks, kHiddenBlocks}),
      "gemm1_weights_scale must have shape [32, 32, 56]");
  TORCH_CHECK(
      gemm2_weights.sizes()
          == torch::IntArrayRef({kNumLocalExperts, kHiddenSize, kIntermediateSize}),
      "gemm2_weights must have shape [32, 7168, 2048]");
  TORCH_CHECK(
      gemm2_weights_scale.sizes()
          == torch::IntArrayRef({kNumLocalExperts, kHiddenBlocks, kIntermediateBlocks}),
      "gemm2_weights_scale must have shape [32, 56, 16]");

  check_tensor_device_and_dtype(routing_logits, torch::kFloat32, "routing_logits");
  check_tensor_device_and_dtype(routing_bias, torch::kBFloat16, "routing_bias");
  check_tensor_device_and_dtype(hidden_states, at::kFloat8_e4m3fn, "hidden_states");
  check_tensor_device_and_dtype(hidden_states_scale, torch::kFloat32, "hidden_states_scale");
  check_tensor_device_and_dtype(gemm1_weights, at::kFloat8_e4m3fn, "gemm1_weights");
  check_tensor_device_and_dtype(gemm1_weights_scale, torch::kFloat32, "gemm1_weights_scale");
  check_tensor_device_and_dtype(gemm2_weights, at::kFloat8_e4m3fn, "gemm2_weights");
  check_tensor_device_and_dtype(gemm2_weights_scale, torch::kFloat32, "gemm2_weights_scale");

  const auto device = routing_logits.device();
  TORCH_CHECK(routing_bias.device() == device, "routing_bias must share the routing_logits device");
  TORCH_CHECK(hidden_states.device() == device, "hidden_states must share the routing_logits device");
  TORCH_CHECK(
      hidden_states_scale.device() == device,
      "hidden_states_scale must share the routing_logits device");
  TORCH_CHECK(
      gemm1_weights.device() == device && gemm1_weights_scale.device() == device
          && gemm2_weights.device() == device && gemm2_weights_scale.device() == device,
      "all tensors must live on the same CUDA device");
}

torch::Tensor expand_hidden_state_scales(const torch::Tensor& scales, int64_t seq_len) {
  return scales.permute({1, 0})
      .contiguous()
      .unsqueeze(-1)
      .repeat({1, 1, kBlockSize})
      .reshape({seq_len, kHiddenSize})
      .contiguous();
}

torch::Tensor expand_gemm1_scales(const torch::Tensor& scales) {
  return scales.unsqueeze(2)
      .unsqueeze(4)
      .repeat({1, 1, kBlockSize, 1, kBlockSize})
      .reshape({kNumLocalExperts, kGemm1OutSize, kHiddenSize})
      .contiguous();
}

torch::Tensor expand_gemm2_scales(const torch::Tensor& scales) {
  return scales.unsqueeze(2)
      .unsqueeze(4)
      .repeat({1, 1, kBlockSize, 1, kBlockSize})
      .reshape({kNumLocalExperts, kHiddenSize, kIntermediateSize})
      .contiguous();
}

}  // namespace

torch::Tensor kernel(
    const torch::Tensor& routing_logits,
    const torch::Tensor& routing_bias,
    const torch::Tensor& hidden_states,
    const torch::Tensor& hidden_states_scale,
    const torch::Tensor& gemm1_weights,
    const torch::Tensor& gemm1_weights_scale,
    const torch::Tensor& gemm2_weights,
    const torch::Tensor& gemm2_weights_scale,
    int64_t local_expert_offset,
    double routed_scaling_factor) {
  at::NoGradGuard no_grad_guard;

  validate_inputs(
      routing_logits,
      routing_bias,
      hidden_states,
      hidden_states_scale,
      gemm1_weights,
      gemm1_weights_scale,
      gemm2_weights,
      gemm2_weights_scale);

  const auto seq_len = routing_logits.size(0);
  const auto device = hidden_states.device();

  auto activations =
      hidden_states.to(torch::kFloat32) * expand_hidden_state_scales(hidden_states_scale.to(torch::kFloat32), seq_len);
  auto gemm1 =
      gemm1_weights.to(torch::kFloat32) * expand_gemm1_scales(gemm1_weights_scale.to(torch::kFloat32));
  auto gemm2 =
      gemm2_weights.to(torch::kFloat32) * expand_gemm2_scales(gemm2_weights_scale.to(torch::kFloat32));

  auto logits = routing_logits.to(torch::kFloat32);
  auto bias = routing_bias.to(torch::kFloat32).reshape({kNumExpertsGlobal});
  auto scores = 1.0 / (1.0 + torch::exp(-logits));
  auto biased_scores = scores + bias;

  const auto group_size = kNumExpertsGlobal / kNumGroups;
  auto grouped_scores = biased_scores.view({seq_len, kNumGroups, group_size});
  auto top2_vals = std::get<0>(torch::topk(grouped_scores, static_cast<int64_t>(2), 2, true, false));
  auto group_scores = top2_vals.sum(2);
  auto group_idx =
      std::get<1>(torch::topk(group_scores, static_cast<int64_t>(kTopKGroup), 1, true, false));
  auto group_mask = torch::zeros_like(group_scores);
  group_mask.scatter_(1, group_idx, torch::ones_like(group_idx, group_scores.options()));
  auto score_mask = group_mask.unsqueeze(2).expand({seq_len, kNumGroups, group_size}).reshape(
      {seq_len, kNumExpertsGlobal});

  const auto neg_inf = std::numeric_limits<float>::lowest();
  auto scores_pruned = biased_scores.masked_fill(score_mask == 0, neg_inf);
  auto topk_idx = std::get<1>(torch::topk(scores_pruned, static_cast<int64_t>(kTopK), 1, true, false));

  auto expert_mask = torch::zeros_like(scores);
  expert_mask.scatter_(1, topk_idx, torch::ones_like(topk_idx, scores.options()));
  auto weights = scores * expert_mask;
  auto weights_sum = weights.sum(1, true) + 1e-20;
  weights = (weights / weights_sum) * routed_scaling_factor;

  auto output = torch::zeros({seq_len, kHiddenSize}, hidden_states.options().dtype(torch::kFloat32).device(device));

  for (int64_t local_expert = 0; local_expert < kNumLocalExperts; ++local_expert) {
    const int64_t global_expert = local_expert_offset + local_expert;
    if (global_expert < 0 || global_expert >= kNumExpertsGlobal) {
      continue;
    }

    auto token_mask = topk_idx.eq(global_expert).any(1);
    if (!token_mask.any().item<bool>()) {
      continue;
    }

    auto token_idx = torch::nonzero(token_mask).squeeze(1);
    auto activations_e = activations.index_select(0, token_idx);
    auto gemm1_e = gemm1.select(0, local_expert);
    auto gemm2_e = gemm2.select(0, local_expert);

    auto gemm1_out = torch::matmul(activations_e, gemm1_e.transpose(0, 1));
    auto x1 = gemm1_out.slice(1, 0, kIntermediateSize);
    auto x2 = gemm1_out.slice(1, kIntermediateSize, kGemm1OutSize);
    auto gated = (x2 / (1.0 + torch::exp(-x2))) * x1;
    auto expert_output = torch::matmul(gated, gemm2_e.transpose(0, 1));

    auto token_weights = weights.index_select(0, token_idx).select(1, global_expert);
    output.index_add_(0, token_idx, expert_output * token_weights.unsqueeze(1));
  }

  return output.to(torch::kBFloat16);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("kernel", &kernel, "Naive fused-MoE reference-faithful kernel");
}
