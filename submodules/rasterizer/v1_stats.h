#pragma once
#include <torch/extension.h>
torch::Tensor ReplayJointCUDA(int P, int R, int W, int H,
    const torch::Tensor& geometry, const torch::Tensor& binning, const torch::Tensor& image,
    const torch::Tensor& colors, const torch::Tensor& background,
    const torch::Tensor& under, const torch::Tensor& over);
std::tuple<torch::Tensor,torch::Tensor> ProjectV1CUDA(
    const torch::Tensor& means, const torch::Tensor& opacity, const torch::Tensor& scales,
    const torch::Tensor& rotation, const torch::Tensor& covariance,
    const torch::Tensor& view, const torch::Tensor& projection, const torch::Tensor& campos,
    int W,int H,float tanx,float tany,float mult);
