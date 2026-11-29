// Additional diagnostics over the unchanged CompactBox forward cache.
// Rasterizer/preprocess code remains subject to the upstream research license.
#include "v1_stats.h"
#include "cuda_rasterizer/rasterizer_impl.h"
#include "cuda_rasterizer/forward.h"
#include "cuda_rasterizer/config.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void replayJoint(int W,int H,int tiles_x,const uint2* ranges,
    const uint32_t* point_list,const uint32_t* last,const float* final_T,
    const float2* means,const float4* conic,const float* colors,const float* bg,
    const float* under,const float* over,float* output) {
    int pixel=blockIdx.x*blockDim.x+threadIdx.x;
    if(pixel>=W*H)return;
    int x=pixel%W,y=pixel/W,tile=(y/BLOCK_Y)*tiles_x+x/BLOCK_X;
    uint2 range=ranges[tile];
    int count=min((int)last[pixel],(int)(range.y-range.x));
    float trans_after=final_T[pixel];
    float behind[3]={bg[0],bg[1],bg[2]};
    for(int j=count-1;j>=0;--j) {
        uint32_t row=point_list[range.x+j];
        float2 mean=means[row];float4 co=conic[row];
        float dx=mean.x-x,dy=mean.y-y;
        float power=-.5f*(co.x*dx*dx+co.z*dy*dy)-co.y*dx*dy;
        if(power>0)continue;
        float alpha=fminf(.99f,co.w*expf(power));
        if(alpha<1.f/255.f)continue;
        // count ends at the actual final accepted contributor. Candidates that
        // caused early termination lie beyond it and cannot enter this replay.
        float trans_before=trans_after/(1.f-alpha);
        float weight=trans_before*alpha,norm2=0;
        for(int ch=0;ch<3;++ch) {
            float value=colors[row*3+ch];
            float effect=weight*(value-behind[ch]);norm2+=effect*effect;
            behind[ch]=alpha*value+(1.f-alpha)*behind[ch];
        }
        float effect=sqrtf(norm2),u=under[pixel],o=over[pixel];
        atomicAdd(output+6*row+0,weight);atomicAdd(output+6*row+1,weight*u);
        atomicAdd(output+6*row+2,effect*u);atomicAdd(output+6*row+3,effect);
        atomicAdd(output+6*row+4,weight*o);atomicAdd(output+6*row+5,effect*o);
        trans_after=trans_before;
    }
}

static void checkFloat(const torch::Tensor& t,const torch::Tensor& reference) {
    TORCH_CHECK(t.is_cuda() && t.device()==reference.device() && t.scalar_type()==torch::kFloat32 && t.is_contiguous(),"Expected contiguous float32 on same GPU");
}

torch::Tensor ReplayJointCUDA(int P,int R,int W,int H,
    const torch::Tensor& geometry,const torch::Tensor& binning,const torch::Tensor& image,
    const torch::Tensor& colors,const torch::Tensor& background,
    const torch::Tensor& under,const torch::Tensor& over) {
    c10::cuda::CUDAGuard guard(under.device());
    checkFloat(under,under);checkFloat(over,under);checkFloat(background,under);
    TORCH_CHECK(P>=0 && R>=0 && W>0 && H>0 && under.numel()==W*H && over.numel()==W*H,"Invalid replay dimensions");
    TORCH_CHECK(background.numel()==3,"Invalid background");
    auto out=torch::zeros({P,6},under.options());
    if(P==0 || R==0)return out;
    for(const auto& t:{geometry,binning,image})TORCH_CHECK(t.is_cuda() && t.device()==under.device() && t.scalar_type()==torch::kByte && t.is_contiguous(),"Invalid forward cache");
    char* g=(char*)geometry.data_ptr();char* b=(char*)binning.data_ptr();char* im=(char*)image.data_ptr();
    auto geom=CudaRasterizer::GeometryState::fromChunk(g,P);
    auto bins=CudaRasterizer::BinningState::fromChunk(b,R);
    auto img=CudaRasterizer::ImageState::fromChunk(im,W*H);
    const float* features=geom.rgb;
    if(colors.numel()){checkFloat(colors,under);TORCH_CHECK(colors.numel()==3*P,"Invalid colors");features=colors.data_ptr<float>();}
    auto stream=at::cuda::getCurrentCUDAStream();
    replayJoint<<<(W*H+255)/256,256,0,stream>>>(W,H,(W+BLOCK_X-1)/BLOCK_X,img.ranges,bins.point_list,
        img.n_contrib,img.accum_alpha,geom.means2D,geom.conic_opacity,features,background.data_ptr<float>(),
        under.data_ptr<float>(),over.data_ptr<float>(),out.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<torch::Tensor,torch::Tensor> ProjectV1CUDA(
    const torch::Tensor& means,const torch::Tensor& opacity,const torch::Tensor& scales,
    const torch::Tensor& rotation,const torch::Tensor& covariance,
    const torch::Tensor& view,const torch::Tensor& projection,const torch::Tensor& campos,
    int W,int H,float tanx,float tany,float mult) {
    c10::cuda::CUDAGuard guard(means.device());
    for(const auto& t:{means,opacity,view,projection,campos})checkFloat(t,means);
    int P=means.size(0);
    TORCH_CHECK(means.dim()==2 && means.size(1)==3 && opacity.numel()==P,"Invalid projection dimensions");
    TORCH_CHECK(W>0 && H>0 && tanx>0 && tany>0 && mult>0,"Invalid camera");
    auto metadata=torch::zeros({P,7},means.options());
    auto radii=torch::zeros({P},means.options().dtype(torch::kInt32));
    if(P==0)return std::make_tuple(metadata,radii);
    if(covariance.numel()){checkFloat(covariance,means);TORCH_CHECK(covariance.numel()==P*6,"Invalid covariance");}
    else {checkFloat(scales,means);checkFloat(rotation,means);TORCH_CHECK(scales.numel()==3*P && rotation.numel()==4*P,"Invalid scale/rotation");}
    auto buffer=torch::empty({(int64_t)CudaRasterizer::required<CudaRasterizer::GeometryState>(P)},means.options().dtype(torch::kByte));
    char* chunk=(char*)buffer.data_ptr();auto state=CudaRasterizer::GeometryState::fromChunk(chunk,P);
    auto colors=torch::zeros({P,3},means.options());
    dim3 grid((W+BLOCK_X-1)/BLOCK_X,(H+BLOCK_Y-1)/BLOCK_Y,1);
    // Call the existing preprocess: same perspective clamp, +0.3I filter,
    // centre convention and CompactBox visibility. No surrogate projection.
    FORWARD::preprocess(P,0,0,means.data_ptr<float>(),
        scales.numel()?(glm::vec3*)scales.data_ptr<float>():nullptr,1.f,
        rotation.numel()?(glm::vec4*)rotation.data_ptr<float>():nullptr,opacity.data_ptr<float>(),
        nullptr,nullptr,state.clamped,covariance.numel()?covariance.data_ptr<float>():nullptr,
        colors.data_ptr<float>(),view.data_ptr<float>(),projection.data_ptr<float>(),(glm::vec3*)campos.data_ptr<float>(),
        mult,W,H,W/(2.f*tanx),H/(2.f*tany),tanx,tany,radii.data_ptr<int>(),state.means2D,state.depths,
        state.cov3D,state.rgb,state.conic_opacity,grid,state.tiles_touched,false,metadata.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(metadata,radii);
}
