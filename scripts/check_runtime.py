"""Verify that native extensions are loaded from this repository's local build."""
from pathlib import Path
import json
import torch
import diff_gaussian_rasterization_v1 as raster
import fused_ssim
import fused_ssim_cuda
import simple_knn._C as knn

root=Path(__file__).resolve().parents[1]
modules=[raster,raster._C,fused_ssim,fused_ssim_cuda,knn]
locations={m.__name__:str(Path(m.__file__).resolve()) for m in modules}
assert all(Path(p).is_relative_to(root) for p in locations.values()),locations
assert torch.cuda.is_available()
points=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],device='cuda')
assert torch.isfinite(knn.distCUDA2(points)).all()
record=dict(passed=True,torch=torch.__version__,cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0),native_modules=locations,
            native_extensions_built_from_bundled_sources=True)
(root/'validation').mkdir(exist_ok=True)
(root/'validation/native-build.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
