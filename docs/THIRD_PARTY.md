# Third-party source and license map

The repository is a derived research implementation. A repository-level MIT badge
on an upstream project does not replace its inherited component licenses.
`LICENSE.md` preserves the Gaussian-Splatting research/evaluation terms. Each listed
component retains its original terms and copyright notices; no broader commercial
permission is asserted here.

| Component | Retained use | License text / upstream |
| --- | --- | --- |
| 3D Gaussian Splatting | Scene readers, Gaussian parameters, data/math utilities, rasterizer ancestry, KNN | [Root license](../LICENSE.md); [upstream](https://github.com/graphdeco-inria/gaussian-splatting) |
| FastGS | Native admission, clone/prune rules, Compact Box renderer ancestry | [MIT additions](../third_party/licenses/FastGS-LICENSE), inherited root terms; [upstream](https://github.com/fastgs/FastGS) |
| SAD-GS | Multiscale texture analysis and inherited Gaussian optimizer/data support | [Upstream license](../third_party/licenses/SAD-GS-LICENSE), inherited root terms; [upstream](https://github.com/LinjieLyu/SADGS) |
| Taming-3DGS | Renderer/optimizer acceleration ancestry via FastGS | [License](../third_party/licenses/Taming-3DGS-LICENSE), [original terms](../third_party/licenses/Taming-3DGS-LICENSE-ORIGINAL); [upstream](https://github.com/humansensinglab/taming-3dgs) |
| Speedy-Splat | Rendering/pruning ancestry via FastGS | [License](../third_party/licenses/Speedy-Splat-LICENSE); [upstream](https://github.com/j-alex-hanson/speedy-splat) |
| fused-SSIM | Training SSIM CUDA extension | [MIT](../submodules/fused-ssim/LICENSE); [upstream](https://github.com/rahul-goel/fused-ssim) |
| GLM | Vendored renderer C++ math headers | [Dual-license text](../submodules/rasterizer/third_party/glm/copying.txt); [upstream](https://github.com/g-truc/glm) |
| lpips-pytorch | Bundled LPIPS Python implementation | [BSD-2-Clause](../third_party/licenses/LPIPS-PyTorch-LICENSE); [upstream](https://github.com/S-aiueo32/lpips-pytorch) |
| PerceptualSimilarity | Downloaded LPIPS calibration weights | [BSD terms](../third_party/licenses/PerceptualSimilarity-LICENSE); [upstream](https://github.com/richzhang/PerceptualSimilarity) |

Downloaded metric weights and datasets are not included. Their own distribution
terms remain applicable. The LPIPS Python implementation is bundled through the
3DGS lineage; its network helper includes inherited adjustments. Both the Python
implementation and weight-provider notices are preserved.

`provenance/extracted-sources.json` records the actual frozen source lineage and
SHA256 checks. `provenance/upstream-license-sources.json` records downloaded license
URLs and hashes, checked on 2026-11-29. Upstream URLs identify the projects; they
do not imply that this snapshot was rebased to their latest commits.

Source organization was reviewed against the official
[FastGS](https://github.com/fastgs/FastGS),
[SAD-GS](https://github.com/LinjieLyu/SADGS) and
[gsplat](https://github.com/nerfstudio-project/gsplat) repositories, and GitHub's
[licensing](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)
and [citation-file](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files)
guidance. No upstream claim of acceptance or speed is reused as our own claim.
