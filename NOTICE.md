# Source attribution

This is a research source snapshot of TexAlloc-GS. The active texture descriptor and Gaussian optimizer/data support derive from SAD-GS and 3DGS; native densification/pruning and Compact Box rendering derive from FastGS and their upstream components, including Taming-3DGS and Speedy-Splat. The renderer's statistics/replay integration is the same native base used by the executed method. KNN, fused-SSIM, GLM and LPIPS sources retain their own notices and license texts; see [the component map](docs/THIRD_PARTY.md).

Original copyright notices remain in copied or extracted files. The corresponding upstream license texts are retained in `LICENSE.md`, `third_party/licenses/` and the individual native source directories. No blanket MIT relicensing or new commercial permission is asserted for this mixed-source snapshot. No authors, publication venue or acceptance status have been invented for the TexAlloc-GS manuscript.

Code/data preparation and runtime source hashes are recorded under `provenance/` and `validation/`. Algorithm branches not used by the current complete method have been removed from the Python training path. Upstream native ABI capabilities and general mathematical/data utilities are retained where required by the shared engine.
