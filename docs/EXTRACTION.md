# Extraction and audit map

The retained method is the current paper's complete U branch. Historical SAD split/merge controllers and later comparison branches are not alternative training modes in this repository. The ongoing RGB-ranking comparison has its own immutable source snapshots and is not modified by this extraction.

The read-only source tree used for migration checks is identified by the relative paths and SHA256 records in `provenance/extracted-sources.json` and `validation/reference-equivalence.json`. It is not required to train a scene here.

| Retained component | Standalone location | Frozen source / validation |
| --- | --- | --- |
| RGB multiscale structure descriptor | `texalloc/texture.py` | Unchanged descriptor recorded in extraction manifest |
| Normalized structural deficit, reliability and orientation tests | `texalloc/texture_evidence.py` | Same function AST as `tools/directional_moment.py` |
| Footprint sampling, visibility/contribution aggregation and axis choice | `texalloc/texture_evidence.py`, `projection.py` | Retained U path; native same-state replay and active dataset smoke |
| Frozen quota ranking and two/four-child geometry | `texalloc/allocation.py`, `geometry.py` | Exact original ranking/geometry routines; replayed selections and parent lineage |
| Temporary normalized RGB weights | `texalloc/rgb_weight.py`, `schedule.py` | Exact weights, loss and image gradients; all30k intervention steps checked |
| Native admission, cloning and pruning | `texalloc/density.py` | Exact original FastGS function AST, including late prune |
| Main Adam AMSGrad and sparse SH optimizer | `scene/gaussian_model.py`, `texalloc/rendering.py` | Identical initialization/LRs and tensor/moment transactions in append, prune and opacity reset |
| COLMAP loading and coverage sampler | `scene/`, `texalloc/sampler.py` | Unchanged loading/sampling sources and exact real-smoke camera streams |
| CompactBox rasterization and replay | `submodules/rasterizer/` | Rebuilt from bundled sources; same-input forward/backward/replay test |
| KNN and fused SSIM | `submodules/simple-knn/`, `submodules/fused-ssim/` | Independently built locally; actual training and metric smoke |
| Training, export, inference and evaluation orchestration | `train.py`, `render.py`, `metrics.py` | New independent entry points; actual export, reload, rendering and evaluation smoke |

No RandomAlloc, GT-only, RGBAlloc, merge, lifetime, auxiliary-density or old eta-controller training option is exposed. Native source interfaces are kept intact for compatibility with the audited shared engine; their presence does not enable the removed Python algorithms.

The source archive excludes compiled libraries, build intermediates, datasets, descriptor caches, metric weights, trained models and large smoke outputs. These remain local runtime/validation artifacts where applicable. It includes the small verification records and source checksums.
