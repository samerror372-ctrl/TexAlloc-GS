# TexAlloc-GS

**Joint Texture Analysis for Allocating Additional Gaussian Subdivisions**

[中文说明](README.zh-CN.md) | [Reproduce](docs/REPRODUCING.md) |
[Release preparation](docs/RELEASE.md) | [Licenses and sources](docs/THIRD_PARTY.md)

This repository contains the current complete TexAlloc-GS method, extracted from the executed research implementation. It trains a scene from SfM points, uses joint ground-truth/rendered texture evidence to rank already-admitted split parents, and assigns a frozen extra-subdivision quota. Texture-guided principal-axis choice, moment initialization and temporary RGB reweighting are retained.

## Repository

```text
train.py, render.py, metrics.py   Training, model inference and shared evaluation
texalloc/                        The single retained method
scene/, utils/, arguments/       Scene loading and Gaussian/optimizer support
configs/texalloc.json            Active common training and method parameters
configs/quotas/                  Frozen reference quotas for 13 benchmark scenes
submodules/                      Complete native rasterizer, KNN and fused-SSIM sources
scripts/                         Local extension build, runtime check and plotting
tests/                           Mechanism and optional frozen-source migration checks
docs/                            Data preparation, precise protocol and validation scope
provenance/                      Source hashes and extraction scope
third_party/licenses/            Upstream attribution and license texts
```

The Python method has no early SAD joint-controller variants, Gaussian merging, lifetime pruning, auxiliary density branch, random/GT/RGB ranking variants, or inactive optimizer modes. The shared native renderer is vendored with its upstream interfaces; dormant native capabilities are not wired into the method.

## Environment and native build

Validated environment: Linux/WSL2, Python 3.10, PyTorch 2.1.2, torchvision 0.16.2, CUDA toolkit 11.8, and a compatible C++ compiler. The local smoke uses an RTX 4080. Other architectures require a matching build; they have not been verified by that smoke.

```bash
conda env create -f environment.yml
conda activate texalloc-gs
pip install -r requirements.txt
export CUDA_HOME=/path/to/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.9  # use 8.6 for an RTX 3090
bash scripts/build_extensions.sh
bash scripts/run.sh tests/test_math.py
```

Native libraries install into `.runtime/site-packages` within this folder. The build does not replace libraries in another experiment's environment. `TEXALLOC_PYTHON` can select an existing compatible Python executable. Do not copy an unrelated rasterizer binary: metadata, four-channel screen gradients and contribution replay are required.

## Dataset

Use a prepared COLMAP scene with `images/` and `sparse/0/`. Dataset identity, resolution and held-out split must match the comparison protocol; see [data preparation](docs/DATA.md). Data, pretrained metric weights, texture caches and trained models are not distributed as source code.

```bash
bash scripts/run.sh train.py \
  -s datasets/counter -m outputs/counter --scene-name counter --seed 2
bash scripts/run.sh metrics.py --renders outputs/counter/test/ours_30000
bash scripts/run.sh scripts/plot_population.py -m outputs/counter
```

Defaults follow the currently executed paper protocol: 30k iterations, batch 2, all SfM points plus 1,536 bounding-box surface points, and training/evaluation `mult=0.5`. Growth occurs every 500 steps at 1k–14.5k; prune-only events occur at 18k/21k/24k/27k. Opacity, scale and rotation optimization continue during the remaining training. The inherited scale/rotation LR schedules stay enabled. See [the full protocol](docs/METHOD_AND_PROTOCOL.md).

Final parameters are stored losslessly in `model.pt.gz`. `--save-ply` also writes a PLY. Existing run directories are never overwritten. Population is recorded every 100 steps; allocation requests, executions, shortfalls, parent decisions and lineage are recorded at every growth event.

## Frozen reference quotas

The bundled 13 scene files reproduce the current reference budgets. These are requested **extra-parent** counts, not fixed final Gaussian counts. For a new scene, first run the same method without extra subdivisions to obtain its reference trajectory:

```bash
bash scripts/run.sh train.py \
  -s datasets/new_scene -m outputs/new_scene_reference \
  --reference-quota-output configs/quotas/new_scene.json
bash scripts/run.sh train.py \
  -s datasets/new_scene -m outputs/new_scene --quota-file configs/quotas/new_scene.json
```

The first command keeps texture axes, moment initialization and RGB reweighting, with zero extra quota. It writes `floor(reference_split_parents / 20)` for each event. This preparatory run is part of the current method's workflow and has an additional cost. Insufficient eligible parents produce a recorded shortfall; the gates are not relaxed and quotas are not borrowed across events.

## Smoke and inference

```bash
bash scripts/run.sh train.py \
  -s datasets/counter -m outputs/counter_smoke --scene-name counter \
  --stop-at 1600 --limit-test-views 2 --save-ply
bash scripts/run.sh metrics.py --renders outputs/counter_smoke/test/ours_1600
bash scripts/run.sh render.py \
  -s datasets/counter -m outputs/counter_smoke -o outputs/reloaded --limit-views 2
```

`--stop-at` stops the unchanged 30k recipe early; it does not compress the growth or learning-rate schedule. `--limit-test-views` is for checking the pipeline and is not a benchmark result. A texture cache is built lazily from training images. A compatible identity-checked existing cache may be supplied through `--texture-cache`; training does not require any old research code.

## Verification

For multi-scene reproduction, `scripts/run_benchmark.py` prints a plan by default;
`--execute` runs it sequentially. `scripts/collect_results.py` summarizes completed
results while keeping missing scenes explicit. Full commands, the tested package
versions and the release checks are in [REPRODUCING](docs/REPRODUCING.md).

See [validation](docs/VALIDATION.md) and the JSON evidence under `validation/`. The migration audit compares mathematical routines, initialization, hybrid optimizer row transactions, the full 30k schedule, and the rebuilt CUDA backend on identical inputs. Separate CUDA training runs are not claimed to have bit-identical trajectories. A 1,600-step smoke is not a full 30k or full-dataset quality reproduction.

## Acknowledgments and licenses

The implementation retains components from [3DGS](https://github.com/graphdeco-inria/gaussian-splatting), [FastGS](https://github.com/fastgs/FastGS), SAD-GS and fused-SSIM. Their notices and license texts are preserved. See [NOTICE](NOTICE.md), `LICENSE.md` and `third_party/licenses/`; this mixed-source extraction is not relicensed wholesale as MIT. Bibliographic details for the TexAlloc-GS manuscript can be completed in `CITATION.bib` when finalized.
