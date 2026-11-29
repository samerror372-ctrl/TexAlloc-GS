# Reproducing TexAlloc-GS

## Installation

The validated environment is Linux/WSL2, Python 3.10, PyTorch 2.1.2+cu118,
torchvision 0.16.2+cu118 and CUDA toolkit 11.8. A CUDA-enabled PyTorch wheel alone
does not install the compiler required to build the three native extensions.
Native Windows is not covered by the current validation.

```bash
conda create -n texalloc-gs python=3.10 -y
conda activate texalloc-gs
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-tested.txt
export CUDA_HOME=/path/to/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.9
bash scripts/build_extensions.sh
bash scripts/run.sh scripts/check_runtime.py
python scripts/audit_release.py
python -m unittest discover -s tests -p test_release_tools.py -v
bash scripts/run.sh tests/test_math.py
```

RTX 4080 uses architecture 8.9; RTX 3090 uses 8.6. The latter is not validated by
the local 4080 smoke. Use a C++ compiler supported by CUDA 11.8. If the system compiler
is too new, set `CC` and `CXX` to compatible compiler binaries before building.
`TEXALLOC_PYTHON` selects a compatible existing Python, and all native extensions
are installed inside this checkout's `.runtime/` rather than another experiment.

The first LPIPS evaluation downloads torchvision VGG16 and LPIPS v0.1 VGG weights
through PyTorch Hub. A connected first evaluation or a pre-populated `TORCH_HOME`
is needed. Keep the original weights and the same VGG metric on all methods.

## Data and resolution

Prepare data using [DATA](DATA.md). Obtain Mip-NeRF 360 from the
[dataset authors](https://jonbarron.info/mipnerf360/) and the benchmark COLMAP scenes
for Tanks & Temples / Deep Blending from the
[3DGS project](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/).
Respect the original dataset terms. No benchmark images or SfM points ship here.

The runner expects each supplied root to contain scene directories, for example
`datasets/mip360/counter/{images,sparse/0}`. Roots may point to prepared copies.
Explicitly select the intended image directory and resolution. The standalone
defaults use `images` and inherited `resolution=-1`; this does not automatically
choose the official outdoor/indoor downsampling for raw Mip-NeRF 360 downloads.
For raw data, make separate outdoor/indoor runs with the corresponding `--images`
choice. Do not compare results at different image sizes or held-out splits.

## Short GPU smoke

```bash
bash scripts/smoke.sh datasets/mip360/counter outputs/release-smoke
```

This runs 1,600 iterations of the unchanged 30k schedule, exercises growth at
1k and 1.5k, evaluates two held-out views, reloads the model, verifies selection
and population ledgers, and plots the population curve. With a precomputed
identity-compatible descriptor cache, pass its directory as a third argument.
Otherwise descriptors are computed from training images. Never use held-out images
to create training evidence. These smoke metrics are not benchmark results.

## One scene and 13-scene reproduction

```bash
bash scripts/run.sh train.py -s datasets/mip360/counter -m outputs/counter --scene-name counter --seed 2
bash scripts/run.sh metrics.py --renders outputs/counter/test/ours_30000

# A dry run prints all commands without training or creating results.
bash scripts/run.sh scripts/run_benchmark.py \
  --mip360-root datasets/mip360 --tanks-root datasets/tandt \
  --deepblending-root datasets/db --output outputs/benchmark --seeds 2 3 4

# Add --execute only when ready to run the printed sequential plan.
bash scripts/run.sh scripts/collect_results.py --root outputs/benchmark --output outputs/benchmark-summary.json
```

The runner uses the **same** `configs/texalloc.json` and the 13 bundled per-event
reference quotas. Seeds are explicit. Growth and late pruning follow
[METHOD_AND_PROTOCOL](METHOD_AND_PROTOCOL.md); no historical split/merge controller
is enabled. Existing model directories are rejected. The batch is 2, opacity LR
is 0.05, scale/rotation schedules remain enabled, and train/test `mult` are both 0.5.
Per-scene options do not silently alter those common settings.

Specify `--scenes counter garden truck drjohnson` to select the four diagnostic
scenes. The default plan covers 9/2/2 scenes. `CUDA_VISIBLE_DEVICES` selects one GPU;
the runner is sequential, not distributed training.

Frozen quotas permit repeating the allocation study. A new scene requires the
no-extra reference run documented in the README. Report that preparatory run's
cost separately or include it in end-to-end training time; it is not free.

## Outputs and fair aggregation

- `run.json`, `config.json`, `quotas.json`: actual recipe, seed and renderer scale.
- `population.jsonl`: every 100 training steps, with a population accounting ledger.
- `allocation_events.jsonl`: requested/actual extra parents, shortfall and net births.
- `direction_events.jsonl`, decision/lineage files: evidence, axes and parent mapping.
- `dynamic_rgb.jsonl`: detached weight statistics and weighted/unweighted screen gradients.
- `model.pt.gz`: FP32 inference model; `--save-ply` also exports an interoperable PLY.
- `test/ours_30000/metrics.json`: PNG-space PSNR, SSIM and VGG-LPIPS per view and means.

The collector averages test views within a run, runs within a scene, then scenes
with equal weight. Population is an integer until display. Sample SD is computed
across runs **within each scene**. Missing scenes, incomplete 30k runs and two-view
smokes are not filled with manuscript values or reported as full-dataset results.
Resource timings and quality runs remain separately identified.

## Validation limits

See [VALIDATION](VALIDATION.md). The extraction was compared to the frozen executed
source on identical inputs and through dataset smokes. CUDA atomics mean separate
training trajectories are not guaranteed bit-identical. A new clean-package smoke
checks portability of the packaging; it does not establish a new 13-scene result.
