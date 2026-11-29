# Validation scope

The JSON records under `validation/` distinguish three kinds of evidence:

- `release-validation.json`: an independent clean-source-package build, local native-module isolation, seven GPU mechanism tests, four release-tool tests, and a fresh-cache Counter training smoke.
- `reference-equivalence.json`: same-input comparison with the frozen executed research source, covering deficit/axis/moment/Top-K routines, RGB weights and image gradients, the complete30k intervention schedule, initialization, learning rates, hybrid optimizer row transactions and native rendering/replay.
- `smoke-audit.json`: actual Counter training through1,600 steps, event quotas, population ledger, dynamic RGB activation, model export/reload and PNG-space metrics. This smoke uses only two test views and is not a reported benchmark.
- `fresh-cache-audit.json`: another1,600-step run that creates its own descriptors from the raw training images, without an old cache.
- `dependency-audit.json`:40 loaded project modules resolve within this folder, five native modules resolve within its local runtime, and no removed research controller is imported.

The first two growth events are1k and1.5k. They exercise ordinary subdivision and one additional generation with requested quotas2,162 and2,444. Late prune-only execution is tested on a small model and checked against the unchanged native function; a1,600-step run does not reach18k.

The original and extracted implementations share formulas and execution policy. GPU atomic reductions can yield different independent training trajectories, so final population and loss after separate training runs need not be bit-identical. Same-state backend checks use explicit tolerances and record their actual maximum differences.

The final smoke starts with157,303 Gaussians and ends at252,764. Both growth events execute their complete requested extra-parent quotas (4,606 in total), with no shortfall. Sixteen population records cover every100 iterations. Reloaded model renders are pixel-identical to the saved training renders. The initialization, training camera stream, scoring views, learning-rate samples and common training parameters also match the frozen original smoke. The fresh-cache run ends at252,645, illustrating why separate CUDA trajectories are not required to have the same final population.

The rebuilt backend and original backend produce exactly equal RGB and tested parameter/screen gradients on the same synthetic input. Contribution replay differs by at most9.54e-7. The full30k control schedule and later prune functions are checked separately; the dataset smoke does not execute the18k/21k/24k/27k events. No complete30k quality replication or independent efficiency benchmark is claimed here.

The default standalone cache can compute descriptors directly from training images. The local migration smoke may reuse the identity-checked existing descriptor cache as an input data artifact. Neither training nor inference imports the frozen research code. The optional `tests/verify_frozen_reference.py --reference-work ...` reads that source only to verify the extraction.

Run standard mechanisms with `bash scripts/run.sh tests/test_math.py`. See the main README for a dataset-backed smoke. Generated models, caches and local native binaries are ignored by source control and excluded from the source archive.

The 2026-11-29 release check unpacked a source ZIP into a separate directory and rebuilt all three bundled native extensions there. Its fresh-cache Counter run completed 1,600 iterations and ended with 252,504 Gaussians. Both growth events executed all 4,606 requested extra-parent allocations, with zero shortfall. Selection replay, two-or-four-child lineage, temporary RGB weights, the optimizer population ledger, sixteen population records, finite two-view evaluation, and byte-identical reloaded renders all passed. This verifies the packaged execution path; it does not establish full-scene reconstruction quality or training throughput.
