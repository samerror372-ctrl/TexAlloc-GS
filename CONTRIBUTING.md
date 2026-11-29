# Contributing

Use Python 3.10 and the documented CUDA/PyTorch environment. Keep changes to the
scientific preset separate from installation, documentation or packaging changes.
The existing protocol is recorded in `configs/texalloc.json` and
[METHOD_AND_PROTOCOL](docs/METHOD_AND_PROTOCOL.md).

Before a change, run `python scripts/audit_release.py` and
`python -m unittest discover -s tests -p test_release_tools.py -v`.
Changes to topology, rendering, weights or optimizers also require the GPU mechanism
tests and dataset smoke in [REPRODUCING](docs/REPRODUCING.md). Report the actual
commands, GPU, PyTorch/CUDA versions and affected behavior. A short smoke does not
validate full benchmark quality.

Keep upstream copyright/license headers. Do not include credentials, machine paths,
datasets, pretrained weights, trained models or generated caches in a source change.
Submit small, reviewable changes with the validation performed and its limitations.
