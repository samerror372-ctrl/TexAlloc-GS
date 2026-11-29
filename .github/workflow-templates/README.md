# Optional GitHub Actions workflow

Copy source-check.yml from this directory to .github/workflows/source-check.yml
to enable source checks. The template runs CPU-only release-tool tests and source
audits; CUDA mechanism and dataset-backed smoke tests are run separately.

The initial private upload stores this as a template because its GitHub CLI
credential does not have the optional workflow scope. No algorithm or training
setting depends on GitHub Actions.
