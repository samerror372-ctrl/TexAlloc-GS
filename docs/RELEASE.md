# Preparing a public source release

This folder is a local release candidate. No public repository, tag, DOI or model
download has been created.

## Prepared content

- Complete active method and native sources, with no old Python controller modes.
- Frozen common parameters and 13 per-event quota files.
- English/Chinese README; data, protocol, reproduction and validation documentation.
- Training, render, evaluation, smoke, benchmark-plan and collection commands.
- An optional source-check workflow template plus separate CUDA mechanism/data smoke instructions.
- Explicit third-party license map and preserved copyright notices.
- An allowlist-based source packager, checksum manifest and archive integrity audit.

## Local release commands

```bash
python scripts/audit_release.py
python -m unittest discover -s tests -p test_release_tools.py -v
python scripts/package_release.py --output ../TexAlloc-GS-release-candidate
```

The packager rejects an existing destination, copies only the allowlisted source
payload, and writes a ZIP, SHA256 sidecar and audit record. It excludes `.git`,
compiled extensions, datasets, image/model outputs, descriptor caches and local
builds. Small numerical validation records are retained, with no dataset images.
It does not rely on `.gitignore` as the only filter. Credentials/history are not
imported from the research workspace. The source scanner is a targeted check for
known credential/path patterns, not a guarantee that every possible secret format
has been detected.

Unzip into a new folder and run installation/mechanism/smoke commands there before
publishing. This tests the distributable itself. The complete directory can be
reviewed locally before creating a remote repository.

## Information the authors still need to supply

1. Confirm the actual author order/names and repository URL in `release-metadata.json`.
2. Complete `CITATION.cff.in`, then rename it to `CITATION.cff`; complete `CITATION.bib`.
   Add the real manuscript URL/DOI only when available.
3. Confirm publication/anonymity timing and the licensing of the authors' own additions.
   Preserve the inherited 3DGS restrictions; do not relabel the whole tree as MIT.
4. If releasing trained models later, separately check their data/weight terms,
   add hashes and storage links, and describe the exact recipe used.

After these items are settled, create a fresh public repository from the cleaned
tree, inspect the first commit, and enable GitHub secret scanning/push protection
where available. See [GitHub's guidance](https://docs.github.com/en/code-security/concepts/secret-security/secret-scanning).
This preparation does not authorize a public push by itself.

## Optional GitHub Actions setup

The workflow template is stored in .github/workflow-templates/source-check.yml.
Move it to .github/workflows/source-check.yml when enabling GitHub Actions.
Uploading a live workflow through GitHub CLI requires its optional workflow
authorization scope; the training and source verification commands do not.
