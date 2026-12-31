# Reproduction scripts

This directory contains local startup, verification, and release-packaging entry points; none publishes or uploads anything.

- `run_demo.sh`: frozen dependencies and localhost web console.
- `verify.sh`: tests plus the hardware-free evaluation.
- `local_model.sh`: optional Apple Silicon MLX model server, weights cached outside the repository.
- `package_release.py`: builds a source ZIP from an explicit allowlist, with SHA-256 manifest.
- `summarize_evidence.py`: refreshes public-safe evidence snapshots and the technical report from completed evaluation runs.
