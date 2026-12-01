# Project rules

- Do not train, optimize, merge adapters, or modify model weights.
- Do not edit `upstream/marigold-v2`. Import its pinned code; new code belongs in `ours/`.
- Never invent results. Preserve blank metric cells and explicit 미실행 status until measured.
- Paper reference values are human input only; do not copy values from a paper or README.
- Respect `dataset_access.md`; do not download gated datasets or accept licenses.
- Every run must record seeds, settings, source/split/model hashes and environment.
- Do not silently change precision, resolution, alignment, ensemble, or split membership.
- Stop a failing official experiment and preserve its logs. Repair environment issues only with a documented deviation.
- Do not start long GPU experiments as part of a setup-only request. Current GPU allocation requires coordination with the user.
