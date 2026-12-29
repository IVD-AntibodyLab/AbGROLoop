---
license: other
license_name: abgroloop-use-only-1.0
license_link: https://github.com/IVD-AntibodyLab/AbGROLoop/blob/main/LICENSE
tags:
  - antibody-design
  - protein-generation
  - sequence-generation
---

# AbGROLoop SelAbGen

SelAbGen is the antigen-conditioned VH/VL generation component of AbGROLoop.
This repository contains one inference-only project adapter:

`AbGROLoop_SelAbGen_adapter.pt`

The adapter is not a standalone foundation model. The exact official MAGE
snapshot and ProGen2 implementation required at runtime are identified by
immutable revision and per-file SHA-256 in the AbGROLoop GitHub release lock.
Download the AbGROLoop source and follow its README; do not substitute a
similarly named or newer base model.

## Use in AbGROLoop

Download the matching `AbGROLoop-models.lock.json` from the
[GitHub releases](https://github.com/IVD-AntibodyLab/AbGROLoop/releases),
check out the `source_revision` in that file, then follow the
[installation and artifact download instructions](https://github.com/IVD-AntibodyLab/AbGROLoop#installation).
The download helper fetches this adapter at the lock's exact Hugging Face
revision and verifies its byte count and SHA-256. This weight is intended to
run with the other two AbGROLoop components. `release-readiness.json` is
optional for use; if supplied, it must match the lock and package version.
A release is GPU validated only when its matching readiness record reports a
complete weighted run for the exact source revision and model lock.

The released container includes only the adapter tensors and the path-free
adapter configuration needed for inference. It contains no training examples,
optimizer state, local paths, or third-party base weights.

SelAbGen produces computational candidates, not measured affinity, safety,
efficacy, or clinical evidence. Use the complete AbGROLoop workflow and retain
the model-lock revision with reported results.

The file is governed by the AbGROLoop Use-Only License 1.0 in the GitHub
repository: unmodified use is permitted; modification and redistribution are
not.
