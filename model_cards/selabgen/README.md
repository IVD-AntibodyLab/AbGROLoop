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

The released container includes only the adapter tensors and the path-free
adapter configuration needed for inference. It contains no training examples,
optimizer state, local paths, or third-party base weights.

SelAbGen produces computational candidates, not measured affinity, safety,
efficacy, or clinical evidence. Use the complete AbGROLoop workflow and retain
the model-lock revision with reported results.

The public workflow does not impose a fixed candidate count. All unique
SelAbGen VH/VL pairs that pass the runtime sequence and ANARCII/IMGT checks are
passed to ACRRank. For example, `raw_draws=1000` means up to 1000 sampling
attempts; the run summary reports the number that were unique and valid.

The file is governed by the AbGROLoop Use-Only License 1.0 in the GitHub
repository: unmodified use is permitted; modification and redistribution are
not.
