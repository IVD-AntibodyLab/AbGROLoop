---
license: other
license_name: abgroloop-use-only-1.0
license_link: https://github.com/IVD-AntibodyLab/AbGROLoop/blob/main/LICENSE
tags:
  - antibody-design
  - protein-ranking
---

# AbGROLoop ACRRank

ACRRank is the antigen-conditioned candidate-ranking component of AbGROLoop.
This repository contains one inference-only ranker:

`AbGROLoop_ACRRank_ranker.pt`

The ranker requires the exact official ESMC 600M December 2024 checkpoint and
the fixed PALM antibody RoFormer Heavy and Light snapshots recorded in the
AbGROLoop GitHub release lock. The runtime verifies every required file before
loading it.

## Use in AbGROLoop

Download the matching `AbGROLoop-models.lock.json` from the
[GitHub releases](https://github.com/IVD-AntibodyLab/AbGROLoop/releases),
check out the `source_revision` in that file, then follow the
[installation and artifact download instructions](https://github.com/IVD-AntibodyLab/AbGROLoop#installation).
The download helper fetches this ranker at the lock's exact Hugging Face
revision and verifies its byte count and SHA-256. Its base dependencies come
from their official publishers and are independently checked against the
lock. `release-readiness.json` is optional for use; if supplied, it must
match the lock and package version. A release is GPU validated only when its
matching readiness record reports a complete weighted run for the exact source
revision and model lock.

ACRRank ranks candidates only within the same antigen-specific group. Rank 1
means predicted strongest within that group. Internal scores are not calibrated
affinities and must not be compared across antigen groups. The checkpoint
contains no training examples, optimizer state, local paths, or third-party
base weights.

Predictions are computational evidence only and require independent validation.
Use the complete AbGROLoop workflow and retain the model-lock revision with
reported results.

The file is governed by the AbGROLoop Use-Only License 1.0 in the GitHub
repository: unmodified use is permitted; modification and redistribution are
not.
