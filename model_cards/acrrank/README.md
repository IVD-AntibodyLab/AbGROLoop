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

ACRRank ranks candidates only within the same antigen-specific group. Rank 1
means predicted strongest within that group. Internal scores are not calibrated
affinities and must not be compared across antigen groups. The checkpoint
contains no training examples, optimizer state, local paths, or third-party
base weights.

Predictions are computational evidence only and require independent validation.
Use the complete AbGROLoop workflow and retain the model-lock revision with
reported results.

ACRRank processes the complete validated candidate pool in GPU-memory batches;
the batch size does not discard rows. The main AbGROLoop result retains all
survivors and writes their within-antigen ranks to `AbGROLoop_ranking.csv`.
Rank 1 is a relative ordering, not an absolute affinity cutoff.

The file is governed by the AbGROLoop Use-Only License 1.0 in the GitHub
repository: unmodified use is permitted; modification and redistribution are
not.
