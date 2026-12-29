---
license: other
license_name: abgroloop-use-only-1.0
license_link: https://github.com/IVD-AntibodyLab/AbGROLoop/blob/main/LICENSE
tags:
  - antibody-design
  - antibody-optimization
  - protein-ranking
---

# AbGROLoop AbRankLift

AbRankLift is the legal-mutation proposal component of AbGROLoop. This
repository contains one inference-only policy network:

`AbGROLoop_AbRankLift_policy.pt`

The released container includes its frozen network configuration and mutation
policy. It contains no training examples, optimizer state, local paths, or
third-party base weights. The public runtime uses ANARCII/AbNumber numbering
directly and does not apply a machine-specific source patch.

## Use in AbGROLoop

Download the matching `AbGROLoop-models.lock.json` from the
[GitHub releases](https://github.com/IVD-AntibodyLab/AbGROLoop/releases),
check out the `source_revision` in that file, then follow the
[installation and artifact download instructions](https://github.com/IVD-AntibodyLab/AbGROLoop#installation).
The download helper fetches this policy at the lock's exact Hugging Face
revision and verifies its byte count and SHA-256. This weight is intended to
run with SelAbGen and ACRRank. `release-readiness.json` is optional for use;
if supplied, it must match the lock and package version. A release is GPU
validated only when its matching readiness record reports a complete weighted
run for the exact source revision and model lock.

AbRankLift proposes substitutions under the locked CDR and biochemical guards.
A proposal is retained only when the complete workflow's ACRRank comparison
accepts it. Policy scores are surrogate signals, not measured affinity,
developability, safety, efficacy, or clinical evidence.

Use the complete AbGROLoop workflow and retain the model-lock revision with
reported results.

The file is governed by the AbGROLoop Use-Only License 1.0 in the GitHub
repository: unmodified use is permitted; modification and redistribution are
not.
