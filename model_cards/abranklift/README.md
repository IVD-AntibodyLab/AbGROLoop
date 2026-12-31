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

AbRankLift proposes substitutions under the locked CDR and biochemical guards.
A proposal is retained only when the complete workflow's ACRRank comparison
accepts it. Policy scores are surrogate signals, not measured affinity,
developability, safety, efficacy, or clinical evidence.

Use the complete AbGROLoop workflow and retain the model-lock revision with
reported results.

AbRankLift does not impose a final candidate-count limit. It proposes mutations
for the selected parents, and a proposal replaces its parent only after the
locked ACRRank comparison shows a strict improvement. Candidates without an
improving child remain in the survivor set. The public workflow therefore
reports all survivors and their ranks instead of applying a final percentage
or top-K cutoff.

The file is governed by the AbGROLoop Use-Only License 1.0 in the GitHub
repository: unmodified use is permitted; modification and redistribution are
not.
