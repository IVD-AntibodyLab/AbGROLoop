---
license: other
license_name: abgroloop-use-only-1.0
license_link: https://github.com/IVD-AntibodyLab/AbGROLoop/blob/b4a47b6ab0ff1330cad7c5f3794eb1405879367e/LICENSE
tags:
  - antibody-design
  - protein-ranking
---

# AbGROLoop · ACRRank

[GitHub README](https://github.com/IVD-AntibodyLab/AbGROLoop#readme) · [Releases](https://github.com/IVD-AntibodyLab/AbGROLoop/releases)

ACRRank is the candidate ranking component of AbGROLoop. This file contains the ranking network. The ESMC and PALM RoFormer encoders are distributed separately.

## Verified download

| Item | Value |
| --- | --- |
| File | `AbGROLoop_ACRRank_ranker.pt` |
| Size | 2,795,454 bytes |
| SHA-256 | `1b5ef71e2464cceeade0ec0c90c4e53559e51991d23301a8322e58c77185e7ed` |
| Weight revision | [`c175b04e36b466acd5fb7568c71fb9fb0383d184`](https://huggingface.co/IVD-AntibodyLab/acrrank/tree/c175b04e36b466acd5fb7568c71fb9fb0383d184) |
| Source revision | [`b4a47b6ab0ff1330cad7c5f3794eb1405879367e`](https://github.com/IVD-AntibodyLab/AbGROLoop/tree/b4a47b6ab0ff1330cad7c5f3794eb1405879367e) |

The file at the pinned revision was downloaded without authentication. Its size and SHA-256 digest matched the model lock. **End-to-end GPU validation of all three components is pending.**

## Interpretation

Ranks apply only within a single antigen-specific group. They cannot be compared across groups or interpreted as measured binding affinities.

The [AbGROLoop Use-Only License 1.0](https://github.com/IVD-AntibodyLab/AbGROLoop/blob/b4a47b6ab0ff1330cad7c5f3794eb1405879367e/LICENSE) permits use of unmodified copies and prohibits modification and redistribution.
