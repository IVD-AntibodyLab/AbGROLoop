# AbGROLoop runtime parameters

This document defines the public count semantics for the three-model closed loop.

## Generation

| Parameter | Meaning |
| --- | --- |
| `selabgen_raw_draws` | Positive number of SelAbGen sampling attempts. The default is `1000`; increase it when a larger search pool is needed. |
| `generation.block_size` | Internal ten-attempt resume unit. It controls memory and progress reporting, not the final candidate count. |
| `max_initial_candidates` | `0` means keep every unique, valid SelAbGen pair. The public default is `0`, so there is no initial-count cap. |

SelAbGen output is deduplicated by the `(VH, VL)` pair. Rows with an invalid
antigen, noncanonical residues, or failed ANARCII/IMGT numbering are rejected
and recorded in `numberability.json`; they do not silently count as usable
candidates.

## Ranking and optimization

| Parameter | Meaning |
| --- | --- |
| `optimize_percent` | Percentage of currently ranked parents that receive AbRankLift mutation proposals. It controls compute allocation, not final retention. |
| `ranking_batch_size` | ACRRank inference batch size. Lower it when GPU memory is limited; it does not change which candidates are processed. |
| `abranklift_candidate_budget` | AbRankLift proposal budget per policy call. The reviewed release keeps this at 64. |
| `abranklift_inner_rounds` | Number of reviewed proposal rounds per outer cycle. |
| `abranklift_actions_per_round` | Number of accepted mutation actions per proposal round. |
| `retention_rule` | The public default is `all_survivors`. A parent is replaced only by a child that passes the locked comparison and is strictly stronger by ACRRank. |

The public workflow does not apply `final_top_percent` or `final_top_k` to the
main result. `AbGROLoop_candidates.csv` contains every current survivor.
`AbGROLoop_ranking.csv` contains those survivors ordered by ACRRank rank within
the same antigen group. `AbGROLoop_summary.json` records the retention audit,
counts, and the selected IDs.

## Interpretation

The final number is determined by valid unique generation rows and
strict-improvement decisions. ACRRank provides a relative ordering within one
antigen-specific object; it is not an experimentally calibrated affinity
threshold. Computational candidates still require independent sequence review,
expression and purification checks, and experimental validation.
