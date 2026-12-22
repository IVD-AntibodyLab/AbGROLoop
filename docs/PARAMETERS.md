# AbGROLoop private modular parameter contract

The v6 private runner exposes all five AbGROLoop application modes over the
reviewed local runtimes:

| Mode | Input | Models used |
|---|---|---|
| `generate` | one-entry FASTA/plain antigen | SelAbGen |
| `generate_rank` | one-entry FASTA/plain antigen | SelAbGen + ACRRank |
| `full_loop` | one-entry FASTA/plain antigen | SelAbGen + ACRRank + AbRankLift |
| `rank_existing` | records CSV | ACRRank |
| `optimize_existing` | records CSV | ACRRank + AbRankLift |

The records CSV columns are
`object_id,record_id,antigen_sequence,VH,VL`. `rank_existing` accepts multiple
objects and ranks each only within its own antigen group. The first private
`optimize_existing` implementation accepts exactly one object per run so it
cannot accidentally compare candidates across antigens.

| CLI option | Default | Allowed meaning |
|---|---:|---|
| `--iterations` | `3` | Positive number of outer optimization cycles. |
| `--optimize-percent` | `50` | Bottom 1–100% by the current ACRRank ordering sent to AbRankLift. |
| `--final-top-percent` | `50` | Final-round top 1–100% threshold. |
| `--persistent-top-percent` | `50` | Top 1–100% threshold that must hold at every outer-round ranking when persistent retention is selected. |
| `--retention-rule` | `persistent` | `final_round`, `persistent`, `both`, or `either`. |
| `--final-top-k` | `0` | Optional absolute cap; `0` means use the percentage rule. |
| `--max-initial-candidates` | `8` for SelAbGen modes; `0` for user-record modes | Accepted SelAbGen rows returned or entering ranking/optimization; `0` means all. User-record modes always process the supplied table. |
| `--ranking-batch-size` | `64` | Positive ACRRank inference batch size; lower it if GPU memory requires. |

The following values are frozen by the reviewed AbRankLift artifact and are
not user-editable in this runner: candidate budget `64`, two internal rounds,
one substitution per round, IMGT CDR masks, no indels, no new cysteine, no new
N-glycosylation motif, and canonical amino acids only.

SelAbGen's reviewed runtime remains fixed at 100 raw draws. The
`--max-initial-candidates` option controls accepted unique candidates returned
or passed downstream; it does not change the raw sampling contract.

Before `full_loop` or `optimize_existing`, candidates are checked through
AbNumber/ANARCII IMGT numbering. Generated rows that cannot be numbered are
audited and excluded. User-supplied optimization records fail closed if any
row cannot be numbered; they are never silently discarded. Synthetic control
antibodies are available only with the explicit `--technical-fixture` test.

`rank=1` is the predicted strongest candidate within one same-antigen ACRRank
object. It is not an absolute affinity measurement. Optimization modes emit
`final_candidates.csv`, `final_ranking.csv`, `retention_audit.json`, and
`lineage.json`. A valid run may select zero candidates; this is reported as
`selection_status=NO_CANDIDATES_MEET_RETENTION`, not as model failure.

For the first remote verification run, use `--ranking-batch-size 8` if GPU
memory is tight; this changes batching only, not model weights or ranking
semantics. The contract default remains 64.

The runner does not upload anything. `PASS_PRIVATE_THREE_MODEL_EXECUTION`
proves private `full_loop` execution of SelAbGen, ACRRank, and AbRankLift;
mode-specific markers cover the other workflows. No private execution marker
changes the separate license or public-release gates.
