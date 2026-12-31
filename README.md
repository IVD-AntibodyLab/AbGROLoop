# AbGROLoop

AbGROLoop is a three-component, antigen-conditioned antibody design workflow:

1. **SelAbGen** generates paired VH/VL candidates from an antigen sequence.
2. **ACRRank** ranks candidates only within the same antigen-specific group.
3. **AbRankLift** proposes legal antibody mutations; ACRRank accepts only
   candidates that improve under the locked comparison rule.

The runtime accepts a configurable number of SelAbGen raw draws. Every unique
candidate that passes the antigen, canonical-amino-acid, and ANARCII/IMGT
checks enters the ranking pool by default; `max_initial_candidates=0` means
there is no artificial initial-count cap. A run with `raw_draws=1000` therefore
keeps all valid unique pairs it obtains, and records rejected and duplicate
rows in its audit files.

AbRankLift still uses its reviewed per-call budget (64 proposals, two inner
rounds, and one accepted action per round). `optimize_percent` controls which
currently ranked parents receive mutation proposals; it does not discard the
other candidates. The public retention rule is `all_survivors`: the final CSV
contains every candidate that remains after strict-improvement replacement,
with its ACRRank rank. There is no final top-percentage or top-K truncation.
The ranking batch size remains a GPU-memory setting and does not change the
candidate set.

AbGROLoop produces computational candidates. Its scores are not measured
affinity, developability, safety, efficacy, or clinical evidence. Generated
sequences require independent in-silico review and experimental validation.

## What is published

The release is deliberately split between GitHub and Hugging Face:

- this GitHub repository contains inference and orchestration source;
- `IVD-AntibodyLab/selabgen` contains
  `AbGROLoop_SelAbGen_adapter.pt`;
- `IVD-AntibodyLab/acrrank` contains
  `AbGROLoop_ACRRank_ranker.pt`;
- `IVD-AntibodyLab/abranklift` contains
  `AbGROLoop_AbRankLift_policy.pt`.

The three project weights are small because they are trained adapters or
task-specific networks. They do **not** contain the large third-party base
models needed by SelAbGen and ACRRank. Training data, training checkpoints,
optimizer state, construction-time paths, private audit material, and internal
runtime mirrors are not part of the release.

Every usable release includes `AbGROLoop-models.lock.json`. That file is the
only authority for the three Hugging Face commit revisions, filenames, byte
sizes, SHA-256 values, official base-dependency revisions, and per-file hashes.
Never replace a locked revision with `main`.

## Required official base dependencies

Users download these dependencies from their original publishers. AbGROLoop
does not copy, rename, or redistribute their weights.

| Dependency | Role | Locked source |
| --- | --- | --- |
| MAGE | SelAbGen base generator and tokenizer | Official MAGE distribution recorded in the model lock; gated terms may require acceptance |
| ProGen2 | Exact model implementation used to load MAGE | `enijkamp/progen2` commit `9b4d4fb5ec19c9e55c4bb06305c0e613e46c1cf5`; only the two locked implementation files are required |
| ESMC 600M (December 2024 legacy format) | ACRRank antigen encoder | `biohub/esmc-600m-2024-12` commit `7e4f32b401da05820ac00a8be676a85959dc475d`, file `data/weights/esmc_600m_2024_12_v0.pth`; do not substitute the newer repository |
| PALM antibody RoFormer Heavy and Light | ACRRank VH/VL encoders | Fixed Zenodo record [`10.5281/zenodo.7794583`](https://doi.org/10.5281/zenodo.7794583), with all ten files checked against the lock |

ACRRank loads the official ESMC legacy file directly. Its expected size is
2,300,275,866 bytes and its SHA-256 is
`8ef856e1a237ee3f995442df997a962e70057faadecf38fc0c8561bd3c2f4324`.
The MAGE files and both RoFormer snapshots must likewise pass the exact
compatibility checks recorded in the release lock. Similar names, matching
file sizes, a locally converted ESMC snapshot, or a newer upstream release are
not sufficient.

## Release-readiness rule

Repository visibility alone does not establish a working release. A tag is
usable only when both conditions below hold:

- `metadata/AbGROLoop-models.lock.json` has `release_ready: true`, and every
  project model and base dependency has `verification_status: "PROVEN"`;
- `validation/release-readiness.json` reports `PASS` for source scanning,
  project-weight integrity, base-dependency equivalence, and the complete
  three-component GPU smoke test.

The current preparation branch must not be described as GPU-validated until
those files are generated on the deployment computer. Partial static tests or
public Hugging Face visibility do not satisfy this rule.

### Maintainer sealing workflow

There is one controlled bootstrap step before the readiness record exists.
From a clean checkout at the exact source revision already named by the final
model lock, a maintainer runs the strict release smoke:

```bash
PYTHONDONTWRITEBYTECODE=1 python scripts/run_abgroloop_release_smoke.py \
  --source-root . \
  --artifact-root "$ABGROLOOP_ARTIFACTS" \
  --sequence-file antigen.fasta \
  --output release-smoke
```

This entry point skips only the not-yet-created readiness file. It still
requires the release-ready lock, three `PROVEN` project weights, five `PROVEN`
official base dependencies, exact file hashes, the locked Python/PyTorch/CUDA
runtime, CUDA, BF16, and the complete weighted three-component workflow. It
refuses to run after readiness has been sealed. The maintainer then passes
`release-smoke/AbGROLoop_summary.json`, the strict base-dependency report, and
the weight-repack report to `scripts/attest_abgroloop_release.py`. Public
`abgroloop verify` and `abgroloop run` never use this bootstrap exception and
continue to require the sealed readiness record.

## Installation

The reference runtime is Linux or WSL2, Python 3.10.13, CUDA 12.8, and an
NVIDIA GPU with BF16 support. The exact Python package set is recorded in
`AbGROLoop-environment.lock.txt`.

Create an isolated environment and install the platform-specific official
PyTorch CUDA wheel first. Then install AbGROLoop:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

python -m pip install \
  torch==2.10.0+cu128 torchvision==0.25.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
```

Do not copy an existing virtual environment from another computer. Do not put
tokens, absolute machine paths, or base weights into the Git repository.

## Artifact directory

Create one machine-local directory. Its location is your choice; the example
below uses `$ABGROLOOP_ARTIFACTS` and is not a repository path:

```text
$ABGROLOOP_ARTIFACTS/
├── metadata/
│   └── AbGROLoop-models.lock.json
├── validation/
│   └── release-readiness.json
├── models/
│   ├── selabgen/AbGROLoop_SelAbGen_adapter.pt
│   ├── acrrank/AbGROLoop_ACRRank_ranker.pt
│   └── abranklift/AbGROLoop_AbRankLift_policy.pt
└── base/
    ├── mage/
    ├── progen2/
    ├── esmc-600m-2024-12/
    ├── palm-roformer-heavy/
    └── palm-roformer-light/
```

Download each project weight from its Hugging Face repository at the exact
40-character revision in the model lock. For example:

```bash
hf download IVD-AntibodyLab/selabgen \
  AbGROLoop_SelAbGen_adapter.pt \
  --revision <selabgen revision from AbGROLoop-models.lock.json> \
  --local-dir "$ABGROLOOP_ARTIFACTS/models/selabgen"
```

Repeat for ACRRank and AbRankLift, then download the official base dependencies
to the five `base/` directories. A Hugging Face token is needed only when an
upstream gated repository requires it; never store a token in a command file or
commit it to Git.

## Verify before running

Verification is mandatory and performs local size/SHA checks. It does not
silently download or repair files. It also requires the final readiness
record to match the installed code version, immutable Git source revision, and
exact SHA-256 of the model lock:

```bash
abgroloop verify --artifact-root "$ABGROLOOP_ARTIFACTS"
```

Do not proceed unless verification exits successfully and names the locked
release revision.

## Run the publication workflow

Place one antigen amino-acid sequence in FASTA format:

```text
>antigen
ACDEFGHIKLMNPQRSTVWY...
```

Run:

```bash
abgroloop run \
  --artifact-root "$ABGROLOOP_ARTIFACTS" \
  --sequence-file antigen.fasta \
  --output results
```

The output directory must not already exist. A successful run writes
`AbGROLoop_candidates.csv`, `AbGROLoop_ranking.csv`,
`AbGROLoop_summary.json`, lineage information, and component reports. Preserve
the model lock and summary with any reported result so the exact code and
weights remain traceable.

### Candidate-count semantics

`raw_draws` is the number of SelAbGen attempts. The resulting candidate count
is determined by generation, sequence deduplication, numbering validation, and
strict ACRRank improvement decisions. It is not forced to 8, 50%, or another
operator-selected number. The main CSV keeps all final survivors.
`AbGROLoop_ranking.csv` contains those survivors with their within-antigen
ranks. ACRRank rank is relative evidence; it is not an absolute affinity
measurement.

For a larger run, set the generation count in the run configuration, for
example:

```json
{
  "generation": {"raw_draws": 1000, "block_size": 10},
  "optimization": {
    "max_initial_candidates": 0,
    "retention_rule": "all_survivors"
  }
}
```

The runtime may process the pool in batches to fit GPU memory. Batching changes
execution memory use only; it does not impose a candidate-count limit.

## Reproducing on the deployment computer

The maintainers prepare the release on a separate computer and stage the final
copy on that computer's E drive. That maintainer-only staging location is
**not** a path required from public users. The staging refresher is allowed to
replace it only after all four release gates pass; it does not upload
base-model weights.

## Licensing and citation

AbGROLoop source and project weights are published under the
`AbGROLoop Use-Only License 1.0` in `LICENSE`. It permits downloading,
installing, and running unmodified copies. It does not permit modification,
derivative works, redistribution, sublicensing, or a hosted service, and it
does not grant patent rights. Public visibility alone does not add permissions
beyond that license.

Each official base dependency remains subject to its own license, model terms,
acceptable-use policy, and citation requirements. See
`THIRD_PARTY_NOTICES.md`. Citation metadata for the AbGROLoop paper will be
added when the manuscript record is available.
