# AbGROLoop

AbGROLoop is a three-component, antigen-conditioned antibody design workflow:

1. **SelAbGen** generates paired VH/VL candidates from an antigen sequence.
2. **ACRRank** ranks candidates only within the same antigen-specific group.
3. **AbRankLift** proposes legal antibody mutations; ACRRank accepts only
   candidates that improve under the locked comparison rule.

The publication profile defaults to 100 SelAbGen raw draws, at most eight initial
candidates, one outer iteration, a 50% optimization cohort, a 64-action
AbRankLift budget, two inner rounds, one accepted action per round, batch size
eight, final-round top-50% selection, and the reviewed SelAbGen cache
numerical cap of `0.065`. Explicit runtime flags can change the reviewed
selection and loop controls; the summary labels those runs `custom`. The
SelAbGen and AbRankLift weight contracts remain fixed. The release-readiness
record attests only the default publication profile.

`AbGROLoop_candidates.csv` contains the final ranking's top 50%. The summary
also records `retention.persistent_ids`, candidates that remained in the top
50% across the initial and final rankings. This audit subset does not restrict
the main candidate CSV.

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

Get the lock from the matching [GitHub release assets](https://github.com/IVD-AntibodyLab/AbGROLoop/releases).
The lock belongs outside the Git checkout because its `source_revision` names
the completed source commit. The optional `release-readiness.json` in the same
release assets records a maintainer GPU acceptance test for that exact source
and lock. An attestation from an earlier source revision cannot establish
acceptance of a later one.

## Required official base dependencies

Users download these dependencies from their original publishers. AbGROLoop
does not copy, rename, or redistribute their weights.

| Dependency | Role | Locked source |
| --- | --- | --- |
| MAGE | SelAbGen base generator and tokenizer | [Official MAGE weight host](https://huggingface.co/perrywasdin/MAGE_V1), subdirectory `model_epoch4`; gated terms may require acceptance; exact revision is in the lock |
| ProGen2 | Exact model implementation used to load MAGE | [Official source](https://github.com/enijkamp/progen2) at commit `9b4d4fb5ec19c9e55c4bb06305c0e613e46c1cf5`; only the two locked implementation files are required |
| ESMC 600M (December 2024 legacy format) | ACRRank antigen encoder | [Official model](https://huggingface.co/biohub/esmc-600m-2024-12) at commit `7e4f32b401da05820ac00a8be676a85959dc475d`, file `data/weights/esmc_600m_2024_12_v0.pth`; do not substitute the newer repository |
| PALM antibody RoFormer Heavy and Light | ACRRank VH/VL encoders | Fixed Zenodo record [`10.5281/zenodo.7794583`](https://doi.org/10.5281/zenodo.7794583), with all ten files checked against the lock |

ACRRank loads the official ESMC legacy file directly. Its expected size is
2,300,275,866 bytes and its SHA-256 is
`8ef856e1a237ee3f995442df997a962e70057faadecf38fc0c8561bd3c2f4324`.
The MAGE files and both RoFormer snapshots must likewise pass the exact
compatibility checks recorded in the release lock. Similar names, matching
file sizes, a locally converted ESMC snapshot, or a newer upstream release are
not sufficient.

## Release validation

Repository visibility alone does not establish a validated release. A release
tag may claim complete GPU validation only when both conditions below hold:

- `metadata/AbGROLoop-models.lock.json` has `release_ready: true`, and every
  project model and base dependency has `verification_status: "PROVEN"`;
- `validation/release-readiness.json` reports `PASS` for source scanning,
  project-weight integrity, base-dependency equivalence, and the complete
  three-component GPU smoke test.

Normal `abgroloop verify` and `abgroloop run` work without the optional
readiness record. They still check the model lock and every locked file.
If a readiness record exists, they validate it and reject stale or invalid
evidence. A missing record is reported as `NOT_ATTESTED` by `verify`.
To use a matching readiness asset, place it at
`$ABGROLOOP_ARTIFACTS/validation/release-readiness.json`. Otherwise leave the
`validation/` directory absent.

### Maintainer sealing workflow

From a clean checkout at the exact source revision named by the final model
lock, a maintainer runs the strict release smoke for the default profile:

```bash
PYTHONDONTWRITEBYTECODE=1 python scripts/run_abgroloop_release_smoke.py \
  --source-root . \
  --artifact-root "$ABGROLOOP_ARTIFACTS" \
  --sequence-file "$HOME/abgroloop-inputs/antigen.fasta" \
  --output "$HOME/abgroloop-runs/release-smoke-001"
```

This entry point skips only the not-yet-created readiness file. It still
requires the release-ready lock, three `PROVEN` project weights, five `PROVEN`
official base dependencies, exact file hashes, the locked Python/PyTorch/CUDA
runtime, CUDA, BF16, and the complete weighted three-component workflow. It
refuses to run after readiness has been sealed. The maintainer then passes
`release-smoke/AbGROLoop_summary.json`, the strict base-dependency report, and
the weight-repack report to `scripts/attest_abgroloop_release.py`.

## Installation

The reference runtime is Linux or WSL2, Python 3.10.13, CUDA 12.8, and an
NVIDIA GPU with BF16 support. The exact Python package set is recorded in
`AbGROLoop-environment.lock.txt`. This file is an environment inventory, not
a pip requirements file.

Download `AbGROLoop-models.lock.json` from the matching GitHub release asset.
Use its `source_revision` to select the exact GitHub commit:

```bash
git clone https://github.com/IVD-AntibodyLab/AbGROLoop.git
cd AbGROLoop
export ABGROLOOP_ARTIFACTS="$HOME/abgroloop-artifacts"
mkdir -p "$ABGROLOOP_ARTIFACTS/metadata"
cp /path/to/AbGROLoop-models.lock.json \
  "$ABGROLOOP_ARTIFACTS/metadata/AbGROLoop-models.lock.json"
REV=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_revision"])' \
  "$ABGROLOOP_ARTIFACTS/metadata/AbGROLoop-models.lock.json")
git checkout --detach "$REV"
test "$(git rev-parse HEAD)" = "$REV"
```

Create an isolated environment outside the Git checkout. Install the official
PyTorch CUDA wheel first, then the package. The download helper uses Python's
standard library:

```bash
python3.10 -m venv "$HOME/.venvs/abgroloop"
source "$HOME/.venvs/abgroloop/bin/activate"
python -m pip install --upgrade pip

python -m pip install \
  torch==2.10.0+cu128 torchvision==0.25.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r AbGROLoop-runtime-requirements.txt
python -m pip install "git+https://github.com/IVD-AntibodyLab/AbGROLoop.git@$REV"
abgroloop --help
```

The package install uses a temporary Git checkout, so the source checkout used
with `--source-root .` stays clean. Do not copy an existing virtual environment
from another computer. Do not put
tokens, absolute machine paths, or base weights into the Git repository.

## Artifact directory

Create one machine-local directory. Its location is your choice; the example
below uses `$ABGROLOOP_ARTIFACTS` and is not a repository path:

```text
$ABGROLOOP_ARTIFACTS/
├── metadata/
│   └── AbGROLoop-models.lock.json
├── validation/                     optional publication attestation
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

The download helper reads the pinned revisions and SHA-256 values from the
lock. It downloads the three project weights from Hugging Face, MAGE and ESMC
from their official Hugging Face repositories, the two ProGen2 source files
from the pinned GitHub commit, and the PALM Heavy and Light files from the
official Zenodo record. Existing files with matching size and hash can be
reused. It checks every file before reporting success:

```bash
python scripts/download_abgroloop_artifacts.py \
  --model-lock "$ABGROLOOP_ARTIFACTS/metadata/AbGROLoop-models.lock.json" \
  --artifact-root "$ABGROLOOP_ARTIFACTS"
```

If you already have a complete base dependency directory in the same layout,
add `--reuse-base-root /path/to/existing-artifacts` to copy the base files
after checking their locked hashes. This can avoid downloading large files
again. A mismatched file is rejected; the helper does not silently substitute
it.

Access to the official MAGE repository may require accepting its terms and
providing `HF_TOKEN` in the environment. The PALM download temporarily needs
room for the upstream `Model.zip` archive, approximately 2.3 GB, in addition
to the installed files. Never put a token in a command file or commit it to
Git. If an official source is unavailable, the helper must stop; changing the
lock or using a similarly named file would break the published compatibility
claim.

After accepting the MAGE terms and running `hf auth login`, an already logged
in user can make that token available to the download helper for the current
shell with `export HF_TOKEN="$(hf auth token)"`.

## Verify before running

Verification performs local size/SHA checks. It does not silently download or
repair files. When a readiness record is present, it must match the installed
code version, immutable Git source revision, and exact SHA-256 of the model
lock:

```bash
abgroloop verify --source-root . --artifact-root "$ABGROLOOP_ARTIFACTS"
```

Do not proceed unless verification exits successfully and names the locked
source revision. `readiness_status: NOT_ATTESTED` permits local use but does not
prove a completed GPU acceptance test.

## Run the fixed publication workflow

Place one antigen amino-acid sequence in FASTA format outside the Git checkout,
for example at `$HOME/abgroloop-inputs/antigen.fasta`:

```text
>antigen
ACDEFGHIKLMNPQRSTVWY...
```

Run:

```bash
abgroloop run \
  --source-root . \
  --artifact-root "$ABGROLOOP_ARTIFACTS" \
  --sequence-file "$HOME/abgroloop-inputs/antigen.fasta" \
  --output "$HOME/abgroloop-runs/run-001"
```

The output directory must not already exist. A successful run writes
`AbGROLoop_candidates.csv`, `AbGROLoop_summary.json`, lineage information, and
component reports. Preserve the model lock and summary with any reported
result so the exact code and weights remain traceable.

The default main CSV contains the final ranking's top 50%. For explicit
research runs, `abgroloop run` also accepts:

| Flag | Default | Meaning |
| --- | ---: | --- |
| `--iterations` | `1` | Outer optimization cycles, positive integer |
| `--optimize-percent` | `50` | Bottom percentage sent to AbRankLift, 1–100 |
| `--final-top-percent` | `50` | Final ranking threshold, 1–100 |
| `--persistent-top-percent` | `50` | Threshold at every ranking for the persistent audit, 1–100 |
| `--retention-rule` | `final_round` | `final_round`, `persistent`, `both`, or `either` |
| `--final-top-k` | `0` | Cap selected rows after the rule; zero disables the cap |
| `--max-initial-candidates` | `8` | Accepted unique initial candidates; zero means all; one is unsupported |
| `--ranking-batch-size` | `8` | ACRRank compute batch size, positive integer |

For example, `--iterations 3 --final-top-k 4` uses a custom profile. The
summary records every value and labels the run `custom`. The release smoke and
readiness record attest only the default profile. The SelAbGen raw draw count
remains 100; AbRankLift keeps its trained 64-action budget, two inner rounds,
and one accepted action per round.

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
