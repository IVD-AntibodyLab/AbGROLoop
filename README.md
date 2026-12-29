# AbGROLoop

AbGROLoop brings three research models together in one Python package.
SelAbGen generates antibody candidates, ACRRank orders candidates within the
same antigen group, and AbRankLift proposes changes for comparison within
that group. A rank is a relative prediction. It does not establish measured
binding affinity, developability, safety or clinical efficacy.

[Source snapshot](https://github.com/IVD-AntibodyLab/AbGROLoop/tree/b4a47b6ab0ff1330cad7c5f3794eb1405879367e) · [Releases](https://github.com/IVD-AntibodyLab/AbGROLoop/releases) · [Environment](AbGROLoop-environment.lock.txt) · [License](LICENSE)

> **Preview · 1.0.0rc1**
>
> The source and all three weight files are available for download.
> Full GPU validation is pending. The public CLI requires a matching release
> record before it can verify or run the workflow.

## What has been checked

| Check | Result |
| --- | --- |
| GitHub source | Anonymous download and content checks passed for 38 files at [`b4a47b6`](https://github.com/IVD-AntibodyLab/AbGROLoop/commit/b4a47b6ab0ff1330cad7c5f3794eb1405879367e). |
| Project weights | All three anonymous downloads matched the expected sizes and SHA-256 digests. |
| Base dependencies | The 19 required files passed local size and SHA-256 checks. |
| Reference hardware | Package versions, CUDA availability and a BF16 matrix calculation passed on an NVIDIA GeForce RTX 5070 Ti. |
| End-to-end test | Pending for the pinned release candidate. |

The hardware check used a synthetic calculation. It did not load the three
models or establish a minimum GPU memory requirement. Independent installation
testing is planned separately.

## Project files

GitHub hosts the source code. Hugging Face hosts the project weights.
Follow each component link for its model card. The revision links identify
the exact snapshots used in the download check. Documentation on `main` may
change independently of those snapshots.

| Component | Weight file | Bytes | Checked revision |
| --- | --- | ---: | --- |
| [SelAbGen](https://huggingface.co/IVD-AntibodyLab/selabgen) | `AbGROLoop_SelAbGen_adapter.pt` | 42,547,343 | [`d47e83a`](https://huggingface.co/IVD-AntibodyLab/selabgen/tree/d47e83a97a9d33be36765638e66309f26a57ba23) |
| [ACRRank](https://huggingface.co/IVD-AntibodyLab/acrrank) | `AbGROLoop_ACRRank_ranker.pt` | 2,795,454 | [`c175b04`](https://huggingface.co/IVD-AntibodyLab/acrrank/tree/c175b04e36b466acd5fb7568c71fb9fb0383d184) |
| [AbRankLift](https://huggingface.co/IVD-AntibodyLab/abranklift) | `AbGROLoop_AbRankLift_policy.pt` | 3,806,815 | [`aeffc74`](https://huggingface.co/IVD-AntibodyLab/abranklift/tree/aeffc74a61188a454069b238cb36997eabf6496e) |

These are project-specific weights. Training data and third-party base
weights are excluded. The base dependencies are MAGE, the ProGen2
implementation, ESMC 600M and the heavy- and light-chain PALM RoFormer
snapshots. Their publishers set the access conditions. See
[Third-party notices](THIRD_PARTY_NOTICES.md) for provenance and terms.

## Release records

Check the [Releases page](https://github.com/IVD-AntibodyLab/AbGROLoop/releases)
for the two records belonging to the same release. If either is missing,
the preview is incomplete. A dependency template or a successful download
check cannot replace either file.

| Record | Purpose |
| --- | --- |
| `metadata/AbGROLoop-models.lock.json` | Identifies the source commit, weight revisions, upstream files, sizes and checksums. |
| `validation/release-readiness.json` | Binds the source revision and lock digest to the results of the source scan, weight checks, base dependency checks and full GPU test. |

The `release_ready` field in the model lock alone cannot establish that the
full GPU test passed.

## Installation

The reference runtime is Linux or WSL2, Python 3.10.13, CUDA 12.8, and an
NVIDIA GPU with BF16 support. The exact Python package set is recorded in
`AbGROLoop-environment.lock.txt`.

From the root of the matching source snapshot, create an isolated environment.
Keep the environment outside the source tree. These commands install the
Python package only. They do not download weights or release records.

```bash
python3.10 -m venv "$HOME/.venvs/abgroloop"
source "$HOME/.venvs/abgroloop/bin/activate"
python -m pip install --upgrade pip

python -m pip install \
  torch==2.10.0+cu128 torchvision==0.25.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install .
abgroloop --help
```

Do not copy an existing virtual environment from another computer. Do not put
tokens, absolute machine paths, or base weights into the Git repository.

## Artifact directory

Keep the release files separate from the source checkout. The diagram uses
`$ABGROLOOP_ARTIFACTS` for the directory you choose.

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

## Check a complete release

Once the matching records and files are available, set `ABGROLOOP_ARTIFACTS`
to the directory shown above. The following command checks the files locally.

```bash
abgroloop verify --artifact-root "$ABGROLOOP_ARTIFACTS"
```

If the CLI reports missing release-readiness evidence, check the release
assets and version first. Reinstalling CUDA cannot supply a missing record.
Keep the original records intact.

## Inputs and outputs

The CLI expects a single FASTA record and a new output directory. Consult
`abgroloop run --help` for the interface. A completed run produces
`AbGROLoop_candidates.csv`, `AbGROLoop_summary.json`, lineage information
and component reports. Retain the summary and model lock with the results.
Do not compare ranks across antigen groups.

## Reporting reproducibility issues

Include the source revision, the SHA-256 digest of the model lock, the package
versions, the GPU model and the first relevant error message. Remove local
paths, account details, access tokens and sequence data before sharing a report.
See [SECURITY.md](SECURITY.md) for private vulnerability reporting.

## Licensing and citation

AbGROLoop source and project weights are published under the
`AbGROLoop Use-Only License 1.0` in [LICENSE](LICENSE). It permits downloading,
installing, and running unmodified copies. It does not permit modification,
derivative works, redistribution, sublicensing, or a hosted service, and it
does not grant patent rights. Public visibility alone does not add permissions
beyond that license.

Each official base dependency remains subject to its own license, model terms,
acceptable-use policy, and citation requirements. See
[Third-party notices](THIRD_PARTY_NOTICES.md). Citation metadata for the AbGROLoop paper will be
added when the manuscript record is available.
