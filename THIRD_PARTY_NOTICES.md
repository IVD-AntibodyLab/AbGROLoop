# Third-party notices

AbGROLoop depends on third-party software and model artifacts. They are not
authored by the AbGROLoop maintainers and are not relicensed as AbGROLoop.
Users must comply with each upstream license, model terms, acceptable-use
policy, access condition, and citation requirement.

AbGROLoop's release bundle contains neither third-party base-model weights nor
training data. The model lock records the exact upstream revision and file
hashes required for compatibility.

## Base-model and source dependencies

| Upstream work | AbGROLoop use | Official source | Terms to retain/review |
| --- | --- | --- | --- |
| MAGE | SelAbGen base generator and tokenizer | [IGlab-VUMC/MAGE_ab_generation](https://github.com/IGlab-VUMC/MAGE_ab_generation) and the official gated weight host identified in the model lock | Source and model-weight terms are distinct; accept the official weight-host terms and do not redistribute its weights |
| ProGen2 | Exact MAGE model implementation | [enijkamp/progen2](https://github.com/enijkamp/progen2), locked commit `9b4d4fb5ec19c9e55c4bb06305c0e613e46c1cf5` | BSD-3-Clause; preserve the upstream notice |
| ESMC 600M, December 2024 legacy release | ACRRank antigen encoder | [biohub/esmc-600m-2024-12](https://huggingface.co/biohub/esmc-600m-2024-12), locked commit `7e4f32b401da05820ac00a8be676a85959dc475d`, official file `data/weights/esmc_600m_2024_12_v0.pth` | Model card lists MIT plus additional terms and links an upstream third-party notice; review the current acceptable-use terms |
| PALM antibody RoFormer Heavy and Light | ACRRank antibody encoders | [Zenodo record 7794583](https://doi.org/10.5281/zenodo.7794583) and [TencentAILabHealthcare/PALM](https://github.com/TencentAILabHealthcare/PALM) | Preserve the record metadata and paper citation; confirm the record's terms before use or redistribution |

The official ESMC legacy file is loaded directly and is locked to 2,300,275,866
bytes with SHA-256
`8ef856e1a237ee3f995442df997a962e70057faadecf38fc0c8561bd3c2f4324`.
The newer Hugging Face ESMC repository and locally converted snapshots are not
drop-in replacements.

## Direct Python dependencies

The release environment pins these packages. Their upstream licenses remain
in force:

- PyTorch 2.10.0 with the official CUDA 12.8 build;
- Transformers 4.48.1 and tokenizers 0.21.4;
- ESM 3.2.1.post1;
- NumPy 2.2.6;
- Biopython 1.88;
- AbNumber 0.4.4 (MIT);
- ANARCII 2.0.5 (BSD-3-Clause);
- HTTPX 0.28.1.

Transitive dependencies and their notices are captured by the final
environment inventory generated on the deployment computer. This file is a
practical attribution index, not legal advice and not a replacement for the
complete upstream license texts.
