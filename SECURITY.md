# Security policy

Report suspected vulnerabilities privately to the repository maintainers. Do not
open a public issue for a vulnerability until a maintainer confirms that a fix is
available.

AbGROLoop never needs a Hugging Face or GitHub token at inference time after all
locked artifacts have been downloaded. Never place access tokens, private keys,
training data, patient data, or machine-specific paths in an issue, model card,
checkpoint, release bundle, or run output. Model files are checked against the
release lock before they are deserialized.
