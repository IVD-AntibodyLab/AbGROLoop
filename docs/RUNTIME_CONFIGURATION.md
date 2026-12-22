# Runtime configuration

Set these environment variables to reviewed local runtime locations before
running `scripts/run_abgroloop_private_wsl.sh`:

```text
ABGROLOOP_RUNTIME_ROOT
ABGROLOOP_MIRROR_ROOT
ABGROLOOP_RELEASE_ROOT
ABGROLOOP_ACR_DATA_ROOT
ABGROLOOP_RUNTIME_PYTHON
ABGROLOOP_OUTPUT_ROOT (optional; defaults to the current directory)
ABGROLOOP_ALLOW_PRIVATE_CLOSED_LOOP=1
```

No access token belongs in this file or in repository history.
