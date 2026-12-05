# Local Path Configuration

`config/keno8.yaml` must not hardcode machine-specific absolute paths.
Local legacy inputs are configured through environment-variable placeholders:

```text
LEGACY_ROOT
CODEX_LEGACY_REPORTS_DIR
```

The config loader supports `${VAR}` and `${VAR:-default}` syntax. Defaults are
resolved relative to the repository root when they are not absolute paths.
