# Unambiguous artifact identities

Date: 2 December 2026. Base: `a888722605d866ac373c7542d981949f2b58b2a3`, existing draft PR #47.

The previous parser used the default JSON last-value-wins rule. Four generated
fixtures reproduced false acceptance of duplicate manifest inventories, artifact
digests, source inventories, and source digests. The conflicting earlier value
was silently discarded even when the summary's bytes matched its manifest hash.

The repair rejects duplicate keys at every object depth. Malformed manifests
terminate before verification. Ambiguous summary JSON records an explicit
`source_inventory_error` and cannot pass `--strict-current-source`. Ordinary
artifact-only mode retains its existing scope: matching bytes do not certify
source identity. No retained study artifact was edited or regenerated.

## Verification

- Baseline: 10 existing cases passed, four new regressions failed.
- Candidate: all 14 cases passed.
- Runtime: Python 3.12.16; each existing/new `test_*(tmp_path)` function was
  executed directly in its own `TemporaryDirectory` using a standard-library
  driver. Pytest and Ruff were unavailable. These are focused fixture results,
  not a claim that the full project suite or hosted CI passed.
- `baseline.json` retains the failures; `candidate.json` binds the candidate
  source and test SHA-256 values and records each case.

In the repository's normal development environment, run the same test module:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_verify_artifact_cli.py -q -W error
```

No scientific dataset, protected outcome, model fitting, GPU job, or efficacy
comparison was used. Original scientific conclusions and earlier receipts remain
unchanged. A later 28-test local patch mentioned in historical task notes was not
located; this update makes no claim to have recovered or integrated that patch.
