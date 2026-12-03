# Canonical artifact path repair — 2 December 2026

## Observed problem

At `18215b523814468f7278392d4a75657d59d37326`, distinct manifest strings could name the same file and count it twice. For example, `result.txt` and `./result.txt` both verified. Portable-summary mode also accepted `runs/../missing.txt` as an omitted run artifact, even though its resolved target was outside `runs/`.

## Repair

Validate every artifact identity as a canonical relative POSIX path before filesystem reads or portable omission. Reject dot-segment aliases, parent traversal, repeated separators, and backslashes. Existing symlink checks and ordinary canonical run omissions remain covered by the original tests.

## Evidence

The 14 pre-existing test functions passed before and after the change. All six new generated counterexamples failed against the parent verifier and passed after the repair, giving 20/20 passing checks locally. Each test function was called directly in a separate temporary directory because pytest and Ruff are unavailable in this runtime. The baseline and repaired JSON receipts retain every result. `git diff --check` passed. Hosted CI results are separate.

The local snapshot contains only the four fetched files needed for these checks. It is not represented as a full repository checkout or full neural-model test run. No real study outcomes, training, checkpoints, manuscripts, or scientific claims were changed.
