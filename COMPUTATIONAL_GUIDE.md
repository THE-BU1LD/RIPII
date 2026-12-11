# RIPII — object-state dynamics and structured latents

## Scope
Experimental Python/PyTorch research on graph-based physical dynamics, structured latent representations and multiresolution learning.

## Source tour (pre-maintenance snapshot)

- [Object-state model, learned grouping and latent graph](https://github.com/THE-BU1LD/RIPII/blob/a998a7d5a6287d2abb2dec29b30a12a7f0ab215a/ripii/models/ripii.py)
- [Graph operations](https://github.com/THE-BU1LD/RIPII/blob/a998a7d5a6287d2abb2dec29b30a12a7f0ab215a/ripii/models/graph.py)
- [Physical multiresolution constraints](https://github.com/THE-BU1LD/RIPII/blob/a998a7d5a6287d2abb2dec29b30a12a7f0ab215a/ripii/world/multiresolution.py)
- [Physics and forward simulation](https://github.com/THE-BU1LD/RIPII/blob/a998a7d5a6287d2abb2dec29b30a12a7f0ab215a/ripii/world/physics.py)
- [Paired inference and statistical controls](https://github.com/THE-BU1LD/RIPII/blob/a998a7d5a6287d2abb2dec29b30a12a7f0ab215a/ripii/utils/statistics.py)
- [Construction/property tests](https://github.com/THE-BU1LD/RIPII/blob/a998a7d5a6287d2abb2dec29b30a12a7f0ab215a/tests/test_multiresolution.py)

## How to inspect
`uv sync --locked --extra dev` then `uv run pytest -q` and `uv run ruff check ripii scripts tests` (see CONTRIBUTING.md). Use the original source revision for reproducing any frozen evidence.

## Recorded Git provenance
- GitHub repository creation: 2026-05-17 (not a completion or invention date).
- Source snapshot inspected: [a998a7d5a628](https://github.com/THE-BU1LD/RIPII/commit/a998a7d5a6287d2abb2dec29b30a12a7f0ab215a), 2026-12-03, GitHub author account `build-the-future-11`.
- File history for `ripii/models/ripii.py`: the earliest entry returned by the file-history query is [e76b69263407](https://github.com/THE-BU1LD/RIPII/commit/e76b692634076d9d94bc69bab5cee2faf2676edd) (2026-05-17, author `build-the-future-11`, message: initial RIPII commit).
- Most recent entry for that file in the same query: [327d7abd1a40](https://github.com/THE-BU1LD/RIPII/commit/327d7abd1a409906d00b6261eed54baec43dbc9e) (2026-09-28, author `build-the-future-11`).
- [Full repository history](https://github.com/THE-BU1LD/RIPII/commits/main/) remains the authoritative record; public Git author accounts, existing contributor records and disclosed AI/tool assistance are not proof of sole human authorship. No historical identity or credit has been changed.

## Research and engineering boundaries
The current study is negative/partial, not evidence of predictive superiority or validated invariant discovery. Follow README.md, RESEARCH_STATUS.md and LICENSE_STATUS.md; no license or authorship determination is being made.

## Maintenance verification (2026-12-11)
Prior pinned push runs CI 47074529301 and quality 48006982279 completed successfully. The maintenance review compiled 88 fetched source/test files; the exact sign-flip candidate is tested in isolation, not on a full PyTorch installation.
The new prospective statistics change replaces scale-dependent ties with exact integer comparisons of the same finite binary64 inputs. 94 isolated generated-fixture checks passed, including 80 comparisons with an independent rational oracle. No historical results or manifests were regenerated. Full CI is required before using the candidate.

This navigation document and any new maintenance changes dated 2026-12-11 were prepared with AI assistance. They are not evidence of pre-existing human programming contributions; the pinned source history above can be inspected independently.

Dependency maintenance (11 December 2026): uv regenerated the lock with filelock 4.3.2 (previous 4.2.4); no other package versions changed. Offline lock checks and a direct pinned-requirements pip-audit reported no known vulnerabilities. The first local pip dry-run audit was blocked by temporary-disk capacity; the direct no-deps pinned audit passed. The previous code candidate passed full CI and quality, but the hosted dependency audit failed before this repair. Final exact-head checks remain required.
