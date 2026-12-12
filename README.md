# RIPII · Learning the dynamics of interacting objects

Does a model predict motion more accurately when it learns to group objects into a hierarchy? RIPII compares graph, multiscale and equivariant models on simulated interactions.

## What happened when we removed components?

In the [corrected synthetic pilot](research/protocols/pilot_v2.md), both simpler variants reconstructed the data more accurately. Lower mean squared error (MSE) is better.

| Variant | Reconstruction MSE | Held-out probe accuracy |
| --- | ---: | ---: |
| Full model | 0.297911 | 49.12% |
| Without vector quantization | 0.236362 | 50.88% |
| Without refinement, quantization or latent action | 0.236221 | 57.89% |

These [three-seed results](research/results/pilot_v2/summary.md) describe one pilot. See [research status](RESEARCH_STATUS.md) for the other experiments and limitations.

## Verify the published summaries

From the repository root with Python 3.11 or newer, run

```bash
python scripts/verify_artifact.py --manifest research/results/pilot_v2/manifest.json --protocol research/protocols/pilot_v2.md --portable-summary
```

This checks the protocol and three summaries against the manifest. The verifier skips 48 local run artifacts and reports source differences separately.

## Explore the model

[Two short functions](ripii/models/ripii.py#L183-L201) show how the model represents structure. `split_nodes` reshapes a learned projection into a batch of nodes, each with its own feature vector. `encode_hierarchy` returns both the intermediate stages and the final representation. This makes it possible to inspect what changes across levels.

See the [simulation code](ripii/world/) for the separate object-state experiments.

To run the tests and inspect the simulation commands, install uv and run

```bash
uv sync --locked --extra dev
uv run --locked --extra dev pytest
uv run --locked --extra dev python -m ripii.world --help
```

[Tests](tests/) · [Development history](COMPUTATIONAL_GUIDE.md) · [Detailed documentation](PROJECT_REFERENCE.md) · [License status](LICENSE_STATUS.md)
