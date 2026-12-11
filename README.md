# RIPII

Python/PyTorch research toolkit for structured latent representations and object-state dynamics. It compares graph, multiscale and equivariant predictors on physical systems.

## Start here

Use an isolated development environment. The lock pins the dependencies; review [current CI checks](https://github.com/THE-BU1LD/RIPII/actions) before installing or deployment.

```bash
uv sync --locked --extra dev
uv run pytest
uv run python -m ripii.world --help
```

Python 3.11+ and uv are required. Tests check implementation properties, not predictive superiority.

## Explore the code

- [Model and graph layers](ripii/models/)
- [World-model physics and multiresolution algorithms](ripii/world/)
- [Tests](tests/)
- [Source history and computational guide](COMPUTATIONAL_GUIDE.md)

## Research status

The experiments do not establish a general hierarchy advantage. The frozen negative results, protocols and limitations are retained in [research status](RESEARCH_STATUS.md) and the [full project reference](PROJECT_REFERENCE.md). See [license status](LICENSE_STATUS.md) before reuse.
