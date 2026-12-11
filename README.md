# RIPII

RIPII studies how learned hierarchies affect predictions of interacting physical objects. It compares graph, multiscale and equivariant models. In the retained experiments, simpler models generally perform better.

## Run the tests

Python 3.11+ and uv are required.

```bash
uv sync --locked --extra dev
uv run pytest
uv run python -m ripii.world --help
```

[Models](ripii/models/) · [Simulation and dynamics](ripii/world/) · [Tests](tests/)

[Results and limitations](RESEARCH_STATUS.md) · [Development history](COMPUTATIONAL_GUIDE.md) · [Detailed documentation](PROJECT_REFERENCE.md) · [License status](LICENSE_STATUS.md)
