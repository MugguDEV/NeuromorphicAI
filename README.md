# NeuromorphicAI
Für das Fach neuromorpheAI

## Environment Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/) via [`pyproject.toml`](pyproject.toml).

```bash
# Install dependencies into .venv
uv sync

# Launch JupyterLab
uv run jupyter lab

# Run tests and linter
uv run pytest
uv run ruff check .
```

### Included Packages
- **Neuromorphic / SNN**: `snntorch`, `brian2`, `torch`, `torchvision`
- **Scientific & Notebooks**: `numpy`, `scipy`, `matplotlib`, `pandas`, `jupyterlab`, `ipykernel`
- **Dev Tools**: `pytest`, `ruff`

