# Contributing to PolicyPilot

Thanks for your interest. This project ships as a portfolio reference but accepts focused PRs.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env
pre-commit install                # optional
```

## Branching & commits

- Branch from `main`, named `feat/<short-slug>`, `fix/<short-slug>`, or `docs/<short-slug>`.
- Use [Conventional Commits](https://www.conventionalcommits.org/) (e.g. `feat(retrieval): add MMR diversification`).
- Keep PRs under ~400 lines diff where possible.

## Quality gates (must pass before review)

```bash
ruff check .
ruff format --check .
mypy src/
pytest --cov=src/policypilot
```

CI runs the same commands plus the RAGAS evaluation on PRs that touch retrieval or generation.


