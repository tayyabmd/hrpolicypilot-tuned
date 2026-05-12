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

## Adding a new feature

1. Open an issue describing the use case.
2. Add or update Pydantic models in `src/policypilot/models/` first — these are the contract.
3. Implement behind the existing module boundaries (don't cross-import between `ingestion/`, `retrieval/`, `generation/`).
4. Add unit tests under `tests/unit/` and, if the feature affects an end-to-end path, an integration test under `tests/integration/`.
5. Update `README.md` and `CHANGELOG.md` (under `## [Unreleased]`).

## Reporting security issues

Email the maintainer privately rather than filing a public issue.

## Code of conduct

Be respectful. Assume good intent. No harassment, no discrimination.
