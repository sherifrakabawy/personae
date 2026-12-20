# Contributing to Personae

## Development Setup

```bash
git clone <repo>
cd personae
cp .env.example .env
docker compose -f docker-compose.yml -f docker-compose.dev.yml up
```

## Running Tests

```bash
cd apps/api
pip install -r requirements.txt
pytest tests/
```

## Code Style

- Python: `ruff check .` and `ruff format .`
- TypeScript: `npm run build` (type-check)

## Pull Requests

1. Branch from `main`
2. Write tests for new functionality
3. Ensure `pytest` passes
4. Open a PR with a clear description of the change
