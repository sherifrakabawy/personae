# Personae Architecture

Personae is built as a four-layer simulation stack:

```
Agent response
      ↑
LLM (variance + language)
      ↑
World State Service     ← economic indicators + news sentiment
      ↑
Psychographic Constraint Repository  ← validated behavioural correlations
      ↑
Demographic persona     ← sampled from cohort distributions
```

## System Components

| Layer | Technology |
|-------|-----------|
| UI | React 18 + TypeScript + Vite + Tailwind |
| API | FastAPI 0.111 + Celery 5 |
| Database | PostgreSQL 15 + SQLModel + Alembic |
| Queue | Redis 7 |
| LLM client | litellm (any OpenAI-compatible endpoint) |

## Services (Docker Compose)

- `personae-web` — React SPA via Nginx (port 80)
- `personae-api` — FastAPI + Celery worker (port 8000)
- `personae-db` — PostgreSQL 15 (port 5432)
- `personae-queue` — Redis 7 (port 6379)
- `personae-files` — volume for exports/uploads
