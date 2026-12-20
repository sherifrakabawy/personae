# Personae REST API Reference

Base URL: `http://localhost:8000`

## Surveys

| Method | Path | Description |
|--------|------|-------------|
| POST | `/surveys` | Create or import a survey |
| GET | `/surveys/{id}` | Get survey by ID |

## Cohorts

| Method | Path | Description |
|--------|------|-------------|
| POST | `/cohorts` | Define a cohort |
| POST | `/cohorts/{id}/personas` | Upload pre-defined persona list (501) |

## Runs

| Method | Path | Description |
|--------|------|-------------|
| POST | `/runs` | Trigger simulation run |
| GET | `/runs/{id}` | Run status + progress |
| GET | `/runs/{id}/results` | Respondent-level results (JSON or CSV) |
| GET | `/runs/{id}/validation` | ValidationReport |
| WS | `/runs/{id}/progress` | Live WebSocket progress |
| GET | `/runs/{id}/artefact` | Complete run artefact (501) |
| POST | `/runs/{id}/replay` | Re-run with same seed/snapshot (501) |

## PCR

| Method | Path | Description |
|--------|------|-------------|
| POST | `/pcr/modules` | Register custom PCR module (501) |

## WSS

| Method | Path | Description |
|--------|------|-------------|
| POST | `/wss/snapshots` | Upload custom WSS snapshot (501) |

## CSV Export

Add `Accept: text/csv` header to `GET /runs/{id}/results` to receive a CSV download.
