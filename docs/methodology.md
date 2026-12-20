# Methodology

## WEIRD Bias and Coverage Scores

LLM training data is heavily skewed toward Western, Educated, Industrialised, Rich, and Democratic
(WEIRD) populations. Personae makes this explicit via **coverage scores** (0–100):

| Score | Label | Examples |
|-------|-------|---------|
| 70–100 | High | US, UK, Germany, Japan |
| 40–69 | Medium | Brazil, India, Poland |
| 0–39 | Low | Rural Kenya, Nigeria |

Coverage scores are always visible. They are never hidden.

## Psychographic Constraint Repository (PCR)

The PCR stores validated empirical correlations of the form:

`demographic attributes × attitudinal variable → {r, 95% CI, population, moderators, source}`

Entries express **probabilistic tendencies only** — never deterministic rules.
A persona with r=0.67 for nationalist sentiment will be *nudged* in that direction;
the LLM retains variance around that tendency.

## World State Service (WSS)

Each run snapshots current economic and sentiment context per country:
inflation, unemployment, Gini coefficient, GDP growth, consumer confidence,
news sentiment (GDELT), and topic salience (Google Trends).

This snapshot is stored with the run for full reproducibility.

## Input Modes

| Mode | Description |
|------|-------------|
| `guided` | All built-in PCR + WSS enabled (default) |
| `augmented` | Built-in + researcher supplements |
| `override` | Researcher replaces specific components |
| `custom_only` | Researcher inputs exclusively; built-in grounding disabled |

Validation always runs regardless of input mode. The ValidationReport adapts its disclosures accordingly.
