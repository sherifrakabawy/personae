# Benchmarks

Benchmark files are researcher-provided reference datasets used for optional calibration scoring.

When supplied, the validation framework computes:
- Mean Absolute Error (MAE) between synthetic and real response distributions
- Demographic parity delta
- Calibration score (0–100)
- Bootstrapped uncertainty bands

## Format

JSON with `source`, `questions` (array of `{question_id, distribution}` objects).

## Included Stubs

- `gss_2022_excerpts.json` — placeholder for GSS 2022 excerpts
