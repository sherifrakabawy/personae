# Contributing PCR Entries

The Psychographic Constraint Repository (PCR) is licensed CC-BY 4.0 and welcomes contributions.

## Requirements for a Valid Entry

1. **Empirically grounded** — must cite a peer-reviewed paper, major cross-national survey dataset (ESS, WVS, Findex, Afrobarometer), or government report
2. **Probabilistic framing** — correlation expresses a tendency, never a deterministic rule
3. **r within [-1, 1]** — enforced by schema validation
4. **95% CI provided** — both bounds required
5. **Population specified** — be precise (e.g. "Sub-Saharan Africa" not "developing countries")
6. **Source is a full citation** — enough detail to locate the specific statistic

## Prohibited Entries

- Entries based on stereotypes without empirical backing
- Entries derived from LLM outputs
- r values outside [-1, 1]
- Entries without a source citation

## PR Process

1. Add your entry to the appropriate domain YAML in `packages/pcr/domains/`
2. Add the full citation to `packages/pcr/SOURCES.md`
3. Validate: `python -c "import yaml; yaml.safe_load(open('packages/pcr/domains/your_domain.yaml'))"`
4. Open a PR — maintainers will review the citation and statistical quality
