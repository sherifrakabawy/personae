# Demographic Presets

Census-weighted demographic distributions for supported countries.

| File | Country | Source basis |
|------|---------|-------------|
| `us.json` | United States | US Census Bureau ACS |
| `gb.json` | United Kingdom | ONS Census 2021 |
| `ke.json` | Kenya | KNBS 2019 Census + Findex 2022 |
| `ng.json` | Nigeria | NBS 2023 estimates |
| `za.json` | South Africa | StatsSA Census 2022 |
| `in.json` | India | Census of India 2011 + NFHS-5 |
| `br.json` | Brazil | IBGE Censo 2022 |
| `de.json` | Germany | Destatis 2022 |

Values are approximate and intended for simulation purposes.
To use a preset in a cohort, set `sampling_strategy: census_weighted` and `country_context: XX`.
