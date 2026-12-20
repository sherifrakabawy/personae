# Personae CLI

## Installation

```bash
pip install -e apps/api
```

## Usage

```
personae run --config <config.yaml> [--api-url http://localhost:8000]
```

## Example Config (`run_config.yaml`)

```yaml
survey:
  title: "Financial Inclusion Attitudes"
  description: "Study of attitudes toward formal financial services."
  questions:
    - type: multiple_choice
      text: "Do you have an account at a bank or financial institution?"
      options: ["Yes", "No", "Prefer not to say"]
      order: 0
    - type: likert
      text: "How much do you trust your country's banking system?"
      order: 1
    - type: open_text
      text: "What is the biggest barrier to accessing financial services in your area?"
      order: 2

cohort:
  name: "Kenya Sample"
  size: 50
  sampling_strategy: census_weighted
  country_context: KE
  demographic_dimensions:
    - name: age
      distribution: categorical
      categories:
        - {label: "18-34", weight: 0.55}
        - {label: "35-54", weight: 0.31}
        - {label: "55+", weight: 0.14}
    - name: gender
      distribution: categorical
      categories:
        - {label: female, weight: 0.50}
        - {label: male, weight: 0.50}
    - name: residence
      distribution: categorical
      categories:
        - {label: urban, weight: 0.29}
        - {label: rural, weight: 0.71}

llm_config:
  model: gpt-4o-mini
  temperature: 0.7
  max_tokens: 256
  seed: 42

input_mode: guided
```
