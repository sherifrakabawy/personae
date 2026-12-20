export type SurveyStatus = 'draft' | 'published' | 'archived'
export type RunStatus = 'queued' | 'running' | 'complete' | 'failed'
export type ParseStatus = 'ok' | 'fallback' | 'failed'
export type ReliabilityFlag = 'high' | 'moderate' | 'low'
export type InputMode = 'guided' | 'augmented' | 'override' | 'custom_only'

export interface Survey {
  id: string
  title: string
  description?: string
  status: SurveyStatus
}

export interface Question {
  id: string
  survey_id: string
  type: string
  text: string
  options?: string[]
  scale?: Record<string, unknown>
  required: boolean
  order: number
}

export interface Cohort {
  id: string
  name: string
  size: number
  sampling_strategy: string
  country_context?: string
}

export interface LLMConfig {
  provider: string
  model: string
  temperature: number
  max_tokens: number
  seed?: number
}

export interface SimulationRun {
  id: string
  survey_id: string
  cohort_id: string
  llm_config: LLMConfig
  input_mode: InputMode
  status: RunStatus
  progress: { completed: number; total: number; errors: number }
  created_at: string
  started_at?: string
  completed_at?: string
  cost_estimate_usd?: number
}

export interface Response {
  id: string
  run_id: string
  persona_id: string
  question_id: string
  raw_llm_output: string
  parsed_value?: { value: unknown }
  token_count: number
  parse_status: ParseStatus
}

export interface ValidationReport {
  id: string
  run_id: string
  coverage_score?: number
  within_agent_consistency?: number
  inter_agent_variance?: number
  parse_failure_rate?: number
  calibration_score?: number
  reliability_flag?: ReliabilityFlag
  grounding_provenance?: Record<string, unknown>
}
