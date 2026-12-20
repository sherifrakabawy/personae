const API_BASE = import.meta.env.VITE_API_URL ?? ''

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...options?.headers },
    ...options,
  })
  if (!res.ok) throw new Error(`API error ${res.status}: ${await res.text()}`)
  return res.json() as Promise<T>
}

import type { Survey, Cohort, SimulationRun, ValidationReport } from '../types'

export const createSurvey = (payload: unknown) =>
  request<Survey>('/surveys', { method: 'POST', body: JSON.stringify(payload) })

export const createCohort = (payload: unknown) =>
  request<Cohort>('/cohorts', { method: 'POST', body: JSON.stringify(payload) })

export const createRun = (payload: unknown) =>
  request<SimulationRun>('/runs', { method: 'POST', body: JSON.stringify(payload) })

export const getRun = (id: string) => request<SimulationRun>(`/runs/${id}`)

export const getRunResults = (id: string) => request<unknown>(`/runs/${id}/results`)

export const getValidationReport = (id: string) =>
  request<ValidationReport>(`/runs/${id}/validation`)
