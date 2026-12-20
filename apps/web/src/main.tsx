import React from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter, Routes, Route } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import Surveys from './pages/surveys'
import Cohorts from './pages/cohorts'
import Runs from './pages/runs'
import Results from './pages/results'
import Settings from './pages/settings'

const queryClient = new QueryClient()

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <div className="min-h-screen bg-gray-50">
          <header className="bg-white border-b px-6 py-4">
            <h1 className="text-xl font-semibold text-gray-900">Personae</h1>
            <p className="text-sm text-gray-500">Synthetic Survey Simulation Platform</p>
          </header>
          <main className="p-6">
            <Routes>
              <Route path="/" element={<Surveys />} />
              <Route path="/surveys" element={<Surveys />} />
              <Route path="/cohorts" element={<Cohorts />} />
              <Route path="/runs" element={<Runs />} />
              <Route path="/results" element={<Results />} />
              <Route path="/settings" element={<Settings />} />
            </Routes>
          </main>
        </div>
      </BrowserRouter>
    </QueryClientProvider>
  </React.StrictMode>,
)
