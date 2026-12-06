export interface EngineContract {
  source_hash: string
  game_version: string
  server_rules_version: string
  n_actions: number
  obs_floats: number
  obs_cards: number
  n_cards: number
}

export interface SystemStatus {
  engine: EngineContract
  cuda_available: boolean
  cuda_name: string | null
  card_cache_ready: boolean
  advisor_mode: 'rl_hybrid' | 'engine_lookahead'
  advisor_model: { path: string; iteration: number; params: number } | null
  watcher_running: boolean
  watcher_path: string | null
  default_log_dirs: string[]
  training_running: boolean
}

export interface CombatOdds {
  win: number
  tie: number
  loss: number
  avg_dmg_dealt: number
  avg_dmg_taken: number
  lethal_risk_est: number
  opponent_observed_turn?: number
  sims: number
}

export interface Recommendation {
  action: number
  action_name: string
  label_zh: string
  prob?: number
  win_after?: number
  delta_win?: number
  score?: number
  source: string
  target?: Record<string, any>
}

export interface AdviceResult {
  mode: string
  expected_placement: number | null
  first_prob: number | null
  top4_prob: number | null
  state_value: number | null
  combat_odds: CombatOdds | null
  recommendations: Recommendation[]
  suppressed_reason_zh?: string
  elapsed_ms: number
}

export interface PositionResult {
  improved: boolean
  current_odds: CombatOdds
  best_odds: CombatOdds
  delta_win: number
  opponent_observed_turn?: number
  best_order: Array<{
    index: number
    eid: number
    card_id: string
    name_zh: string
    atk?: number
    hp?: number
  }>
  evaluated: number
  elapsed_ms: number
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    const text = await res.text()
    throw new Error(text || `HTTP ${res.status}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  status: () => req<SystemStatus>('/api/status'),
  catalogNames: () =>
    req<Record<string, { name_zh: string; name: string; tier: number; kind: string }>>('/api/catalog/names'),
  liveLatest: () => req<any>('/api/live/latest'),
  presets: () => req<Record<string, any>>('/api/train/presets'),
  prepareCards: () => req<any>('/api/train/prepare-cards?force=true', { method: 'POST' }),
  trainStart: (preset: string, iterations: number, runName?: string) =>
    req<any>('/api/train/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ preset, iterations, run_name: runName || '', resume: true }),
    }),
  trainStop: () => req<any>('/api/train/stop', { method: 'POST' }),
  trainStatus: () => req<any>('/api/train/status'),
  checkpoints: () => req<any[]>('/api/train/checkpoints'),
  loadCoachModel: (checkpoint_path: string) =>
    req<any>('/api/coach/load-model', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ checkpoint_path }),
    }),
  unloadCoachModel: () => req<any>('/api/coach/unload-model', { method: 'POST' }),
  exportOnnx: (checkpoint_path: string) =>
    req<any>('/api/train/export-onnx', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ checkpoint_path }),
    }),
  evalBench: (checkpoint_path: string | null, max_tasks = 24, combat_sims = 64) =>
    req<any>('/api/train/eval-bench', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ checkpoint_path, max_tasks, combat_sims }),
    }),

  matches: (patch?: string) =>
    req<any[]>(patch ? `/api/log/matches?patch_version=${encodeURIComponent(patch)}` : '/api/log/matches'),
  matchTurns: (matchId: string) => req<any[]>(`/api/log/matches/${matchId}/turns`),
  importSampleLog: () => req<any>('/api/log/import-sample', { method: 'POST' }),
  uploadLog: (file: File, patchVersion: string, mmr: number) => {
    const fd = new FormData()
    fd.append('file', file)
    const q = new URLSearchParams({ patch_version: patchVersion, mmr_estimate: String(mmr) })
    return req<any>(`/api/log/upload?${q}`, { method: 'POST', body: fd })
  },
  watchStart: (log_path: string, patch_version = '', mmr_estimate = 0) =>
    req<any>('/api/log/watch/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ log_path, patch_version, mmr_estimate, from_beginning: true }),
    }),
  watchStop: () => req<any>('/api/log/watch/stop', { method: 'POST' }),
  analyzeSnapshot: (snapshot: any) =>
    req<{ game_view: any; advice: AdviceResult; positioning: PositionResult | null }>('/api/log/analyze-snapshot', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(snapshot),
    }),
  oppLibraryStats: (patch?: string) =>
    req<any>(
      patch
        ? `/api/data/opponent-library?patch_version=${encodeURIComponent(patch)}`
        : '/api/data/opponent-library',
    ),
  exportOppLibrary: (patch?: string) =>
    req<any>(
      patch
        ? `/api/data/opponent-library/export?patch_version=${encodeURIComponent(patch)}`
        : '/api/data/opponent-library/export',
      { method: 'POST' },
    ),

  sandboxNew: (seed = 42, state_json?: string) =>
    req<{ session_id: string; view: any; advice: AdviceResult }>('/api/sandbox/new', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ seed, state_json: state_json || null }),
    }),
  sandboxStep: (sid: string, action: number) =>
    req<{ session_id: string; is_over: boolean; view: any; advice: AdviceResult | null }>(
      `/api/sandbox/${sid}/step`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action }),
      },
    ),
  sandboxOptimizePos: (sid: string, sims = 256) =>
    req<PositionResult>(`/api/sandbox/${sid}/optimize-position?sims=${sims}`, { method: 'POST' }),
  sandboxAutoplay: (sid: string, mode: 'turn' | 'match' = 'turn', max_steps = 80) =>
    req<{
      session_id: string
      is_over: boolean
      placements: number[] | null
      steps_taken: Array<{ turn: number; action: number; label_zh: string }>
      view: any
      advice: AdviceResult | null
    }>(`/api/sandbox/${sid}/autoplay`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode, max_steps }),
    }),
  quizTasks: (limit = 20) => req<any[]>(`/api/quiz/tasks?limit=${limit}`),
}
