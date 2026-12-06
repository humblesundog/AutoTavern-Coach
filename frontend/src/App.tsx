import React, { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  Cpu,
  Database,
  FileUp,
  Layers,
  Monitor,
  Play,
  RefreshCw,
  Shield,
  Sparkles,
  Square,
  Swords,
  Trophy,
} from 'lucide-react'
import { AdviceResult, api, PositionResult, SystemStatus } from './api'
import { CardTile } from './components/CardTile'

type Tab = 'live' | 'sandbox' | 'data' | 'train'

const pct = (v?: number | null) => (v == null ? '--' : `${(v * 100).toFixed(1)}%`)

function positioningHeading(position: PositionResult) {
  const observed = position.opponent_observed_turn
  const context = observed == null ? '站位推演' : `对手第 ${observed} 回合阵容的站位推演`
  if (!position.improved) return `${context} · 未找到更好的排列`
  const delta = position.delta_win * 100
  const damageDelta = position.best_odds.avg_dmg_taken - position.current_odds.avg_dmg_taken
  if (Math.abs(delta) < 0.05 && damageDelta < -0.005) {
    return `${context} · 平均承伤减少 ${(-damageDelta).toFixed(2)}`
  }
  return `${context} · 模拟胜率 ${delta >= 0 ? '+' : ''}${delta.toFixed(1)} 个百分点`
}

function ChronumBadge({ chronum = 0, inTimewarp = false }: { chronum?: number; inTimewarp?: boolean }) {
  if (!(chronum > 0 || inTimewarp)) return null
  return (
    <span className="inline-flex w-fit rounded-full border border-neutral-200 px-2 py-0.5 text-[11px] font-medium text-neutral-700 tabular-nums">
      时光标记 {chronum}
    </span>
  )
}

function OddsBar({ odds }: { odds: NonNullable<AdviceResult['combat_odds']> }) {
  const w = Math.max(0, Math.min(100, odds.win * 100))
  const t = Math.max(0, Math.min(100, odds.tie * 100))
  const l = Math.max(0, Math.min(100, odds.loss * 100))
  return (
    <div className="space-y-2">
      {odds.opponent_observed_turn != null && (
        <div className="text-xs text-neutral-500">依据对手第 {odds.opponent_observed_turn} 回合的阵容</div>
      )}
      <div className="flex items-center justify-between text-xs font-medium tabular-nums">
        <span className="text-emerald-700">胜 {w.toFixed(1)}%</span>
        <span className="text-neutral-500">平 {t.toFixed(1)}%</span>
        <span className="text-rose-600">负 {l.toFixed(1)}%</span>
      </div>
      <div className="flex h-2 w-full overflow-hidden rounded-full bg-neutral-100">
        <div className="bg-emerald-600 transition-all" style={{ width: `${w}%` }} />
        <div className="bg-neutral-300 transition-all" style={{ width: `${t}%` }} />
        <div className="bg-rose-500 transition-all" style={{ width: `${l}%` }} />
      </div>
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-[11px] text-neutral-500 tabular-nums">
        <span>预计血入 +{odds.avg_dmg_dealt.toFixed(1)}</span>
        <span>预计承伤 -{odds.avg_dmg_taken.toFixed(1)}</span>
        {odds.lethal_risk_est > 0 && (
          <span className="font-semibold text-rose-600">致死风险 {pct(odds.lethal_risk_est)}</span>
        )}
      </div>
    </div>
  )
}

function MiniLineChart({
  data,
  valueKey,
  label,
  color,
}: {
  data: any[]
  valueKey: string
  label: string
  color: string
}) {
  const pts = data.map((d) => Number(d[valueKey])).filter((v) => Number.isFinite(v))
  if (pts.length === 0) {
    return (
      <div className="flex h-28 items-center justify-center rounded-xl border border-neutral-200 bg-neutral-50/70 text-xs text-neutral-500">
        {label}：暂无训练数据
      </div>
    )
  }
  const min = Math.min(...pts)
  const max = Math.max(...pts)
  const span = max - min || 1
  const poly = pts
    .map((v, i) => {
      const x = pts.length === 1 ? 150 : (i / (pts.length - 1)) * 280 + 10
      const y = 90 - ((v - min) / span) * 70
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')

  return (
    <div className="rounded-xl border border-neutral-200 bg-neutral-50/70 p-3.5">
      <div className="mb-1.5 flex items-center justify-between gap-2 text-xs">
        <span className="font-medium text-neutral-600">{label}</span>
        <span className="font-mono font-semibold text-neutral-900 tabular-nums">
          {pts[pts.length - 1].toFixed(4)}
        </span>
      </div>
      <svg viewBox="0 0 300 100" className="h-24 w-full">
        <polyline fill="none" stroke={color} strokeWidth="2.2" points={poly} />
      </svg>
    </div>
  )
}

export default function App() {
  const [tab, setTab] = useState<Tab>('live')
  const [compactOverlay, setCompactOverlay] = useState(
    () => new URLSearchParams(window.location.search).get('overlay') === '1',
  )
  useEffect(() => {
    const prev = document.body.style.background
    if (compactOverlay) {
      document.body.style.background = 'transparent'
    }
    return () => {
      document.body.style.background = prev
    }
  }, [compactOverlay])
  const [status, setStatus] = useState<SystemStatus | null>(null)
  const [toast, setToast] = useState<string>('')

  // Tab 1: Live & Replay Coach
  const [matches, setMatches] = useState<any[]>([])
  const [selectedMatch, setSelectedMatch] = useState<string>('')
  const [turns, setTurns] = useState<any[]>([])
  const [turnIdx, setTurnIdx] = useState(0)
  const [liveAnalysis, setLiveAnalysis] = useState<{
    game_view: any
    advice: AdviceResult
    positioning: PositionResult | null
  } | null>(null)
  const [analyzing, setAnalyzing] = useState(false)

  // Tab 2: Sandbox & TavernBench Quiz
  const [sandboxSid, setSandboxSid] = useState<string>('')
  const [sandboxView, setSandboxView] = useState<any>(null)
  const [sandboxAdvice, setSandboxAdvice] = useState<AdviceResult | null>(null)
  const [sandboxPos, setSandboxPos] = useState<PositionResult | null>(null)
  const [sandboxTrace, setSandboxTrace] = useState<Array<{ turn: number; action: number; label_zh: string }>>([])
  const [autoplaying, setAutoplaying] = useState(false)
  const [catalogNames, setCatalogNames] = useState<
    Record<string, { name_zh: string; name: string; tier: number; kind: string }>
  >({})
  const [quizTasks, setQuizTasks] = useState<any[]>([])
  const [activeQuiz, setActiveQuiz] = useState<any>(null)

  // Tab 3: Power.log & Opponent Library
  const [oppStats, setOppStats] = useState<any>(null)
  const [watchPath, setWatchPath] = useState('auto')
  const [mmrInput, setMmrInput] = useState(0)

  const cardNameZh = useCallback(
    (cardId?: string, explicitZh?: string) => {
      if (explicitZh) return explicitZh
      if (!cardId) return '未知卡牌'
      const clean = cardId.replace(/_SKIN_[A-Za-z0-9]+$/, '')
      return catalogNames[cardId]?.name_zh || catalogNames[clean]?.name_zh || catalogNames[cardId]?.name || cardId
    },
    [catalogNames],
  )

  // Tab 4: Training Workbench
  const [presets, setPresets] = useState<Record<string, any>>({})
  const [selectedPreset, setSelectedPreset] = useState('colab_l4_18m')
  const [trainIters, setTrainIters] = useState(3)
  const [trainStatus, setTrainStatus] = useState<any>(null)
  const [checkpoints, setCheckpoints] = useState<any[]>([])
  const [benchEval, setBenchEval] = useState<any>(null)
  const [evaluatingBench, setEvaluatingBench] = useState(false)

  const notify = useCallback((msg: string) => {
    setToast(msg)
    setTimeout(() => setToast(''), 3600)
  }, [])

  const refreshCore = useCallback(async () => {
    try {
      const [st, ms, os, ps, ts, ck] = await Promise.all([
        api.status(),
        api.matches(),
        api.oppLibraryStats(),
        api.presets(),
        api.trainStatus(),
        api.checkpoints(),
      ])
      setStatus(st)
      setWatchPath((cur) => (cur === 'auto' && st.default_log_dirs?.length ? st.default_log_dirs[0] : cur))
      setMatches(ms)
      setOppStats(os)
      setPresets(ps)
      setTrainStatus(ts)
      setCheckpoints(ck)
      if (!selectedMatch && ms.length > 0) {
        setSelectedMatch(ms[0].match_id)
      }
    } catch (err: any) {
      notify(`连接后端失败: ${err.message}`)
    }
  }, [notify, selectedMatch])

  useEffect(() => {
    api.catalogNames().then(setCatalogNames).catch(() => {})
  }, [])

  useEffect(() => {
    refreshCore()
    const timer = setInterval(async () => {
      try {
        const ts = await api.trainStatus()
        setTrainStatus(ts)
      } catch {
        // ignore transient poll errors
      }
    }, 2500)
    return () => clearInterval(timer)
  }, [refreshCore])

  // WebSocket stream for live Power.log updates & training metrics
  useEffect(() => {
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/live`)
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data)
        if (msg.type === 'train_metric') {
          setTrainStatus((prev: any) =>
            prev ? { ...prev, running: true, metrics: [...(prev.metrics || []), msg.data] } : prev,
          )
        } else if (msg.type === 'train_done') {
          refreshCore()
          notify('训练/冒烟测试完成，已更新 Checkpoint 列表')
        } else if (msg.type === 'live_snapshot') {
          setLiveAnalysis(null)
          setTurns((prev) => {
            const next = [...prev.slice(-19), msg.data]
            setTurnIdx(next.length - 1)
            return next
          })
        } else if (msg.type === 'live_advice') {
          if (msg.data?.analysis) {
            setLiveAnalysis(msg.data.analysis)
          }
        }
      } catch {
        // ignore malformed ws frame
      }
    }
    return () => ws.close()
  }, [notify, refreshCore])

  // Load match turns when selection changes
  useEffect(() => {
    if (!selectedMatch) return
    api
      .matchTurns(selectedMatch)
      .then((t) => {
        setTurns(t)
        setTurnIdx(Math.max(0, t.length - 1))
      })
      .catch(() => {})
  }, [selectedMatch])

  const currentSnap = turns[turnIdx] || null
  const observedBoard = currentSnap?.board
  const analyzedBoard = liveAnalysis?.game_view?.me?.board
  const liveBoard = observedBoard ?? analyzedBoard ?? []
  const sandboxPending = sandboxView?.me?.pending
  const sandboxTimewarp = sandboxPending?.kind === 'timewarp'
  const sandboxChronum = (sandboxTimewarp ? sandboxPending.chronum : undefined)
    ?? sandboxView?.me?.chronum ?? sandboxView?.me?.chronum_balance

  const runSnapshotAnalysis = useCallback(
    async (snap: any) => {
      if (!snap) return
      setAnalyzing(true)
      try {
        const res = await api.analyzeSnapshot(snap)
        setLiveAnalysis(res)
      } catch (err: any) {
        notify(`分析失败: ${err.message}`)
      } finally {
        setAnalyzing(false)
      }
    },
    [notify],
  )

  useEffect(() => {
    if (currentSnap && tab === 'live') {
      runSnapshotAnalysis(currentSnap)
    }
  }, [currentSnap, tab, runSnapshotAnalysis])

  // Sandbox helpers
  const startSandbox = async (seed = Math.floor(Math.random() * 10000), stateJson?: string) => {
    try {
      const res = await api.sandboxNew(seed, stateJson)
      setSandboxSid(res.session_id)
      setSandboxView(res.view)
      setSandboxAdvice(res.advice)
      setSandboxPos(null)
      setSandboxTrace([])
    } catch (err: any) {
      notify(`沙盒初始化失败: ${err.message}`)
    }
  }

  const stepSandbox = async (action: number) => {
    if (!sandboxSid) return
    try {
      const res = await api.sandboxStep(sandboxSid, action)
      setSandboxView(res.view)
      setSandboxAdvice(res.advice)
      setSandboxPos(null)
      setSandboxTrace([])
    } catch (err: any) {
      notify(`操作非法: ${err.message}`)
    }
  }

  const autoplaySandbox = async (mode: 'turn' | 'match') => {
    if (!sandboxSid || autoplaying) return
    setAutoplaying(true)
    try {
      const res = await api.sandboxAutoplay(sandboxSid, mode, mode === 'turn' ? 60 : 350)
      setSandboxView(res.view)
      setSandboxAdvice(res.advice)
      setSandboxPos(null)
      setSandboxTrace(res.steps_taken || [])
      if (res.is_over && res.placements?.length) {
        notify(`沙盒托管整局结束，第 ${res.placements[0]} 名（共执行 ${res.steps_taken?.length || 0} 步）`)
      } else {
        notify(`AI 已自动执行 ${res.steps_taken?.length || 0} 步`)
      }
    } catch (err: any) {
      notify(`AI 托管失败: ${err.message}`)
    } finally {
      setAutoplaying(false)
    }
  }

  const loadQuizList = async () => {
    try {
      const list = await api.quizTasks(20)
      setQuizTasks(list)
    } catch (err: any) {
      notify(`加载 TavernBench 题库失败: ${err.message}`)
    }
  }

  useEffect(() => {
    if (tab === 'sandbox' && !sandboxSid) {
      startSandbox(42)
      loadQuizList()
    }
  }, [tab, sandboxSid])

  // Compact HUD Overlay Mode for live play (?overlay=1 or toggle)
  if (compactOverlay) {
    const odds = liveAnalysis?.advice.combat_odds
    const recs = liveAnalysis?.advice.recommendations ?? []
    const pos = liveAnalysis?.positioning
    const lethalRisk = odds?.lethal_risk_est ?? 0
    return (
      <div className="min-h-screen bg-transparent p-2.5">
        <div className="mx-auto w-[340px] space-y-3 rounded-2xl border border-neutral-200/90 bg-white/95 p-4 text-neutral-900 shadow-lg backdrop-blur-md">
          <div className="flex items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-2 text-xs font-semibold text-neutral-900">
              <Swords className="h-3.5 w-3.5 shrink-0 text-neutral-700" />
              <span className="truncate">AutoTavern 精简浮窗</span>
            </div>
            <button
              onClick={() => setCompactOverlay(false)}
              className="shrink-0 whitespace-nowrap rounded-lg border border-neutral-200 bg-white px-2.5 py-1 text-[11px] font-medium text-neutral-700 hover:bg-neutral-50"
            >
              完整界面
            </button>
          </div>

          {odds ? (
            <OddsBar odds={odds} />
          ) : (
            <div className="rounded-lg border border-neutral-100 bg-neutral-50 px-3 py-2 text-xs text-neutral-500">
              {liveAnalysis?.advice.suppressed_reason_zh ?? '等待可核验的对局快照'}
            </div>
          )}

          {odds && lethalRisk > 0 && (
            <div className="flex items-center justify-between gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-medium text-rose-700 tabular-nums">
              <span>致死警告</span>
              <span>
                {(lethalRisk * 100).toFixed(1)}% · 均伤 {odds.avg_dmg_taken.toFixed(1)}
              </span>
            </div>
          )}

          {pos && pos.best_order.length > 0 && (
            <div
              className={
                pos.improved
                  ? 'rounded-xl border border-emerald-200 bg-emerald-50/70 p-2.5 text-xs'
                  : 'rounded-xl border border-neutral-200 bg-neutral-50 p-2.5 text-xs'
              }
            >
              <div className={pos.improved ? 'font-semibold text-emerald-800' : 'font-medium text-neutral-700'}>
                {positioningHeading(pos)}
              </div>
              <div className="mt-1.5 flex flex-wrap gap-1.5 text-[11px] text-neutral-700">
                {pos.best_order.map((m, i) => (
                  <span
                    key={m.eid}
                    className="rounded-md border border-neutral-200 bg-white px-1.5 py-0.5 tabular-nums"
                  >
                    {i + 1}. {m.name_zh}
                  </span>
                ))}
              </div>
            </div>
          )}

          <div className="space-y-1.5">
            <div className="text-[11px] font-medium text-neutral-500">Top-3 推荐操作</div>
            {recs.slice(0, 3).map((r, i) => (
              <div
                key={r.action}
                className="flex items-center justify-between gap-2 rounded-lg border border-neutral-200 bg-neutral-50/80 px-2.5 py-1.5 text-xs"
              >
                <span className="min-w-0 truncate font-medium text-neutral-900">
                  <span className="mr-1.5 text-neutral-400 tabular-nums">#{i + 1}</span>
                  {r.label_zh}
                </span>
                <span className="shrink-0 font-mono text-[11px] font-semibold text-neutral-700 tabular-nums">
                  {r.prob != null
                    ? pct(r.prob)
                    : `${(r.delta_win || 0) >= 0 ? '+' : ''}${((r.delta_win || 0) * 100).toFixed(1)}%`}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="min-h-screen bg-[#F7F7F5] text-neutral-900">
      {/* Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-neutral-200 bg-white/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-5 py-3">
          <div className="flex min-w-0 items-center gap-3">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-neutral-900 text-xs font-bold tracking-tight text-white">
              AT
            </div>
            <div className="min-w-0">
              <h1 className="truncate text-sm font-semibold tracking-tight text-neutral-900">
                AutoTavern 酒馆战棋教练工作台
              </h1>
              <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-neutral-500 tabular-nums">
                <span>Patch {status?.engine.game_version || '...'}</span>
                <span aria-hidden="true">·</span>
                <span className="font-mono">Gate G2 {status?.engine.source_hash?.slice(0, 8) || '...'}</span>
                <span aria-hidden="true">·</span>
                <span className={status?.advisor_mode === 'rl_hybrid' ? 'font-medium text-emerald-700' : 'text-neutral-600'}>
                  {status?.advisor_mode === 'rl_hybrid' ? 'RL 策略模型已挂载' : '引擎算力模式'}
                </span>
              </div>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1 rounded-lg bg-neutral-100 p-1" aria-label="主导航">
            {(
              [
                ['live', '实战与复盘', Swords],
                ['sandbox', '沙盒与题库', Sparkles],
                ['data', '日志与对手库', Database],
                ['train', '训练控制台', Cpu],
              ] as const
            ).map(([key, label, Icon]) => (
              <button
                key={key}
                onClick={() => setTab(key)}
                className={[
                  'flex h-8 items-center gap-1.5 whitespace-nowrap rounded-md px-3 text-xs font-medium transition-colors',
                  tab === key
                    ? 'bg-white text-neutral-900 shadow-sm'
                    : 'text-neutral-600 hover:text-neutral-900',
                ].join(' ')}
              >
                <Icon className="h-3.5 w-3.5 shrink-0" />
                {label}
              </button>
            ))}
          </nav>

          <button
            onClick={() => setCompactOverlay(true)}
            className="flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-neutral-200 bg-white px-3 text-xs font-medium text-neutral-700 transition-colors hover:border-neutral-300 hover:bg-neutral-50 hover:text-neutral-900"
          >
            <Monitor className="h-3.5 w-3.5 shrink-0" />
            精简浮窗
          </button>
        </div>
      </header>

      {toast && (
        <div className="fixed bottom-5 right-5 z-50 max-w-sm rounded-xl border border-neutral-200 bg-neutral-900 px-4 py-2.5 text-xs font-medium text-white shadow-lg">
          {toast}
        </div>
      )}

      <main className="mx-auto max-w-[1440px] p-5">
        {/* ==================== TAB 1: LIVE & REPLAY COACH ==================== */}
        {tab === 'live' && (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            {/* Left: Match & Lobby */}
            <section className="space-y-5 lg:col-span-3">
              <div className="rounded-xl border border-neutral-200 bg-white p-4">
                <div className="mb-3 flex items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-neutral-900">对局记录</h2>
                  <button
                    onClick={refreshCore}
                    title="刷新对局列表"
                    className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-neutral-200 bg-white text-neutral-500 hover:bg-neutral-50 hover:text-neutral-900"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                  </button>
                </div>
                <select
                  value={selectedMatch}
                  onChange={(e) => setSelectedMatch(e.target.value)}
                  className="h-9 w-full rounded-lg border border-neutral-200 bg-white px-2.5 text-xs text-neutral-900"
                >
                  {matches.length === 0 && <option value="">暂无对局（可先在日志页导入样本）</option>}
                  {matches.map((m) => (
                    <option key={m.match_id} value={m.match_id}>
                      [{m.patch_version}] #{m.match_id.slice(0, 6)} · 第{m.final_placement || '?'}名 ·{' '}
                      {m.n_turns}回合
                    </option>
                  ))}
                </select>

                {turns.length > 0 && (() => {
                  const prevSnap = turnIdx > 0 ? turns[turnIdx - 1] : null
                  const sumBoard = (snap: any) =>
                    (snap?.board || []).reduce(
                      (acc: { atk: number; hp: number }, m: any) => ({
                        atk: acc.atk + Number(m.atk || 0),
                        hp: acc.hp + Number(m.hp || 0),
                      }),
                      { atk: 0, hp: 0 },
                    )
                  const curTot = sumBoard(currentSnap)
                  const prevTot = prevSnap ? sumBoard(prevSnap) : null
                  const dAtk = prevTot ? curTot.atk - prevTot.atk : 0
                  const dHp = prevTot ? curTot.hp - prevTot.hp : 0
                  const fmtDelta = (n: number) => `${n >= 0 ? '+' : ''}${n}`
                  return (
                    <div className="mt-4 border-t border-neutral-100 pt-3.5">
                      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                        <span className="text-neutral-500">回放时间轴</span>
                        <div className="flex items-center gap-1.5 tabular-nums">
                          {prevTot && (
                            <span
                              className={[
                                'rounded border px-1.5 py-0.5 font-mono text-[10px] font-medium',
                                dAtk + dHp > 0
                                  ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                                  : dAtk + dHp < 0
                                    ? 'border-rose-200 bg-rose-50 text-rose-700'
                                    : 'border-neutral-200 bg-neutral-50 text-neutral-500',
                              ].join(' ')}
                              title="相较上一回合场面总攻血变化"
                            >
                              {fmtDelta(dAtk)}/{fmtDelta(dHp)}
                            </span>
                          )}
                          <span className="font-semibold text-neutral-900">
                            T{currentSnap?.turn} · {currentSnap?.phase}
                          </span>
                        </div>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={Math.max(0, turns.length - 1)}
                        value={turnIdx}
                        onChange={(e) => setTurnIdx(Number(e.target.value))}
                        className="w-full accent-neutral-900"
                      />
                    </div>
                  )
                })()}
              </div>

              {/* 8-Player Lobby Sidebar */}
              <div className="rounded-xl border border-neutral-200 bg-white p-4">
                <h2 className="mb-3 flex items-center gap-1.5 text-sm font-semibold text-neutral-900">
                  <Shield className="h-4 w-4 text-neutral-500" />
                  大厅玩家状态
                </h2>
                <div className="space-y-2">
                  {currentSnap && (
                    <div className="flex items-center justify-between gap-2 rounded-lg border border-neutral-900/15 bg-neutral-50 px-3 py-2.5 text-xs">
                      <div className="min-w-0">
                        <div className="truncate font-semibold text-neutral-900">
                          我方（{cardNameZh(currentSnap.hero_card_id, currentSnap.hero_name_zh)}）
                        </div>
                        <div className="mt-0.5 text-[11px] text-neutral-500 tabular-nums">
                          {currentSnap.tier}本 · {currentSnap.gold}金币
                        </div>
                        <ChronumBadge chronum={currentSnap.chronum} inTimewarp={currentSnap.in_timewarp} />
                      </div>
                      <div className="shrink-0 font-mono text-xs font-semibold tabular-nums">
                        <span className="text-neutral-900">{currentSnap.health}</span>
                        {currentSnap.armor > 0 && (
                          <span className="ml-1 text-neutral-500">+{currentSnap.armor}</span>
                        )}
                      </div>
                    </div>
                  )}
                  {(currentSnap?.opponents || []).map((o: any) => {
                    const isNext = o.player_id === currentSnap?.next_opponent_id
                    return (
                      <div
                        key={o.player_id}
                        className={[
                          'flex items-center justify-between gap-2 rounded-lg border px-3 py-2 text-xs',
                          isNext
                            ? 'border-rose-200 bg-rose-50/60'
                            : 'border-neutral-200/80 bg-white',
                        ].join(' ')}
                      >
                        <div className="min-w-0">
                          <div className="truncate font-medium text-neutral-800">
                            {o.hero_card_id ? cardNameZh(o.hero_card_id, o.hero_name_zh) : `对手 #${o.player_id}`}
                            {isNext && <span className="ml-1.5 text-[11px] font-semibold text-rose-600">下轮交战</span>}
                          </div>
                          <div className="mt-0.5 text-[11px] text-neutral-500 tabular-nums">
                            {o.tier}本 · 随从 {o.board?.length || 0} 个
                          </div>
                        </div>
                        <div className="shrink-0 font-mono font-semibold tabular-nums">
                          <span className="text-neutral-800">{o.health}</span>
                          {o.armor > 0 && <span className="ml-1 text-neutral-400">+{o.armor}</span>}
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
            </section>

            {/* Center: Boards & Shop */}
            <section className="space-y-5 lg:col-span-6">
              {/* Next Opponent Last Seen Board */}
              <div className="rounded-xl border border-neutral-200 bg-white p-4">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-neutral-900">下轮对手已知阵容</h3>
                  <span className="text-xs text-neutral-500">来自 Power.log 交战记录</span>
                </div>
                <div className="flex flex-wrap gap-2.5">
                  {(() => {
                    const nextOpp =
                      (currentSnap?.opponents || []).find(
                        (o: any) => o.player_id === currentSnap?.next_opponent_id,
                      ) || currentSnap?.opponents?.[0]
                    const oppBoard = nextOpp?.board || []
                    if (oppBoard.length === 0) {
                      return <div className="py-5 text-xs text-neutral-400">尚未记录该对手场面</div>
                    }
                    return oppBoard.map((m: any) => (
                      <CardTile
                        key={m.entity_id}
                        cardId={m.card_id}
                        nameZh={cardNameZh(m.card_id, m.name_zh)}
                        name={catalogNames[m.card_id]?.name}
                        atk={m.atk}
                        hp={m.hp}
                        tier={m.tier}
                        golden={m.golden}
                        keywords={m.keywords}
                        compact
                      />
                    ))
                  })()}
                </div>
              </div>

              {/* My Board */}
              <div className="rounded-xl border border-neutral-200 bg-white p-4">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-neutral-900">我方当前战团（从左至右）</h3>
                  <button
                    onClick={() => runSnapshotAnalysis(currentSnap)}
                    disabled={analyzing || !currentSnap}
                    className="h-8 shrink-0 whitespace-nowrap rounded-lg bg-neutral-900 px-3.5 text-xs font-medium text-white transition-colors hover:bg-neutral-800 disabled:opacity-40"
                  >
                    {analyzing ? '推演中...' : '重新测算胜率与站位'}
                  </button>
                </div>
                <div className="flex flex-wrap gap-2.5">
                  {liveBoard.length === 0 ? (
                    <div className="py-5 text-xs text-neutral-400">当前战团为空</div>
                  ) : (
                    liveBoard.map((m: any, idx: number) => {
                      const cardId = m.card_id || m.id
                      const card = analyzedBoard?.[idx]
                      const metadata = card?.id === cardId ? card : m
                      return (
                        <CardTile
                          key={m.eid || m.entity_id || idx}
                          cardId={cardId}
                          nameZh={cardNameZh(cardId, metadata.name_zh)}
                          name={metadata.name || catalogNames[cardId]?.name}
                          atk={m.atk}
                          hp={m.hp}
                          tier={m.tier}
                          golden={m.golden}
                          keywords={m.keywords}
                        />
                      )
                    })
                  )}
                </div>
              </div>

              {/* Shop & Hand */}
              <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
                <div className="rounded-xl border border-neutral-200 bg-white p-4">
                  <h3 className="mb-3 text-sm font-semibold text-neutral-900">酒馆刷牌</h3>
                  <div className="flex flex-wrap gap-2.5">
                    {(currentSnap?.shop || []).length === 0 ? (
                      <span className="py-3 text-xs text-neutral-400">本回合未记录酒馆槽位</span>
                    ) : (
                      currentSnap.shop.map((m: any) => (
                        <CardTile
                          key={m.entity_id}
                          cardId={m.card_id}
                          nameZh={cardNameZh(m.card_id, m.name_zh)}
                          name={catalogNames[m.card_id]?.name}
                          atk={m.atk}
                          hp={m.hp}
                          tier={m.tier}
                          keywords={m.keywords}
                          compact
                        />
                      ))
                    )}
                  </div>
                </div>
                <div className="rounded-xl border border-neutral-200 bg-white p-4">
                  <h3 className="mb-3 text-sm font-semibold text-neutral-900">我方手牌</h3>
                  <div className="flex flex-wrap gap-2.5">
                    {(currentSnap?.hand || []).length === 0 ? (
                      <span className="py-3 text-xs text-neutral-400">当前手牌为空</span>
                    ) : (
                      currentSnap.hand.map((m: any) => (
                        <CardTile
                          key={m.entity_id}
                          cardId={m.card_id}
                          nameZh={cardNameZh(m.card_id, m.name_zh)}
                          name={catalogNames[m.card_id]?.name}
                          atk={m.atk}
                          hp={m.hp}
                          tier={m.tier}
                          keywords={m.keywords}
                          compact
                        />
                      ))
                    )}
                  </div>
                </div>
              </div>
            </section>

            {/* Right: Live Coach HUD */}
            <section className="space-y-5 lg:col-span-3">
              <div className="space-y-4 rounded-xl border border-neutral-200 bg-white p-4">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="flex items-center gap-1.5 text-sm font-semibold text-neutral-900">
                    <Trophy className="h-4 w-4 text-neutral-500" />
                    实时教练分析
                  </h2>
                  <span className="shrink-0 font-mono text-[11px] text-neutral-500 tabular-nums">
                    {liveAnalysis?.advice.elapsed_ms ?? '--'} ms
                  </span>
                </div>

                {liveAnalysis?.advice.combat_odds && <OddsBar odds={liveAnalysis.advice.combat_odds} />}

                {liveAnalysis?.advice.expected_placement != null && (
                  <div className="grid grid-cols-3 gap-2 rounded-lg border border-neutral-200 bg-neutral-50 p-2.5 text-center text-xs tabular-nums">
                    <div>
                      <div className="text-[11px] text-neutral-500">预期排名</div>
                      <div className="mt-0.5 font-mono font-semibold text-neutral-900">
                        #{liveAnalysis.advice.expected_placement}
                      </div>
                    </div>
                    <div>
                      <div className="text-[11px] text-neutral-500">吃鸡率</div>
                      <div className="mt-0.5 font-mono font-semibold text-emerald-700">
                        {pct(liveAnalysis.advice.first_prob)}
                      </div>
                    </div>
                    <div>
                      <div className="text-[11px] text-neutral-500">前四率</div>
                      <div className="mt-0.5 font-mono font-semibold text-neutral-900">
                        {pct(liveAnalysis.advice.top4_prob)}
                      </div>
                    </div>
                  </div>
                )}

                {/* Optimal Positioning */}
                {liveAnalysis?.positioning && (
                  <div
                    className={`rounded-xl border p-3 text-xs ${
                      liveAnalysis.positioning.improved
                        ? 'border-emerald-200 bg-emerald-50/70'
                        : 'border-neutral-200 bg-neutral-50/80'
                    }`}
                  >
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-1 font-medium">
                      <span
                        className={
                          liveAnalysis.positioning.improved ? 'text-emerald-800' : 'text-neutral-700'
                        }
                      >
                        {positioningHeading(liveAnalysis.positioning)}
                      </span>
                      <span className="font-mono text-[10px] text-neutral-500 tabular-nums">
                        {liveAnalysis.positioning.evaluated} 组排列
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {liveAnalysis.positioning.best_order.map((m, i) => (
                        <span
                          key={m.eid}
                          className="rounded-md border border-neutral-200 bg-white px-2 py-0.5 text-[11px] text-neutral-700 tabular-nums"
                        >
                          {i + 1}. {m.name_zh}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                {/* Top-K Recommendations */}
                <div>
                  <div className="mb-2 text-xs font-medium text-neutral-500">Top-5 推荐操作</div>
                  <div className="space-y-1.5">
                    {(liveAnalysis?.advice.recommendations || []).map((r, i) => (
                      <div
                        key={r.action}
                        className="flex items-center justify-between gap-2 rounded-lg border border-neutral-200 bg-neutral-50/60 px-3 py-2 text-xs"
                      >
                        <div className="min-w-0 truncate font-medium text-neutral-900">
                          <span className="mr-1.5 font-mono text-neutral-400 tabular-nums">#{i + 1}</span>
                          {r.label_zh}
                        </div>
                        <span className="shrink-0 font-mono text-[11px] font-semibold text-neutral-700 tabular-nums">
                          {r.prob != null
                            ? pct(r.prob)
                            : `${(r.delta_win || 0) >= 0 ? '+' : ''}${((r.delta_win || 0) * 100).toFixed(1)}%`}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </section>
          </div>
        )}

        {/* ==================== TAB 2: SANDBOX & TAVERNBENCH QUIZ ==================== */}
        {tab === 'sandbox' && (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            {/* Left: TavernBench Quiz Picker */}
            <section className="rounded-xl border border-neutral-200 bg-white p-4 lg:col-span-3">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold text-neutral-900">TavernBench 题库</h2>
                <button
                  onClick={() => {
                    setActiveQuiz(null)
                    startSandbox()
                  }}
                  className="h-7 shrink-0 whitespace-nowrap rounded-lg border border-neutral-200 bg-white px-2.5 text-[11px] font-medium text-neutral-700 hover:bg-neutral-50"
                >
                  随机新开
                </button>
              </div>
              <div className="max-h-[580px] space-y-1.5 overflow-y-auto pr-1">
                {quizTasks.map((t) => (
                  <button
                    key={t.id}
                    onClick={() => {
                      setActiveQuiz(t)
                      startSandbox(1, t.state_json)
                    }}
                    className={[
                      'w-full rounded-lg border px-3 py-2 text-left text-xs transition-colors',
                      activeQuiz?.id === t.id
                        ? 'border-neutral-900 bg-neutral-900 text-white'
                        : 'border-neutral-200 bg-white text-neutral-800 hover:border-neutral-300 hover:bg-neutral-50',
                    ].join(' ')}
                  >
                    <div className="flex items-center justify-between gap-2 font-medium">
                      <span className="truncate">{t.id}</span>
                      <span
                        className={[
                          'shrink-0 rounded px-1.5 py-0.5 text-[10px]',
                          activeQuiz?.id === t.id
                            ? 'bg-white/15 text-neutral-100'
                            : 'bg-neutral-100 text-neutral-600',
                        ].join(' ')}
                      >
                        {t.category}
                      </span>
                    </div>
                    <div
                      className={`mt-0.5 text-[11px] ${
                        activeQuiz?.id === t.id ? 'text-neutral-300' : 'text-neutral-500'
                      }`}
                    >
                      场景 {t.scenario}
                    </div>
                  </button>
                ))}
              </div>
            </section>

            {/* Center: Interactive Sandbox Board */}
            <section className="space-y-5 lg:col-span-6">
              {sandboxView && (
                <div className="space-y-5 rounded-xl border border-neutral-200 bg-white p-5">
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-neutral-100 pb-3.5">
                    <div className="flex flex-wrap items-center gap-3 text-xs tabular-nums">
                      <span className="rounded-md bg-neutral-100 px-2.5 py-1 font-semibold text-neutral-900">
                        Turn {sandboxView.turn}
                      </span>
                      <span className="font-medium text-neutral-700">金币 {sandboxView.me.gold}</span>
                      <ChronumBadge chronum={sandboxChronum} inTimewarp={sandboxTimewarp} />
                      <span className="text-neutral-600">酒馆 {sandboxView.me.tier} 本</span>
                      <span className="text-neutral-600">
                        生命 {sandboxView.me.health}
                        {sandboxView.me.armor > 0 ? `+${sandboxView.me.armor}` : ''}
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-2">
                      <button
                        onClick={() => autoplaySandbox('turn')}
                        disabled={autoplaying}
                        className="h-8 shrink-0 whitespace-nowrap rounded-lg border border-blue-200 bg-blue-50 px-3 text-xs font-medium text-blue-800 hover:bg-blue-100 disabled:opacity-40"
                      >
                        {autoplaying ? '推演中...' : 'AI 代打本回合'}
                      </button>
                      <button
                        onClick={() => autoplaySandbox('match')}
                        disabled={autoplaying}
                        className="h-8 shrink-0 whitespace-nowrap rounded-lg border border-neutral-200 bg-white px-3 text-xs font-medium text-neutral-800 hover:bg-neutral-50 disabled:opacity-40"
                      >
                        AI 托管整局
                      </button>
                      <button
                        onClick={async () => {
                          if (!sandboxSid) return
                          try {
                            const res = await api.sandboxOptimizePos(sandboxSid, 256)
                            setSandboxPos(res)
                          } catch (err: any) {
                            notify(`站位测算失败: ${err.message}`)
                          }
                        }}
                        className="h-8 shrink-0 whitespace-nowrap rounded-lg border border-neutral-200 bg-white px-3 text-xs font-medium text-neutral-800 hover:bg-neutral-50"
                      >
                        搜索最优站位
                      </button>
                      <button
                        onClick={() => stepSandbox(0)}
                        className="h-8 shrink-0 whitespace-nowrap rounded-lg bg-neutral-900 px-3.5 text-xs font-medium text-white hover:bg-neutral-800"
                      >
                        结束回合
                      </button>
                    </div>
                  </div>

                  {/* Tavern Shop */}
                  <div>
                    <div className="mb-2.5 text-xs font-medium text-neutral-500">
                      酒馆商店（点击随从购买）
                    </div>
                    <div className="flex flex-wrap gap-2.5">
                      {(sandboxView.me.shop || []).map((c: any, idx: number) => (
                        <CardTile
                          key={c.sid || idx}
                          cardId={c.id}
                          nameZh={c.name_zh}
                          name={c.name}
                          atk={c.atk}
                          hp={c.hp}
                          tier={c.tier}
                          cost={c.price}
                          keywords={c.keywords}
                          compact
                          onClick={() => stepSandbox(8 + idx)}
                        />
                      ))}
                    </div>
                  </div>

                  {/* My Board */}
                  <div>
                    <div className="mb-2.5 text-xs font-medium text-neutral-900">
                      我方场面（点击随从出售）
                    </div>
                    <div className="flex flex-wrap gap-2.5">
                      {(sandboxView.me.board || []).length === 0 ? (
                        <span className="py-3 text-xs text-neutral-400">场面上暂无随从</span>
                      ) : (
                        sandboxView.me.board.map((m: any, idx: number) => (
                          <CardTile
                            key={m.eid || idx}
                            cardId={m.id}
                            nameZh={m.name_zh}
                            name={m.name}
                            atk={m.atk}
                            hp={m.hp}
                            tier={m.tier}
                            golden={m.golden}
                            keywords={m.keywords}
                            onClick={() => stepSandbox(16 + idx)}
                          />
                        ))
                      )}
                    </div>
                  </div>

                  {/* Hand */}
                  <div>
                    <div className="mb-2.5 text-xs font-medium text-neutral-500">
                      手牌（点击打出至最右侧）
                    </div>
                    <div className="flex flex-wrap gap-2.5">
                      {(sandboxView.me.hand || []).length === 0 ? (
                        <span className="py-3 text-xs text-neutral-400">手牌为空</span>
                      ) : (
                        sandboxView.me.hand.map((h: any, idx: number) => (
                          <CardTile
                            key={h.hid || idx}
                            cardId={h.id}
                            nameZh={h.name_zh}
                            name={h.name}
                            atk={h.atk}
                            hp={h.hp}
                            tier={h.tier}
                            keywords={h.keywords}
                            compact
                            onClick={() =>
                              stepSandbox(46 + idx * 8 + (sandboxView.me.board?.length || 0))
                            }
                          />
                        ))
                      )}
                    </div>
                  </div>
                </div>
              )}
            </section>

            {/* Right: Sandbox Advisor */}
            <section className="space-y-5 lg:col-span-3">
              <div className="space-y-4 rounded-xl border border-neutral-200 bg-white p-4">
                <h2 className="text-sm font-semibold text-neutral-900">沙盒实时建议</h2>
                {sandboxAdvice?.combat_odds && <OddsBar odds={sandboxAdvice.combat_odds} />}
                {sandboxPos && (
                  <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3 text-xs">
                    <div className="font-semibold text-emerald-800 tabular-nums">
                      最优站位胜率 {pct(sandboxPos.best_odds.win)} (Δ
                      {(sandboxPos.delta_win * 100).toFixed(1)}%)
                    </div>
                    <div className="mt-1.5 flex flex-wrap gap-1.5">
                      {sandboxPos.best_order.map((m, i) => (
                        <span
                          key={m.eid}
                          className="rounded-md border border-neutral-200 bg-white px-1.5 py-0.5 text-[11px] text-neutral-700 tabular-nums"
                        >
                          {i + 1}. {m.name_zh}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
                <div className="space-y-1.5">
                  <div className="text-xs font-medium text-neutral-500">点击即执行推荐动作</div>
                  {(sandboxAdvice?.recommendations || []).map((r, i) => (
                    <button
                      key={r.action}
                      onClick={() => stepSandbox(r.action)}
                      className="flex w-full items-center justify-between gap-2 rounded-lg border border-neutral-200 bg-white px-3 py-2 text-left text-xs transition-colors hover:border-neutral-400 hover:bg-neutral-50"
                    >
                      <span className="min-w-0 truncate font-medium text-neutral-900">
                        <span className="mr-1.5 font-mono text-neutral-400 tabular-nums">#{i + 1}</span>
                        {r.label_zh}
                      </span>
                      <span className="shrink-0 font-mono text-[11px] font-semibold text-neutral-700 tabular-nums">
                        {r.prob != null
                          ? pct(r.prob)
                          : `${(r.delta_win || 0) >= 0 ? '+' : ''}${((r.delta_win || 0) * 100).toFixed(1)}%`}
                      </span>
                    </button>
                  ))}
                </div>
                {sandboxTrace.length > 0 && (
                  <div className="rounded-xl border border-blue-200/80 bg-blue-50/50 p-3 text-xs">
                    <div className="mb-1.5 font-semibold text-blue-900">
                      AI 最近托管动作记录（{sandboxTrace.length} 步）
                    </div>
                    <div className="max-h-40 space-y-1 overflow-y-auto pr-1 text-[11px] text-neutral-700">
                      {sandboxTrace.slice(-18).map((st, idx) => (
                        <div key={idx} className="truncate">
                          <span className="mr-1 font-mono text-neutral-400">T{st.turn}</span>
                          {st.label_zh}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
                {activeQuiz?.label_summary?.answer && (
                  <div className="rounded-xl border border-neutral-200 bg-neutral-50 p-3 text-xs">
                    <div className="font-semibold text-neutral-800">TavernBench 标准答案参考</div>
                    <pre className="mt-1.5 overflow-x-auto font-mono text-[11px] text-neutral-600">
                      {JSON.stringify(activeQuiz.label_summary.answer, null, 2)}
                    </pre>
                  </div>
                )}
              </div>
            </section>
          </div>
        )}

        {/* ==================== TAB 3: POWER.LOG & OPPONENT LIBRARY ==================== */}
        {tab === 'data' && (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            <section className="space-y-5 lg:col-span-5">
              <div className="space-y-4 rounded-xl border border-neutral-200 bg-white p-5">
                <h2 className="flex items-center gap-2 text-sm font-semibold text-neutral-900">
                  <Activity className="h-4 w-4 text-neutral-500" />
                  本地 Power.log 监听（只读）
                </h2>
                <p className="text-xs leading-relaxed text-neutral-600">
                  开启炉石官方 log.config 后，软件只读本地文本日志，自动同步对局并按补丁版本沉淀对手阵容库。
                </p>
                <div className="space-y-3">
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-neutral-700">
                      Power.log 文件路径或 Logs 目录（填 auto 自动追踪最新对局）
                    </label>
                    <input
                      value={watchPath}
                      onChange={(e) => setWatchPath(e.target.value)}
                      className="h-9 w-full rounded-lg border border-neutral-200 bg-white px-3 font-mono text-xs text-neutral-900"
                    />
                    {status?.default_log_dirs?.length ? (
                      <button
                        type="button"
                        onClick={() => setWatchPath(status.default_log_dirs[0])}
                        className="mt-1.5 text-[11px] text-blue-700 hover:underline"
                      >
                        使用已探测到的炉石目录：{status.default_log_dirs[0]}
                      </button>
                    ) : null}
                  </div>
                  <div className="flex items-center gap-2.5">
                    <label className="text-xs font-medium text-neutral-700">估算 MMR 分段</label>
                    <input
                      type="number"
                      value={mmrInput}
                      onChange={(e) => setMmrInput(Number(e.target.value))}
                      className="h-8 w-28 rounded-lg border border-neutral-200 bg-white px-2.5 font-mono text-xs text-neutral-900 tabular-nums"
                    />
                  </div>
                </div>
                <div className="flex flex-wrap gap-2 pt-1">
                  <button
                    onClick={async () => {
                      try {
                        await api.watchStart(watchPath, status?.engine.game_version || '', mmrInput)
                        notify('已启动 Power.log 实时监听')
                        refreshCore()
                      } catch (e: any) {
                        notify(e.message)
                      }
                    }}
                    className="flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg bg-neutral-900 px-3.5 text-xs font-medium text-white hover:bg-neutral-800"
                  >
                    <Play className="h-3.5 w-3.5" /> 启动监听
                  </button>
                  <button
                    onClick={async () => {
                      await api.watchStop()
                      notify('已停止日志监听')
                      refreshCore()
                    }}
                    className="flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-neutral-200 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
                  >
                    <Square className="h-3.5 w-3.5" /> 停止
                  </button>
                  <button
                    onClick={async () => {
                      const res = await api.importSampleLog()
                      notify(`已导入内置样本对局 (${res.imported} 局)`)
                      refreshCore()
                    }}
                    className="h-8 shrink-0 whitespace-nowrap rounded-lg border border-neutral-200 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
                  >
                    导入内置样本
                  </button>
                </div>

                <div className="border-t border-neutral-100 pt-4">
                  <label className="flex cursor-pointer items-center justify-center gap-2 rounded-xl border border-dashed border-neutral-300 bg-neutral-50/70 p-4 text-xs font-medium text-neutral-700 transition-colors hover:border-neutral-400 hover:bg-neutral-100/70">
                    <FileUp className="h-4 w-4 text-neutral-500" />
                    <span>点击上传本地 Power.log 离线解析入库</span>
                    <input
                      type="file"
                      accept=".log,.txt"
                      className="hidden"
                      onChange={async (e) => {
                        const f = e.target.files?.[0]
                        if (!f) return
                        try {
                          const res = await api.uploadLog(
                            f,
                            status?.engine.game_version || '',
                            mmrInput,
                          )
                          notify(`成功解析 ${res.imported} 局对局并入库`)
                          refreshCore()
                        } catch (err: any) {
                          notify(`上传解析失败: ${err.message}`)
                        }
                      }}
                    />
                  </label>
                </div>
              </div>
            </section>

            <section className="space-y-5 lg:col-span-7">
              <div className="space-y-5 rounded-xl border border-neutral-200 bg-white p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-neutral-900">对手阵容库（按补丁版本隔离）</h2>
                  <button
                    onClick={async () => {
                      const res = await api.exportOppLibrary()
                      notify(`已导出 ${res.exported_boards} 条对手阵容到 ${res.path}`)
                    }}
                    className="h-8 shrink-0 whitespace-nowrap rounded-lg bg-neutral-900 px-3.5 text-xs font-medium text-white hover:bg-neutral-800"
                  >
                    导出 JSONL
                  </button>
                </div>

                <div className="grid grid-cols-3 gap-3 text-center tabular-nums">
                  <div className="rounded-lg border border-neutral-200 bg-neutral-50/70 p-3">
                    <div className="text-xs text-neutral-500">累计入库对局</div>
                    <div className="mt-1 font-mono text-xl font-semibold text-neutral-900">
                      {oppStats?.total_matches ?? 0}
                    </div>
                  </div>
                  <div className="rounded-lg border border-neutral-200 bg-neutral-50/70 p-3">
                    <div className="text-xs text-neutral-500">对手场面快照</div>
                    <div className="mt-1 font-mono text-xl font-semibold text-neutral-900">
                      {oppStats?.total_opponent_boards ?? 0}
                    </div>
                  </div>
                  <div className="rounded-lg border border-neutral-200 bg-neutral-50/70 p-3">
                    <div className="text-xs text-neutral-500">覆盖补丁数</div>
                    <div className="mt-1 font-mono text-xl font-semibold text-neutral-900">
                      {oppStats?.patches?.length ?? 0}
                    </div>
                  </div>
                </div>

                <div className="space-y-2">
                  <div className="text-xs font-medium text-neutral-500">各回合对手战力分布</div>
                  {(oppStats?.by_turn || []).length === 0 ? (
                    <div className="py-4 text-xs text-neutral-400">暂无对手场面统计，导入日志后自动生成</div>
                  ) : (
                    (oppStats?.by_turn || []).map((row: any) => (
                      <div
                        key={row.turn}
                        className="flex items-center gap-3 rounded-lg border border-neutral-200/80 bg-neutral-50/50 px-3 py-2 text-xs tabular-nums"
                      >
                        <span className="w-14 shrink-0 font-mono font-medium text-neutral-700">
                          Turn {row.turn}
                        </span>
                        <div className="h-2 flex-1 overflow-hidden rounded-full bg-neutral-200/80">
                          <div
                            className="h-full rounded-full bg-neutral-800"
                            style={{ width: `${Math.min(100, (row.avg_stats / 120) * 100)}%` }}
                          />
                        </div>
                        <span className="w-24 shrink-0 text-right font-mono text-neutral-700">
                          均身材 {row.avg_stats}
                        </span>
                        <span className="w-14 shrink-0 text-right font-mono text-neutral-500">
                          {row.count} 条
                        </span>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </section>
          </div>
        )}

        {/* ==================== TAB 4: 18M TRAINING WORKBENCH ==================== */}
        {tab === 'train' && (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            {/* Left: Engine Gate G2 & Presets */}
            <section className="space-y-5 lg:col-span-5">
              <div className="space-y-4 rounded-xl border border-neutral-200 bg-white p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="flex items-center gap-2 text-sm font-semibold text-neutral-900">
                    <Layers className="h-4 w-4 text-neutral-500" />
                    版本门控与算力预设
                  </h2>
                  <button
                    onClick={async () => {
                      const res = await api.prepareCards()
                      notify(`卡牌特征缓存已刷新 (${res.n_cards} 卡, ${res.game_version})`)
                      refreshCore()
                    }}
                    className="h-8 shrink-0 whitespace-nowrap rounded-lg border border-neutral-200 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
                  >
                    刷新卡表缓存
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-3 rounded-lg border border-neutral-200 bg-neutral-50/70 p-3.5 text-xs">
                  <div className="min-w-0">
                    <div className="text-neutral-500">模拟器补丁</div>
                    <div className="mt-0.5 truncate font-mono font-semibold text-neutral-900">
                      {status?.engine.game_version}
                    </div>
                  </div>
                  <div className="min-w-0">
                    <div className="text-neutral-500">Gate G2 Hash</div>
                    <div className="mt-0.5 truncate font-mono font-semibold text-neutral-900">
                      {status?.engine.source_hash}
                    </div>
                  </div>
                  <div className="min-w-0">
                    <div className="text-neutral-500">计算设备</div>
                    <div className="mt-0.5 truncate font-mono text-neutral-800">
                      {status?.cuda_available ? status.cuda_name : 'CPU (冒烟/ONNX)'}
                    </div>
                  </div>
                  <div className="min-w-0">
                    <div className="text-neutral-500">卡表缓存状态</div>
                    <div
                      className={`mt-0.5 font-medium ${
                        status?.card_cache_ready ? 'text-emerald-700' : 'text-amber-700'
                      }`}
                    >
                      {status?.card_cache_ready ? '已对齐当前补丁' : '待生成'}
                    </div>
                  </div>
                </div>

                <div className="space-y-2">
                  <div className="text-xs font-medium text-neutral-500">训练预设（8 席位 PFSP 自模拟）</div>
                  {Object.entries(presets).map(([key, p]: [string, any]) => (
                    <button
                      key={key}
                      onClick={() => {
                        setSelectedPreset(key)
                        setTrainIters(key === 'smoke' ? 3 : p.ppo.total_iterations)
                      }}
                      className={[
                        'w-full rounded-lg border p-3 text-left text-xs transition-colors',
                        selectedPreset === key
                          ? 'border-neutral-900 bg-neutral-50'
                          : 'border-neutral-200 bg-white hover:border-neutral-300',
                      ].join(' ')}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 font-semibold">
                        <span className="text-neutral-900">{key}</span>
                        <span className="font-mono text-[11px] font-medium text-neutral-600 tabular-nums">
                          d={p.model.d_model} · L={p.model.n_layers} · {p.ppo.n_games}局并发
                        </span>
                      </div>
                      <p className="mt-1 text-[11px] leading-relaxed text-neutral-500">{p.notes}</p>
                    </button>
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-2.5 pt-1">
                  <label className="text-xs font-medium text-neutral-700">迭代轮数</label>
                  <input
                    type="number"
                    min={1}
                    max={2000}
                    value={trainIters}
                    onChange={(e) => setTrainIters(Number(e.target.value))}
                    className="h-8 w-24 rounded-lg border border-neutral-200 bg-white px-2.5 font-mono text-xs text-neutral-900 tabular-nums"
                  />
                  {!trainStatus?.running ? (
                    <button
                      onClick={async () => {
                        try {
                          await api.trainStart(selectedPreset, trainIters)
                          notify(`已启动 ${selectedPreset} 训练 (${trainIters} 轮)`)
                          refreshCore()
                        } catch (e: any) {
                          notify(e.message)
                        }
                      }}
                      className="ml-auto flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg bg-neutral-900 px-3.5 text-xs font-medium text-white hover:bg-neutral-800"
                    >
                      <Play className="h-3.5 w-3.5" /> 启动训练
                    </button>
                  ) : (
                    <button
                      onClick={async () => {
                        await api.trainStop()
                        notify('已发送安全停止信号，当前轮结束后落盘')
                      }}
                      className="ml-auto flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg bg-rose-600 px-3.5 text-xs font-medium text-white hover:bg-rose-700"
                    >
                      <Square className="h-3.5 w-3.5" /> 安全停止
                    </button>
                  )}
                </div>
              </div>
            </section>

            {/* Right: Live Curves & Checkpoint Manager */}
            <section className="space-y-5 lg:col-span-7">
              <div className="space-y-4 rounded-xl border border-neutral-200 bg-white p-5">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-neutral-900">训练监控曲线</h2>
                  <span
                    className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                      trainStatus?.running
                        ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                        : 'border-neutral-200 bg-neutral-50 text-neutral-500'
                    }`}
                  >
                    {trainStatus?.running ? `运行中 (${trainStatus.preset})` : '空闲'}
                  </span>
                </div>
                {trainStatus?.last_error && (
                  <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-700">
                    错误：{trainStatus.last_error}
                  </div>
                )}
                <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                  <MiniLineChart
                    data={trainStatus?.metrics || []}
                    valueKey="vf_loss"
                    label="Value Loss"
                    color="#111827"
                  />
                  <MiniLineChart
                    data={trainStatus?.metrics || []}
                    valueKey="entropy"
                    label="Policy Entropy"
                    color="#2563EB"
                  />
                </div>
              </div>

              {/* Checkpoints & ONNX Export */}
              <div className="space-y-3.5 rounded-xl border border-neutral-200 bg-white p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-neutral-900">
                    模型权重管理（挂载教练 / 导出 ONNX / TavernBench 评测）
                  </h2>
                  <div className="flex shrink-0 items-center gap-2">
                    <button
                      disabled={evaluatingBench}
                      onClick={async () => {
                        setEvaluatingBench(true)
                        try {
                          const res = await api.evalBench(null, 16, 64)
                          setBenchEval(res)
                          notify(`引擎基线 TavernBench 评测完成 (${(res.overall_accuracy * 100).toFixed(1)}%)`)
                        } catch (e: any) {
                          notify(e.message)
                        } finally {
                          setEvaluatingBench(false)
                        }
                      }}
                      className="h-8 whitespace-nowrap rounded-lg border border-neutral-200 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50 disabled:opacity-40"
                    >
                      {evaluatingBench ? '评测中...' : '评测引擎基线'}
                    </button>
                    {status?.advisor_mode === 'rl_hybrid' && (
                      <button
                        onClick={async () => {
                          await api.unloadCoachModel()
                          notify('已切回引擎算力模式')
                          refreshCore()
                        }}
                        className="h-8 whitespace-nowrap rounded-lg border border-neutral-200 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
                      >
                        卸载当前模型
                      </button>
                    )}
                  </div>
                </div>

                {checkpoints.length === 0 ? (
                  <div className="rounded-xl border border-neutral-200 bg-neutral-50/70 p-6 text-center text-xs text-neutral-500">
                    暂无本地 Checkpoint。可先选 <code className="rounded bg-neutral-200/70 px-1 py-0.5 text-neutral-800">smoke</code> 跑 3 轮冒烟验证，或等新版本后在 Colab L4 训练。
                  </div>
                ) : (
                  <div className="space-y-2">
                    {checkpoints.map((ck) => {
                      const isOnnx = ck.format === 'onnx' || String(ck.path).endsWith('.onnx')
                      return (
                        <div
                          key={ck.path}
                          className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-neutral-200 bg-neutral-50/50 px-3.5 py-2.5 text-xs"
                        >
                          <div className="min-w-0">
                            <div className="flex items-center gap-2">
                              <span className="shrink-0 rounded border border-neutral-200 bg-white px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase text-neutral-700">
                                {isOnnx ? 'ONNX' : 'PT'}
                              </span>
                              <span className="truncate font-mono font-medium text-neutral-900">
                                {ck.rel_path}
                              </span>
                            </div>
                            <div className="mt-0.5 text-[11px] text-neutral-500 tabular-nums">
                              {ck.size_mb} MB{isOnnx ? ' · 0 显存 CPU 推理' : ''}
                            </div>
                          </div>
                          <div className="flex shrink-0 flex-wrap gap-2">
                            <button
                              onClick={async () => {
                                try {
                                  await api.loadCoachModel(ck.path)
                                  notify(`已热加载到实时教练: ${ck.rel_path}`)
                                  refreshCore()
                                } catch (e: any) {
                                  notify(e.message)
                                }
                              }}
                              className="h-8 whitespace-nowrap rounded-lg bg-neutral-900 px-3 text-xs font-medium text-white hover:bg-neutral-800"
                            >
                              {isOnnx ? '挂载 ONNX' : '挂载模型'}
                            </button>
                            <button
                              disabled={evaluatingBench}
                              onClick={async () => {
                                setEvaluatingBench(true)
                                try {
                                  const res = await api.evalBench(ck.path, 24, 64)
                                  setBenchEval(res)
                                  notify(`TavernBench 评测完成: ${(res.overall_accuracy * 100).toFixed(1)}%`)
                                } catch (e: any) {
                                  notify(e.message)
                                } finally {
                                  setEvaluatingBench(false)
                                }
                              }}
                              className="h-8 whitespace-nowrap rounded-lg border border-neutral-200 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50 disabled:opacity-40"
                            >
                              评测
                            </button>
                            {!isOnnx && (
                              <button
                                onClick={async () => {
                                  try {
                                    const res = await api.exportOnnx(ck.path)
                                    notify(`已导出 ONNX (${res.size_mb} MB): ${res.onnx_path}`)
                                    refreshCore()
                                  } catch (e: any) {
                                    notify(e.message)
                                  }
                                }}
                                className="h-8 whitespace-nowrap rounded-lg border border-neutral-200 bg-white px-3 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
                              >
                                导出 ONNX
                              </button>
                            )}
                          </div>
                        </div>
                      )
                    })}
                  </div>
                )}

                {benchEval && (
                  <div className="rounded-xl border border-neutral-200 bg-neutral-50/70 p-4 text-xs">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold text-neutral-900">
                        TavernBench 评测结果（{benchEval.evaluated} 题 · {benchEval.advisor_mode}）
                      </span>
                      <span className="font-mono text-neutral-600 tabular-nums">
                        总准确率 {(benchEval.overall_accuracy * 100).toFixed(1)}% · 中位延迟{' '}
                        {benchEval.median_latency_ms} ms
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 tabular-nums">
                      {Object.entries(benchEval.by_category || {}).map(([cat, st]: [string, any]) => (
                        <div key={cat} className="rounded-lg border border-neutral-200 bg-white p-2.5">
                          <div className="text-[11px] text-neutral-500">{cat}</div>
                          <div className="mt-0.5 font-mono text-sm font-semibold text-neutral-900">
                            {(st.accuracy * 100).toFixed(1)}%
                          </div>
                          <div className="mt-0.5 text-[10px] text-neutral-400">
                            {st.n} 题 · {st.median_latency_ms} ms
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </section>
          </div>
        )}
      </main>
    </div>
  )
}
