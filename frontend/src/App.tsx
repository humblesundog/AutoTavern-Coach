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

function OddsBar({ odds }: { odds: AdviceResult['combat_odds'] }) {
  const w = Math.max(0, Math.min(100, odds.win * 100))
  const t = Math.max(0, Math.min(100, odds.tie * 100))
  const l = Math.max(0, Math.min(100, odds.loss * 100))
  return (
    <div className="space-y-2">
      <div className="flex justify-between text-xs font-semibold">
        <span className="text-emerald-400">胜 {w.toFixed(1)}%</span>
        <span className="text-slate-400">平 {t.toFixed(1)}%</span>
        <span className="text-rose-400">负 {l.toFixed(1)}%</span>
      </div>
      <div className="flex h-3 w-full overflow-hidden rounded-full bg-slate-800">
        <div className="bg-emerald-500 transition-all" style={{ width: `${w}%` }} />
        <div className="bg-slate-500 transition-all" style={{ width: `${t}%` }} />
        <div className="bg-rose-500 transition-all" style={{ width: `${l}%` }} />
      </div>
      <div className="flex justify-between text-[11px] text-slate-400">
        <span>预计血入: +{odds.avg_dmg_dealt.toFixed(1)}</span>
        <span>预计承伤: -{odds.avg_dmg_taken.toFixed(1)}</span>
        {odds.lethal_risk_est > 0 && (
          <span className="font-bold text-rose-400">致死风险 {pct(odds.lethal_risk_est)}</span>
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
      <div className="flex h-28 items-center justify-center rounded-xl border border-slate-800 bg-slate-950/60 text-xs text-slate-500">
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
    <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
      <div className="mb-1 flex items-center justify-between text-xs">
        <span className="text-slate-400">{label}</span>
        <span className="font-mono font-semibold text-slate-100">{pts[pts.length - 1].toFixed(4)}</span>
      </div>
      <svg viewBox="0 0 300 100" className="h-24 w-full">
        <polyline fill="none" stroke={color} strokeWidth="2.5" points={poly} />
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
    positioning: PositionResult
  } | null>(null)
  const [analyzing, setAnalyzing] = useState(false)

  // Tab 2: Sandbox & TavernBench Quiz
  const [sandboxSid, setSandboxSid] = useState<string>('')
  const [sandboxView, setSandboxView] = useState<any>(null)
  const [sandboxAdvice, setSandboxAdvice] = useState<AdviceResult | null>(null)
  const [sandboxPos, setSandboxPos] = useState<PositionResult | null>(null)
  const [quizTasks, setQuizTasks] = useState<any[]>([])
  const [activeQuiz, setActiveQuiz] = useState<any>(null)

  // Tab 3: Power.log & Opponent Library
  const [oppStats, setOppStats] = useState<any>(null)
  const [watchPath, setWatchPath] = useState('training/data/sample_power.log')
  const [mmrInput, setMmrInput] = useState(8500)

  // Tab 4: Training Workbench
  const [presets, setPresets] = useState<Record<string, any>>({})
  const [selectedPreset, setSelectedPreset] = useState('colab_l4_18m')
  const [trainIters, setTrainIters] = useState(3)
  const [trainStatus, setTrainStatus] = useState<any>(null)
  const [checkpoints, setCheckpoints] = useState<any[]>([])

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
          setTurns((prev) => [...prev.slice(-19), msg.data])
          setTurnIdx((prev) => prev + 1)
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
    } catch (err: any) {
      notify(`操作非法: ${err.message}`)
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
    const odds = liveAnalysis?.advice.combat_odds || sandboxAdvice?.combat_odds
    const recs = liveAnalysis?.advice.recommendations || sandboxAdvice?.recommendations || []
    const pos = liveAnalysis?.positioning || sandboxPos
    const lethalRisk = odds?.lethal_risk_est ?? 0
    return (
      <div className="min-h-screen bg-transparent p-2">
        <div className="mx-auto w-[340px] space-y-2.5 rounded-2xl border border-amber-500/40 bg-[#101520]/85 p-3.5 shadow-2xl backdrop-blur-md">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-1.5 text-xs font-bold text-amber-400">
              <Swords className="h-3.5 w-3.5" />
              AutoTavern 精简浮窗 HUD
            </div>
            <button
              onClick={() => setCompactOverlay(false)}
              className="rounded-md bg-slate-800/90 px-2 py-0.5 text-[11px] text-slate-300 hover:bg-slate-700"
            >
              完整界面
            </button>
          </div>
          {odds && <OddsBar odds={odds} />}
          {odds && lethalRisk > 0 && (
            <div className="flex items-center justify-between rounded-xl border border-rose-500/60 bg-rose-950/60 px-2.5 py-1.5 text-xs font-semibold text-rose-200">
              <span>致死警告 (Lethal Risk)</span>
              <span className="font-mono text-rose-300">
                {(lethalRisk * 100).toFixed(1)}% · 均伤 {odds.avg_dmg_taken.toFixed(1)}
              </span>
            </div>
          )}
          {pos && pos.best_order.length > 0 && (
            <div
              className={
                pos.improved
                  ? 'rounded-xl border border-emerald-500/40 bg-emerald-950/35 p-2.5 text-xs'
                  : 'rounded-xl border border-slate-700/70 bg-slate-900/70 p-2.5 text-xs'
              }
            >
              <div className={pos.improved ? 'font-semibold text-emerald-300' : 'font-semibold text-slate-300'}>
                {pos.improved
                  ? `建议调换站位 (+${(pos.delta_win * 100).toFixed(1)}% 胜率)`
                  : '当前推荐站位顺序'}
              </div>
              <div className="mt-1 flex flex-wrap gap-1 text-[11px] text-slate-200">
                {pos.best_order.map((m, i) => (
                  <span key={m.eid} className="rounded bg-slate-800/90 px-1.5 py-0.5">
                    {i + 1}. {m.name_zh}
                  </span>
                ))}
              </div>
            </div>
          )}
          <div className="space-y-1.5">
            <div className="text-[11px] font-semibold text-slate-400">Top-3 推荐操作</div>
            {recs.slice(0, 3).map((r, i) => (
              <div
                key={r.action}
                className="flex items-center justify-between rounded-lg bg-slate-900/85 px-2.5 py-1.5 text-xs"
              >
                <span className="truncate pr-2 font-medium text-slate-100">
                  #{i + 1} {r.label_zh}
                </span>
                <span className="shrink-0 font-mono text-amber-400">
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
    <div className="min-h-screen bg-[#0c0f16] text-slate-100">
      {/* Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#0e121b]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-amber-500 to-orange-600 font-black text-slate-950 shadow-lg">
              AT
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-wide text-slate-100">
                AutoTavern 酒馆战棋 AI 教练 &amp; 18M 自训工作台
              </h1>
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
                <span>引擎 Patch {status?.engine.game_version || '...'}</span>
                <span>·</span>
                <span className="font-mono">Gate G2: {status?.engine.source_hash?.slice(0, 8) || '...'}</span>
                <span>·</span>
                <span
                  className={
                    status?.advisor_mode === 'rl_hybrid' ? 'text-emerald-400' : 'text-amber-400'
                  }
                >
                  {status?.advisor_mode === 'rl_hybrid'
                    ? 'RL 策略模型已挂载'
                    : '引擎精确算力模式 (无权重即用)'}
                </span>
              </div>
            </div>
          </div>

          <nav className="flex items-center gap-1 rounded-xl bg-slate-900/90 p-1">
            {(
              [
                ['live', '实战 & 复盘教练', Swords],
                ['sandbox', '战术沙盒 & 题库', Sparkles],
                ['data', 'Power.log & 对手库', Database],
                ['train', '18M 训练控制台', Cpu],
              ] as const
            ).map(([key, label, Icon]) => (
              <button
                key={key}
                onClick={() => setTab(key)}
                className={[
                  'flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition',
                  tab === key
                    ? 'bg-amber-500 text-slate-950 shadow'
                    : 'text-slate-300 hover:bg-slate-800 hover:text-white',
                ].join(' ')}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            ))}
          </nav>

          <button
            onClick={() => setCompactOverlay(true)}
            className="flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-1.5 text-xs font-semibold text-amber-300 hover:bg-amber-500/20"
          >
            <Monitor className="h-3.5 w-3.5" />
            精简浮窗模式
          </button>
        </div>
      </header>

      {toast && (
        <div className="fixed bottom-5 right-5 z-50 rounded-xl border border-amber-500/50 bg-slate-900/95 px-4 py-2.5 text-xs font-medium text-amber-200 shadow-2xl">
          {toast}
        </div>
      )}

      <main className="mx-auto max-w-[1440px] p-4">
        {/* ==================== TAB 1: LIVE & REPLAY COACH ==================== */}
        {tab === 'live' && (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* Left: Match & Lobby */}
            <section className="space-y-4 lg:col-span-3">
              <div className="rounded-2xl border border-slate-800 bg-[#141925] p-4">
                <div className="mb-2 flex items-center justify-between">
                  <h2 className="text-xs font-bold uppercase tracking-wider text-slate-400">
                    对局记录 (只读 Power.log)
                  </h2>
                  <button
                    onClick={refreshCore}
                    className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                  </button>
                </div>
                <select
                  value={selectedMatch}
                  onChange={(e) => setSelectedMatch(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-slate-100"
                >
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
                    <div className="mt-3">
                      <div className="mb-1 flex items-center justify-between text-xs text-slate-400">
                        <span>回放时间轴</span>
                        <div className="flex items-center gap-1.5">
                          {prevTot && (
                            <span
                              className={[
                                'rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold',
                                dAtk + dHp > 0
                                  ? 'bg-emerald-500/20 text-emerald-300'
                                  : dAtk + dHp < 0
                                    ? 'bg-rose-500/20 text-rose-300'
                                    : 'bg-slate-800 text-slate-400',
                              ].join(' ')}
                              title="相较上一回合场面总攻血变化"
                            >
                              {fmtDelta(dAtk)}/{fmtDelta(dHp)}
                            </span>
                          )}
                          <span className="font-semibold text-amber-400">
                            Turn {currentSnap?.turn} ({currentSnap?.phase})
                          </span>
                        </div>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={Math.max(0, turns.length - 1)}
                        value={turnIdx}
                        onChange={(e) => setTurnIdx(Number(e.target.value))}
                        className="w-full accent-amber-500"
                      />
                    </div>
                  )
                })()}
              </div>

              {/* 8-Player Lobby Sidebar */}
              <div className="rounded-2xl border border-slate-800 bg-[#141925] p-4">
                <h2 className="mb-3 flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-400">
                  <Shield className="h-3.5 w-3.5 text-amber-400" />
                  大厅玩家状态
                </h2>
                <div className="space-y-2">
                  {currentSnap && (
                    <div className="flex items-center justify-between rounded-xl border border-amber-500/50 bg-amber-500/10 px-3 py-2 text-xs">
                      <div>
                        <div className="font-bold text-amber-300">我方 ({currentSnap.hero_card_id})</div>
                        <div className="text-[11px] text-slate-300">
                          {currentSnap.tier}本 · {currentSnap.gold}金币
                        </div>
                      </div>
                      <div className="text-right font-mono font-bold">
                        <span className="text-rose-400">{currentSnap.health}</span>
                        {currentSnap.armor > 0 && (
                          <span className="ml-1 text-slate-300">+{currentSnap.armor}</span>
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
                          'flex items-center justify-between rounded-xl border px-3 py-2 text-xs',
                          isNext
                            ? 'border-rose-500/60 bg-rose-950/30'
                            : 'border-slate-800 bg-slate-900/60',
                        ].join(' ')}
                      >
                        <div>
                          <div className="font-semibold text-slate-200">
                            对手 #{o.player_id} {isNext && <span className="text-rose-400">(下轮交战)</span>}
                          </div>
                          <div className="text-[11px] text-slate-400">
                            {o.tier}本 · 已记录随从 {o.board?.length || 0} 个
                          </div>
                        </div>
                        <div className="font-mono font-bold">
                          <span className="text-rose-400">{o.health}</span>
                          {o.armor > 0 && <span className="ml-1 text-slate-400">+{o.armor}</span>}
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
            </section>

            {/* Center: Boards & Shop */}
            <section className="space-y-4 lg:col-span-6">
              {/* Next Opponent Last Seen Board */}
              <div className="rounded-2xl border border-slate-800 bg-[#141925] p-4">
                <div className="mb-3 flex items-center justify-between">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-rose-400">
                    下轮对手已知阵容 (模拟对比基准)
                  </h3>
                  <span className="text-[11px] text-slate-400">来自 Power.log 交战记录</span>
                </div>
                <div className="flex flex-wrap gap-2">
                  {(() => {
                    const nextOpp = (currentSnap?.opponents || []).find(
                      (o: any) => o.player_id === currentSnap?.next_opponent_id,
                    ) || currentSnap?.opponents?.[0]
                    const oppBoard = nextOpp?.board || []
                    if (oppBoard.length === 0) {
                      return <div className="py-6 text-xs text-slate-500">尚未记录该对手场面</div>
                    }
                    return oppBoard.map((m: any) => (
                      <CardTile
                        key={m.entity_id}
                        cardId={m.card_id}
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
              <div className="rounded-2xl border border-amber-500/30 bg-[#141925] p-4">
                <div className="mb-3 flex items-center justify-between">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-amber-400">
                    我方当前战团 (从左至右)
                  </h3>
                  <button
                    onClick={() => runSnapshotAnalysis(currentSnap)}
                    disabled={analyzing || !currentSnap}
                    className="rounded-lg bg-amber-500 px-3 py-1 text-xs font-bold text-slate-950 hover:bg-amber-400 disabled:opacity-50"
                  >
                    {analyzing ? '推演中...' : '重新测算胜率与站位'}
                  </button>
                </div>
                <div className="flex flex-wrap gap-2">
                  {(liveAnalysis?.game_view?.me?.board || currentSnap?.board || []).map((m: any, idx: number) => (
                    <CardTile
                      key={m.eid || m.entity_id || idx}
                      cardId={m.id || m.card_id}
                      nameZh={m.name_zh}
                      name={m.name}
                      atk={m.atk}
                      hp={m.hp}
                      tier={m.tier}
                      golden={m.golden}
                      keywords={m.keywords}
                    />
                  ))}
                </div>
              </div>

              {/* Shop & Hand */}
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="rounded-2xl border border-slate-800 bg-[#141925] p-4">
                  <h3 className="mb-2 text-xs font-bold uppercase tracking-wider text-slate-400">
                    酒馆当前刷牌
                  </h3>
                  <div className="flex flex-wrap gap-2">
                    {(currentSnap?.shop || []).length === 0 ? (
                      <span className="text-xs text-slate-500">本回合未记录酒馆槽位</span>
                    ) : (
                      currentSnap.shop.map((m: any) => (
                        <CardTile
                          key={m.entity_id}
                          cardId={m.card_id}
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
                <div className="rounded-2xl border border-slate-800 bg-[#141925] p-4">
                  <h3 className="mb-2 text-xs font-bold uppercase tracking-wider text-slate-400">
                    我方手牌
                  </h3>
                  <div className="flex flex-wrap gap-2">
                    {(currentSnap?.hand || []).length === 0 ? (
                      <span className="text-xs text-slate-500">当前手牌为空</span>
                    ) : (
                      currentSnap.hand.map((m: any) => (
                        <CardTile
                          key={m.entity_id}
                          cardId={m.card_id}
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
            <section className="space-y-4 lg:col-span-3">
              <div className="rounded-2xl border border-slate-800 bg-[#141925] p-4 space-y-4">
                <div className="flex items-center justify-between">
                  <h2 className="flex items-center gap-1.5 text-sm font-bold text-amber-400">
                    <Trophy className="h-4 w-4" />
                    实时教练分析
                  </h2>
                  <span className="font-mono text-[11px] text-slate-400">
                    {liveAnalysis?.advice.elapsed_ms ?? '--'} ms
                  </span>
                </div>

                {liveAnalysis?.advice.combat_odds && <OddsBar odds={liveAnalysis.advice.combat_odds} />}

                {liveAnalysis?.advice.expected_placement != null && (
                  <div className="grid grid-cols-3 gap-2 rounded-xl bg-slate-900/80 p-2.5 text-center text-xs">
                    <div>
                      <div className="text-[10px] text-slate-400">预期排名</div>
                      <div className="font-mono font-bold text-amber-300">
                        #{liveAnalysis.advice.expected_placement}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-slate-400">吃鸡率</div>
                      <div className="font-mono font-bold text-emerald-400">
                        {pct(liveAnalysis.advice.first_prob)}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-slate-400">前四率</div>
                      <div className="font-mono font-bold text-sky-400">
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
                        ? 'border-emerald-500/50 bg-emerald-950/25'
                        : 'border-slate-800 bg-slate-900/60'
                    }`}
                  >
                    <div className="mb-1.5 flex items-center justify-between font-semibold">
                      <span
                        className={
                          liveAnalysis.positioning.improved ? 'text-emerald-300' : 'text-slate-300'
                        }
                      >
                        {liveAnalysis.positioning.improved
                          ? `发现更优站位 (+${(liveAnalysis.positioning.delta_win * 100).toFixed(1)}% 胜率)`
                          : '当前站位已接近局部最优'}
                      </span>
                      <span className="font-mono text-[10px] text-slate-400">
                        {liveAnalysis.positioning.evaluated} 种排列
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-1">
                      {liveAnalysis.positioning.best_order.map((m, i) => (
                        <span
                          key={m.eid}
                          className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-slate-200"
                        >
                          {i + 1}. {m.name_zh}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                {/* Top-K Recommendations */}
                <div>
                  <div className="mb-2 text-xs font-semibold text-slate-400">Top-5 推荐操作</div>
                  <div className="space-y-1.5">
                    {(liveAnalysis?.advice.recommendations || []).map((r, i) => (
                      <div
                        key={r.action}
                        className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/80 px-3 py-2 text-xs"
                      >
                        <div className="font-medium text-slate-100">
                          <span className="mr-1.5 font-mono text-amber-400">#{i + 1}</span>
                          {r.label_zh}
                        </div>
                        <span className="font-mono text-[11px] text-emerald-400">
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
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* Left: TavernBench Quiz Picker */}
            <section className="rounded-2xl border border-slate-800 bg-[#141925] p-4 lg:col-span-3">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="text-xs font-bold uppercase tracking-wider text-amber-400">
                  TavernBench 决策题库
                </h2>
                <button
                  onClick={() => {
                    setActiveQuiz(null)
                    startSandbox()
                  }}
                  className="rounded-lg bg-slate-800 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-700"
                >
                  随机新开一局
                </button>
              </div>
              <div className="max-h-[560px] space-y-1.5 overflow-y-auto pr-1">
                {quizTasks.map((t) => (
                  <button
                    key={t.id}
                    onClick={() => {
                      setActiveQuiz(t)
                      startSandbox(1, t.state_json)
                    }}
                    className={[
                      'w-full rounded-xl border px-3 py-2 text-left text-xs transition',
                      activeQuiz?.id === t.id
                        ? 'border-amber-500 bg-amber-500/15 text-amber-200'
                        : 'border-slate-800 bg-slate-900/70 text-slate-300 hover:border-slate-600',
                    ].join(' ')}
                  >
                    <div className="flex items-center justify-between font-semibold">
                      <span>{t.id}</span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                        {t.category}
                      </span>
                    </div>
                    <div className="mt-0.5 text-[11px] text-slate-400">场景 {t.scenario}</div>
                  </button>
                ))}
              </div>
            </section>

            {/* Center: Interactive Sandbox Board */}
            <section className="space-y-4 lg:col-span-6">
              {sandboxView && (
                <div className="rounded-2xl border border-slate-800 bg-[#141925] p-4 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
                    <div className="flex items-center gap-3 text-xs">
                      <span className="rounded-lg bg-amber-500/20 px-2.5 py-1 font-bold text-amber-300">
                        Turn {sandboxView.turn}
                      </span>
                      <span className="font-semibold text-yellow-300">
                        金币 {sandboxView.me.gold}
                      </span>
                      <span className="text-slate-300">酒馆 {sandboxView.me.tier} 本</span>
                      <span className="text-rose-400">
                        生命 {sandboxView.me.health}+{sandboxView.me.armor}
                      </span>
                    </div>
                    <div className="flex gap-2">
                      <button
                        onClick={async () => {
                          if (!sandboxSid) return
                          const res = await api.sandboxOptimizePos(sandboxSid, 256)
                          setSandboxPos(res)
                        }}
                        className="rounded-lg bg-emerald-600 px-3 py-1 text-xs font-semibold text-white hover:bg-emerald-500"
                      >
                        自动搜索最优站位
                      </button>
                      <button
                        onClick={() => stepSandbox(0)}
                        className="rounded-lg bg-amber-500 px-3 py-1 text-xs font-bold text-slate-950 hover:bg-amber-400"
                      >
                        结束回合
                      </button>
                    </div>
                  </div>

                  {/* Tavern Shop */}
                  <div>
                    <div className="mb-2 text-xs font-semibold text-slate-400">
                      酒馆商店 (点击随从直接购买)
                    </div>
                    <div className="flex flex-wrap gap-2">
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
                    <div className="mb-2 text-xs font-semibold text-amber-400">
                      我方场面 (点击随从出售)
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {(sandboxView.me.board || []).length === 0 ? (
                        <span className="text-xs text-slate-500">场面上暂无随从</span>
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
                    <div className="mb-2 text-xs font-semibold text-sky-400">
                      手牌 (点击打出至最右侧)
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {(sandboxView.me.hand || []).length === 0 ? (
                        <span className="text-xs text-slate-500">手牌为空</span>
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
            <section className="space-y-4 lg:col-span-3">
              <div className="rounded-2xl border border-slate-800 bg-[#141925] p-4 space-y-4">
                <h2 className="text-sm font-bold text-amber-400">沙盒实时建议</h2>
                {sandboxAdvice?.combat_odds && <OddsBar odds={sandboxAdvice.combat_odds} />}
                {sandboxPos && (
                  <div className="rounded-xl border border-emerald-500/40 bg-emerald-950/20 p-3 text-xs">
                    <div className="font-semibold text-emerald-300">
                      最优站位胜率: {pct(sandboxPos.best_odds.win)} (Δ
                      {(sandboxPos.delta_win * 100).toFixed(1)}%)
                    </div>
                    <div className="mt-1 flex flex-wrap gap-1">
                      {sandboxPos.best_order.map((m, i) => (
                        <span key={m.eid} className="rounded bg-slate-800 px-1.5 py-0.5 text-[11px]">
                          {i + 1}. {m.name_zh}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
                <div className="space-y-1.5">
                  <div className="text-xs font-semibold text-slate-400">点击即执行推荐动作</div>
                  {(sandboxAdvice?.recommendations || []).map((r, i) => (
                    <button
                      key={r.action}
                      onClick={() => stepSandbox(r.action)}
                      className="flex w-full items-center justify-between rounded-xl border border-slate-800 bg-slate-900/80 px-3 py-2 text-left text-xs hover:border-amber-500/60"
                    >
                      <span>
                        <span className="mr-1.5 font-mono text-amber-400">#{i + 1}</span>
                        {r.label_zh}
                      </span>
                      <span className="font-mono text-emerald-400">
                        {r.prob != null
                          ? pct(r.prob)
                          : `${(r.delta_win || 0) >= 0 ? '+' : ''}${((r.delta_win || 0) * 100).toFixed(1)}%`}
                      </span>
                    </button>
                  ))}
                </div>
                {activeQuiz?.label_summary?.answer && (
                  <div className="rounded-xl border border-indigo-500/40 bg-indigo-950/20 p-3 text-xs">
                    <div className="font-semibold text-indigo-300">TavernBench 标准答案参考</div>
                    <pre className="mt-1 overflow-x-auto text-[11px] text-slate-300">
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
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            <section className="space-y-4 lg:col-span-5">
              <div className="rounded-2xl border border-slate-800 bg-[#141925] p-5 space-y-4">
                <h2 className="flex items-center gap-2 text-sm font-bold text-amber-400">
                  <Activity className="h-4 w-4" />
                  本地 Power.log 实时监听 (零注入 · 纯只读)
                </h2>
                <p className="text-xs text-slate-400">
                  开启炉石官方 log.config 后，软件只读本地文本日志，自动同步对局并按补丁版本沉淀对手阵容库。
                </p>
                <div className="space-y-2">
                  <label className="block text-xs text-slate-400">Power.log 文件路径</label>
                  <input
                    value={watchPath}
                    onChange={(e) => setWatchPath(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100"
                  />
                  <div className="flex items-center gap-2">
                    <label className="text-xs text-slate-400">估算 MMR 分段:</label>
                    <input
                      type="number"
                      value={mmrInput}
                      onChange={(e) => setMmrInput(Number(e.target.value))}
                      className="w-28 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs"
                    />
                  </div>
                </div>
                <div className="flex flex-wrap gap-2">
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
                    className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-2 text-xs font-bold text-white hover:bg-emerald-500"
                  >
                    <Play className="h-3.5 w-3.5" /> 启动实时监听
                  </button>
                  <button
                    onClick={async () => {
                      await api.watchStop()
                      notify('已停止日志监听')
                      refreshCore()
                    }}
                    className="flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-2 text-xs font-semibold text-slate-200 hover:bg-slate-700"
                  >
                    <Square className="h-3.5 w-3.5" /> 停止
                  </button>
                  <button
                    onClick={async () => {
                      const res = await api.importSampleLog()
                      notify(`已导入内置样本对局 (${res.imported} 局)`)
                      refreshCore()
                    }}
                    className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs font-semibold text-amber-300 hover:bg-amber-500/20"
                  >
                    导入内置样本日志
                  </button>
                </div>

                <div className="border-t border-slate-800 pt-4">
                  <label className="flex cursor-pointer items-center justify-center gap-2 rounded-xl border border-dashed border-slate-700 bg-slate-900/60 p-4 text-xs text-slate-300 hover:border-amber-500/60">
                    <FileUp className="h-4 w-4 text-amber-400" />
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

            <section className="space-y-4 lg:col-span-7">
              <div className="rounded-2xl border border-slate-800 bg-[#141925] p-5 space-y-4">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-bold text-amber-400">
                    按补丁版本隔离的对手阵容库 (Opponent Library)
                  </h2>
                  <button
                    onClick={async () => {
                      const res = await api.exportOppLibrary()
                      notify(`已导出 ${res.exported_boards} 条对手阵容到 ${res.path}`)
                    }}
                    className="rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-bold text-slate-950 hover:bg-amber-400"
                  >
                    导出训练 JSONL
                  </button>
                </div>
                <div className="grid grid-cols-3 gap-3 text-center">
                  <div className="rounded-xl bg-slate-900/80 p-3">
                    <div className="text-xs text-slate-400">累计入库对局</div>
                    <div className="mt-1 font-mono text-xl font-bold text-slate-100">
                      {oppStats?.total_matches ?? 0}
                    </div>
                  </div>
                  <div className="rounded-xl bg-slate-900/80 p-3">
                    <div className="text-xs text-slate-400">对手场面快照</div>
                    <div className="mt-1 font-mono text-xl font-bold text-amber-400">
                      {oppStats?.total_opponent_boards ?? 0}
                    </div>
                  </div>
                  <div className="rounded-xl bg-slate-900/80 p-3">
                    <div className="text-xs text-slate-400">覆盖补丁数</div>
                    <div className="mt-1 font-mono text-xl font-bold text-emerald-400">
                      {oppStats?.patches?.length ?? 0}
                    </div>
                  </div>
                </div>

                {/* Per-turn bar breakdown */}
                <div className="space-y-2">
                  <div className="text-xs font-semibold text-slate-400">各回合对手战力分布</div>
                  {(oppStats?.by_turn || []).map((row: any) => (
                    <div
                      key={row.turn}
                      className="flex items-center gap-3 rounded-lg bg-slate-900/60 px-3 py-2 text-xs"
                    >
                      <span className="w-16 font-mono text-amber-300">Turn {row.turn}</span>
                      <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full bg-gradient-to-r from-amber-500 to-orange-500"
                          style={{ width: `${Math.min(100, (row.avg_stats / 120) * 100)}%` }}
                        />
                      </div>
                      <span className="w-24 text-right font-mono text-slate-300">
                        均身材 {row.avg_stats}
                      </span>
                      <span className="w-16 text-right font-mono text-slate-400">
                        {row.count} 条
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </section>
          </div>
        )}

        {/* ==================== TAB 4: 18M TRAINING WORKBENCH ==================== */}
        {tab === 'train' && (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* Left: Engine Gate G2 & Presets */}
            <section className="space-y-4 lg:col-span-5">
              <div className="rounded-2xl border border-slate-800 bg-[#141925] p-5 space-y-4">
                <div className="flex items-center justify-between">
                  <h2 className="flex items-center gap-2 text-sm font-bold text-amber-400">
                    <Layers className="h-4 w-4" />
                    版本门控 (Gate G2) &amp; 算力预设
                  </h2>
                  <button
                    onClick={async () => {
                      const res = await api.prepareCards()
                      notify(`卡牌特征缓存已刷新 (${res.n_cards} 卡, ${res.game_version})`)
                      refreshCore()
                    }}
                    className="rounded-lg bg-slate-800 px-2.5 py-1 text-xs font-semibold text-slate-200 hover:bg-slate-700"
                  >
                    刷新卡牌特征缓存
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-2 rounded-xl bg-slate-900/80 p-3 text-xs">
                  <div>
                    <div className="text-slate-400">模拟器补丁</div>
                    <div className="font-mono font-bold text-slate-100">
                      {status?.engine.game_version}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-400">Source Hash</div>
                    <div className="font-mono font-bold text-amber-300">
                      {status?.engine.source_hash}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-400">本机计算设备</div>
                    <div className="font-mono text-emerald-400">
                      {status?.cuda_available ? status.cuda_name : 'CPU (冒烟/ONNX 推理)'}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-400">卡表缓存状态</div>
                    <div
                      className={
                        status?.card_cache_ready
                          ? 'font-semibold text-emerald-400'
                          : 'font-semibold text-amber-400'
                      }
                    >
                      {status?.card_cache_ready ? '已对齐当前补丁' : '待生成 (点右上刷新)'}
                    </div>
                  </div>
                </div>

                <div className="space-y-2">
                  <div className="text-xs font-semibold text-slate-400">选择训练预设 (方案 A：8人 PFSP 自模拟)</div>
                  {Object.entries(presets).map(([key, p]: [string, any]) => (
                    <button
                      key={key}
                      onClick={() => {
                        setSelectedPreset(key)
                        setTrainIters(key === 'smoke' ? 3 : p.ppo.total_iterations)
                      }}
                      className={[
                        'w-full rounded-xl border p-3 text-left text-xs transition',
                        selectedPreset === key
                          ? 'border-amber-500 bg-amber-500/10'
                          : 'border-slate-800 bg-slate-900/60 hover:border-slate-700',
                      ].join(' ')}
                    >
                      <div className="flex items-center justify-between font-bold">
                        <span className="text-slate-100">{key}</span>
                        <span className="font-mono text-[11px] text-amber-300">
                          d={p.model.d_model} · L={p.model.n_layers} · {p.ppo.n_games}局并发
                        </span>
                      </div>
                      <p className="mt-1 text-[11px] text-slate-400">{p.notes}</p>
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-2 pt-1">
                  <label className="text-xs text-slate-400">迭代轮数:</label>
                  <input
                    type="number"
                    min={1}
                    max={2000}
                    value={trainIters}
                    onChange={(e) => setTrainIters(Number(e.target.value))}
                    className="w-24 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs"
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
                      className="ml-auto flex items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-2 text-xs font-bold text-slate-950 hover:bg-amber-400"
                    >
                      <Play className="h-3.5 w-3.5" /> 启动训练 / 冒烟验证
                    </button>
                  ) : (
                    <button
                      onClick={async () => {
                        await api.trainStop()
                        notify('已发送安全停止信号，当前轮结束后落盘')
                      }}
                      className="ml-auto flex items-center gap-1.5 rounded-lg bg-rose-600 px-4 py-2 text-xs font-bold text-white hover:bg-rose-500"
                    >
                      <Square className="h-3.5 w-3.5" /> 安全停止
                    </button>
                  )}
                </div>
              </div>
            </section>

            {/* Right: Live Curves & Checkpoint Manager */}
            <section className="space-y-4 lg:col-span-7">
              <div className="rounded-2xl border border-slate-800 bg-[#141925] p-5 space-y-4">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-bold text-amber-400">实时训练监控曲线</h2>
                  <span
                    className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                      trainStatus?.running
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'bg-slate-800 text-slate-400'
                    }`}
                  >
                    {trainStatus?.running ? `运行中 (${trainStatus.preset})` : '空闲'}
                  </span>
                </div>
                {trainStatus?.last_error && (
                  <div className="rounded-xl border border-rose-500/50 bg-rose-950/40 p-3 text-xs text-rose-300">
                    错误: {trainStatus.last_error}
                  </div>
                )}
                <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                  <MiniLineChart
                    data={trainStatus?.metrics || []}
                    valueKey="vf_loss"
                    label="Value Loss"
                    color="#f59e0b"
                  />
                  <MiniLineChart
                    data={trainStatus?.metrics || []}
                    valueKey="entropy"
                    label="Policy Entropy"
                    color="#38bdf8"
                  />
                </div>
              </div>

              {/* Checkpoints & ONNX Export */}
              <div className="rounded-2xl border border-slate-800 bg-[#141925] p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-bold text-amber-400">
                    模型权重管理 (热插拔进教练 / 导出 0 显存 ONNX)
                  </h2>
                  {status?.advisor_mode === 'rl_hybrid' && (
                    <button
                      onClick={async () => {
                        await api.unloadCoachModel()
                        notify('已切回引擎算力模式')
                        refreshCore()
                      }}
                      className="rounded-lg bg-slate-800 px-2.5 py-1 text-xs text-slate-300 hover:bg-slate-700"
                    >
                      卸载当前 RL 模型
                    </button>
                  )}
                </div>

                {checkpoints.length === 0 ? (
                  <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-6 text-center text-xs text-slate-500">
                    暂无本地 Checkpoint。可先选 <code className="text-amber-300">smoke</code> 跑 3 轮冒烟验证生成测试权重，或等新版本后在 Colab L4 训练。
                  </div>
                ) : (
                  <div className="space-y-2">
                    {checkpoints.map((ck) => (
                      <div
                        key={ck.path}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/70 px-3 py-2.5 text-xs"
                      >
                        <div>
                          <div className="font-mono font-semibold text-slate-100">{ck.rel_path}</div>
                          <div className="text-[11px] text-slate-400">{ck.size_mb} MB</div>
                        </div>
                        <div className="flex gap-2">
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
                            className="rounded-lg bg-emerald-600 px-2.5 py-1 font-semibold text-white hover:bg-emerald-500"
                          >
                            挂载为教练模型
                          </button>
                          <button
                            onClick={async () => {
                              try {
                                const res = await api.exportOnnx(ck.path)
                                notify(`已导出 ONNX (${res.size_mb} MB): ${res.onnx_path}`)
                              } catch (e: any) {
                                notify(e.message)
                              }
                            }}
                            className="rounded-lg bg-slate-800 px-2.5 py-1 font-semibold text-amber-300 hover:bg-slate-700"
                          >
                            导出 ONNX
                          </button>
                        </div>
                      </div>
                    ))}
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
