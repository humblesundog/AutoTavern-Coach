import React, { useState } from 'react'

interface CardTileProps {
  cardId: string
  nameZh?: string
  name?: string
  atk?: number
  hp?: number
  tier?: number
  cost?: number
  golden?: boolean
  keywords?: string[]
  highlight?: boolean
  compact?: boolean
  onClick?: () => void
}

const KW_LABELS: Record<string, { label: string; color: string }> = {
  TAUNT: { label: '嘲讽', color: 'bg-slate-600/80 text-slate-100' },
  DIVINE_SHIELD: { label: '圣盾', color: 'bg-amber-500/80 text-slate-950' },
  REBORN: { label: '复生', color: 'bg-sky-500/80 text-slate-950' },
  VENOMOUS: { label: '烈毒', color: 'bg-emerald-500/80 text-slate-950' },
  POISONOUS: { label: '剧毒', color: 'bg-emerald-500/80 text-slate-950' },
  WINDFURY: { label: '风怒', color: 'bg-cyan-400/80 text-slate-950' },
  CLEAVE: { label: '狂战', color: 'bg-rose-500/80 text-white' },
  DEATHRATTLE: { label: '亡语', color: 'bg-purple-500/80 text-white' },
  BATTLECRY: { label: '战吼', color: 'bg-indigo-500/80 text-white' },
  MAGNETIC: { label: '磁力', color: 'bg-orange-500/80 text-slate-950' },
}

export const CardTile: React.FC<CardTileProps> = ({
  cardId,
  nameZh,
  name,
  atk,
  hp,
  tier,
  cost,
  golden,
  keywords = [],
  highlight,
  compact,
  onClick,
}) => {
  const [imgErr, setImgErr] = useState(false)
  const displayName = nameZh || name || cardId || '未知卡牌'

  return (
    <div
      onClick={onClick}
      className={[
        'relative flex flex-col justify-between overflow-hidden rounded-xl border transition select-none',
        compact ? 'w-24 h-28 p-1.5' : 'w-32 h-40 p-2',
        golden
          ? 'border-amber-400 bg-gradient-to-b from-amber-950/60 to-slate-900 shadow-[0_0_16px_rgba(245,158,11,0.28)]'
          : 'border-slate-700/80 bg-[#1b2232]',
        highlight ? 'ring-2 ring-emerald-400' : '',
        onClick ? 'cursor-pointer hover:-translate-y-0.5 hover:border-amber-400/80' : '',
      ].join(' ')}
    >
      {/* Background HearthstoneJSON cached art with graceful CSS fallback */}
      {!imgErr && cardId && (
        <img
          src={`/api/art/art/${encodeURIComponent(cardId)}`}
          alt={displayName}
          loading="lazy"
          onError={() => setImgErr(true)}
          className="pointer-events-none absolute inset-0 h-full w-full object-cover opacity-35"
        />
      )}
      <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-slate-950 via-slate-950/55 to-slate-950/20" />

      {/* Header badges */}
      <div className="relative z-10 flex items-center justify-between gap-1">
        {tier !== undefined && tier > 0 && (
          <span className="rounded bg-amber-500/90 px-1.5 py-0.5 text-[10px] font-bold text-slate-950">
            ★{tier}
          </span>
        )}
        {cost !== undefined && cost > 0 && (
          <span className="rounded bg-yellow-400/90 px-1.5 py-0.5 text-[10px] font-bold text-slate-950">
            {cost}金
          </span>
        )}
        {golden && (
          <span className="ml-auto rounded bg-amber-300/20 px-1 text-[10px] font-semibold text-amber-300">
            金
          </span>
        )}
      </div>

      {/* Card Name + Keywords */}
      <div className="relative z-10 my-auto">
        <div
          className={`font-semibold leading-tight text-slate-100 drop-shadow ${
            compact ? 'text-[11px]' : 'text-xs'
          } line-clamp-2`}
          title={`${displayName} (${cardId})`}
        >
          {displayName}
        </div>
        {keywords.length > 0 && (
          <div className="mt-1 flex flex-wrap gap-0.5">
            {keywords.slice(0, 3).map((kw) => {
              const info = KW_LABELS[kw.toUpperCase()]
              return (
                <span
                  key={kw}
                  className={`rounded px-1 py-0.5 text-[9px] font-medium ${
                    info?.color || 'bg-slate-700 text-slate-200'
                  }`}
                >
                  {info?.label || kw}
                </span>
              )
            })}
          </div>
        )}
      </div>

      {/* Stats Footer */}
      {atk !== undefined && hp !== undefined && (
        <div className="relative z-10 flex items-center justify-between text-xs font-bold">
          <span className="rounded-md bg-amber-600/90 px-1.5 py-0.5 text-white shadow">{atk}</span>
          <span className="rounded-md bg-rose-600/90 px-1.5 py-0.5 text-white shadow">{hp}</span>
        </div>
      )}
    </div>
  )
}
