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

const KW_LABELS: Record<string, string> = {
  TAUNT: '嘲讽',
  DIVINE_SHIELD: '圣盾',
  REBORN: '复生',
  VENOMOUS: '烈毒',
  POISONOUS: '剧毒',
  WINDFURY: '风怒',
  MEGA_WINDFURY: '超级风怒',
  CLEAVE: '狂战',
  DEATHRATTLE: '亡语',
  BATTLECRY: '战吼',
  MAGNETIC: '磁力',
  STEALTH: '潜行',
  RESILIENT: '坚韧',
  KEYWORD_RESILIENT: '坚韧',
  MISSION: '使命',
  BACON_MISSION: '使命',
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
      role={onClick ? 'button' : undefined}
      tabIndex={onClick ? 0 : undefined}
      onKeyDown={
        onClick
          ? (e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                onClick()
              }
            }
          : undefined
      }
      className={[
        'group relative flex flex-col overflow-hidden rounded-xl border bg-white transition-colors select-none',
        compact ? 'w-[108px]' : 'w-[132px]',
        golden ? 'border-amber-400/90 bg-amber-50/25' : 'border-neutral-200',
        highlight ? 'ring-2 ring-blue-600 ring-offset-1' : '',
        onClick ? 'cursor-pointer hover:border-neutral-400 hover:bg-neutral-50/60' : '',
      ].join(' ')}
    >
      {/* Top artwork band */}
      <div
        className={[
          'relative w-full overflow-hidden border-b border-neutral-100 bg-neutral-100',
          compact ? 'h-12' : 'h-16',
        ].join(' ')}
      >
        {!imgErr && cardId ? (
          <img
            src={`/api/art/art/${encodeURIComponent(cardId)}`}
            alt={displayName}
            loading="lazy"
            onError={() => setImgErr(true)}
            className="h-full w-full object-cover object-center"
          />
        ) : (
          <div className="flex h-full w-full items-center justify-center text-[10px] font-medium text-neutral-400">
            {cardId ? cardId.slice(0, 10) : '无卡图'}
          </div>
        )}

        {/* Corner meta badges on image band — kept compact & non-overlapping */}
        {tier !== undefined && tier > 0 && (
          <span className="absolute left-1.5 top-1.5 rounded bg-white/95 px-1.5 py-0.5 text-[10px] font-semibold leading-none text-neutral-900 shadow-sm tabular-nums">
            {tier}本
          </span>
        )}
        {cost !== undefined && cost > 0 && (
          <span className="absolute right-1.5 top-1.5 rounded bg-neutral-900/90 px-1.5 py-0.5 text-[10px] font-semibold leading-none text-white tabular-nums">
            {cost}金
          </span>
        )}
        {golden && (
          <span className="absolute bottom-1 right-1.5 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold leading-none text-amber-800">
            金
          </span>
        )}
      </div>

      {/* Card body: title + quiet monochrome keywords + stats */}
      <div className={compact ? 'flex flex-1 flex-col justify-between gap-1.5 p-2' : 'flex flex-1 flex-col justify-between gap-2 p-2.5'}>
        <div className="min-w-0">
          <div
            className={[
              'font-medium leading-snug text-neutral-900 line-clamp-2',
              compact ? 'text-[11px] min-h-[28px]' : 'text-xs min-h-[32px]',
            ].join(' ')}
            title={`${displayName} (${cardId})`}
          >
            {displayName}
          </div>

          {keywords.length > 0 && (
            <div className="mt-1 flex flex-wrap gap-1">
              {keywords.slice(0, 2).map((kw) => (
                <span
                  key={kw}
                  className="rounded border border-neutral-200 bg-neutral-50 px-1 py-0.5 text-[10px] font-medium leading-none text-neutral-600"
                >
                  {KW_LABELS[kw.toUpperCase()] || kw}
                </span>
              ))}
              {keywords.length > 2 && (
                <span className="rounded border border-neutral-200 bg-neutral-50 px-1 py-0.5 text-[10px] leading-none text-neutral-500">
                  +{keywords.length - 2}
                </span>
              )}
            </div>
          )}
        </div>

        {atk !== undefined && hp !== undefined && (
          <div className="flex items-center justify-between border-t border-neutral-100 pt-1.5 text-xs font-semibold tabular-nums">
            <span className="text-neutral-900" title="攻击力">
              攻 {atk}
            </span>
            <span className="text-neutral-600" title="生命值">
              血 {hp}
            </span>
          </div>
        )}
      </div>
    </div>
  )
}
