import { useEffect, useMemo, useState } from 'react'
import type { ResultSummary } from '../types'
import './yard.css'

interface YardPageProps {
  active?: boolean
  embedded?: boolean
  /** Changes when a run finishes so the saved-result list reloads. */
  refreshToken?: string
}

interface Box {
  id: string
  label: string
  priority: number | null
  vesselStack: number | null
  vesselTier: number | null
}

interface Move {
  container: Box
  source: number
  destination: number | null
}

interface RunDetail {
  problem?: string
  algorithm?: string
  metrics?: Record<string, number>
  prob_config?: {
    layout_file_path?: string
    num_rows?: number
    max_tiers?: number
    vessel_heights?: number[]
  }
  moves?: unknown
}

const SPEEDS = [
  { label: 'Slow', ms: 1400 },
  { label: 'Normal', ms: 800 },
  { label: 'Fast', ms: 450 },
]

function fileLabel(file: string) {
  const name = file.split('/').pop() ?? file
  return name.replace(/\.json$/, '')
}

function parseBox(raw: unknown): Box | null {
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    return {
      id: `p:${raw}`,
      label: String(raw),
      priority: raw,
      vesselStack: null,
      vesselTier: null,
    }
  }
  if (
    Array.isArray(raw)
    && raw.length === 2
    && raw.every((item) => Number.isFinite(Number(item)))
  ) {
    const vesselStack = Number(raw[0])
    const vesselTier = Number(raw[1])
    const letter = String.fromCharCode(65 + vesselStack)
    return {
      id: `s:${vesselStack}:${vesselTier}`,
      label: `${letter}${vesselTier}`,
      priority: null,
      vesselStack,
      vesselTier,
    }
  }
  return null
}

function parseMoves(raw: unknown): Move[] {
  if (!Array.isArray(raw)) return []
  const moves: Move[] = []
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue
    const record = item as {
      container?: unknown
      source?: unknown
      destination?: unknown
    }
    const container = parseBox(record.container)
    if (!container || !Array.isArray(record.source)) continue
    const destination = Array.isArray(record.destination)
      ? Number(record.destination[0])
      : null
    moves.push({
      container,
      source: Number(record.source[0]),
      destination,
    })
  }
  return moves
}

function buildFrames(moves: Move[], columns: number): string[][][] {
  const width = Math.max(columns, 1)
  const stacks: string[][] = Array.from({ length: width }, () => [])
  const stowage = moves.some((move) => move.container.vesselStack != null)
  const labelOf = new Map<string, string>()
  let serial = 0
  for (let index = moves.length - 1; index >= 0; index -= 1) {
    const move = moves[index]
    if (move.destination == null) {
      if (!stowage) move.container.id = `box:${serial}`
      serial += 1
      labelOf.set(move.container.id, move.container.label)
      stacks[move.source].push(move.container.id)
      continue
    }
    const top = stacks[move.destination].pop()
    const sameBox = stowage
      ? top === move.container.id
      : top != null && labelOf.get(top) === move.container.label
    if (!sameBox || top == null) throw new Error('Saved moves do not replay')
    if (!stowage) move.container.id = top
    stacks[move.source].push(top)
  }
  const frames: string[][][] = [stacks.map((stack) => stack.slice())]
  for (const move of moves) {
    const current = frames[frames.length - 1].map((stack) => stack.slice())
    const container = current[move.source].pop()
    if (container !== move.container.id) throw new Error('Saved moves do not replay')
    if (move.destination != null) current[move.destination].push(container)
    frames.push(current)
  }
  return frames
}

function yardColumns(moves: Move[], saved: number | undefined) {
  const used = moves.reduce(
    (max, move) => Math.max(
      max,
      move.source + 1,
      move.destination == null ? 0 : move.destination + 1,
    ),
    0,
  )
  return Math.max(Number(saved) || 0, used, 1)
}

function vesselHeights(detail: RunDetail, moves: Move[]) {
  const saved = detail.prob_config?.vessel_heights
  if (Array.isArray(saved) && saved.length) return saved.map((item) => Number(item))
  const stow = moves.some((move) => move.container.vesselStack != null)
  if (!stow) return []
  const count = moves.reduce(
    (max, move) => Math.max(max, (move.container.vesselStack ?? -1) + 1),
    0,
  )
  return Array.from({ length: count }, (_, index) => {
    const tiers = moves
      .filter((move) => move.container.vesselStack === index)
      .map((move) => (move.container.vesselTier ?? 0) + 1)
    return Math.max(1, ...tiers)
  })
}

function preferredPath(runs: ResultSummary[]) {
  const named = runs.find((run) => (
    fileLabel(run.file).includes('caserta_3x3_01') && run.algorithm === 'Rollout'
  ))
  if (named) return named.file
  const small = runs.find((run) => fileLabel(run.file).includes('3x3'))
  return small?.file ?? runs[0]?.file ?? ''
}

function colorFor(box: Box, totalPriority: number) {
  if (box.vesselStack != null) {
    const hue = 8 + (box.vesselStack % 12) * 28
    const light = 38 + ((box.vesselTier ?? 0) % 4) * 6
    return `hsl(${hue} 62% ${light}%)`
  }
  const span = Math.max(totalPriority - 1, 1)
  const hue = 8 + (((box.priority ?? 1) - 1) / span) * 210
  return `hsl(${hue} 64% 44%)`
}

function formatMetric(value: number | undefined) {
  if (value == null || Number.isNaN(value)) return '—'
  return value.toFixed(3)
}

export function YardPage({ active = true, embedded = false, refreshToken = '' }: YardPageProps) {
  const [runs, setRuns] = useState<ResultSummary[]>([])
  const [filter, setFilter] = useState('')
  const [path, setPath] = useState('')
  const [detail, setDetail] = useState<RunDetail | null>(null)
  const [step, setStep] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(800)
  const [listError, setListError] = useState('')
  const [detailError, setDetailError] = useState('')

  useEffect(() => {
    if (!active) {
      setPlaying(false)
      return
    }
    let cancel = false
    fetch('/api/results?limit=1000')
      .then(async (response) => {
        if (!response.ok) throw new Error(`Request failed (${response.status})`)
        return response.json() as Promise<ResultSummary[]>
      })
      .then((list) => {
        if (cancel) return
        const sorted = [...list].sort((a, b) => (
          fileLabel(a.file).localeCompare(fileLabel(b.file), undefined, { numeric: true })
          || a.algorithm.localeCompare(b.algorithm)
          || a.problem.localeCompare(b.problem)
        ))
        setRuns(sorted)
        setPath((current) => current || preferredPath(sorted))
        setListError('')
      })
      .catch((error: unknown) => {
        if (cancel) return
        setListError(error instanceof Error ? error.message : String(error))
      })
    return () => {
      cancel = true
    }
  }, [active, refreshToken])

  useEffect(() => {
    if (!path) return
    let cancel = false
    setDetail(null)
    setDetailError('')
    setStep(0)
    setPlaying(false)
    const query = `/api/results/detail?path=${encodeURIComponent(path)}`
    fetch(query)
      .then(async (response) => {
        if (!response.ok) throw new Error(`Request failed (${response.status})`)
        return response.json() as Promise<RunDetail>
      })
      .then((run) => {
        if (!cancel) setDetail(run)
      })
      .catch((error: unknown) => {
        if (!cancel) setDetailError(error instanceof Error ? error.message : String(error))
      })
    return () => {
      cancel = true
    }
  }, [path])

  const built = useMemo(() => {
    if (!detail) return null
    try {
      const moves = parseMoves(detail.moves)
      if (!moves.length) {
        return { error: 'This result has no moves.', moves, frames: [] as string[][][], heights: [] as number[] }
      }
      const columns = yardColumns(moves, detail.prob_config?.num_rows)
      const heights = vesselHeights(detail, moves)
      return { error: '', moves, frames: buildFrames(moves, columns), heights }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      return { error: message, moves: [] as Move[], frames: [] as string[][][], heights: [] as number[] }
    }
  }, [detail])

  const moveCount = built?.moves.length ?? 0

  useEffect(() => {
    if (!playing) return
    if (!built || built.error || step >= moveCount) {
      setPlaying(false)
      return
    }
    const timer = window.setTimeout(() => setStep((current) => current + 1), speed)
    return () => window.clearTimeout(timer)
  }, [playing, step, speed, built, moveCount])

  const needle = filter.trim().toLowerCase()
  const visible = runs.filter((run) => {
    if (!needle) return true
    const haystack = `${run.problem} ${run.algorithm} ${fileLabel(run.file)}`.toLowerCase()
    return haystack.includes(needle) || run.file === path
  })

  const frames = built?.frames ?? []
  const frame = frames[step] ?? []
  const moves = built?.moves ?? []
  const heights = built?.heights ?? []
  const boxesById = new Map(moves.map((move) => [move.container.id, move.container]))
  const occupiedTiers = Math.max(1, ...frames.map((yard) => (
    Math.max(0, ...yard.map((stack) => stack.length))
  )))
  const yardTiers = Math.max(Number(detail?.prob_config?.max_tiers) || 1, occupiedTiers)
  const stageTiers = Math.max(yardTiers, ...heights, 1)
  const totalPriority = Math.max(0, ...moves.map((move) => move.container.priority ?? 0))
  const retrieved = moves.slice(0, step).filter((move) => move.destination == null)
  const latest = retrieved.length ? retrieved[retrieved.length - 1].container : null
  const activeContainer = step > 0 ? moves[step - 1]?.container.id : moves[0]?.container.id
  const stowage = heights.length > 0

  const cell = 52
  const pitchX = 68
  const pitchY = 58
  const pad = 18
  const laneGap = 48
  const sideColumns = stowage ? heights.length : 1
  const stageWidth = pad + frame.length * pitchX + laneGap + sideColumns * pitchX + 8
  const stageHeight = pad + stageTiers * pitchY + 28
  const travel = Math.round(speed * 0.62)
  const ground = (tier: number) => pad + (stageTiers - 1 - tier) * pitchY

  const placed: { id: string, x: number, y: number }[] = []
  frame.forEach((stack, stackIndex) => {
    stack.forEach((containerId, tier) => {
      placed.push({
        id: containerId,
        x: pad + stackIndex * pitchX,
        y: ground(tier),
      })
    })
  })
  const vesselOrigin = pad + frame.length * pitchX + laneGap
  if (stowage) {
    retrieved.forEach((move) => {
      const box = move.container
      if (box.vesselStack == null || box.vesselTier == null) return
      placed.push({
        id: box.id,
        x: vesselOrigin + box.vesselStack * pitchX,
        y: ground(box.vesselTier),
      })
    })
  } else if (latest && frame.length) {
    placed.push({
      id: latest.id,
      x: vesselOrigin,
      y: ground(0),
    })
  }

  const layoutName = detail?.prob_config?.layout_file_path?.split('/').pop()
    ?? (path ? fileLabel(path) : '')
  const current = step > 0 ? moves[step - 1] : null
  const caption = !moves.length
    ? 'Choose a saved run'
    : current == null
      ? `Start · ${frame.reduce((sum, stack) => sum + stack.length, 0)} containers`
      : current.destination == null
        ? `Retrieve ${current.container.label} from stack ${current.source + 1}`
        : `Relocate ${current.container.label} from stack ${current.source + 1} to stack ${current.destination + 1}`

  const play = () => {
    if (!moves.length || built?.error) return
    if (step >= moveCount) setStep(0)
    setPlaying(true)
  }

  const Root = embedded ? 'article' : 'main'
  return (
    <Root className={embedded ? 'visual-card card yard-embed' : 'page yard-page'}>
      {embedded ? (
        <div className="card-heading">
          <div>
            <span className="eyebrow">Demonstration</span>
            <h2>Yard playback</h2>
          </div>
          <span>Saved run, not a new solve</span>
        </div>
      ) : (
        <header className="page-header">
          <div>
            <span className="eyebrow">Demonstration</span>
            <h1>Yard playback</h1>
            <p>Replay one saved solution. This view does not run the solver.</p>
          </div>
        </header>
      )}

      <div className="yard-layout">
        <section className="card yard-controls">
          <label className="yard-field yard-find">
            <span>Find a run</span>
            <input
              type="text"
              value={filter}
              placeholder="3x3, Rollout"
              onChange={(event) => setFilter(event.target.value)}
            />
          </label>
          <label className="yard-field yard-result">
            <span>Saved result</span>
            <select
              value={path}
              onChange={(event) => setPath(event.target.value)}
            >
              {visible.map((run) => (
                <option key={run.file} value={run.file}>
                  {`${fileLabel(run.file)} · ${run.algorithm} · ${run.problem}`}
                </option>
              ))}
            </select>
          </label>
          <label className="yard-field yard-speed">
            <span>Speed</span>
            <select
              value={speed}
              onChange={(event) => setSpeed(Number(event.target.value))}
            >
              {SPEEDS.map((item) => (
                <option key={item.ms} value={item.ms}>{item.label}</option>
              ))}
            </select>
          </label>

          {listError && <p className="yard-error">{listError}</p>}
          {detailError && <p className="yard-error">{detailError}</p>}
          {built?.error && <p className="yard-error">{built.error}</p>}

          <dl className="yard-metrics">
            <div>
              <dt>Instance</dt>
              <dd>{layoutName || '—'}</dd>
            </div>
            <div>
              <dt>Algorithm</dt>
              <dd>{detail?.algorithm ?? '—'}</dd>
            </div>
            <div>
              <dt>Relocations</dt>
              <dd>{formatMetric(detail?.metrics?.relocations)}</dd>
            </div>
            <div>
              <dt>f2</dt>
              <dd>{formatMetric(detail?.metrics?.crane_time_f2)}</dd>
            </div>
            <div>
              <dt>f2vert</dt>
              <dd>{formatMetric(detail?.metrics?.crane_time_vertical)}</dd>
            </div>
          </dl>

          <div className="yard-bar">
            <div className="yard-actions">
              <button type="button" onClick={() => { setPlaying(false); setStep(0) }} disabled={!moves.length}>
                Restart
              </button>
              <button type="button" onClick={() => { setPlaying(false); setStep((currentStep) => Math.max(0, currentStep - 1)) }} disabled={step === 0}>
                Back
              </button>
              {playing ? (
                <button type="button" className="primary" onClick={() => setPlaying(false)}>Pause</button>
              ) : (
                <button type="button" className="primary" onClick={play} disabled={!moves.length || Boolean(built?.error)}>
                  {step >= moveCount && moveCount > 0 ? 'Replay' : 'Play'}
                </button>
              )}
              <button
                type="button"
                onClick={() => { setPlaying(false); setStep((currentStep) => Math.min(moveCount, currentStep + 1)) }}
                disabled={step >= moveCount}
              >
                Next
              </button>
            </div>

            <div className="yard-status">
              <p className="yard-caption">
                {caption}
                {moveCount ? <span>{step} / {moveCount}</span> : null}
              </p>
              <div className="yard-progress">
                <i style={{ width: moveCount ? `${(step / moveCount) * 100}%` : '0%' }} />
              </div>
            </div>
          </div>
        </section>

        <section className="card yard-board">
          {!detail && !detailError && <p className="yard-waiting">Loading run…</p>}
          {frame.length > 0 && (
            <div
              className="yard-stage"
              style={{
                width: stageWidth,
                height: stageHeight,
                ['--move-ms' as string]: `${travel}ms`,
              }}
            >
              {frame.map((_stack, stackIndex) => (
                <div
                  key={`yard-${stackIndex}`}
                  className="yard-col"
                  style={{
                    left: pad + stackIndex * pitchX,
                    top: pad + (stageTiers - yardTiers) * pitchY,
                    width: cell,
                    height: (yardTiers - 1) * pitchY + 48,
                  }}
                >
                  <span>{stackIndex + 1}</span>
                </div>
              ))}
              {stowage ? heights.map((height, stackIndex) => (
                <div
                  key={`vessel-${stackIndex}`}
                  className="yard-col yard-vessel"
                  style={{
                    left: vesselOrigin + stackIndex * pitchX,
                    top: pad + (stageTiers - height) * pitchY,
                    width: cell,
                    height: (height - 1) * pitchY + 48,
                  }}
                >
                  <span>{String.fromCharCode(65 + stackIndex)}</span>
                </div>
              )) : (
                <div
                  className="yard-lane"
                  style={{
                    left: vesselOrigin,
                    top: ground(0),
                    width: cell,
                    height: 48,
                  }}
                >
                  <em>Lane</em>
                </div>
              )}
              {placed.map((spot) => {
                const box = boxesById.get(spot.id)
                if (!box) return null
                return (
                  <div
                    key={spot.id}
                    className={spot.id === activeContainer ? 'yard-box active' : 'yard-box'}
                    style={{
                      width: cell,
                      height: 48,
                      background: colorFor(box, totalPriority),
                      fontSize: box.label.length > 2 ? 12 : 15,
                      transform: `translate(${spot.x}px, ${spot.y}px)${spot.id === activeContainer ? ' scale(1.06)' : ''}`,
                    }}
                  >
                    {box.label}
                  </div>
                )
              })}
            </div>
          )}
          <p className="yard-legend">
            {stowage
              ? 'Letter is the vessel stack. The number is the vessel tier.'
              : 'Lower numbers leave first.'}
            {retrieved.length > 0 && ` Retrieved ${retrieved.length}.`}
          </p>
        </section>
      </div>
    </Root>
  )
}
