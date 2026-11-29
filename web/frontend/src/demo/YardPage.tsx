// Yard player. Sidebar snapshot: web/frontend/saved-ui/sidebar/
import { useEffect, useMemo, useState } from 'react'
import type { ResultSummary } from '../types'
import './yard.css'

interface YardPageProps {
  active?: boolean
  embedded?: boolean
  /** Changes when a run finishes so the saved-result list reloads. */
  refreshToken?: string
}

interface Move {
  container: number
  source: number
  destination: number | null
}

interface RunDetail {
  problem?: string
  algorithm?: string
  metrics?: Record<string, number>
  prob_config?: { layout_file_path?: string }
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
    if (!Array.isArray(record.source)) continue
    const destination = Array.isArray(record.destination)
      ? Number(record.destination[0])
      : null
    moves.push({
      container: Number(record.container),
      source: Number(record.source[0]),
      destination,
    })
  }
  return moves
}

function buildFrames(moves: Move[]): number[][][] {
  const width = moves.reduce(
    (max, move) => Math.max(
      max,
      move.source + 1,
      move.destination == null ? 0 : move.destination + 1,
    ),
    0,
  )
  const stacks: number[][] = Array.from({ length: width }, () => [])
  for (let index = moves.length - 1; index >= 0; index -= 1) {
    const move = moves[index]
    if (move.destination == null) {
      stacks[move.source].push(move.container)
      continue
    }
    const top = stacks[move.destination].pop()
    if (top !== move.container) throw new Error('Saved moves do not replay')
    stacks[move.source].push(move.container)
  }
  const frames: number[][][] = [stacks.map((stack) => stack.slice())]
  for (const move of moves) {
    const current = frames[frames.length - 1].map((stack) => stack.slice())
    const container = current[move.source].pop()
    if (container !== move.container) throw new Error('Saved moves do not replay')
    if (move.destination != null) current[move.destination].push(container)
    frames.push(current)
  }
  return frames
}

function preferredPath(runs: ResultSummary[]) {
  const named = runs.find((run) => (
    fileLabel(run.file).includes('caserta_3x3_01') && run.algorithm === 'Rollout'
  ))
  if (named) return named.file
  const small = runs.find((run) => fileLabel(run.file).includes('3x3'))
  return small?.file ?? runs[0]?.file ?? ''
}

function colorFor(container: number, total: number) {
  const span = Math.max(total - 1, 1)
  const hue = 8 + ((container - 1) / span) * 210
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
        return { error: 'This result has no moves.', moves, frames: [] as number[][][] }
      }
      return { error: '', moves, frames: buildFrames(moves) }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      return { error: message, moves: [] as Move[], frames: [] as number[][][] }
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
  const maxHeight = Math.max(1, ...frames.map((yard) => (
    Math.max(0, ...yard.map((stack) => stack.length))
  )))
  const totalContainers = Math.max(0, ...moves.map((move) => move.container))
  const retrieved = moves.slice(0, step).filter((move) => move.destination == null)
  const latest = retrieved.length ? retrieved[retrieved.length - 1].container : null
  const activeContainer = step > 0 ? moves[step - 1]?.container : moves[0]?.container

  const cell = 52
  const pitchX = 68
  const pitchY = 58
  const pad = 18
  const laneGap = 48
  const stageWidth = pad + frame.length * pitchX + laneGap + cell + 8
  const stageHeight = pad + maxHeight * pitchY + 28
  const travel = Math.round(speed * 0.62)

  const boxes: { id: number, x: number, y: number }[] = []
  frame.forEach((stack, stackIndex) => {
    stack.forEach((container, tier) => {
      boxes.push({
        id: container,
        x: pad + stackIndex * pitchX,
        y: pad + (maxHeight - 1 - tier) * pitchY,
      })
    })
  })
  if (latest != null && frame.length) {
    boxes.push({
      id: latest,
      x: pad + frame.length * pitchX + laneGap,
      y: pad + (maxHeight - 1) * pitchY,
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
        ? `Retrieve ${current.container} from stack ${current.source + 1}`
        : `Relocate ${current.container} from stack ${current.source + 1} to stack ${current.destination + 1}`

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
              <dt>Crane time</dt>
              <dd>{formatMetric(detail?.metrics?.crane_time)}</dd>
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
                  key={stackIndex}
                  className="yard-col"
                  style={{
                    left: pad + stackIndex * pitchX,
                    top: pad,
                    width: cell,
                    height: (maxHeight - 1) * pitchY + 48,
                  }}
                >
                  <span>{stackIndex + 1}</span>
                </div>
              ))}
              <div
                className="yard-lane"
                style={{
                  left: pad + frame.length * pitchX + laneGap,
                  top: pad + (maxHeight - 1) * pitchY,
                  width: cell,
                  height: 48,
                }}
              >
                <em>Lane</em>
              </div>
              {boxes.map((box) => (
                <div
                  key={box.id}
                  className={box.id === activeContainer ? 'yard-box active' : 'yard-box'}
                  style={{
                    width: cell,
                    height: 48,
                    background: colorFor(box.id, totalContainers),
                    transform: `translate(${box.x}px, ${box.y}px)${box.id === activeContainer ? ' scale(1.06)' : ''}`,
                  }}
                >
                  {box.id}
                </div>
              ))}
            </div>
          )}
          <p className="yard-legend">
            Lower numbers leave first.
            {retrieved.length > 0 && ` Retrieved ${retrieved.length}.`}
          </p>
        </section>
      </div>
    </Root>
  )
}
