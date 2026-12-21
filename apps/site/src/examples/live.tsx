import type { SpaceValue } from 'omai-engine/space'
import { type PlaybackController, Player, usePlayback, useTicker } from 'omai-render/react'
import { type ReactNode, useCallback, useEffect, useRef, useState } from 'react'
import type { ExampleModule, Live, Values } from '../../../../examples/_shared/contract.ts'
import index from '../../../../examples/index.json' with { type: 'json' }
import { useOnScreen } from '../home/live.ts'
import { useColourMode } from '../shell/colour-mode.ts'

/** One example of `examples/`, as `examples/index.json` lists it (written by `make readme-examples`). */
export interface ExampleEntry {
  /** Its folder under `examples/`: `<family>/<name>`, e.g. `svm/classification`. */
  readonly name: string
  readonly title: string
  readonly summary: string
  readonly alt: string
  readonly readme: boolean
  /** What it does, in a word (`classification`), or null. */
  readonly task?: string | null
  /** The render parts its figure uses, as recipe paths of the render reference. */
  readonly render?: readonly string[]
  /** The names of its controls (the estimator's own options), if it has any. */
  readonly controls?: readonly string[]
  readonly hasReadme: boolean
  readonly tapes: readonly string[]
  readonly home: { readonly label: string; readonly seconds?: number; readonly fps?: number } | null
}

/** Every example, in the order of the index (README ones first). */
export const EXAMPLES: readonly ExampleEntry[] = index as readonly ExampleEntry[]

const REPOSITORY = 'https://github.com/njtwomey/omai'

// The examples' programs, loaded when first on screen: the site runs them in the browser, so the figure is the
// example's own `View`, played through the steps of its own run.
const programs = import.meta.glob<ExampleModule>('../../../../examples/**/main.tsx')

// The stills: each example's `figure.svg`, the figure the README shows, as a URL.
const stills = import.meta.glob<string>('../../../../examples/**/figure.svg', { query: '?url', import: 'default' })

const find = <T,>(table: Readonly<Record<string, T>>, name: string, file: string): T | undefined =>
  Object.entries(table).find(([path]) => path.endsWith(`/examples/${name}/${file}`))?.[1]

/** Loads an example's program, or nothing when there is no such example. */
export const loaderOf = (name: string): (() => Promise<ExampleModule>) | undefined => find(programs, name, 'main.tsx')

/** Loads the URL of an example's still. */
export const stillOf = (name: string): (() => Promise<string>) | undefined => find(stills, name, 'figure.svg')

/** The links under a figure: the example's README, its source and the tape of its run. */
export function ExampleLinks(props: { readonly entry: ExampleEntry }): ReactNode {
  const { entry } = props
  const base = `${REPOSITORY}/tree/main/examples/${entry.name}`
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 px-1 text-xs text-muted">
      <span className="font-medium text-fg">{entry.title}</span>
      {entry.hasReadme ? (
        <a href={`${base}/README.md`} className="underline underline-offset-4 hover:text-fg">
          README
        </a>
      ) : null}
      <a href={`${base}/main.tsx`} className="underline underline-offset-4 hover:text-fg">
        Source
      </a>
      {entry.tapes.length > 0 ? (
        <a href={`${base}/${entry.tapes[0]}`} className="underline underline-offset-4 hover:text-fg">
          Tape of the run
        </a>
      ) : null}
    </div>
  )
}

/** The frame the figures sit in: a lighter dotted ground, in the page's colours. */
const FIGURE_BOX =
  'dotted min-h-64 overflow-hidden rounded-lg p-1 [&>svg]:mx-auto [&>svg]:h-auto [&>svg]:max-h-[560px] [&>svg]:w-full'

/** An example computed as it is watched: each tick takes a step of its live run and draws what it has so far. */
function Stepped(props: {
  readonly entry: ExampleEntry
  readonly program: ExampleModule
  readonly seen: boolean
  readonly values: Values
}): ReactNode {
  const { entry, program, seen, values } = props
  const mode = useColourMode()
  const run = useRef<Live<unknown> | undefined>(undefined)
  if (run.current === undefined) run.current = program.live?.(values)
  const [, redraw] = useState(0)
  const [playing, setPlaying] = useState(true)
  const [fps, setFps] = useState(entry.home?.fps ?? 10)
  const [steps, setSteps] = useState(0)
  const [over, setOver] = useState(false)
  const advance = useCallback((n: number): void => {
    const live = run.current
    if (live === undefined) return
    let more = true
    for (let i = 0; i < n && more; i++) {
      more = live.step()
      setSteps((k) => k + 1)
    }
    setOver(!more)
    redraw((k) => k + 1)
  }, [])
  const restart = useCallback((): void => {
    run.current = program.live?.(values)
    setSteps(0)
    setOver(false)
    redraw((k) => k + 1)
  }, [program, values])
  // The library's ticker: the steps due at the rate, from the display's animation frames.
  useTicker(seen && playing && !over, fps, advance)
  // A finished run rests a moment, then starts again.
  useEffect(() => {
    if (!over || !seen) return
    const id = setTimeout(restart, 2500)
    return () => clearTimeout(id)
  }, [over, seen, restart])
  const controller: PlaybackController = {
    frame: steps,
    count: steps + 1,
    playing: playing && !over,
    fps,
    open: !over,
    play: () => setPlaying(true),
    pause: () => setPlaying(false),
    toggle: () => setPlaying((p) => !p),
    step: (dir) => {
      setPlaying(false)
      if (dir === 1) advance(1)
    },
    seek: () => undefined,
    setFps,
    reset: restart,
  }
  const result = run.current?.result()
  const frames = program.frames?.(result) ?? 0
  return (
    <>
      <div className={FIGURE_BOX}>
        {result === undefined ? null : (
          <program.View result={result} mode={mode} {...(program.frames === undefined ? {} : { at: frames })} />
        )}
      </div>
      <Player controller={controller} stamp={(f) => `step ${f}`} className="px-1" />
    </>
  )
}

/** An example run to the end and then played back frame by frame, for those without a live run (their runs are quick). */
function Replayed(props: {
  readonly entry: ExampleEntry
  readonly program: ExampleModule
  readonly seen: boolean
  readonly values: Values
}): ReactNode {
  const { entry, program, seen, values } = props
  const mode = useColourMode()
  const [result, setResult] = useState<{ readonly value: unknown } | null>(null)
  const [failed, setFailed] = useState<string | null>(null)
  const started = useRef(false)
  useEffect(() => {
    if (!seen || started.current) return
    started.current = true
    // After a tick, so the slide shows its note before the computation takes the thread.
    setTimeout(() => {
      // A run that throws at once fails the same way as one whose promise rejects.
      Promise.resolve()
        .then(() => program.run(values))
        .then(
          (out) => setResult({ value: out.result }),
          (e: unknown) => {
            console.error(e)
            setFailed(e instanceof Error ? e.message : String(e))
          },
        )
    }, 30)
  }, [seen, program, values])
  const frames = result === null ? 0 : (program.frames?.(result.value) ?? 0)
  // The library's own playback: the run's frames at a rate the reader can change, looping, with play, step and scrub.
  const playback = usePlayback(frames > 0 ? frames + 1 : 0, { loop: true })
  const controls = useRef(playback)
  controls.current = playback
  const fps = entry.home?.fps ?? 10
  const { setFps } = playback
  useEffect(() => {
    if (frames > 0) setFps(fps)
  }, [frames, fps, setFps])
  // Each time the slide comes on screen it starts again from the first frame; off screen it pauses.
  useEffect(() => {
    if (frames === 0) return
    if (seen) {
      controls.current.seek(0)
      controls.current.play()
    } else controls.current.pause()
  }, [seen, frames])
  return (
    <>
      <div className={FIGURE_BOX}>
        {result === null ? (
          failed === null ? (
            <p className="p-6 text-sm text-muted">Running the example…</p>
          ) : (
            <p role="alert" className="p-6 text-sm text-danger">
              This example did not run: {failed}
            </p>
          )
        ) : (
          <program.View result={result.value} mode={mode} {...(frames > 0 ? { at: playback.frame } : {})} />
        )}
      </div>
      {frames > 0 ? <Player controller={playback} stamp={(f) => `${f} / ${frames}`} className="px-1" /> : null}
    </>
  )
}

/**
 * An example run in the browser: loads its program when first on screen, then shows it live (stepped) or run and
 * played back. A change of `values` starts it again with them. `links` adds the README, source and tape links.
 */
export function LiveExample(props: {
  readonly entry: ExampleEntry
  readonly values?: Values
  readonly links?: boolean
  readonly onProgram?: (program: ExampleModule) => void
}): ReactNode {
  const { entry, values = NONE, links = true, onProgram } = props
  const box = useRef<HTMLDivElement>(null)
  const seen = useOnScreen(box)
  const [program, setProgram] = useState<ExampleModule | null>(null)
  const started = useRef(false)
  useEffect(() => {
    const load = loaderOf(entry.name)
    if (!seen || started.current || load === undefined) return
    started.current = true
    void load().then((p) => {
      setProgram(p)
      onProgram?.(p)
    })
  }, [seen, entry.name, onProgram])
  const again = JSON.stringify(values)
  return (
    <div ref={box} className="space-y-2">
      {program === null ? (
        <div className={FIGURE_BOX}>
          <p className="p-6 text-sm text-muted">Loading the example…</p>
        </div>
      ) : program.live === undefined ? (
        <Replayed key={again} entry={entry} program={program} seen={seen} values={values} />
      ) : (
        <Stepped key={again} entry={entry} program={program} seen={seen} values={values} />
      )}
      {links ? <ExampleLinks entry={entry} /> : null}
    </div>
  )
}

const NONE: Values = {}

/** The value of an example's controls as the controls hold it. */
export type ControlValue = Readonly<Record<string, SpaceValue>>
