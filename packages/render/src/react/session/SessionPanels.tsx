/**
 * The panels of a session layout: curves and per-element series of the tape (which scrub the shared step cursor on
 * click), the trials of a sweep, the rows, a probed derived path, a tensor as a heatmap and trajectories in the plane
 * at the viewed step, a projection of the tape so far, and the whole tape; laid out in a grid under one step cursor.
 * Over a comparison, curves and sweeps overlay the variants (one colour each, the step marker shared) and every other
 * panel is drawn once per variant, side by side, titled with the variant's label.
 */

import { isExposition } from 'omai-engine/exposition'
import { arange, type Tensor, toFlat } from 'omai-engine/tensor'
import type { Run } from 'omai-engine/trace'
import { type ReactNode, useMemo } from 'react'
import type { Figure } from '../../figure/index.ts'
import type { LinkStore } from '../../figure/linking.ts'
import type { FigureClock } from '../../spec/clock.ts'
import { type FigureSpec, figureSpec } from '../../spec/spec.ts'
import { type MatrixMark, matrixMarksView } from '../../views/matrix-marks.ts'
import { saveBlob } from '../_download.ts'
import { Chart, } from '../Chart.tsx'
import { FigureFrame } from '../FigureFrame.tsx'
import { STATE_ATTRIBUTE, settledStateOf } from '../settled.ts'
import { useColourMode } from '../theme.tsx'
import { ExpositionView } from '../views/ExpositionView.tsx'
import { probeAt } from './_probe.ts'
import {
  type ChannelView,
  curvesSeek,
  curvesSpec,
  type ProbedSurface,
  seriesSeek,
  seriesSpec,
  sweepSeek,
  sweepSpec,
  tensorSpec,
  trajectorySpec,
} from './channels.ts'
import { leaf } from './compare.ts'
import { StepCursorProvider } from './cursor.tsx'
import { FieldPanel } from './FieldPanel.tsx'
import type { FamilyOptions } from './families.ts'
import type { PanelFigure } from './figures.ts'
import { InnerPanel, type InnerSessionSpec } from './InnerPanel.tsx'
import type { Panel } from './layout.ts'
import { Multiples } from './Multiples.tsx'
import { GraphPanel, ImagesPanel, PointsPanel, ScenePanel, StripPanel, TablePanel } from './RecordPanels.tsx'
import { Note, PanelFigureProvider, RowsPanel, usePanelFigure, useProbe, useRun } from './RowsPanel.tsx'
import { PlayedFigure, SessionFigurePanel } from './SessionFigurePanel.tsx'
import { SpecialisedPanel } from './SpecialisedPanels.tsx'
import { TapeChannels } from './TapeView.tsx'
import { tensorAt } from './trajectory.ts'
import { type LiveSession, type LiveSessions, type LiveVariant, variantsOf } from './useSession.ts'

/**
 * What a panel needs of the page: a name for its files, the session (or a comparison of several), the scrubbed step
 * and the training data (if any).
 */
export interface PanelContext {
  /** The name exported files start with (an entry's id, say). */
  readonly id: string
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any> | LiveSessions<any, any>
  readonly at: number | null
  /** Sets the scrubbed step (`null` follows the head). */
  readonly onScrub?: (t: number | null) => void
  readonly x?: Tensor
  readonly y?: Tensor
  /** The inner sessions the layout's `inner` panels draw, by name (see `InnerSessionSpec`). */
  readonly inner?: Readonly<Record<string, InnerSessionSpec>>
  /**
   * The figures the layout's `figure` panels draw, by name: a builder from what the viewed step shows to a figure spec
   * or a scene, or a clock of the page's own (see `PanelFigure`).
   */
  readonly figures?: Readonly<Record<string, PanelFigure>>
  /**
   * The store the page's figures share (`useStepLink` gives `at`, `onScrub` and this from one store): figures inside
   * the panels (a `SpecChart`, a `SceneView`) read it from the step cursor, so they play with the session.
   */
  readonly link?: LinkStore
}

// What a panel of one variant gets: the page's context with that variant's session and label.
type VariantContext = Omit<PanelContext, 'live'> & {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  /** The variant's label in a comparison; absent for a session on its own. */
  readonly label?: string
  /** The comparison's shared head (the step every variant has reached); the variant's own without one. */
  readonly head?: number
}

const ROWS_TITLES = {
  assignments: 'assignments and centres',
  components: 'components (1σ solid, 2σ dashed)',
  fit: 'the fit',
  band: 'the fit and its band',
  surface: 'decision surface',
  experts: 'experts and the mixture',
} as const

const slug = (s: string): string => s.toLowerCase().replace(/[^a-z0-9]+/g, '-')

/**
 * The panels of a layout over a session or a comparison, in a responsive two-column grid; nothing else is drawn. The
 * viewed step is one cursor: panels of the tape scrub it on click, panels of a step follow it, and a custom panel
 * inside reads it with `useStepCursor`. Over a comparison, curves and sweeps overlay the variants and every other
 * panel takes a full row with one figure per variant. The grid carries `data-omai-state`: `preparing` while the run is
 * being computed or played towards its end, `idle` while the tape is incomplete and nothing computes (a live session
 * before Play, an inactive one), `ready` once the whole tape exists, `failed` when the run failed or was disposed (see
 * `OmaiState`; the panels' own charts carry their own, for `waitForSettled`).
 *
 * @param props - The session or comparison, the scrubbed step and its setter, the training data if any, and the
 *   layout.
 * @returns The grid of panels.
 * @index function React component: panels of a layout over a session: `<SessionPanels id="p" live={live} at={at} layout={l} />`
 */
export function SessionPanels(
  props: PanelContext & {
    readonly layout: readonly Panel[]
    /**
     * The figure every panel is drawn at: width, height, type size and padding (default 440 by 320 pixels at the page's
     * type size). The same as wrapping the panels in a `PanelFigureProvider`.
     */
    readonly figure?: Figure
    /**
     * Whether the panels draw their toolbar: the expand and export buttons of each figure's frame (default true).
     * `false` leaves them all out, for panels placed in a slide. The same as `chrome` of a `PanelFigureProvider`.
     */
    readonly chrome?: boolean
  },
): ReactNode {
  const { layout, live, figure: panelFigure, chrome, ...ctx } = props
  const variants = variantsOf(live)
  const single = variants.length === 1 ? variants[0] : undefined
  const head = live.head
  const viewed = ctx.at === null ? head : Math.min(ctx.at, head)
  const link = ctx.link
  const cursor = useMemo(
    () => ({ viewed, head, scrub: ctx.onScrub ?? (() => undefined), ...(link === undefined ? {} : { link }) }),
    [viewed, head, ctx.onScrub, link],
  )
  const grid = (
    <StepCursorProvider value={cursor}>
      <div
        className="grid grid-cols-1 gap-4 xl:grid-cols-2"
        data-testid="panels"
        {...{ [STATE_ATTRIBUTE]: settledStateOf(live) }}
      >
        {layout.map((panel) => {
          const key = JSON.stringify(panel)
          if (panel.kind === 'multiples')
            return (
              <div key={key} className="col-span-full min-w-0">
                <Multiples
                  spec={panel}
                  variants={variants}
                  renderCell={(cell, limits) => {
                    const cellVariants =
                      cell.variant === undefined ? variants : variants.filter((_, i) => i === cell.variant)
                    const inner = cell.panel
                    if (inner.kind === 'curves' || inner.kind === 'sweep')
                      return (
                        <TapePanel
                          panel={
                            limits !== undefined && inner.kind === 'curves' ? { ...inner, yLimits: limits } : inner
                          }
                          variants={cellVariants}
                          head={head}
                          {...ctx}
                        />
                      )
                    const v = cellVariants[0]
                    return v === undefined ? null : (
                      <PanelView
                        panel={inner}
                        live={v.live}
                        {...(cell.variant === undefined ? {} : { head })}
                        {...ctx}
                      />
                    )
                  }}
                />
              </div>
            )
          if (panel.kind === 'curves' || panel.kind === 'sweep')
            return (
              <div key={key} className="min-w-0">
                <TapePanel panel={panel} variants={variants} head={head} {...ctx} />
              </div>
            )
          if (single !== undefined)
            return (
              <div key={key} className={panel.kind === 'inner' ? 'col-span-full min-w-0' : 'min-w-0'}>
                <PanelView panel={panel} live={single.live} {...ctx} />
              </div>
            )
          return (
            <div key={key} className="col-span-full min-w-0" data-testid="compared">
              <div className={panel.kind === 'tape' ? 'flex flex-col gap-4' : 'flex flex-wrap gap-4'}>
                {variants.map((v) => (
                  <div key={v.label} className="min-w-0">
                    <PanelView panel={panel} live={v.live} label={v.label} head={head} {...ctx} />
                  </div>
                ))}
              </div>
            </div>
          )
        })}
      </div>
    </StepCursorProvider>
  )
  return panelFigure === undefined && chrome === undefined ? (
    grid
  ) : (
    <PanelFigureProvider {...(panelFigure === undefined ? {} : { figure: panelFigure })} chrome={chrome}>
      {grid}
    </PanelFigureProvider>
  )
}

// A panel of the tape over every variant at once: curves or a sweep, overlaid.
function TapePanel(
  props: Omit<PanelContext, 'live'> & {
    readonly panel: Extract<Panel, { kind: 'curves' | 'sweep' }>
    // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
    readonly variants: readonly LiveVariant<any, any>[]
    readonly head: number
  },
): ReactNode {
  const { panel, variants, head, id } = props
  const file = (title: string): string => `${slug(id)}-${slug(title)}`
  if (panel.kind === 'curves') {
    const title = panel.title ?? panel.paths.join(', ')
    return (
      <CurvesView
        variants={variants}
        head={head}
        paths={panel.paths}
        title={title}
        filename={file(title)}
        family={panel}
      />
    )
  }
  const title =
    panel.title ?? `${leaf(panel.path)} against ${panel.over === undefined ? 'the trial' : leaf(panel.over)}`
  return <SweepView variants={variants} head={head} panel={panel} title={title} filename={file(title)} />
}

function PanelView(
  props: VariantContext & { readonly panel: Exclude<Panel, { kind: 'curves' | 'sweep' | 'multiples' }> },
): ReactNode {
  const { panel, id, live, at, onScrub, label } = props
  // The viewed step, never past this variant's head nor the shared one (a variant may run a few steps ahead).
  const limit = Math.min(props.head ?? live.head, live.head)
  const t = at === null ? limit : Math.min(at, limit)
  const titled = (title: string): string => (label === undefined ? title : `${label} · ${title}`)
  const file = (title: string): string => `${slug(id)}-${label === undefined ? '' : `${slug(label)}-`}${slug(title)}`
  switch (panel.kind) {
    case 'rows': {
      if (props.x === undefined) return null
      const channelled = [panel.values, panel.size, panel.marks, panel.regions, panel.focus].some(
        (c) => c !== undefined,
      )
      const title =
        panel.title ??
        (panel.overlay === undefined && channelled ? 'rows' : ROWS_TITLES[panel.overlay ?? 'assignments'])
      return (
        <RowsPanel
          overlay={panel.overlay}
          title={titled(`${title} at step ${t}`)}
          filename={file(title)}
          live={live}
          t={t}
          x={props.x}
          {...(props.y === undefined ? {} : { y: props.y })}
          channels={{
            ...(panel.values === undefined ? {} : { values: panel.values }),
            ...(panel.size === undefined ? {} : { size: panel.size }),
            ...(panel.marks === undefined ? {} : { marks: panel.marks }),
            ...(panel.regions === undefined ? {} : { regions: panel.regions }),
            ...(panel.focus === undefined ? {} : { focus: panel.focus }),
          }}
        />
      )
    }
    case 'figure': {
      const title = panel.title ?? panel.name
      return (
        <SessionFigurePanel
          live={live}
          panel={panel}
          entry={props.figures?.[panel.name]}
          title={titled(title)}
          filename={file(title)}
          {...(props.x === undefined ? {} : { x: props.x })}
          {...(props.y === undefined ? {} : { y: props.y })}
          {...(label === undefined ? {} : { label })}
        />
      )
    }
    case 'probe':
      return <ProbeView {...props} panel={panel} t={t} file={file} titled={titled} />
    case 'series': {
      const title = panel.title ?? leaf(panel.path)
      return <SeriesView live={live} head={limit} panel={panel} title={titled(title)} filename={file(title)} />
    }
    case 'trajectory': {
      const title = panel.title ?? panel.paths.map(leaf).join(', ')
      return (
        <TrajectoryView
          live={live}
          head={limit}
          panel={panel}
          title={titled(`${title} to step ${t}`)}
          filename={file(title)}
        />
      )
    }
    case 'tensor': {
      const title = panel.title ?? leaf(panel.path)
      return <TensorView live={live} head={limit} panel={panel} title={titled(title)} filename={file(title)} t={t} />
    }
    case 'field': {
      const title = panel.title ?? panel.path
      return (
        <FieldPanel live={live} panel={panel} t={t} title={titled(`${title} at step ${t}`)} filename={file(title)} />
      )
    }
    case 'strip':
    case 'table':
    case 'images':
    case 'points':
    case 'scene':
    case 'graph': {
      const title = panel.title ?? panel.path
      const common = { live, t, title: titled(`${title} at step ${t}`), filename: file(title) }
      if (panel.kind === 'strip') return <StripPanel {...common} panel={panel} />
      if (panel.kind === 'table') return <TablePanel {...common} panel={panel} />
      if (panel.kind === 'images') return <ImagesPanel {...common} panel={panel} />
      if (panel.kind === 'points') return <PointsPanel {...common} panel={panel} />
      if (panel.kind === 'scene') return <ScenePanel {...common} panel={panel} />
      return <GraphPanel {...common} panel={panel} />
    }
    case 'inner': {
      const title = panel.title ?? panel.name
      return (
        <InnerPanel
          spec={props.inner?.[panel.name]}
          name={panel.name}
          live={live}
          t={t}
          head={limit}
          {...(panel.args === undefined ? {} : { args: panel.args })}
          {...(panel.follow === undefined ? {} : { follow: panel.follow })}
          title={titled(`${title} at step ${t}`)}
          render={(innerLive, innerAt, scrub) => (
            <SessionPanels
              id={`${id}-${slug(panel.name)}`}
              live={innerLive}
              at={innerAt}
              onScrub={panel.follow === 'outer' ? (onScrub ?? scrub) : scrub}
              layout={panel.layout}
              {...(props.figures === undefined ? {} : { figures: props.figures })}
              {...(props.x === undefined ? {} : { x: props.x })}
              {...(props.y === undefined ? {} : { y: props.y })}
            />
          )}
        />
      )
    }
    case 'zoom':
    case 'landscape':
    case 'stability':
    case 'equation':
    case 'audio':
    case 'transcript':
    case 'samples': {
      const title = panel.title ?? panel.path
      return (
        <SpecialisedPanel
          live={live}
          panel={panel}
          t={t}
          title={titled(`${title} at step ${t}`)}
          filename={file(title)}
        />
      )
    }
    case 'projection': {
      const title = panel.title ?? panel.name
      return (
        <ProjectionView
          live={live}
          name={panel.name}
          t={at === null ? undefined : t}
          title={titled(`${title} at step ${t}`)}
          filename={file(title)}
        />
      )
    }
    case 'tape':
      return label === undefined ? (
        <TapeChannels live={live} at={at} {...(onScrub === undefined ? {} : { onScrub })} />
      ) : (
        <div className="flex flex-col gap-1">
          <div className="text-sm text-muted">{label}</div>
          <TapeChannels live={live} at={at} {...(onScrub === undefined ? {} : { onScrub })} />
        </div>
      )
  }
}

// The tapes of every variant, re-read whenever they grow (they share one version and are remade together).
// biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
function useRuns(variants: readonly LiveVariant<any, any>[]): readonly Run[] {
  const first = variants[0]?.live.session
  const version = variants.reduce((v, x) => Math.max(v, x.live.version), 0)
  // biome-ignore lint/correctness/useExhaustiveDependencies: the tapes change with the version
  return useMemo(() => variants.map((v) => v.live.session.run()), [first, version, variants.length])
}

// The figure of a panel at a step, as a clock over the session's steps in the panel's figure and the page's mode.
function useChannelClock(
  head: number,
  build: (view: ChannelView) => FigureSpec | undefined,
  deps: readonly unknown[],
): { readonly clock: FigureClock<FigureSpec>; readonly figure: Figure } {
  const base = usePanelFigure()
  const mode = useColourMode()
  const figure = useMemo(() => (base.mode === mode ? base : { ...base, mode }), [base, mode])
  // biome-ignore lint/correctness/useExhaustiveDependencies: the builder changes with its own dependencies
  const clock = useMemo(
    (): FigureClock<FigureSpec> => ({
      start: 0,
      end: () => head,
      at: (t) => build({ t, mode, figure }) ?? figureSpec({ figure, panels: [] }),
    }),
    [head, mode, figure, ...deps],
  )
  return { clock, figure }
}

function CurvesView(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly variants: readonly LiveVariant<any, any>[]
  readonly head: number
  readonly paths: readonly string[]
  readonly title: string
  readonly filename: string
  /** The curve families the panel asks for (many runs, bands, a truth line, log axes, slopes, events). */
  readonly family: FamilyOptions
}): ReactNode {
  const { variants, paths, family } = props
  const runs = useRuns(variants)
  const labelled = useMemo(() => runs.map((run, i) => ({ label: variants[i]?.label ?? '', run })), [runs, variants])
  const { clock, figure } = useChannelClock(props.head, (view) => curvesSpec(labelled, paths, family, view), [
    labelled,
    paths,
    family,
  ])
  const seek = useMemo(() => curvesSeek(labelled, paths), [labelled, paths])
  return <PlayedFigure clock={clock} figure={figure} title={props.title} filename={props.filename} seekStep={seek} />
}

// The trials of a sweep: the metric against the knob (or the step), one point set per variant, those after the
// viewed step faint and the viewed one ringed; a click seeks the nearest trial.
function SweepView(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly variants: readonly LiveVariant<any, any>[]
  readonly head: number
  readonly panel: Extract<Panel, { kind: 'sweep' }>
  readonly title: string
  readonly filename: string
}): ReactNode {
  const { variants, panel } = props
  const runs = useRuns(variants)
  const labelled = useMemo(() => runs.map((run, i) => ({ label: variants[i]?.label ?? '', run })), [runs, variants])
  const { clock, figure } = useChannelClock(props.head, (view) => sweepSpec(labelled, panel, view), [labelled, panel])
  const seek = useMemo(() => sweepSeek(labelled, panel), [labelled, panel])
  return <PlayedFigure clock={clock} figure={figure} title={props.title} filename={props.filename} seekStep={seek} />
}

// Each element of a tensor path as a curve against the step or a scalar path; a click seeks the nearest step.
function SeriesView(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly head: number
  readonly panel: Extract<Panel, { kind: 'series' }>
  readonly title: string
  readonly filename: string
}): ReactNode {
  const { live, panel } = props
  const run = useRun(live)
  const { clock, figure } = useChannelClock(props.head, (view) => seriesSpec(run, panel, view), [run, panel])
  const seek = useMemo(() => seriesSeek(run, panel), [run, panel])
  return <PlayedFigure clock={clock} figure={figure} title={props.title} filename={props.filename} seekStep={seek} />
}

// Two elements of tensor paths as paths in the plane up to the viewed step, over a probed surface if asked.
function TrajectoryView(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly head: number
  readonly panel: Extract<Panel, { kind: 'trajectory' }>
  readonly title: string
  readonly filename: string
}): ReactNode {
  const { live, panel } = props
  const run = useRun(live)
  const over = panel.over
  const session = live.session
  const { clock, figure } = useChannelClock(
    props.head,
    (view) => {
      // The surface probed at the step the clock draws (a probe that fails leaves the paths alone).
      let surface: ProbedSurface | undefined
      if (over !== undefined)
        try {
          surface = probeAt(session, view.t, over.path, over.args) as ProbedSurface | undefined
        } catch {
          surface = undefined
        }
      return trajectorySpec(run, panel, view, surface)
    },
    [run, panel, session],
  )
  return <PlayedFigure clock={clock} figure={figure} title={props.title} filename={props.filename} />
}

// A tensor path at the viewed step: as cells (a vector one row, a matrix as is, a deeper tensor by its last axis); with
// labels or marks (fixed, or probed at the viewed step), labelled cells with the marks over them.
function TensorView(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly head: number
  readonly panel: Extract<Panel, { kind: 'tensor' }>
  readonly title: string
  readonly filename: string
  readonly t: number
}): ReactNode {
  const base = usePanelFigure()
  const { live, panel, t } = props
  const mode = useColourMode()
  const run = useRun(live)
  const at = useMemo(() => tensorAt(run, panel.path, t), [run, panel.path, t])
  const marked =
    panel.rowLabels !== undefined ||
    panel.colLabels !== undefined ||
    panel.marks !== undefined ||
    panel.marksPath !== undefined
  const played = useChannelClock(props.head, (view) => tensorSpec(run, panel, view), [run, panel])
  const probedMarks = useProbe(live, t, marked ? panel.marksPath : undefined, panel.marksArgs)
  const option = useMemo(() => {
    if (!marked || at?.values === undefined) return undefined
    const width = at.shape.length >= 2 ? (at.shape[at.shape.length - 1] ?? 1) : at.values.length
    const values = at.values
    const z = toFlat(arange(Math.ceil(values.length / width))).map((r) => [...values.slice(r * width, (r + 1) * width)])
    const probed = Array.isArray(probedMarks.value) ? (probedMarks.value as MatrixMark[]) : []
    return matrixMarksView(z, {
      mode,
      figure: base,
      marks: [...(panel.marks ?? []), ...probed],
      ...(panel.rowLabels === undefined ? {} : { rowLabels: panel.rowLabels }),
      ...(panel.colLabels === undefined ? {} : { colLabels: panel.colLabels }),
    })
  }, [at, mode, marked, panel, probedMarks.value, base])
  const title = `${props.title} at step ${at?.step ?? t}${at === undefined ? '' : ` (${at.shape.join('×')})`}`
  if (at?.values === undefined)
    return (
      <FigureFrame figure={base} title={title} filename={props.filename} caption={<Note>nothing recorded yet</Note>}>
        <div className="h-full" />
      </FigureFrame>
    )
  if (!marked)
    return <PlayedFigure clock={played.clock} figure={played.figure} title={title} filename={props.filename} />
  return (
    <FigureFrame
      figure={base}
      title={title}
      filename={props.filename}
      {...(probedMarks.error === undefined ? {} : { caption: <Note>marks unavailable: {probedMarks.error}</Note> })}
    >
      <Chart figure={base} option={option ?? {}} />
    </FigureFrame>
  )
}

function ProbeView(
  props: VariantContext & {
    readonly panel: Extract<Panel, { kind: 'probe' }>
    readonly t: number
    readonly file: (title: string) => string
    readonly titled: (title: string) => string
  },
): ReactNode {
  const base = usePanelFigure()
  const { panel, live, t } = props
  const probed = useProbe(live, t, panel.path, panel.args)
  const title = props.titled(`${panel.title ?? panel.path} at step ${t}`)
  const filename = props.file(panel.title ?? panel.path)
  // A record at a step is a still: views that would play it along x are told not to.
  if (probed.value !== undefined && isExposition(probed.value))
    return <ExpositionView record={probed.value} figure={base} title={title} filename={filename} play={false} />
  const text = probed.value === undefined ? undefined : JSON.stringify(probed.value, null, 1)
  return (
    <FigureFrame
      figure={base}
      title={title}
      filename={filename}
      exportFormats={['json']}
      onExport={() => saveBlob(text ?? '', 'application/json', `${filename}.json`)}
      {...(probed.error === undefined ? {} : { caption: <Note>unavailable: {probed.error}</Note> })}
    >
      <pre className="h-full overflow-auto p-2 font-mono text-xs">{text}</pre>
    </FigureFrame>
  )
}

// A projection of the tape so far; hidden while it has nothing to project, and a note with the reason when it throws.
function ProjectionView(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly name: string
  /** The scrubbed step: project the tape up to it (`undefined` follows the head). */
  readonly t: number | undefined
  readonly title: string
  readonly filename: string
}): ReactNode {
  const base = usePanelFigure()
  const { live, name, t } = props
  // biome-ignore lint/correctness/useExhaustiveDependencies: the tape changes with the version
  const projected = useMemo((): { readonly record?: unknown; readonly error?: string } => {
    try {
      const s = live.session
      const p = s.method.projections?.[name]
      if (t === undefined || p === undefined) return { record: s.project(name) }
      const run = s.run()
      return { record: p({ ...run, events: run.events.filter((e) => !('step' in e) || e.step <= t) }) }
    } catch (e) {
      return { error: e instanceof Error ? e.message : String(e) }
    }
  }, [live.session, live.version, name, t])
  if (projected.error !== undefined) return <Note>{`projection ${name} unavailable: ${projected.error}`}</Note>
  // The record up to the viewed step is a still: views that would play it are told not to.
  const record = projected.record
  return record !== undefined && isExposition(record) ? (
    <ExpositionView record={record} figure={base} title={props.title} filename={props.filename} play={false} />
  ) : null
}
