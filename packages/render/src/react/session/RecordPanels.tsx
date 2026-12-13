/**
 * The panels of a session that draw one record probed at the viewed step with its own view: a strip, a marked table,
 * a grid of small images, a graph whose looks follow the run. Each says in its frame why when the probe fails or is not
 * a record of the kind it draws.
 */

import type { Exposition, ExpositionKind } from 'omai-engine/exposition'
import { type ReactNode, useMemo } from 'react'
import { imageGridFigure } from '../../views/images.ts'
import { stripAspect } from '../../views/strips.ts'
import { FigureChromeProvider, FigureFrame } from '../FigureFrame.tsx'
import { AudioView } from '../views/audio.tsx'
import { EquationFitView } from '../views/equation-fit.tsx'
import { ImageGridView } from '../views/images.tsx'
import { LandscapeSliceView } from '../views/landscape-slice.tsx'
import { MarkedTableView } from '../views/marked-tables.tsx'
import { PointsStepsView } from '../views/points-steps.tsx'
import { SampleGridView } from '../views/sample-grid.tsx'
import { SceneStepsView } from '../views/scene-steps.tsx'
import { StabilityRegionView } from '../views/stability-region.tsx'
import { StripView } from '../views/strips.tsx'
import { StructureStepsView } from '../views/structure-steps.tsx'
import { TranscriptView } from '../views/transcript.tsx'
import { useStepCursor } from './cursor.tsx'
import type { Panel } from './layout.ts'
import { Note, reshaped, usePanelFigure, useProbe } from './RowsPanel.tsx'
import type { LiveSession } from './useSession.ts'

type Recorded<K extends ExpositionKind> = Extract<Exposition, { kind: K }>

// The probe at the viewed step as a record of one kind, or why not.
function useRecord<K extends ExpositionKind>(
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  live: LiveSession<any, any>,
  t: number,
  kind: K,
  path: string,
  args: Parameters<typeof useProbe>[3],
): { readonly record?: Recorded<K>; readonly problem?: string } {
  const probed = useProbe(live, t, path, args)
  if ((probed.value as { kind?: unknown } | undefined)?.kind === kind) return { record: probed.value as Recorded<K> }
  if (probed.error !== undefined) return { problem: probed.error }
  return probed.value === undefined ? {} : { problem: `the probe is not a ${kind} record` }
}

// A frame saying why nothing is drawn yet.
function Nothing(props: {
  readonly title: string
  readonly filename: string
  readonly problem?: string
  readonly chrome?: boolean
}): ReactNode {
  const base = usePanelFigure()
  return (
    <FigureFrame
      figure={base}
      title={props.title}
      filename={props.filename}
      {...(props.chrome === undefined ? {} : { chrome: props.chrome })}
      caption={<Note>{props.problem === undefined ? 'nothing recorded yet' : `unavailable: ${props.problem}`}</Note>}
    >
      <div className="h-full" />
    </FigureFrame>
  )
}

// The equation panel's figure is taller than the others (500 against 320 pixels by default): the expressions, the table
// of terms, the curve and the residual strip stacked.
const TALL_RATIO = 500 / 320

/**
 * A strip probed at the viewed step: tokens on x, a row of cells per track, tags, the chosen path and marks.
 *
 * @param props - The session, the viewed step, the panel and the frame's title and file name.
 * @returns The figure.
 * @index function React component: token strip at the viewed step.
 */
export function StripPanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: Extract<Panel, { kind: 'strip' }>
  readonly t: number
  readonly title: string
  readonly filename: string
  /** Draw the figure's frame without its buttons (default true; the panel's provider or `PanelFigureProvider` may say). */
  readonly chrome?: boolean
}): ReactNode {
  const base = usePanelFigure()
  const { record, problem } = useRecord(props.live, props.t, 'strip', props.panel.path, props.panel.args)
  // The width is the session panels' figure width, whatever the record's shape.
  const fig = useMemo(
    () => (record === undefined ? base : reshaped(base, { aspect: stripAspect(record) })),
    [record, base],
  )
  if (record === undefined) return <Nothing {...props} {...(problem === undefined ? {} : { problem })} />
  return (
    <FigureChromeProvider chrome={props.chrome}>
      <StripView record={record} figure={fig} title={props.title} filename={props.filename} />
    </FigureChromeProvider>
  )
}

/**
 * A marked table probed at the viewed step.
 *
 * @param props - The session, the viewed step, the panel and the frame's title and file name.
 * @returns The figure.
 * @index function React component: marked table at the viewed step.
 */
export function TablePanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: Extract<Panel, { kind: 'table' }>
  readonly t: number
  readonly title: string
  readonly filename: string
  /** Draw the figure's frame without its buttons (default true; the panel's provider or `PanelFigureProvider` may say). */
  readonly chrome?: boolean
}): ReactNode {
  const base = usePanelFigure()
  const { record, problem } = useRecord(props.live, props.t, 'markedTable', props.panel.path, props.panel.args)
  if (record === undefined) return <Nothing {...props} {...(problem === undefined ? {} : { problem })} />
  return (
    <FigureChromeProvider chrome={props.chrome}>
      <MarkedTableView record={record} figure={base} title={props.title} filename={props.filename} />
    </FigureChromeProvider>
  )
}

/**
 * Small images probed at the viewed step as a grid: a row per group, captions under the images.
 *
 * @param props - The session, the viewed step, the panel and the frame's title and file name.
 * @returns The figure.
 * @index function React component: image grid at the viewed step.
 */
export function ImagesPanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: Extract<Panel, { kind: 'images' }>
  readonly t: number
  readonly title: string
  readonly filename: string
  /** Draw the figure's frame without its buttons (default true; the panel's provider or `PanelFigureProvider` may say). */
  readonly chrome?: boolean
}): ReactNode {
  const base = usePanelFigure()
  const { panel, t } = props
  const { record, problem } = useRecord(props.live, t, 'imageSteps', panel.path, panel.args)
  const fig = useMemo(
    () =>
      record === undefined ? base : { ...imageGridFigure(record, base.width, panel.columns), fontSize: base.fontSize },
    [record, panel.columns, base],
  )
  if (record === undefined) return <Nothing {...props} {...(problem === undefined ? {} : { problem })} />
  return (
    <FigureChromeProvider chrome={props.chrome}>
      <ImageGridView
        record={record}
        step={t}
        figure={fig}
        title={props.title}
        filename={props.filename}
        {...(panel.columns === undefined ? {} : { columns: panel.columns })}
      />
    </FigureChromeProvider>
  )
}

/**
 * A graph probed at the viewed step: its nodes and edges looking as the latest recorded step at or before it says.
 *
 * @param props - The session, the viewed step, the panel and the frame's title and file name.
 * @returns The figure.
 * @index function React component: graph at the viewed step.
 */
export function GraphPanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: Extract<Panel, { kind: 'graph' }>
  readonly t: number
  readonly title: string
  readonly filename: string
  /** Draw the figure's frame without its buttons (default true; the panel's provider or `PanelFigureProvider` may say). */
  readonly chrome?: boolean
}): ReactNode {
  const base = usePanelFigure()
  const { panel, t } = props
  const { record, problem } = useRecord(props.live, t, 'structureSteps', panel.path, panel.args)
  if (record === undefined) return <Nothing {...props} {...(problem === undefined ? {} : { problem })} />
  return (
    <FigureChromeProvider chrome={props.chrome}>
      <StructureStepsView
        record={record}
        step={t}
        figure={base}
        title={props.title}
        filename={props.filename}
        {...(panel.layout === undefined ? {} : { layout: panel.layout })}
      />
    </FigureChromeProvider>
  )
}

/**
 * A point set probed at the viewed step: the points so far on axes that hold still, or a cloud to orbit.
 *
 * @param props - The session, the viewed step, the panel and the frame's title and file name.
 * @returns The figure.
 * @index function React component: point set at the viewed step.
 */
export function PointsPanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: Extract<Panel, { kind: 'points' }>
  readonly t: number
  readonly title: string
  readonly filename: string
  /** Draw the figure's frame without its buttons (default true; the panel's provider or `PanelFigureProvider` may say). */
  readonly chrome?: boolean
}): ReactNode {
  const base = usePanelFigure()
  const { record, problem } = useRecord(props.live, props.t, 'pointsSteps', props.panel.path, props.panel.args)
  if (record === undefined) return <Nothing {...props} {...(problem === undefined ? {} : { problem })} />
  const { colour, fade, camera } = props.panel
  return (
    <FigureChromeProvider chrome={props.chrome}>
      <PointsStepsView
        record={record}
        step={props.t}
        figure={base}
        title={props.title}
        filename={props.filename}
        {...(colour === undefined ? {} : { colour })}
        {...(fade === undefined ? {} : { fade })}
        {...(camera === undefined ? {} : { camera })}
      />
    </FigureChromeProvider>
  )
}

/**
 * A scene probed at the viewed step: the latest scene recorded at or before it.
 *
 * @param props - The session, the viewed step, the panel and the frame's title and file name.
 * @returns The figure.
 * @index function React component: scene at the viewed step.
 */
export function ScenePanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: Extract<Panel, { kind: 'scene' }>
  readonly t: number
  readonly title: string
  readonly filename: string
  /** Draw the figure's frame without its buttons (default true; the panel's provider or `PanelFigureProvider` may say). */
  readonly chrome?: boolean
}): ReactNode {
  const base = usePanelFigure()
  const { record, problem } = useRecord(props.live, props.t, 'sceneSteps', props.panel.path, props.panel.args)
  if (record === undefined) return <Nothing {...props} {...(problem === undefined ? {} : { problem })} />
  return (
    <FigureChromeProvider chrome={props.chrome}>
      <SceneStepsView record={record} step={props.t} figure={base} title={props.title} filename={props.filename} />
    </FigureChromeProvider>
  )
}

/**
 * A slice through a loss landscape probed at the viewed step: a curve or contours with the iterates over them.
 *
 * @param props - The session, the viewed step, the panel and the frame's title and file name.
 * @returns The figure.
 * @index function React component: loss-landscape slice with iterates.
 */
export function LandscapePanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: Extract<Panel, { kind: 'landscape' }>
  readonly t: number
  readonly title: string
  readonly filename: string
  /** Draw the figure's frame without its buttons (default true; the panel's provider or `PanelFigureProvider` may say). */
  readonly chrome?: boolean
}): ReactNode {
  const base = usePanelFigure()
  const { panel, t } = props
  const { record, problem } = useRecord(props.live, t, 'landscapeSlice', panel.path, panel.args)
  if (record === undefined) return <Nothing {...props} {...(problem === undefined ? {} : { problem })} />
  return (
    <FigureChromeProvider chrome={props.chrome}>
      <LandscapeSliceView
        record={record}
        figure={base}
        title={props.title}
        filename={props.filename}
        {...(panel.surface === undefined ? {} : { surface: panel.surface })}
      />
    </FigureChromeProvider>
  )
}

/**
 * The region of absolute stability probed at the viewed step, with the eigenvalues times the step size marked.
 *
 * @param props - The session, the viewed step, the panel and the frame's title and file name.
 * @returns The figure.
 * @index function React component: stability region at the viewed step.
 */
export function StabilityPanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: Extract<Panel, { kind: 'stability' }>
  readonly t: number
  readonly title: string
  readonly filename: string
  /** Draw the figure's frame without its buttons (default true; the panel's provider or `PanelFigureProvider` may say). */
  readonly chrome?: boolean
}): ReactNode {
  const base = usePanelFigure()
  const { record, problem } = useRecord(props.live, props.t, 'stabilityRegion', props.panel.path, props.panel.args)
  if (record === undefined) return <Nothing {...props} {...(problem === undefined ? {} : { problem })} />
  return (
    <FigureChromeProvider chrome={props.chrome}>
      <StabilityRegionView record={record} figure={base} title={props.title} filename={props.filename} />
    </FigureChromeProvider>
  )
}

/**
 * A fitted equation probed at the viewed step, beside the truth with its residual.
 *
 * @param props - The session, the viewed step, the panel and the frame's title and file name.
 * @returns The figure.
 * @index function React component: fitted equation against the truth.
 */
export function EquationPanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: Extract<Panel, { kind: 'equation' }>
  readonly t: number
  readonly title: string
  readonly filename: string
  /** Draw the figure's frame without its buttons (default true; the panel's provider or `PanelFigureProvider` may say). */
  readonly chrome?: boolean
}): ReactNode {
  const base = usePanelFigure()
  const tall = useMemo(() => reshaped(base, { height: Math.round(base.height * TALL_RATIO) }), [base])
  const { record, problem } = useRecord(props.live, props.t, 'equationFit', props.panel.path, props.panel.args)
  if (record === undefined) return <Nothing {...props} {...(problem === undefined ? {} : { problem })} />
  return (
    <FigureChromeProvider chrome={props.chrome}>
      <EquationFitView record={record} figure={tall} title={props.title} filename={props.filename} />
    </FigureChromeProvider>
  )
}

/**
 * An audio clip probed at the viewed step: waveform, spectrogram and a playhead locked to the step cursor, which a click
 * on the picture and the sound playing both move.
 *
 * @param props - The session, the viewed step, the panel and the frame's title and file name.
 * @returns The figure.
 * @index function React component: audio clip with a playhead on the step cursor.
 */
export function AudioPanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: Extract<Panel, { kind: 'audio' }>
  readonly t: number
  readonly title: string
  readonly filename: string
  /** Draw the figure's frame without its buttons (default true; the panel's provider or `PanelFigureProvider` may say). */
  readonly chrome?: boolean
}): ReactNode {
  const { record, problem } = useRecord(props.live, props.t, 'audio', props.panel.path, props.panel.args)
  const cursor = useStepCursor()
  if (record === undefined) return <Nothing {...props} {...(problem === undefined ? {} : { problem })} />
  return (
    <FigureChromeProvider chrome={props.chrome}>
      <AudioView
        record={record}
        step={props.t}
        title={props.title}
        filename={props.filename}
        onStep={(s) => cursor?.scrub(Math.min(s, cursor.head))}
      />
    </FigureChromeProvider>
  )
}

/**
 * A transcript probed at the viewed step: tokens in turns with the highlight of a track and the emitted token marked.
 *
 * @param props - The session, the viewed step, the panel and the frame's title and file name.
 * @returns The figure.
 * @index function React component: transcript tokens at the viewed step.
 */
export function TranscriptPanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: Extract<Panel, { kind: 'transcript' }>
  readonly t: number
  readonly title: string
  readonly filename: string
  /** Draw the figure's frame without its buttons (default true; the panel's provider or `PanelFigureProvider` may say). */
  readonly chrome?: boolean
}): ReactNode {
  const base = usePanelFigure()
  const { record, problem } = useRecord(props.live, props.t, 'transcript', props.panel.path, props.panel.args)
  if (record === undefined) return <Nothing {...props} {...(problem === undefined ? {} : { problem })} />
  return (
    <FigureChromeProvider chrome={props.chrome}>
      <TranscriptView record={record} figure={base} title={props.title} filename={props.filename} />
    </FigureChromeProvider>
  )
}

/**
 * Samples over training probed at the viewed step: the grid of the viewed step with a filmstrip of earlier ones.
 *
 * @param props - The session, the viewed step, the panel and the frame's title and file name.
 * @returns The figure.
 * @index function React component: generated samples over training.
 */
export function SamplesPanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: Extract<Panel, { kind: 'samples' }>
  readonly t: number
  readonly title: string
  readonly filename: string
  /** Draw the figure's frame without its buttons (default true; the panel's provider or `PanelFigureProvider` may say). */
  readonly chrome?: boolean
}): ReactNode {
  const { panel, t } = props
  const { record, problem } = useRecord(props.live, t, 'sampleGrid', panel.path, panel.args)
  if (record === undefined) return <Nothing {...props} {...(problem === undefined ? {} : { problem })} />
  return (
    <FigureChromeProvider chrome={props.chrome}>
      <SampleGridView
        record={record}
        step={t}
        title={props.title}
        filename={props.filename}
        {...(panel.filmstrip === undefined ? {} : { filmstrip: panel.filmstrip })}
      />
    </FigureChromeProvider>
  )
}
