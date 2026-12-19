/**
 * The generic figure panel of a session layout: the figure the page registered under the panel's name, drawn at the
 * page's step by `SpecChart` on the page's link store (or on the step cursor of the panels), so it plays, scrubs,
 * hovers, brushes and zooms with every other figure of the page; and the frame every chart panel of a layout plays its
 * figure clock in.
 */

import type { Tensor } from 'omai-engine/tensor'
import { type ReactNode, useMemo } from 'react'
import type { Figure } from '../../figure/figure.ts'
import { type FigureClock, mapClock } from '../../spec/clock.ts'
import type { FigureSpec } from '../../spec/spec.ts'
import { FigureFrame } from '../FigureFrame.tsx'
import { SpecChart } from '../spec/SpecChart.tsx'
import { useColourMode } from '../theme.tsx'
import { drawableSpec, type PanelFigure, panelFigureClock } from './figures.ts'
import type { Panel } from './layout.ts'
import { Note, usePanelFigure } from './RowsPanel.tsx'
import type { LiveSession } from './useSession.ts'

/**
 * A `figure` panel: the registered figure over the session, at the viewed step, in the panel's frame. Says so in its
 * frame when the page registered no figure of that name, or when the figure could not be built.
 *
 * @param props - The session, the panel, the registered figure, the frame's title and file name, the page's rows and the
 *   variant's label.
 * @returns The framed figure.
 * @index function React component: the generic figure panel of a session layout, on the page's clock and link store.
 */
export function SessionFigurePanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: Extract<Panel, { kind: 'figure' }>
  readonly entry: PanelFigure | undefined
  readonly title: string
  readonly filename: string
  readonly x?: Tensor
  readonly y?: Tensor
  readonly label?: string
}): ReactNode {
  const base = usePanelFigure()
  const mode = useColourMode()
  const fig = useMemo(() => (base.mode === mode ? base : { ...base, mode }), [base, mode])
  const { live, panel, entry, x, y, label } = props
  const argsKey = JSON.stringify(panel.args ?? null)
  // biome-ignore lint/correctness/useExhaustiveDependencies: the tape changes with the version; args by content
  const clock = useMemo(
    () =>
      entry === undefined
        ? undefined
        : mapClock(
            panelFigureClock(entry, {
              session: live.session,
              figure: fig,
              ...(panel.args === undefined ? {} : { args: panel.args }),
              ...(x === undefined ? {} : { x }),
              ...(y === undefined ? {} : { y }),
              ...(label === undefined ? {} : { label }),
              ...(panel.hold === undefined ? {} : { hold: panel.hold }),
            }),
            (d) => drawableSpec(d, fig),
          ),
    [entry, live.session, live.version, fig, argsKey, panel.hold, x, y, label],
  )
  const problem = useMemo(() => {
    if (clock === undefined) return `no figure named '${panel.name}' (give it in the figures of SessionPanels)`
    try {
      clock.at(clock.end())
      return undefined
    } catch (e) {
      return e instanceof Error ? e.message : String(e)
    }
  }, [clock, panel.name])
  if (clock === undefined || problem !== undefined)
    return (
      <FigureFrame figure={fig} title={props.title} filename={props.filename} caption={<Note>{problem}</Note>}>
        <div className="h-full" />
      </FigureFrame>
    )
  return (
    <PlayedFigure
      clock={clock}
      figure={fig}
      title={props.title}
      filename={props.filename}
      {...(panel.seek === undefined ? {} : { seekScale: panel.seek })}
    />
  )
}

/**
 * A panel's figure clock played on the session's step: the figure frame (title, exports) around a `SpecChart` that
 * draws the clock at the viewed step and seeks on a click. Every chart panel of a session layout is one: the
 * `figure` panel and the tape panels (curves, sweeps, series, trajectories, tensors).
 *
 * @param props - The clock, the figure, the title and file name, a caption, and how a click seeks.
 * @returns The panel.
 * @index function React component: a panel's figure clock played on the session's step cursor.
 */
export function PlayedFigure(props: {
  readonly clock: FigureClock<FigureSpec>
  readonly figure: Figure
  readonly title: string
  readonly filename: string
  readonly caption?: ReactNode
  /** The scale a click reads (see `SpecChart`). */
  readonly seekScale?: string
  /** The step a clicked value seeks (see `SpecChart`). */
  readonly seekStep?: (value: number) => number | undefined
}): ReactNode {
  return (
    <FigureFrame
      figure={props.figure}
      title={props.title}
      filename={props.filename}
      {...(props.caption === undefined ? {} : { caption: props.caption })}
    >
      <SpecChart
        clock={props.clock}
        label={props.title}
        {...(props.seekScale === undefined ? {} : { seekScale: props.seekScale })}
        {...(props.seekStep === undefined ? {} : { seekStep: props.seekStep })}
      />
    </FigureFrame>
  )
}
