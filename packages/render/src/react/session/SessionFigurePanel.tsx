/**
 * The generic figure panel of a session layout: the figure the page registered under the panel's name, drawn at the
 * page's step by `SpecChart` on the page's link store (or on the step cursor of the panels), so it plays, scrubs,
 * hovers, brushes and zooms with every other figure of the page.
 */

import type { Tensor } from 'omai-engine/tensor'
import { type ReactNode, useMemo } from 'react'
import { mapClock } from '../../spec/clock.ts'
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
    <FigureFrame figure={fig} title={props.title} filename={props.filename}>
      <SpecChart clock={clock} label={props.title} {...(panel.seek === undefined ? {} : { seekScale: panel.seek })} />
    </FigureFrame>
  )
}
