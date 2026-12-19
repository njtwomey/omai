/**
 * The field panel of a session: a vector field probed at the viewed step, drawn as arrows or streamlines with its
 * nullclines and classified fixed points, and tensor paths of the tape drawn over it as a trajectory ending in its
 * current point.
 */

import type { VectorField } from 'omai-engine/exposition'
import { type ReactNode, useMemo } from 'react'
import { Chart } from '../Chart.tsx'
import { FigureChromeProvider, FigureFrame } from '../FigureFrame.tsx'
import { useColourMode } from '../theme.tsx'
import { fieldOption } from './field.ts'
import type { Panel } from './layout.ts'
import { Note, usePanelFigure, useProbe, useRun } from './RowsPanel.tsx'
import type { LiveSession } from './useSession.ts'

/**
 * A vector field at the viewed step with, when asked, trajectories of the tape over it. The axes keep the field's
 * domain, so the picture holds still while the field and the paths move; a probe that is not a `vectorField` says why
 * in the frame's caption.
 *
 * @param props - The session, the viewed step, the panel and the frame's title and file name.
 * @returns The figure.
 * @index function React component: vector field with trajectories at the viewed step.
 */
export function FieldPanel(props: {
  // biome-ignore lint/suspicious/noExplicitAny: the host is generic over methods
  readonly live: LiveSession<any, any>
  readonly panel: Extract<Panel, { kind: 'field' }>
  readonly t: number
  readonly title: string
  readonly filename: string
  /** Draw the figure's frame without its buttons (default true; the panel's provider or `PanelFigureProvider` may say). */
  readonly chrome?: boolean
}): ReactNode {
  const base = usePanelFigure()
  const { live, panel, t } = props
  const run = useRun(live)
  const mode = useColourMode()
  const probed = useProbe(live, t, panel.path, panel.args)
  const record =
    (probed.value as { kind?: unknown } | undefined)?.kind === 'vectorField' ? (probed.value as VectorField) : undefined
  const option = useMemo(
    () => (record === undefined ? undefined : fieldOption(record, panel, run, t, { mode, figure: base })),
    [record, panel, run, t, mode, base],
  )
  const problem =
    probed.error ?? (record === undefined && probed.value !== undefined ? 'the probe is not a vector field' : undefined)
  return (
    <FigureChromeProvider chrome={props.chrome}>
      <FigureFrame
        figure={base}
        title={props.title}
        filename={props.filename}
        {...(problem === undefined ? {} : { caption: <Note>unavailable: {problem}</Note> })}
      >
        {option === undefined ? <div className="h-full" /> : <Chart figure={base} option={option} />}
      </FigureFrame>
    </FigureChromeProvider>
  )
}
