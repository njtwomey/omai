/**
 * A figure clock live in React: the figure at the step of a link store, drawn by the ECharts backend, with the
 * pointer, hovered datum or scene node, selection, brush and zoom shared through the store (`linkHandlers` writes
 * them, `withLinks` draws them back), a tooltip of the marks under the pointer (`tooltipAt`, the same content for any
 * backend), and a click that seeks the run to the step under it.
 */

import type { ECharts as EChartsInstance } from 'echarts/core'
import { type ReactElement, useMemo, useRef, useState } from 'react'
import { type LinkStore, linkStore } from '../../figure/linking.ts'
import type { FigureClock } from '../../spec/clock.ts'
import { specToECharts } from '../../spec/echarts.ts'
import { linkHandlers, type Tooltip, withLinks } from '../../spec/links.ts'
import { type ResolvedFigure, resolveFigure } from '../../spec/resolve.ts'
import type { FigureSpec } from '../../spec/spec.ts'
import { Chart } from '../Chart.tsx'
import { useLinkState } from '../interaction/useLinkState.ts'
import { useStepCursor } from '../session/cursor.tsx'
import { useTokens } from '../theme.tsx'

/** Props of {@link SpecChart}. */
export interface SpecChartProps {
  /** The clock: the figure at each step. */
  readonly clock: FigureClock<FigureSpec>
  /**
   * The store shared with the other figures: its step is drawn, its pointer, hover, selection, brush and zoom are read
   * and written (default the enclosing session page's store, else one of its own).
   */
  readonly link?: LinkStore
  /** The x scale whose values are steps of the run: a click on a panel on it seeks there (default none). */
  readonly seekScale?: string
  /** A drag on a panel brushes a region shared through the store (default false). */
  readonly brush?: boolean
  /** The wheel zooms the x scale under it, shared through the store; a double click resets it (default false). */
  readonly zoom?: boolean
  /** Show a tooltip of the marks under the pointer (default true). */
  readonly tooltip?: boolean
  /** What a screen reader says of the figure (default its title). */
  readonly label?: string
}

interface ZrEvent {
  readonly offsetX: number
  readonly offsetY: number
  readonly wheelDelta?: number
}

/**
 * Draw a figure clock at the step of a link store, with hover, selection, brush, zoom and seeking shared through the
 * store. Several `SpecChart`s, `SceneView`s, `Chart`s and a `Player` over `useClockPlayback` on one store play and
 * point in step.
 *
 * @param props - The clock, the store, what the pointer does, and a label.
 * @returns The chart.
 * @index function React component: a figure clock drawn at a link store's step, hover, brush and zoom linked.
 */
export function SpecChart(props: SpecChartProps): ReactElement {
  const { clock, seekScale } = props
  const cursor = useStepCursor()
  const own = useMemo(() => linkStore(), [])
  const link = props.link ?? cursor?.link ?? own
  const state = useLinkState(link)
  const t = useTokens()
  const step = Math.min(state.step ?? clock.end(), clock.end())
  const spec = useMemo(() => clock.at(step), [clock, step])
  const resolved = useMemo(() => resolveFigure(withLinks(spec, state)), [spec, state])
  const option = useMemo(() => specToECharts(resolved, { tooltip: false }), [resolved])
  const latest = useRef<ResolvedFigure>(resolved)
  latest.current = resolved
  const [tip, setTip] = useState<{ readonly tooltip: Tooltip; readonly x: number; readonly y: number } | undefined>()
  const showTips = props.tooltip !== false
  const handlers = useMemo(
    () =>
      linkHandlers(link, () => latest.current, {
        ...(seekScale === undefined ? {} : { seekScale }),
        steps: { start: clock.start, end: () => clock.end() },
        brush: props.brush === true,
        zoom: props.zoom === true,
        onTooltip: (tooltip, x, y) => setTip(showTips && tooltip !== undefined ? { tooltip, x, y } : undefined),
      }),
    [link, seekScale, clock, props.brush, props.zoom, showTips],
  )
  const current = useRef(handlers)
  current.current = handlers
  const onInit = (chart: EChartsInstance): void => {
    const zr = chart.getZr()
    zr.on('mousemove', (e: ZrEvent): void => current.current.move(e.offsetX, e.offsetY))
    zr.on('globalout', (): void => current.current.leave())
    zr.on('mousedown', (e: ZrEvent): void => current.current.down(e.offsetX, e.offsetY))
    zr.on('mouseup', (e: ZrEvent): void => current.current.up(e.offsetX, e.offsetY))
    zr.on('click', (e: ZrEvent): void => current.current.click(e.offsetX, e.offsetY))
    zr.on('mousewheel', (e: ZrEvent): void => current.current.wheel(e.offsetX, e.offsetY, e.wheelDelta ?? 0))
    zr.on('dblclick', (): void => current.current.reset())
  }
  return (
    <div style={{ position: 'relative', width: spec.figure.width, maxWidth: '100%' }}>
      <Chart
        option={option}
        figure={spec.figure}
        mode={resolved.mode}
        onInit={onInit}
        label={props.label ?? spec.title ?? 'Figure'}
      />
      {tip === undefined ? null : (
        <div
          role="tooltip"
          style={{
            position: 'absolute',
            left: tip.x + 14,
            top: tip.y + 10,
            pointerEvents: 'none',
            background: t.bg,
            color: t.fg,
            border: `1px solid ${t.grid}`,
            borderRadius: 4,
            padding: '4px 8px',
            font: `12px ${t.font}`,
            whiteSpace: 'nowrap',
            zIndex: 2,
          }}
        >
          <div style={{ color: t.muted }}>{tip.tooltip.title}</div>
          {tip.tooltip.rows.map((r) => (
            <div key={`${r.label}:${r.value}`}>
              <span style={{ color: r.colour }}>{'\u{25cf} '}</span>
              {r.label}: <span style={{ fontVariantNumeric: 'tabular-nums' }}>{r.value}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
