/**
 * A figure clock drawn live: the figure at the step a link store holds, through the ECharts backend, with the pointer
 * shared with the other figures on the store (a dotted rule on every panel on the same x scale) and a click that seeks
 * the run to the step under it.
 */

import type { ECharts as EChartsInstance } from 'echarts/core'
import { type ReactElement, useMemo, useRef } from 'react'
import type { LinkStore } from '../../figure/linking.ts'
import type { FigureClock } from '../../spec/clock.ts'
import { specToECharts } from '../../spec/echarts.ts'
import { panelAt, withLinks } from '../../spec/links.ts'
import { type ResolvedFigure, resolveFigure } from '../../spec/resolve.ts'
import { Chart } from '../Chart.tsx'
import { useLinkState } from '../interaction/useLinkState.ts'

/** Props of {@link SpecChart}. */
export interface SpecChartProps {
  /** The clock: the figure at each step. */
  readonly clock: FigureClock
  /** The store shared with the other figures: its step is drawn, its pointer is read and written. */
  readonly link: LinkStore
  /** The x scale whose values are steps of the run: a click on a panel on it seeks there (default none). */
  readonly seekScale?: string
  /** What a screen reader says of the figure (default its title). */
  readonly label?: string
}

interface ZrEvent {
  readonly offsetX: number
  readonly offsetY: number
}

/**
 * Draw a figure clock at the step of a link store, with hover and seeking shared through the store. Several
 * `SpecChart`s and a `Player` over {@link useClockPlayback} on one store play in step.
 *
 * @param props - The clock, the store, the scale that seeks and a label.
 * @returns The chart.
 * @index function React component: a figure clock drawn at a link store's step, hover linked.
 */
export function SpecChart(props: SpecChartProps): ReactElement {
  const { clock, link, seekScale } = props
  const state = useLinkState(link)
  const step = Math.min(state.step ?? clock.end(), clock.end())
  const spec = useMemo(() => clock.at(step), [clock, step])
  const resolved = useMemo(() => resolveFigure(withLinks(spec, state)), [spec, state])
  const option = useMemo(() => specToECharts(resolved), [resolved])
  const latest = useRef<ResolvedFigure>(resolved)
  latest.current = resolved
  const onInit = (chart: EChartsInstance): void => {
    const zr = chart.getZr()
    const leave = (): void =>
      link.set((s) => {
        if (s.pointer === undefined) return s
        const { pointer: _, ...rest } = s
        return rest
      })
    zr.on('mousemove', (e: ZrEvent): void => {
      const hit = panelAt(latest.current, e.offsetX, e.offsetY)
      if (hit === undefined) leave()
      else link.set({ pointer: { x: hit.x, y: hit.y, scale: hit.xScale } })
    })
    zr.on('globalout', leave)
    zr.on('click', (e: ZrEvent): void => {
      const hit = panelAt(latest.current, e.offsetX, e.offsetY)
      if (hit === undefined || seekScale === undefined || hit.xScale !== seekScale) return
      link.set({ step: Math.min(Math.max(Math.round(hit.x), clock.start), clock.end()) })
    })
  }
  return (
    <Chart
      option={option}
      figure={spec.figure}
      mode={resolved.mode}
      onInit={onInit}
      label={props.label ?? spec.title ?? 'Figure'}
    />
  )
}
