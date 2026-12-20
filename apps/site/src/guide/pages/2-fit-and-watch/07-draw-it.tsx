import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { svc } from 'omai-engine/svm'
import { metricSeries } from 'omai-engine/trace'
import { figure, linkStore } from 'omai-render/figure'
import { FigureFrame, Player, SpecChart, useClockPlayback, useColourMode } from 'omai-render/react'
import { figureClock, figureSpec, holdStill, lineMark, ruleMark } from 'omai-render/spec'
import type { ColourMode } from 'omai-render/theme'
import { type ReactNode, useMemo } from 'react'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Draw it',
  lede: 'A figure is a function of the step: the player moves the step, and every figure on it follows.',
  body: [
    'The chart builders of `omai-render/charts` (`cartesian`, `lines`, `points`, `band`) draw one still. To show training over time, the render package uses a figure spec: plain data of panels, marks and scales (`figureSpec`, `lineMark`, `ruleMark`), drawn by ECharts on a page or as SVG headless.',
    'A clock is the figure at step t: `figureClock(steps, (t) => spec)`. `holdStill` fixes the axes to their range over the whole run, so they do not jump as it plays. A `linkStore` holds the current step; `useClockPlayback` gives a `Player` the controls that move it, and every `SpecChart` on the same store draws that step.',
    'Below, one fit of a support vector classifier is read from its tape and drawn as two panels on one step axis: the duality gap and the number of support vectors.',
  ],
  reading: [
    'Press play or drag the slider: both panels move together. Hover a panel and the same step is marked on the other; click to jump there. The same clock can be written to a GIF or an animated SVG with `clockGif` and `clockAnimatedSvg`, which is how the examples make theirs.',
  ],
  api: ['trace', 'svm'],
  examples: ['optim/optimisers', 'mixture/gaussian-mixture'],
  next: [
    'Add a third panel with the dual objective (`solver/dual`).',
    'Draw a fixed curve instead of one cut at t, and keep only the rule moving.',
    'Look at the render reference for the other marks a panel can hold.',
  ],
}

// region
export function clockOf(mode: ColourMode) {
  const { data } = generate(moons, { knobs: { n: 120, noise: 0.25 }, key: key(0) })
  const model = svc({ kernel: 'rbf', C: 1 })
  const channels = { 'solver/gap': true, 'solver/support': true } as const
  const fitted = model.withObservables({ fit: channels }).fit(data)
  const gap = metricSeries(fitted.run, 'solver/gap')
  const support = metricSeries(fitted.run, 'solver/support')
  const upTo = (values: readonly number[], t: number) => values.slice(0, t + 1)
  // The figure at step t: two panels on one step axis, each with a rule at t.
  const clock = figureClock(gap.steps.length - 1, (t) =>
    figureSpec({
      figure: figure({ width: 640, aspect: 2.2, mode }),
      scales: {
        x: { kind: 'linear', label: 'step' },
        y: { kind: 'linear', label: 'duality gap', zero: true },
        count: { kind: 'linear', label: 'support vectors', zero: true },
      },
      legend: false,
      panels: [
        {
          id: 'gap',
          col: 0,
          marks: [
            lineMark({ x: upTo(gap.steps, t), y: upTo(gap.values, t), key: 'gap' }),
            ruleMark({ x: t, dash: 'solid', colour: 'fg' }),
          ],
        },
        {
          id: 'support',
          col: 1,
          y: 'count',
          marks: [
            lineMark({ x: upTo(support.steps, t), y: upTo(support.values, t), key: 'support' }),
            ruleMark({ x: t, dash: 'solid', colour: 'fg' }),
          ],
        },
      ],
    }),
  )
  return holdStill(clock)
}

export default function DrawIt(): ReactNode {
  const mode = useColourMode()
  // One store holds the step; the player moves it and the chart draws it.
  const link = useMemo(() => linkStore({ step: 0 }), [])
  const clock = useMemo(() => clockOf(mode), [mode])
  const controller = useClockPlayback(link, clock, { fps: 12 })
  return (
    <div className="flex flex-col gap-3">
      <FigureFrame figure={clock.at(0).figure} filename="draw-it">
        <SpecChart clock={clock} link={link} seekScale="x" />
      </FigureFrame>
      <Player controller={controller} stamp={(t) => `step ${t}`} />
    </div>
  )
}
// endregion
