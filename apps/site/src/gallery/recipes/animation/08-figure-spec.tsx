import { add, arange, div, exp, mul, neg, sin, sub, toFlat } from 'omai-engine/tensor'
import { figure, linkStore } from 'omai-render/figure'
import { FigureFrame, Player, SpecChart, useClockPlayback, useColourMode } from 'omai-render/react'
import { bandMark, type FigureClock, figureClock, figureSpec, holdStill, lineMark, ruleMark } from 'omai-render/spec'
import { type ReactNode, useMemo } from 'react'
import type { Recipe } from '../../recipe.ts'

export const recipe: Recipe = {
  title: 'Figure specs in step',
  question: 'How do I play several figures of one run together, with one playhead, linked hover and click to seek?',
  explain:
    'A figure clock (`omai-render/spec`) is the figure at step t: a plain spec of panels, marks and scales that the backends draw. `SpecChart` draws a clock at the step a `linkStore` holds and `useClockPlayback` gives a `Player` the controller that moves that step, so every figure on the store plays, scrubs and hovers together. Hover a panel and the same step is marked on every panel on its scale; click a panel to seek there. Here three toy curves decay at different rates.',
}

const STEPS = 120
const RATES = [20, 40, 80]
const t = arange(STEPS + 1)
const steps = toFlat(t)
// Three toy curves, exp(-t / rate) with a small wobble, and a band round the first.
const wobble = mul(sin(div(t, 4)), 0.03)
const decays = RATES.map((rate) => add(exp(neg(div(t, rate))), wobble))
const curves = decays.map((d) => toFlat(d))
const lower = toFlat(sub(decays[0] ?? t, 0.1))
const upper = toFlat(add(decays[0] ?? t, 0.1))
const upTo = (values: readonly number[], at: number): number[] => values.slice(0, at + 1)

function clocks(mode: 'light' | 'dark'): { readonly main: FigureClock; readonly grid: FigureClock } {
  const fast = curves[0] ?? []
  const main = figureClock(STEPS, (at) =>
    figureSpec({
      figure: figure({ width: 420, aspect: 1.4, mode }),
      title: 'fast curve with a band',
      scales: { x: { kind: 'linear', label: 'step' }, y: { kind: 'linear', label: 'value', zero: true } },
      panels: [
        {
          id: 'main',
          marks: [
            bandMark({
              x: upTo(steps, at),
              lower: upTo(lower, at),
              upper: upTo(upper, at),
              key: 'fast',
            }),
            lineMark({ x: upTo(steps, at), y: upTo(fast, at), key: 'fast' }),
            ruleMark({ x: at, dash: 'solid', colour: 'fg' }),
          ],
        },
      ],
    }),
  )
  const grid = figureClock(STEPS, (at) =>
    figureSpec({
      figure: figure({ width: 420, aspect: 1.4, mode }),
      title: 'three rates, shared axes',
      legend: false,
      scales: { x: { kind: 'linear', label: 'step' }, y: { kind: 'linear', zero: true } },
      panels: curves.map((c, k) => ({
        id: `rate${k}`,
        row: k,
        title: `rate ${RATES[k]}`,
        marks: [
          lineMark({ x: upTo(steps, at), y: upTo(c, at), key: `rate ${k}` }),
          ruleMark({ x: at, dash: 'solid', colour: 'fg' }),
        ],
      })),
    }),
  )
  return { main: holdStill(main), grid: holdStill(grid) }
}

export default function FigureSpecRecipe(): ReactNode {
  const mode = useColourMode()
  const link = useMemo(() => linkStore({ step: 0 }), [])
  const { main, grid } = useMemo(() => clocks(mode), [mode])
  const controller = useClockPlayback(link, main, { fps: 30 })
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-4">
        <FigureFrame figure={main.at(0).figure} filename="fast-curve" title="One curve">
          <SpecChart clock={main} link={link} seekScale="x" />
        </FigureFrame>
        <FigureFrame figure={grid.at(0).figure} filename="three-rates" title="Three rates">
          <SpecChart clock={grid} link={link} seekScale="x" />
        </FigureFrame>
      </div>
      <Player controller={controller} stamp={(f) => `step ${f}`} />
    </div>
  )
}
