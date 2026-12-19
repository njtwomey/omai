import { add, arange, div, exp, mul, neg, sin, toFlat } from 'omai-engine/tensor'
import { figure, linkStore } from 'omai-render/figure'
import { FigureFrame, Player, SpecChart, useClockPlayback, useColourMode } from 'omai-render/react'
import { clockOfClocks, figureClock, figureSpec, lineMark, mapClock, ruleMark, spanRates } from 'omai-render/spec'
import { type ReactNode, useMemo } from 'react'
import type { Recipe } from '../../recipe.ts'

export const recipe: Recipe = {
  title: 'Two runs on one player',
  question: 'How do I play two runs of different lengths side by side with one playhead?',
  explain:
    '`clockOfClocks` puts several figure clocks on one step axis: at each outer step it reads every clock at its own step, and `spanRates` stretches a short run so both end together (here a run of 120 steps beside one of 30, which moves one step for every four). One `Player` drives the outer clock through `useClockPlayback`, and `mapClock` gives each `SpecChart` its part. A live clock in the set would hold the others at its head.',
}

const LONG = 120
const SHORT = 30

// A toy run of n steps: exp(-t / rate) with a wobble, drawn up to step t with a playhead.
function run(n: number, rate: number, title: string, mode: 'light' | 'dark') {
  const t = arange(n)
  const y = toFlat(add(exp(neg(div(t, rate))), mul(sin(t), 0.02)))
  const x = toFlat(t)
  return figureClock(n - 1, (at) =>
    figureSpec({
      figure: figure({ width: 380, aspect: 1.4, mode }),
      title: `${title}, step ${at}`,
      scales: { x: { kind: 'linear', domain: [0, n - 1], label: 'step' }, y: { kind: 'linear', domain: [0, 1.05] } },
      panels: [
        {
          id: 'p',
          marks: [lineMark({ x: x.slice(0, at + 1), y: y.slice(0, at + 1) }), ruleMark({ x: at, colour: 'fg' })],
        },
      ],
    }),
  )
}

export default function TwoRunsRecipe(): ReactNode {
  const mode = useColourMode()
  const link = useMemo(() => linkStore({ step: 0 }), [])
  const { both, long, short } = useMemo(() => {
    const clocks = { long: run(LONG, 30, 'long run', mode), short: run(SHORT, 6, 'short run', mode) }
    const both = clockOfClocks(clocks, { rates: spanRates({ long: LONG, short: SHORT }) })
    return { both, long: mapClock(both, (r) => r.long), short: mapClock(both, (r) => r.short) }
  }, [mode])
  const controller = useClockPlayback(link, both, { fps: 30 })
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-4">
        <FigureFrame figure={long.at(0).figure} filename="long-run" title="Long run">
          <SpecChart clock={long} link={link} />
        </FigureFrame>
        <FigureFrame figure={short.at(0).figure} filename="short-run" title="Short run">
          <SpecChart clock={short} link={link} />
        </FigureFrame>
      </div>
      <Player
        controller={controller}
        stamp={(f) => `step ${f}: long ${both.local('long', f)}, short ${both.local('short', f)}`}
      />
    </div>
  )
}
