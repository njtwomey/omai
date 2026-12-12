import { key, normal } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import { cartesian, columns, lines, segments } from 'omai-render/charts'
import { figure, fitRange } from 'omai-render/figure'
import {
  Chart,
  ControlPanel,
  FigureFrame,
  NumberField,
  SeedInput,
  useColourMode,
  useHeldRange,
} from 'omai-render/react'
import { type ReactNode, useMemo, useState } from 'react'
import type { Recipe } from '../../recipe.ts'

export const recipe: Recipe = {
  title: 'Columns, segments and an axis that holds still',
  question: 'How do I draw bars of heights I already have, and residual sticks, without the axis jumping?',
  explain:
    '`columns(series)` draws bars of given heights at given positions on a value axis and `segments(list)` draws many separate line segments as one legend entry. `useHeldRange(fit, key)` keeps the axis from shrinking while the noise changes, and restarts when the seed changes. Toy residuals about a line.',
}

const FIGURE = figure({ width: 680, height: 420 })
const AT = Array.from({ length: 12 }, (_, i) => i + 1)

export default function ColumnsAndSegments(): ReactNode {
  const mode = useColourMode()
  const [noise, setNoise] = useState(1)
  const [seed, setSeed] = useState(0)
  const residuals = useMemo(() => (toArray(normal(key(seed), [12])) as number[]).map((z) => noise * z), [noise, seed])
  const y = useHeldRange(fitRange([0, ...residuals]), seed)
  const option = useMemo(
    () =>
      cartesian(
        [
          columns([{ x: AT, height: residuals, name: 'residual', width: 0.5 }], { mode }),
          segments(
            residuals.map((r, i) => ({ from: [i + 0.65, r], to: [i + 1.35, r] })),
            { mode, name: 'height', colour: 'fg' },
          ),
          lines([{ x: [0.5, 12.5], y: [0, 0], name: 'fit', dash: 'dashed', colour: 'muted' }], { mode }),
        ],
        { mode, x: { label: 'observation' }, y: { label: 'residual', limits: y } },
      ),
    [residuals, y, mode],
  )
  return (
    <div className="flex flex-col gap-3">
      <ControlPanel columns={2}>
        <NumberField label="noise" value={noise} onChange={setNoise} min={0.1} max={3} step={0.1} />
        <SeedInput value={seed} onChange={setSeed} />
      </ControlPanel>
      <FigureFrame figure={FIGURE} filename="columns-and-segments">
        <Chart option={option} figure={FIGURE} />
      </FigureFrame>
    </div>
  )
}
