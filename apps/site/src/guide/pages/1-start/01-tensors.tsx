import { createContext } from 'omai-engine/context'
import { normal } from 'omai-engine/random'
import { arange, cumsum, neg, sqrt, toArray } from 'omai-engine/tensor'
import { band, cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Tensors and randomness',
  lede: 'Numbers live in tensors, and every random draw comes from a key you can name and repeat.',
  body: [
    'A tensor is an array of numbers with a shape. `tensor`, `zeros`, `arange` and `linspace` make one; arithmetic (`add`, `mul`, `sqrt`), reductions (`sum`, `mean`, `cumsum`) and shape operations (`reshape`, `stack`) make new ones. Outside a gradient nothing is recorded: a tensor is a plain array.',
    'Randomness is explicit. `key(seed)` is an immutable value; `split` derives new keys from it, and every sampler (`normal`, `uniform`, `choice`) takes a key and a shape. The same key gives the same numbers on every run.',
    "A context holds one seed and derives a key for each name you ask for, as `ctx.key('steps')`. Code that draws for different purposes asks for different names, so two uses never share a stream by accident.",
    'The code below draws a [3, 200] tensor of normal steps, sums each row into a random walk, and draws the walks over the band of plus and minus the square root of the step.',
  ],
  reading: [
    'Each line is one row of the tensor. The band is the standard deviation of a sum of t standard normal steps, the square root of t: most of the time the walks stay inside it. Reload the page and the walks are the same, because the seed is.',
  ],
  api: ['tensor', 'random', 'context'],
  examples: ['dynamics/ode', 'sampling/hmc'],
  next: [
    'Change the seed in `createContext` and reload: new walks, the same band.',
    'Draw the steps from `uniform` instead of `normal`: the walks are narrower than the band. By how much?',
    'Sum along axis 0 instead of axis 1 and look at the shape of the result.',
  ],
}

// region
export function figure(mode: ColourMode) {
  // One seed; the context derives a key for each named use of randomness.
  const ctx = createContext({ seed: 7 })
  // Three walks of 200 steps: a [3, 200] tensor of standard normal steps.
  const steps = normal(ctx.key('steps'), [3, 200])
  // Each walk is the running sum of its row.
  const walks = cumsum(steps, 1)
  // The spread a walk is expected to reach after t steps: the square root of t.
  const t = arange(1, 201)
  const spread = sqrt(t)
  const rows = toArray(walks) as number[][]
  const curves = rows.map((y, i) => ({ x: t, y, name: `walk ${i + 1}` }))
  const area = { x: t, lower: neg(spread), upper: spread, name: 'plus or minus √t', colour: 'muted' }
  const expected = band([area], { mode })
  return cartesian([expected, lines(curves, { mode })], {
    mode,
    x: { label: 'step' },
    y: { label: 'position' },
  })
}
// endregion
