import { compile, diff, parse, simplify } from 'omai-engine/symbolic'
import { linspace } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Symbolic maths',
  lede: 'Expressions as trees: simplify, differentiate, integrate, solve, and compile to tensors.',
  body: [
    '`omai-engine/symbolic` works with expressions the way SymPy does: parse text or LaTeX into a tree, simplify it, differentiate and integrate it, solve equations, expand series, and print LaTeX. `compile` turns an expression into a function on tensors, so a formula can be plotted, differentiated again by the autodiff of part 3, or used as an objective.',
    'Below, f(x) = sin(x) e^(-x/3) is parsed, differentiated symbolically and simplified to (3 cos x - sin x) e^(-x/3) / 3, and both are compiled and drawn.',
  ],
  reading: [
    'The derivative crosses zero exactly where f has its peaks and troughs, at tan x = 3, and it decays at the same rate as f.',
  ],
  api: ['symbolic'],
  examples: ['autodiff/newton'],
  next: [
    'Print `toLatex(slope)` and compare it with the formula above.',
    'Integrate f with `integrate` and check by differentiating back.',
    'Solve `3 cos(x) - sin(x) = 0` with `solve`.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const f = parse('sin(x) * exp(-x / 3)')
  // d/dx, then simplified.
  const slope = simplify(diff(f, 'x'))
  const x = linspace(0, 12, 300)
  const curves = [
    { x, y: compile(f, ['x'])(x), name: 'f(x) = sin(x) exp(-x/3)' },
    { x, y: compile(slope, ['x'])(x), name: 'f′(x), differentiated symbolically' },
  ]
  return cartesian([lines(curves, { mode })], { mode, x: { label: 'x' }, y: { label: 'value' } })
}
// endregion
