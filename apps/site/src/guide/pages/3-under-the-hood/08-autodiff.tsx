import { checkPrimitive, grad, vmap } from 'omai-engine/autodiff'
import { exp, linspace, mul, neg, sin, square, tensor, type Value } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Automatic differentiation',
  lede: 'Any function written with tensor operations can be differentiated, to any order, on request.',
  body: [
    'Every tensor operation is a primitive with a rule for its derivative, forward (`jvp`) and reverse (`vjp`). Differentiation is opt-in, in the style of JAX: `grad(f)` is a new function that returns the gradient of `f`. Outside such a call nothing is recorded, so ordinary code pays nothing for it.',
    'The transforms compose. `grad(grad(f))` is the second derivative; `vmap(g)` maps a function over a batch of inputs, so `vmap(grad(f))` gives the derivative at many points at once. `jacobian`, `hessian` and `hvp` are built from the same two rules.',
    '`checkPrimitive` is the test every primitive passes: the reverse and forward rules against finite differences, the two against each other, the batch rule against a loop, and no input changed. It works on any function made of primitives.',
    'Below, a wave under a Gaussian envelope is differentiated twice.',
  ],
  reading: [
    'Where `f` has a peak or a trough, its first derivative crosses zero; where `f` bends most, the second derivative is largest. The legend reports the outcome of `checkPrimitive` on `f` at two points.',
  ],
  api: ['autodiff', 'tensor'],
  examples: ['autodiff/newton', 'optim/optimisers'],
  next: [
    'Replace `grad` with `jvp`: `jvp(f, x, 1)` gives the value and the derivative along 1 in one pass.',
    'Compute `hessian` of a function of two variables and compare it with `grad(grad(...))`.',
    'Write a function with `Math.sin` instead of `sin` and see what `grad` says.',
  ],
}

// region
export function figure(mode: ColourMode) {
  // A function of tensors: a wave under a Gaussian envelope.
  const f = (x: Value) => mul(sin(mul(x, 3)), exp(neg(square(x))))
  // Its derivative, and the derivative of that, as new functions.
  const df = grad(f)
  const d2f = grad(df)
  // grad differentiates a function of one point; vmap maps it over many.
  const x = linspace(-2.5, 2.5, 200)
  const slope = vmap(df)(x)
  const bend = vmap(d2f)(x)
  // The derivative rules of f, checked against finite differences.
  const check = checkPrimitive(f, [tensor([0.3, -1.2])])
  const curves = [
    { x, y: f(x), name: `f (checkPrimitive: ${check.passed ? 'passed' : 'failed'})` },
    { x, y: slope, name: "f'" },
    { x, y: bend, name: "f''", dash: 'dashed' as const },
  ]
  return cartesian([lines(curves, { mode })], { mode, x: { label: 'x' }, y: { label: 'value' } })
}
// endregion
