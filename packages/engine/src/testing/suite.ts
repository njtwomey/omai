// A golden-test suite over a fixture: one `it` per case, dispatching on the case's `fn`. Node only; not published.
import { describe, expect, it } from 'vitest'
import type { Tensor, Value } from '../lib/tensor/index.ts'
import { decode, expectMatches, type GoldenCase, loadFixture } from './golden.ts'

/** Case parameters as plain JSON (tensors decoded). */
export type Params = Readonly<Record<string, unknown>>

/** A case's decoded inputs: at least two by type (absent ones are undefined at run time and fail loudly). */
export type Inputs = readonly [Tensor, Tensor, ...(Tensor | undefined)[]]

/** Compute a case's output from its decoded inputs and parameters. */
export type CaseFn = (inputs: Inputs, params: Params, c: GoldenCase) => Value | number | string

/** Decode a case's parameters: encoded tensors become tensors, everything else passes through. */
export function decodeParams(params: Params): Params {
  return Object.fromEntries(Object.entries(params).map(([k, v]) => [k, decode(v)]))
}

/**
 * Register one test per case of a fixture: `fns[c.fn]` computes the output, which must match within the case's
 * tolerances (string outputs must be equal). Unknown function names fail their test. `only` keeps the cases of the
 * named functions (a second suite over a fixture that another file checks in full).
 */
export function goldenSuite(
  title: string,
  fixture: string,
  fns: Readonly<Record<string, CaseFn>>,
  only?: readonly string[],
): void {
  describe(title, () => {
    for (const c of loadFixture(fixture).cases) {
      if (only !== undefined && !only.includes(c.fn)) continue
      it(c.name, () => {
        const f = fns[c.fn]
        if (f === undefined) throw new Error(`no function ${c.fn}`)
        const inputs = c.inputs.map((x) => decode(x) as Tensor) as unknown as Inputs
        const got = f(inputs, decodeParams(c.params), c)
        if (typeof got === 'string') expect(got).toBe(c.output)
        else expectMatches(got, c.output, c.rtol, c.atol, c.name)
      })
    }
  })
}
