/**
 * The table of the observability test of kernels. The folder has no algorithm of its own: these are the one-call forms
 * that run one of another folder's (the Weisfeiler-Lehman refinement, the k-means clustering behind Nyström
 * landmarks). Not part of the public API: `lib/kernels/observables.test.ts` reads it, with the exemptions beside it.
 */

import { pathGraph } from '../lib/graph/index.ts'
import * as kernels from '../lib/kernels/index.ts'
import { key } from '../lib/random/index.ts'
import { arange, reshape } from '../lib/tensor/index.ts'
import { type ObservableCase, pathCase } from '../lib/trace/index.ts'

const points = reshape(arange(0, 12), [6, 2])

export const cases: readonly ObservableCase[] = [
  pathCase('wlSubtreeKernel', (tracer, policy) =>
    kernels.wlSubtreeKernel([pathGraph(3), pathGraph(4)], undefined, { iterations: 2, tracer, policy }),
  ),
  pathCase('nystroem', (tracer, policy) =>
    kernels.nystroem(kernels.rbfKernel(), points, { sampling: 'kmeans', nComponents: 2, key: key(0), tracer, policy }),
  ),
]

export const notCovered: Readonly<Record<string, string>> = {}
