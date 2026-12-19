/**
 * The fitters of the external methods of the variational matrix, put together: the stochastic variational Gaussian process
 * (`gp`) and Bayes by Backprop (`learn`), which `probprog/variational/suite` may not import. The digest and the report scripts give
 * this table to the matrix; a test of the suite does the same from the two modules.
 */
import { svgpViFitter } from '../packages/engine/src/lib/gp/index.ts'
import { bayesByBackpropViFitter } from '../packages/engine/src/lib/networks/index.ts'
import type { ViFitters } from '../packages/engine/src/lib/probprog/variational/index.ts'

/** The fitters by the kind of the setting (`method:svgp`, `method:bayes-by-backprop`). */
export const viFitters: ViFitters = { svgp: svgpViFitter, 'bayes-by-backprop': bayesByBackpropViFitter }
