/**
 * The exemptions of the observability test of explain. Generated: see docs/observability/README.md.
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = { rules: [], floors: [] }
