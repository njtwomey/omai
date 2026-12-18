/**
 * The key of a probe trace: the one run of a program that reads its structure (its sites, shapes, plates and
 * supports) before anything is inferred. Its draws are a prototype, not the randomness of an inference, so a function
 * that only probes (`potentialEnergy`, `analyse`) uses this fixed key when its caller gives none, and the same
 * program always probes to the same prototype; a caller whose result depends on the prototype's values passes its own
 * key. Internal.
 */

import { type Key, key as makeKey } from '../random/index.ts'

/** The fixed key of a probe trace a caller gave no key for. */
export const PROBE_KEY: Key = makeKey(0)
