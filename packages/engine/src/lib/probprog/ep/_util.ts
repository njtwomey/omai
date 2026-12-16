/**
 * The small helpers the atoms of this folder share, among them `once` (a value computed the first time it is asked
 * for: a reference grid that a calibration over many seeds never reads). Not exported from the folder; a helper that
 * more than one file needs lives here and not in a copy.
 */

export { once } from '../../base/index.ts'
