/**
 * What a space takes, in words, for the messages that refuse a value outside it: a configuration of a session, an
 * argument of a probe.
 */

import type { Space } from '../space/index.ts'

/**
 * What a dimension of a space takes, in words.
 *
 * @param space - The space.
 * @returns A phrase: "an integer in [2, 400]", "one of 'a', 'b'".
 */
export function rangeText(space: Space): string {
  switch (space.kind) {
    case 'real':
      return `a number in [${space.low}, ${space.high}]`
    case 'int':
      return `an integer in [${space.low}, ${space.high}]`
    case 'choice':
      return `one of ${space.options.map((o) => JSON.stringify(o)).join(', ')}`
    case 'bool':
      return 'true or false'
    case 'multiDiscrete':
      return `${space.nvec.length} whole numbers from 0`
    case 'box':
      return `${space.shape.join(' by ')} numbers`
    default:
      return `a value of a ${space.kind} space`
  }
}
