/** The words for why a decoder stopped, shared by greedy and sampled decoding and speculative decoding. */

/**
 * Why a decoding run ended.
 *
 * @param finished - What stopped it: the end-of-sequence token, the length limit, or a constraint.
 * @param maxNewTokens - The length limit.
 * @returns The reason.
 */
export const endOfDecoding = (finished: 'eos' | 'length' | 'constraint', maxNewTokens: number): string => {
  if (finished === 'eos') return 'the end-of-sequence token was produced'
  if (finished === 'constraint') return 'the constraint allows no token'
  return `the length limit of ${maxNewTokens} new tokens was reached`
}
