# Observability audit: information

Written 2026-12-16 on branch `agent-o22-gaps`: audit and fix in one pass over `packages/engine/src/lib/information`. The definitions are in [README.md](README.md). Gaps are `IN-F01` to `IN-F06`, open question `IN-D1`.
Searched first and reused: the case builders, `failureFixture`, `contractSchema`, `withContract`, `lzContract` and `rsContract`.

## 1. Numbers

| what                              | count                                                                                         |
| --------------------------------- | --------------------------------------------------------------------------------------------- |
| entries tagged `@index algorithm` | 16                                                                                            |
| cases                             | 18: the 16, belief propagation, and Reed-Solomon decoding once past what the code can correct |
| indexed, not covered              | 0                                                                                             |
| exemptions left                   | none                                                                                          |
| failure fixtures                  | 3 (rate-distortion, belief propagation, soft Viterbi)                                         |

## 2. Judgements

- The iterations on a channel, a source or a joint distribution are solvers. The coding, parsing and merging algorithms are finite procedures, so each is a simulation and rule R3 does not apply.
- Blahut-Arimoto for capacity reports two bounds and stops on their gap. Neither is a quantity (README 2.8), so `R3` is skipped.
- The other constructors refuse an input that is not a distribution or not a symbol, so they have no failure fixture.

## 3. Gaps, ranked, all fixed

- **IN-F01.** Belief propagation read a likelihood that was not a number as a zero bit, and could end `converged`. It ends `diverged`, and `ldpcDecode` says it did not converge.
- **IN-F02.** Soft Viterbi on a value that was not a number ran to the end with no surviving path and said `completed`; rate-distortion with a distortion that was not a number ran to its budget. Both end `diverged`.
- **IN-F03.** Lempel-Ziv complexity, LZ77 and Reed-Solomon decoding logged the paths of their contracts and declared no schema.
- **IN-F04.** The bottleneck's objective and change were untagged; rate-distortion reported no objective at all (it now records `rate + beta distortion`).
- **IN-F05.** Ten algorithms ended without saying why, among them a failed Reed-Solomon decoding.
- **IN-F06.** Four tensors had no shape and two messages no description.

## 4. Behaviour changes

Results on finite inputs are unchanged (compared case by case before and after). On an input that is not a number: belief propagation stops at once and `ldpcDecode` reports `converged: false`; soft Viterbi stops at the first stage with no path (`viterbiDecode` throws as before); rate-distortion stops after one step.

## 5. Open, for the owner

- **IN-D1.** Huffman's construction, LZ77 and Lempel-Ziv complexity say `converged` when their input runs out. The same question as decision 1 of [decisions.md](decisions.md).

## 6. Reproduce

```
nice -n 19 env OMAI_TEST_WORKERS=1 mise exec -- pnpm exec vitest run packages/engine/src/lib/information/observables.test.ts --maxWorkers=1
```
