# Observability audit: text

Written 2026-12-16 on branch `agent-o19-gaps`: audit and fix in one pass over `packages/engine/src/lib/text`, the way the cluster and decomposition round did. The definitions are in [README.md](README.md). Gaps are `TX-F01` to `TX-F05`, open questions are `TX-D1` to `TX-D4`.
Searched first and reused: the case builders, `failureFixture`, `channels`, `withContract`, the dynamic-programming, parsing and tokeniser contracts, `traceTarget`, `toleranceStop` and `divergedIfNotFinite`.

## 1. Numbers

| what                 | count                                       |
| -------------------- | ------------------------------------------- |
| indexed              | 13 algorithms                               |
| cases                | 26: 15 algorithms and 11 one-call functions |
| indexed, not covered | 0                                           |
| exemptions left      | none                                        |

## 2. Judgements

- Inside-outside and Fellegi-Sunter raise a log-likelihood: it is the objective. The rise of it is the change in the first, the largest move of a parameter in the second.
- Unigram training follows a fixed schedule of EM passes and prunings. Its objective is the negative log-likelihood per word, and it is excused the stop-measure rule.
- The tables, parsers, tokenisers and counters have no objective: they are runs over a fixed amount of work.
- Algorithms whose input is strings only have no failure fixture.

## 3. Gaps, ranked, all fixed

- **TX-F01.** Fellegi-Sunter ended `completed` after 500 steps on a prior that is not a number, and BPE training ended `converged` on a count that is not a number. Both end `diverged`, as do unigram training and the tables on weights that are not finite.
- **TX-F02.** None of the 13 algorithms declared what it logs.
- **TX-F03.** `dpTable`, `fellegiSunter`, `bpeTokenize`, `wordPieceTokenize`, `cyk`, `earley` and `trainPunkt` left no tape. They take `tracer`, `policy` and `parent`.
- **TX-F04.** Runs ended without saying why.
- **TX-F05.** `1e300` stood for a change and `NaN` for an objective before the first step. The record is left out.

## 4. Behaviour changes

Results on finite inputs are unchanged: compared case by case before and after.
- Runs on numbers that are not finite end `diverged`.
- The series of `change` (Fellegi-Sunter) and `objective` (unigram) start one step later.
- `pcfgEm` records `improvement`.
- `bpeTokenize` with a tracer merges one rule at a time, as it does with dropout, so the merges can be seen.
- Runs gain end reasons; one that stops at a tolerance gains `stopValue` and `stopTolerance`.

## 5. Limits

- The unit tests of the source files were not run in this round, only the conformance tests of the area.
- `editCounts`, `editOperations`, `longestCommonSubsequence` and `sellers`, which read a table through `dpTable`, take a
  tracer as their last argument.
- `indexCorpus` and the language models count in one pass and have no one-call run of the algorithm.

## 6. Open, for the owner

- **TX-D1.** Should the similarity measures built on `dpTable` take `tracer`?
- **TX-D2.** BPE and unigram training end `converged` when the vocabulary reaches its size or a round limit is hit. `completed` may be the truer word.
- **TX-D3.** A count or a weight that is not finite ends the run `diverged`. Should it be refused at construction instead?
- **TX-D4.** Should the counters (`indexing`, `ngramTraining`, `topKFuzzy`) report `completed` rather than `converged`?
