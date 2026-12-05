# Area review: neural networks, signals, graphs and text, efficiency (2026-12-04)

Where the neural-network layers (`nn`), signal processing (`signal`), graphs (`graph`), text (`text`), time series
(`timeseries`), classical vision (`vision`) and the dataset generators (`datasets`) of `packages/engine/src/lib` spend time or
memory they do not need to, and where their design makes callers slower. All paths below are relative to
`packages/engine/src/lib/`. The review builds on the core reviews (`core-tensor-base-efficiency.md`,
`core-autodiff-trace-efficiency.md`, `core-numerics-efficiency.md`, `docs/perf/core-efficiency-audit.md`) and does not repeat
them; where a finding sits in the core underneath it says so and names the file. No source was changed.

## How it was measured

Node 24.22.1 on macOS (Apple silicon, 10 cores), the engine source run directly (`node --conditions=source
--experimental-transform-types`), source at 02a7b416c for the first survey and at 2693aaf4e (main after the reductions with a
gap, the tiled transposes and the linalg fixes were merged) for the later ones (the paired norm and activation runs, the random
graphs, NMS, the continuous wavelet transform and the scratch copy used for NS-1); the merge touched only the tensor and linalg
kernels, so the other figures are unaffected. Every process ran at `nice -n 15`.
**The machine was heavily shared** (load average 9 to 14 on 10 cores, other agents running test suites), so single figures carry
a factor of 1.3 to 2 of noise and the first 0.5 s of every process runs JIT-cold code up to 10 times slower (`relu` of 4,096
values: 75 µs in the first half second of a process, 7 µs afterwards). The rules used to cope with it:
- every timing is a median of batches taken after a warm-up of at least 0.5 s, and the minimum of three rounds;
- a ratio is only quoted from two measurements taken in the same process, back to back (or interleaved block by block);
- scaling exponents come from two sizes (4x apart) and flag a problem only above about 1.5 for a linear algorithm or 2.3 for a
  quadratic one, because the smaller size is partly JIT-cold;
- fixes were prototyped in scratch scripts or in a scratch copy of `lib/` (outside the repository), checked against the
  library with `Object.is` on every element where "bit-identical" is claimed, and profiled with `node --cpu-prof`.

Workloads (sizes kept to a second or two each): the 1-D and 2-D layers of `nn` at 8 x 16 x 32 x 32 and 64 x 128, sequences of
50 to 2,048 steps, graphs of 400 to 8,000 nodes (Barabasi-Albert with m = 3 or 4, paths, grids, Erdos-Renyi), 1-D signals of
2,000 to 80,000 samples, images of 128^2 to 512^2, 500 to 4,000 documents, series of 500 to 4,000 samples, and the 96
synthetic dataset generators that take a row count, at 500 and 2,000 rows. The measurement scripts are in the session scratchpad, not in the
repository.

## 1. Summary

**State of the area.** The area is in better shape than its size (about 140,000 source lines) suggests. The algorithm driver
costs 0.8 µs a run and 0.11 µs a step; a `Module`'s forward pass costs the same as the raw tensor operations it wraps (176 µs
against 176 µs for a 10-64-64-1 network on 64 rows); a training step of that network is 0.95 ms (0.62 ms forward and backward, 0.16 ms Adam). The graph structure is a CSR adjacency, and the linear-time algorithms on it (Dijkstra, components, bridges, MST,
PageRank, triangles) run at 5 to 80 ns an edge. Filters (`lfilter` 20 ns a sample for a 4th-order IIR), spectra (`welch`,
`stft`: FFT based), wavelets, the time-series models (ARIMA, ETS, STL, GARCH, VAR, Johansen), the subword trainers (BPE on 20,000
words: 0.34 s), the tokenisers, the n-gram models and most of the 96 dataset generators with a row-count knob scale linearly at 1 to 20 µs a row.
Autoregressive decoding already carries a cache.

What is slow falls into five groups, and the first four are mechanical:
1. **Closures and copies where a loop would do (NS-1).** `Float64Array.from(x, fn)` costs 30 to 55 times a loop, and the area
   has about 440 such sites (168 in `signal`), among them the entry conversion of every vision function. Removing the
   conversion alone halves a 256 x 256 `gaussianBlur` (25.7 to 11.9 ms), `pyrDown` (17.5 to 6.8 ms) and `equalizeHist`.
2. **Per-step copies and per-step slices that make a loop quadratic (NS-2, NS-4, NS-6).** The state-space scans slice the
   input at every step, so their reverse pass is quadratic in the sequence length (`linearRecurrence` gradient at T = 1,024: 546 ms,
   12.4 ms with one `unstack`, bit-identical); `bfs` copies its arrays at every layer (a path of 8,000 nodes: 192 ms against 77 µs);
   `maximalIndependentSet` re-sorts and re-counts at every step (n = 8,000: 3.9 s).
3. **All pairs where the answer is a few of them (NS-3, NS-10).** `nms` builds the whole IoU matrix through an allocating helper
   (4,000 boxes: 689 ms against 1.1 ms for a flat loop with the same keep set); `erdosRenyiGraph`, `gnmRandomGraph`,
   `stochasticBlockModel` and `randomDag` list every candidate pair as an array (n = 4,000: 0.84 s and 831 MB for a graph of 6,000 edges).
4. **Dense matrices for what is a local operation (NS-5, NS-14).** `channelCausalConvolution` (S4, S4D, Hyena) forms an
   h x l x l Toeplitz tensor (B = 2, L = 512, H = 32: 200 ms and 700 MB resident against 17 ms for a loop, same bits); the
   graph spectral routines eigendecompose the dense Laplacian (`fiedlerVector` at n = 800: 2.0 s).
5. **Composites of many primitives where one kernel would do (NS-8, NS-12, NS-15, NS-18).** The normalisation layers are 8 to 10
   primitives (layer norm 6 to 11 times, batch norm 5 to 10 times a fused kernel), pooling and depthwise convolution go through
   `im2col` (max pooling 9.8 times a direct loop), and gelu, mish, elu and the LSTM cell are chains of primitives.

**The five things that matter most**, by impact on realistic callers times ease: NS-1 (the copies, one helper and a sweep),
NS-2 (the scans, one `unstack` each), NS-3 (`nms`, a flat loop), NS-4 (the deep-graph and per-element-step copies) and NS-5 (the
causal convolution). All five are bit-identical and small.

**Already good.** The algorithm driver and the tape; `Module.apply`; the CSR graph and its linear algorithms; `runAlgorithm` with
no observer; the FFT-based spectral estimators; the IIR/FIR filters; wavelets; ARIMA, ETS, STL, GARCH and VAR fits; the subword
trainers; the tokenisers; decoding's cache; the dataset generators. See section 5.

## 2. Findings, ranked

Ranked by the gain on a realistic caller times the ease of the fix. "Bit-identical" means a prototype matched the library with
`Object.is` on every element. Effort: small (under a day with tests), medium (one to three days), large (a design change).
"Last bits" refers to the decision of 2026-11-28 (`decisions.md`) to accept changes in the last bits where the fixtures'
tolerance tiers hold.

| ID    | Finding                                                                                                 | Where                                                                                                                      | Measurement                                                         | Gain                                                                       | Risk                | Effort          |
| ----- | ------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | -------------------------------------------------------------------------- | ------------------- | --------------- |
| NS-1  | `Float64Array.from(x, fn)` and `Array.from` with a closure in numeric paths                             | about 440 sites; `vision/_image.ts:25`, `signal/image/_plane.ts:18`                                                        | 65,536 values: 3.5 ms against 0.09 (copy) and 0.11 ms (loop)        | 2x on cheap image calls; 30 to 50x on the conversion                       | none                | small           |
| NS-2  | State-space and linear-recurrence scans slice per step: quadratic reverse pass                          | `nn/functional/state-space.ts:299,331,587,673,835`                                                                         | `linearRecurrence` T = 1,024 x 64: 546 to 12.4 ms                   | 44x (grows with T)                                                         | none (bits equal)   | small           |
| NS-3  | `nms` builds the N x N IoU matrix through an allocating helper                                          | `vision/boxes.ts:181-196`, `metrics/detection.ts:21-45`                                                                    | 4,000 boxes: 689 ms to 1.1 ms                                       | 600x here; O(n x kept)                                                     | none                | small           |
| NS-4  | `bfs` copies its state per layer; `maximalIndependentSet` sorts and recounts per step                   | `graph/traversal.ts:90-105`, `graph/colouring-algorithms.ts:387-433`                                                       | path of 8,000: 192 ms to 77 µs; MIS n = 8,000: 3.9 s                | 2,500x on deep graphs; MIS to O(n + m)                                     | none                | small           |
| NS-5  | `channelCausalConvolution` and `causalConvolution` build a dense Toeplitz tensor                        | `nn/functional/state-space.ts:206-265`                                                                                     | B2 L512 H32: 200 to 17 ms, 726 MB peak                              | 12x and O(h l) memory                                                      | none (bits equal)   | small           |
| NS-6  | Closeness, betweenness, eccentricity and diameter allocate 2n arrays per source                         | `graph/centrality.ts:45-90,124,228,248`, `graph/measures.ts:49-90`                                                         | closeness n = 400: 43.6 to 3.9 ms                                   | 11x (betweenness about 2x)                                                 | none (bits equal)   | small           |
| NS-7  | Image filters are sums of sliced tensors; rank filters decode an index per window element               | `signal/image/correlate.ts:65-175`, `signal/image/filters.ts:188-345`                                                      | gaussian s = 2, 256^2: 12.5 to 5.7 ms; 5 x 5 median 925 ns a pixel  | 2 to 10x                                                                   | none (same order)   | medium          |
| NS-8  | Normalisation layers are 8 to 10 primitives each                                                        | `nn/functional/normalisation.ts:87-300`                                                                                    | batch norm 0.66 to 0.15 ms; layer norm 140 to 22 µs                 | 5 to 10x forward and backward                                              | last bits           | medium          |
| NS-9  | Matrix-profile diagonal kernel: closures, generic top-k and per-pair branches                           | `timeseries/_profile.ts:120-175`, `_matrix-profile.ts`                                                                     | stump n = 4,000, m = 50: 307 to 17.7 ms                             | 17x for k = 1                                                              | last bits (or none) | medium          |
| NS-10 | The random-graph generators materialise every candidate pair                                            | `graph/generators.ts:381-420,543-600`                                                                                      | n = 4,000: 0.84 s, 831 MB                                           | 5.6x and O(n^2) doubles (bit-identical); O(n + m) if the stream may change | none, or the stream | small           |
| NS-11 | DTW allocates four arrays per cell and scans every cell of a band                                       | `signal/similarity.ts:123-205`                                                                                             | 2,000 x 2,000: 260 to 49 ms                                         | 5x; band 10x                                                               | none (bits equal)   | small           |
| NS-12 | Convolution and pooling in `nn`: gather-based `im2col`, depthwise by tiny products, pooling by `im2col` | `numerics/convolution/n-d.ts:48-160`, `nn/functional/pooling.ts:117-300`                                                   | maxPool 945 to 96 µs; depthwise 6.3 to 2.2 ms; im2col 23% of a conv | 2 to 10x                                                                   | none                | medium          |
| NS-13 | Louvain and Leiden allocate a `Map` per node visit                                                      | `graph/_levels.ts:110-190`                                                                                                 | n = 8,000: 339 ms, 46% in the moves                                 | about 2 to 4x (not prototyped)                                             | none                | small           |
| NS-14 | Graph spectral routines eigendecompose the dense Laplacian                                              | `graph/spectral.ts:108,185,513,547`, `resistance.ts`, `measures.ts`                                                        | `fiedlerVector` n = 800: 2.0 s                                      | O(n^3) to O(k m)                                                           | signs, last bits    | medium          |
| NS-15 | Activations written as chains of primitives                                                             | `nn/functional/activations.ts:84-165`                                                                                      | gelu, mish, elu: 3 to 10x relu                                      | 3 to 8x                                                                    | last bits           | medium          |
| NS-16 | `correlate` and `convolve` have no FFT route (core underneath)                                          | `numerics/convolution/one-d.ts`, `signal/similarity.ts:495`                                                                | cross-correlation n = 8,000: 84 ms                                  | 40x at n = 8,000                                                           | last bits           | small           |
| NS-17 | `timeSeriesFeatures`: entropies through generic KD-tree radius queries (core underneath)                | `timeseries/features.ts`, `numerics/spatial/trees.ts:153-290`                                                              | n = 3,000: 359 ms                                                   | about 10x                                                                  | none                | small to medium |
| NS-18 | LSTM and GRU cells are about 25 tensor operations a step                                                | `nn/functional/recurrent.ts:110-140`                                                                                       | 112 µs a step forward (B = 8, h = 32)                               | 3 to 5x on recurrent training                                              | last bits           | large           |
| NS-19 | `graph()` builds edges through string keys                                                              | `graph/graph.ts:112-175`                                                                                                   | 12,000 edges: 7.8 ms (650 ns an edge)                               | 3 to 5x on construction                                                    | none                | small           |
| NS-20 | Vision window operations: stereo, non-local means, descriptor matching                                  | `vision/stereo.ts`, `denoise.ts`, `matching.ts`                                                                            | block matching 128^2: 91 ms; 128-d matching 800^2: 339 ms           | 5 to 12x                                                                   | none or last bits   | medium          |
| NS-21 | Image dataset generators test each pixel against each polygon through closures                          | `datasets/images.ts`                                                                                                       | `geometricScenes` 2 ms an image (64^2)                              | about 10x                                                                  | none                | small           |
| NS-22 | Small items: `bpeTokenize` on long words, `bm25Scores` over every document, `simhash`, `medfilt`, `ssa` | `text/subword/bpe.ts`, `text/features.ts`, `text/fingerprinting.ts`, `signal/filters/apply.ts`, `signal/decompositions.ts` | see NS-22                                                           | each 3 to 40x on its case                                                  | none                | small each      |

### NS-1. `Float64Array.from(x, fn)` and `Array.from` with a closure in numeric paths

- **Where.** About 440 call sites (counted by grep, so approximate) of `Float64Array.from(x, fn)` in the seven folders (`signal` 168, `datasets` 76, `timeseries` 63,
  `vision` 58, `nn` 35, `graph` 35, `text` 9) and about 880 of `Array.from({ length }, fn)`. Twelve are plain conversions,
  `Float64Array.from(v.data, Number)`: `vision/_image.ts:25-27` (`valuesOf`, the entry of every vision function through
  `greyOf`, `rasterOf` and `rgbOf`), `signal/image/_plane.ts:18`, `signal/image/geometry.ts:42,173`, `morphology.ts:28`,
  `filters.ts:582`, `segmentation.ts:29`, `metrics/image-quality.ts`, and four in `signal/audio`.
- **Evidence.** 65,536 values, the same process, loaded machine (median of blocks):

  | Form                                                              | Time                | Against a loop |
  | ----------------------------------------------------------------- | ------------------- | -------------- |
  | `new Float64Array(n)` and a loop                                  | 0.10 to 0.12 ms     | 1x             |
  | `Float64Array.from(typed)` (no function)                          | 0.07 to 0.09 ms     | 0.8x           |
  | `Float64Array.from(typed, Number)`                                | 3.3 to 4.7 ms       | 35 to 50x      |
  | `Float64Array.from(typed, fn)`                                    | 3.5 ms              | 35x            |
  | `Float64Array.from(f64, Math.sqrt)` against a loop of `Math.sqrt` | 3.7 against 0.12 ms | 31x            |
  | `Float64Array.from({ length }, fn)`                               | 2.1 ms              | 20x            |
  | `Array.from({ length }, fn)`                                      | 2.3 ms              | 22x            |
  | `typed.map(fn)`                                                   | 1.6 ms              | 15x            |
  | `Array.from(typed)`                                               | 1.3 ms              | 12x            |
  | `array.map(fn)`                                                   | 0.9 ms              | 8x             |

  Interleaved, library against a scratch copy whose `valuesOf` copies without `Number` (256 x 256 image): `gaussianBlur` 7 x 7
  25.7 to 11.9 ms, `pyrDown` 17.5 to 6.8 ms, `equalizeHist` 26.8 to 13.5 ms. A 30-iteration profile of `guidedFilter`
  (`vision/denoise.ts:298-330`, about 13 such passes over a 65,536-pixel image) puts the `mean` closure (46 ms a call), its own mapping
  passes (42 ms) and `valuesOf` (15 ms) at 20 to 25% of the call, with another 9% in the garbage collector.
- **Who pays.** Every `vision` function (the conversion happens before any work), the image functions of `signal`, the audio
  enhancement and coding functions, the `timeseries` and `datasets` code that maps one array into another; the cost is paid
  per element, so a 256 x 256 image pays 3.5 ms where a copy costs 0.09 ms.
- **Fix.** The twelve conversions: `Float64Array.from(x)` or `new Float64Array(x)` (values are identical, V8 copies a typed array
  natively). The mappings: a loop into a preallocated `Float64Array`, or shared `mapInto` and `zipInto` helpers next to `ddot` and
  `daxpy` in `numerics/linalg/blas.ts`. CLAUDE.md's rule against hand-built arrays is about value containers: where a tensor is in
  hand the answer is a tensor operation, and inside a private kernel it is a plain loop; `.from(fn)` is neither, and the rule
  has probably pushed code towards it.
- **Gain.** 30 to 50x on the conversions; about 2x on the cheaper image calls (5 to 10 ms), 20 to 30% on `guidedFilter`.
- **Risk.** None: the values are identical (`Number` on a number is the identity).
- **Effort.** Small for the twelve conversions and the helper; the rest of the sweep belongs to the domain batches of section 3.

### NS-2. The state-space and linear-recurrence scans slice the input at every step

- **Where.** `nn/functional/state-space.ts`: `ssmRecurrence` (line 299, `sliceAxis(uv, 0, t, t + 1)`), `linearRecurrence` (:331-332, `at(av, i)`
  and `at(bv, i)`), `selectiveScan` (:503-525, four slices a step), `ssd` in the `'recurrent'` form (:587), `deltaRule` (:673) and
  `lruScan` (:835-836). The same pattern is likely in `nn/functional/linear-recurrent.ts` (`wkv`, `decayedLinearAttention`: four
  `sliceAxis`), `nn/blocks/mamba.ts` (12), `recurrent-mixers.ts` (16), `mechanics.ts` and `continuous.ts` (8 each); not measured.
- **Evidence.** The cotangent of a slice is a full-size scatter into zeros (autodiff review AT-5), so the reverse pass over T
  slices is O(T^2). `linearRecurrence` of a [T, 64] input, gradient in `b`: T = 512 110 ms, T = 2,048 1,206 ms (exponent 1.72),
  against 1.9 and 8.6 ms for the forward pass. A prototype that takes the steps once with `unstack` (as commit 881d79703 did for
  the recurrent layers) and stacks the results: **546 ms to 12.4 ms at T = 1,024, forward and gradient bit-identical**.
  `selectiveScan` (B = 2, D = 16, N = 8), gradient in `x`: T = 128 7.3 ms, T = 512 50 ms, against 2.3 and 8.1 ms forward.
- **Who pays.** `Mamba` (`selectiveScan` at `nn/blocks/mamba.ts:236`, `ssd` at :405), `LRUMixer` (`lruScan`, `nn/blocks/state-space.ts:649`),
  the RWKV time mix (`wkv`, `recurrent-mixers.ts:114`) and the linear-attention blocks (`decayedLinearAttention`, `deltaRule`,
  `nn/blocks/linear-attention.ts`), on sequences longer than a few hundred steps; training only (the forward pass is linear). The
  `wkv` and `decayedLinearAttention` loops were not measured.
- **Fix.** The fix of 881d79703: `unstack` the time axis once before the loop and `split` the gates; no new primitive. A
  scan primitive with a reverse-scan vjp is the next step and not needed for the quadratic term.
- **Gain.** 44x at T = 1,024 and growing with T; O(T) instead of O(T^2) memory traffic in the reverse pass.
- **Risk.** None to results (a -0 may stay -0, decided 2026-11-28; the prototype matched bit for bit).
- **Effort.** Small (one function at a time, one pinned-digest test each).

### NS-3. `nms` builds the whole IoU matrix through an allocating helper

- **Where.** `vision/boxes.ts:181-196` (`nms`: `const iou = boxIou(b, b).data`), `batchedNms` (one `nms` per class),
  `softNmsAlgorithm` (:298), `matchAnchors` (:552); `metrics/detection.ts:21-45` (`geometry` returns an object with a four-element `encl` array
  for every pair even for plain IoU; `pairwise` calls it N x M times through `toRows` arrays).
- **Evidence.** 4,000 boxes: **689 ms (1,004 ms in another run) against 1.1 ms** for a flat-array loop that compares the kept
  box only with boxes not yet removed; the same keep set (50 boxes). Profile: `geometry` 33% self, `pairwise` 6%, the garbage
  collector 9%; the matrix is 128 MB at 4,000 boxes. The cost grows as N^2 in time and memory, while greedy suppression needs
  O(N x kept) comparisons.
- **Who pays.** Detection post-processing (an SSD300 head proposes 8,732 boxes per image, where the same law gives 3 to 5 s and 610 MB before any score threshold), `batchedNms`,
  soft-NMS, `matchAnchors`, the SORT tracker (`vision/tracking.ts`, one `boxIou` a frame) and `detectionMeanAveragePrecision`
  (`iouOf` per detection and ground-truth pair, an allocation each).
- **Fix.** Pack the boxes into four `Float64Array`s and the areas once; `nms` compares the kept box with the not-yet-removed boxes
  only; give `metrics/detection` a dedicated IoU loop (no `encl`) that `boxIou`, `nms`, `softNms` and `matchAnchors` share.
- **Gain.** 600x on this input, O(N x kept) time and O(N) memory in general; 5 to 10x for `boxIou` itself.
- **Risk.** None (same arithmetic, same keep set; the prototype matched).
- **Effort.** Small.

### NS-4. Graph algorithms that take one element a step copy or recount all state every step

- **Where.** `graph/traversal.ts:90-105` (`bfsAlgorithm`: a layer is a step, and each step does `Int32Array.from(s.distance)`,
  `Int32Array.from(s.parent)`, `[...s.order, ...next]` and `[...s.layers, next]`); `graph/colouring-algorithms.ts:387-433`
  (`maximalIndependentSetAlgorithm`: per step `new Set(s.free)`, `s.free.filter`, `[...s.chosen, v].sort`, and the `min-degree`
  rule's `minDegreeNode` (:27-39) sorts every remaining node and recounts its remaining neighbours).
- **Evidence.** `bfs` on a path graph: n = 2,000 19 ms, n = 8,000 **202 ms (192 ms in another run) against 77 µs for a plain queue
  loop**; on a grid or a Barabasi-Albert graph (depth up to about 180) it is fine (0.5 to 2.4 ms). `maximalIndependentSet` on a
  Barabasi-Albert graph: n = 2,000 204 ms, n = 8,000 **3.9 s** (exponent 2.1); each of the |MIS| steps costs O(n log n + m).
  `eccentricity`, `diameter` and `closenessCentrality` call `bfs` or a Brandes pass per source (NS-6). The `Algorithm` driver is
  not the cost (0.8 µs a run, 0.11 µs a step).
- **Who pays.** Anything on a deep graph: chains, trees, road and lattice graphs, DAG level sets, dependency graphs; every
  caller of `bfs` in a loop (the per-source measures); `maximalIndependentSet` at any size above a few thousand nodes.
- **Fix.** A step that adds O(1) elements must not copy O(n): mutate the arrays in place and return a new small state object, the
  precedent of 45fe9095f (`rademacherAlgorithm`, `degreesOfFreedomAlgorithm`, VMD "grow in place"); for the maximal
  independent set keep the remaining degrees in a bucket queue (decrement on removal, smallest index first among equal degrees)
  for O(n + m) overall with the same tie order. `bfs` can also keep `order` as one `Int32Array` with a head and a tail.
- **Gain.** 2,500x on a path of 8,000; MIS from O(|MIS| (n log n + m)) to O(n + m).
- **Risk.** None to results if ties keep their order; the tape's checkpoints must copy on write (they encode when due, so in-place
  growth is safe for sessions with no past; see the open question in section 4).
- **Effort.** Small each.

### NS-5. `channelCausalConvolution` and `causalConvolution` build a dense Toeplitz tensor

- **Where.** `nn/functional/state-space.ts:206-265`: an `l x l` (or `h x l x l`) index array, mask and `take`, then `where` and a
  matrix product or `einsum`. Used by `S4D` and `S4` in convolution mode (`nn/blocks/state-space.ts:205,386`) and `Hyena`
  (`nn/blocks/recurrent-mixers.ts:494`).
- **Evidence.** B = 2, L = 512, H = 32, taps = L: **200 ms and a 726 MB peak against 16.8 ms for a direct causal loop with the
  same bits (maximum difference 0)**; B = 2, L = 256, H = 16: 13.1 ms and 540 MB against 1.6 ms. The working set is h l^2
  doubles (67 MB for L = 512, H = 32; 8.6 GB for L = 4,096, H = 64), and the 1-D `causalConvolution` at L = 4,096 takes 1.1 s
  (exponent 2.9 from L = 1,024). The peaks are the resident size of the process.
- **Who pays.** The long-convolution sequence models: S4, S4D, Hyena and anything built on them, at the lengths they exist for
  (thousands of steps), where the tensor does not fit at all.
- **Fix.** A direct loop kernel for `taps << l` and the FFT convolution of `numerics/convolution` (`fftConvolve`, merged
  with the new real FFT) for long kernels, behind the existing signature; the vjp is the same convolution with the roles
  swapped (correlation of the cotangent with the input, and of the cotangent with the kernel). A primitive with a batch rule
  keeps `vmap` working.
- **Gain.** 12x at L = 512 and O(h l) memory; the FFT form O(h l log l).
- **Risk.** None for the direct loop (bits equal in the prototype); last bits for the FFT.
- **Effort.** Small (direct loop with a custom vjp) to medium (FFT with batching).

### NS-6. Closeness, betweenness, eccentricity and diameter allocate 2n arrays per source

- **Where.** `graph/centrality.ts:45-90` (`singleSource` builds `preds` and `predEdges`, each `Array.from({ length: n }, () => [])`,
  although `closenessCentrality` (:124) reads only `dist`); the betweenness step copies `Float64Array.from(st.raw)` (:248) and
  recomputes the extrapolated `score` with `scaled` (:228) every step (O(n) a source on top of the Brandes pass);
  `graph/measures.ts:49-90` (`eccentricity`, `diameter`) call `bfs` per source.
- **Evidence.** `closenessCentrality`, n = 400 (m = 1,600): **43.6 ms against 3.9 ms for a plain BFS per source, bit-identical**
  (distances are integers). Profile: `singleSource` 47% self time, the per-source closure that copies `dist` through `Array.from(...).filter` 14%. `betweennessCentrality`
  n = 400: 34 ms, of which `singleSource` 39%, `scaled` 14%, the step 10%. `eccentricity` n = 300: 25.7 ms, `diameter` 17.2 ms,
  `averageShortestPathLength` 3.2 ms (the same job done on a cheaper path).
- **Who pays.** The per-node measures: closeness, betweenness and edge betweenness, eccentricity, diameter, radius, center,
  periphery, Girvan-Newman (it calls edge betweenness after every removal).
- **Fix.** Give the unweighted case its own BFS that fills one reusable `dist` array (closeness, eccentricity, diameter need no
  predecessors); in Brandes keep predecessors implicit (a node `v` precedes `w` when `dist[v] + 1 === dist[w]` on an edge) or in one
  flat `Int32Array` with the CSR offsets, and compute the extrapolated score only when observed. Within a node the additions to
  `delta[v]` happen in the order of `w`, not of the predecessors, so the sums keep their bits.
- **Gain.** 11x on closeness, about 2x on betweenness, 5 to 10x on eccentricity and diameter.
- **Risk.** None.
- **Effort.** Small.

### NS-7. Image filters are sums of sliced tensors; rank filters decode an index per window element

- **Where.** `signal/image/correlate.ts:65-90` (`correlate1d`: for each of the k taps, `sliceAxis`, `mul` by a one-element tensor
  and `add`: three passes and two allocations a tap) and `:143-175` (`correlateNd`: one such term for each of the k^d kernel
  entries, each cut with one `sliceAxis` per axis); `signal/image/filters.ts:188-345` (`rankFilterOf`: for each output pixel and
  each window element, a division and a modulus per axis, `extendIndex` per axis and an index sum, then `pick` sorts the window
  (`median`, `rank`) or scans it (`min`, `max`)).
- **Evidence.** 256 x 256: `gaussianFilter` s = 2 (17 taps, two axes) **12.5 ms against 5.7 ms for two direct passes, bit-identical** (2.2 million
  multiply-adds at 5.6 against 2.6 ns); `uniformFilter` 9: 7 to 9 ms (6 ns a tap); `vision.filter2D` 5 x 5: 30 to 44 ms (18 to 27 ns a tap);
  `medianFilter` 5 x 5 60.6 ms (925 ns a pixel); `rankFilter` 9 x 9 270 ms (4.1 µs a pixel); `maximumFilter` 5 x 5 42.8 ms (650 ns a
  pixel: a max of 25 values costs what a sort does, the gather is the cost); `greyDilation` 5 52.6 ms; `gabor` 376 ms (5.7 µs a
  pixel); 1-D `medfilt` 31: 24 ms for 20,000 samples (1.2 µs a sample).
- **Who pays.** `vision`'s blur, pyramids, scale space (SIFT), descriptors, denoising, thresholds, snakes and median blur;
  `metrics/image-quality.ts` (SSIM); `explain/visualisation.ts` (saliency smoothing); `signal/image`'s Canny, Harris, HOG,
  Sobel, Gabor, morphology; `signal/filters/apply.ts` (Savitzky-Golay). The design is deliberate: the filters are built from
  tensor operations so that they are differentiable in the input and the weights.
- **Fix.** A fast path when no operand is traced (`isTraced`, `primalOf` are at hand): extend the borders once (`padArray`), then
  loop with the same summation order as the composite (tap 0 first, then 1, 2, ...), which keeps every bit. Rank filters:
  pad once, then slide with precomputed offsets; minimum and maximum filters separably (a pass a axis; van Herk's O(1) a
  pixel for large windows); median by a partial selection or a sorted window updated by insertion. Keep the composite for
  traced input.
- **Gain.** 2 to 3x on the separable filters, about 10x on `filter2D` and the 2-D kernels (the cost is k^2 passes), 10 to 20x on the rank, minimum and
  maximum filters, and a large factor on `gabor` (a k x k kernel is k^2 slices of the image).
- **Risk.** None for the direct loops; a running-sum box filter (`uniformFilter`, the box means of `guidedFilter` and the
  adaptive thresholds) changes the last bits and is optional.
- **Effort.** Medium.

### NS-8. The normalisation layers are 8 to 10 primitives each

- **Where.** `nn/functional/normalisation.ts`: `batchNorm` (:87), `layerNorm` (:159), `rmsNorm` (:190), `groupNorm` (:219), `instanceNorm`
  (:256, through `batchNorm` on a folded batch). Each is `mean`, `variance` (which computes the mean again), `sub`, `add`, `sqrt`,
  `div`, `mul` and `add` for the affine part, with a vjp that is the chain of their rules.
- **Evidence** (same process, forward then forward and backward): `batchNorm` 8 x 16 x 16 x 16 **0.66 to 0.91 ms against 0.09 to
  0.15 ms** for a fused two-pass kernel (maximum difference 1.8e-15); with the gradient 2.0 to 2.5 ms against 0.22 to 0.38 ms.
  `layerNorm` 64 x 128: **140 to 300 µs against 22 to 26 µs**; with the gradient 0.71 ms (rmsNorm 0.27 to 0.88 ms). `groupNorm` g = 4
  0.49 to 1.05 ms forward and 1.7 to 4.6 ms with the gradient; `instanceNorm` 0.72 to 0.82 ms. A 16-channel 3 x 3
  convolution of the same 8 x 16 x 16 x 16 input takes about 3 ms forward (a quarter of the 12.4 ms measured at 8 x 16 x 32 x 32), so
  the batch norm after it adds 22 to 30% to the forward pass and 20 to 28% to forward and backward (derived, not measured together).
- **Who pays.** Every CNN (`BatchNorm`, `GroupNorm`, `InstanceNorm` modules), every transformer (two `LayerNorm` or `RMSNorm` a
  block; estimated at about 10% of a block's step at d = 128 and 15% at d = 64 from the layer's cost and the block's products), the graph and generative blocks.
- **Fix.** The technique of the composites batch (`softplus`, `relu`, `softmax`, `logsumexp` are single kernels): one primitive a
  norm with a fused forward kernel (statistics in a pass or two over each row or channel, Welford or two-pass as `variance` does so
  that the forward keeps its bits), a closed-form vjp (`dx = w inv (g - mean(g) - xhat mean(g xhat))` with saved `inv` and `xhat`),
  a jvp, a batch rule, and `checkPrimitive`. Running statistics stay outside.
- **Gain.** 5 to 10x on the forward and backward of each layer; 25 to 40% on a CNN training step.
- **Risk.** Last bits in the gradients (the decision of 2026-11-28 covers it); the forward can be kept bit-identical.
- **Effort.** Medium (a file of primitives, five thin callers, the batch rules and tests).

### NS-9. The matrix-profile diagonal kernel carries closures and a generic top-k

- **Where.** `timeseries/_profile.ts:120-175` (`correlationDiagonals`, a port of STUMPY's kernel): per pair four closures
  (`covA` to `covD`: two loads and a subtraction each, which are per-index quantities and could be computed once), the finite and
  constant tests, `insertLeft` for a top-k of any k although k = 1 is the default, and four more updates for the left and right
  neighbours; `timeseries/_matrix-profile.ts:152-250` (`writeRow` for the row-wise forms: two scans of the distance row for the
  left and right minima and a generic `insertRight`).
- **Evidence.** `stump` m = 50: n = 1,000 16 ms, n = 4,000 226 ms (28 ns a pair; a compiled kernel does this in a few ns, an estimate).
  A scratch kernel for k = 1 with the four covariance terms precomputed per index: **307 ms against 17.7 ms at n = 4,000
  (17x), the same indices (3,951 of 3,951) and distances within 5e-13** (it recomputed the rolling statistics in a different order).
  `stomp` n = 4,000: 456 ms (twice `stump`); `stamp` n = 2,000: 2.5 s; `scrump` with 10% of the diagonals: 183 ms (as slow as
  all of `stump`); `mstump` with three dimensions, n = 2,000: 1.67 s (exponent 2.4); `mpdist` n = 2,000: 119 ms.
- **Who pays.** The whole matrix-profile family: `stump`, `stomp`, `scrump`, `stumpi` (updates), `motifs`, `discords`, `snippets`,
  `mpdist`, `fluss`, `stimp` (pan profile), `mstump`, and anything on top (`ostinato`, shapelets).
- **Fix.** Specialise the diagonal loop for k = 1 on typed locals: precompute `covA..covD`, the inverse standard deviations and
  the constant-window flags once; keep the generic path for k > 1; hoist the finite test by splitting each diagonal into runs;
  write the row kernels (`stomp`, `stamp`, `mstump`) with a running best instead of `insertRight` and a scan of the row.
- **Gain.** 17x on `stump` and `scrump` with k = 1; 2 to 5x on the row forms.
- **Risk.** Last bits unless the same rolling statistics are reused (they can be: pass the library's own `prepareDiagonal`
  output), then none.
- **Effort.** Medium.

### NS-10. The random-graph generators materialise every candidate pair

- **Where.** `graph/generators.ts:381-420` (`erdosRenyiGraph` and `gnmRandomGraph` build an array of `[i, j]` pairs for all
  n(n - 1)/2 candidates, then filter or index it), :543-600 (`stochasticBlockModel` the same; `randomDag` allocates the uniform
  array of n(n - 1)/2 and walks it); `randomGeometricGraph` (:619) tests all pairs in plain loops (no allocation).
- **Evidence.** `erdosRenyiGraph` with p = 3/n: n = 2,000 158 ms and +250 MB; n = 4,000 **843 ms and +831 MB for a graph of 5,944
  edges**; n = 6,000 7.6 s and 1.7 GB peak. `gnmRandomGraph` (m = 3n): 14.6 ms at n = 1,000, 501 ms at n = 4,000 (exponent 2.55);
  `stochasticBlockModel` (two blocks, n = 4,000) 1.03 s; `randomDag` n = 4,000 269 ms. A scratch ER that makes the same
  draws (`uniform(key, [n(n - 1)/2])`) and walks the index without the pair list: **1.77 s to 0.30 s at n = 3,000 and 7.6 s to
  1.4 s at n = 6,000, with identical edges**. The 4.5 million draws themselves cost 65 ns each, so the O(n^2) floor is 0.3 s at n = 3,000.
- **Who pays.** Every sparse random graph above a few thousand nodes (tests of community detection and GNNs at realistic size,
  scaling studies); at n = 10,000 the pair list alone needs about 5 GB (104 bytes a pair, from the n = 4,000 run) and the process dies.
- **Fix.** Two levels. (a) Keep the draws and walk the index (same edges, 5.6x, O(n^2) doubles instead of O(n^2) arrays);
  for `gnmRandomGraph` unrank the chosen indices (`unrankPair` exists in `graph/growth.ts`). (b) Batagelj-Brandes geometric
  skipping for ER and SBM, selection sampling (or a hash set of drawn indices) for G(n, m), and a skip per row for `randomDag`:
  O(n + m) time and memory, a different random stream for a key. `randomGeometricGraph` wants a cell grid (O(n + m)).
- **Gain.** (a) 5.6x and about 10x less memory; (b) 1,000x or more at n = 10,000.
- **Risk.** (a) none; (b) every seeded generator result changes (a decision).
- **Effort.** Small (a), medium (b).

### NS-11. DTW allocates four arrays per cell, keeps the whole matrix and scans every cell of a band

- **Where.** `signal/similarity.ts:123-205` (`dtwAlgorithm`): per cell a `steps` array of three two-element arrays (:162), closures
  `local` and `at`, a loop over every `j` of the row with a `continue` outside the window, and the full `n x m` cost
  matrix and direction matrix (:145) although `dtw()` with no path asked for returns only the distance.
- **Evidence.** 2,000 x 2,000, symmetric2: **260 ms (201 ms in another run) against 49 ms** for a loop with the same neighbour
  order and tie rule (strict `<` in pattern order): 65 ns a cell against 12; the distance is identical to the last bit.
  500 x 500 takes 20 ms (80 ns a cell). With `window: 200` the library takes 186 ms for 20% of the cells, so the band saves
  a quarter of the time. Memory is 9 bytes a cell (36 MB at 2,000, 900 MB at 10,000).
- **Who pays.** Time-series classification and clustering (n^2 DTW calls), `mpdist`-style comparisons, alignment, DBA.
- **Fix.** Choose the step by three comparisons on locals; compute `j` only from `max(0, i - w)` to `min(m - 1, i + w)`; hoist the
  one-dimensional local cost; keep two rows when the caller needs the distance only (the path needs the direction matrix; it can be
  kept as bits or recomputed in bands).
- **Gain.** 5x now, 10x with a band, and O(m) memory for the distance.
- **Risk.** None.
- **Effort.** Small.

### NS-12. Convolution and pooling in `nn`: gather-based `im2col`, depthwise by tiny products, pooling by `im2col`

- **Where.** `numerics/convolution/n-d.ts:48-160` (`patchIndices` builds an index table with an integer division and modulus per
  axis per entry on every call; `im2col` is a generic `take` and `col2im` a `scatterAdd` over that table); `convNd` (:194) forms
  the product as `[1, groups, cout/g, kc] x [b, groups, kc, L]`, which for a depthwise layer is b x channels products of one row;
  `nn/functional/pooling.ts:117-300` (`windows` materialises k^d copies of the input with `im2col`, then `max` or `sum` over the
  window axis; `avgPool` builds its divisor tensor with a loop of divisions).
- **Evidence** (8 x 16 x 32 x 32 input, same process). `conv2d` 3 x 3, 16 to 16 channels, forward 12.4 ms: padding 0.36 ms, `im2col`
  2.9 ms (the `take` alone 2.7 ms for 1.2 million elements), product 6.3 to 8.4 ms (the product kernel runs at 5 to 6 GFLOPS in every
  layout tried: [16, 144] x [144, 1024], patch-major, the two backward forms), so the gather is 23% of the forward pass; the gradient
  in the input takes 16.8 ms in the pullback (a second product and `col2im` through `takeScatter`, 3 ms). `depthwiseConv` 3 x 3:
  **6.3 ms against 2.2 ms for a direct loop with the same bits** (a loop with a bounds check in the inner body; an interior
  fast path is faster still). `maxPool` 2 x 2: **945 µs against 96 µs (9.8x)**; forward and backward 4.9 ms (the backward is the
  `max` vjp and a scatter, 4 ms); `avgPool` 0.77 ms (backward 0.9 ms), `adaptiveAvgPool` 0.77 ms, `globalAvgPool` 0.16 ms.
- **Who pays.** Every CNN: the stem and the stages (`conv`, `convTranspose`, `unfold`), MobileNet-style depthwise and separable
  blocks (`depthwiseConv`, `separableConv`), every pooling layer, the vision blocks of `nn/blocks/vision.ts`.
- **Fix.** (a) Direct loops for `im2col` and `col2im` (no index table; the strides are known) and for stride-1 small kernels;
  (b) a depthwise kernel (groups = channels) with its own vjp; (c) pooling kernels that read the strided windows directly and
  save the argmax for the backward pass (`maxPoolWithIndices` already computes it) with `avgPool`'s divisor cached by geometry.
  Each is a primitive with a vjp, a jvp, a batch rule and `checkPrimitive`; the product stays on the register-blocked kernel.
- **Gain.** Convolution forward 10 to 15% from the gather alone, depthwise 3 to 8x, pooling 10x forward and about 5x backward (an estimate).
- **Risk.** None for the loops (same arithmetic order); the product's bits are those of the existing kernel.
- **Effort.** Medium.

### NS-13. Louvain and Leiden allocate a `Map` for every node visit

- **Where.** `graph/_levels.ts:110-190`: `linksTo` returns a new `Map<number, number>` of the weights from the node to each neighbouring
  community; `louvainMoves` (:127) and `fastMoves` (:163, which also keeps its community totals in a `Map`) call it for every node of
  every sweep.
- **Evidence.** Barabasi-Albert graph, m = 3: n = 2,000 49.8 ms, n = 8,000 **338.7 ms** (exponent 1.38; label propagation on the same
  graph is linear, 7.7 to 20.6 ms). Profile at n = 8,000: `louvainMoves` 36% self, `linksTo` 10%, the garbage collector 3%.
- **Who pays.** `louvain`, `leiden` and the multilevel code they share (`graph/_levels.ts`).
- **Fix.** A reusable `Float64Array(n)` accumulator indexed by community and a list of the communities touched, reset after each
  node; candidates are visited in the order they were first touched, as the `Map`'s insertion order does, so the tie-breaking
  and the result are the same. In `fastMoves` keep the community totals in a `Float64Array` grown with the fresh labels.
- **Gain.** About 2 to 4x (an estimate from the profile; not prototyped).
- **Risk.** None if the first-touch order is kept.
- **Effort.** Small.

### NS-14. The graph spectral routines eigendecompose the dense Laplacian

- **Where.** `graph/spectral.ts` (`graphFourierTransform` :108, `heatKernel` :185, `fiedlerVector` :513, `spectralEmbedding` :547,
  `spectralFilter`, `graphWavelets`), `graph/resistance.ts` (`effectiveResistance` through a pseudo-inverse), `graph/measures.ts`
  (`algebraicConnectivity`, `spectralGap`, `cheegerConstant`), `graph/community.ts` (`spectralBisection`).
- **Evidence.** Barabasi-Albert graphs: `fiedlerVector` n = 200 23 ms, **n = 800 2.0 s** (exponent 3.2); `spectralEmbedding` with two
  dimensions 44.7 ms to 1.98 s; `heatKernel` 21.5 ms at n = 100, 586 ms at n = 400; `effectiveResistance` 5.7 ms at n = 100, 208 ms
  at n = 400; `algebraicConnectivity` 9.2 to 82 ms; `spectralBisection` n = 300 113 ms. `graphFourierTransform` and `heatKernel` at
  n = 150 take 16 to 18 ms each call because each call decomposes the Laplacian again. A graph of 5,000 nodes needs a 200 MB dense
  matrix and minutes.
- **Who pays.** Spectral clustering and embeddings, Laplacian positional encodings (`laplacianPositionalEncoding`), graph signal
  processing, the connectivity measures; callers that apply several filters to one graph pay the decomposition each time.
- **Fix.** Use the sparse Laplacian (`laplacianCsr` exists, 10 ms at n = 8,000) with a few Lanczos or LOBPCG iterations for the
  k smallest pairs (the Krylov and Lanczos eigensolvers of `numerics/linalg`, merged in f97e5fcdf, iterate on plain arrays), a
  conjugate-gradient solve on the Laplacian for the resistances of chosen pairs, and a cached `GraphSpectrum` (eigenpairs
  computed once) that the transform, kernel and wavelets share. Keep the dense path for n below about 150.
- **Gain.** From O(n^3) to O(k m) (n = 800 from 2 s to tens of ms); one decomposition for several filters.
- **Risk.** Eigenvector signs and the last bits change (fix the sign convention, for instance the largest component
  positive); a decision for the owner.
- **Effort.** Medium.

### NS-15. Activations written as chains of primitives

- **Where.** `nn/functional/activations.ts`: `gelu` (:121, five primitives with an `erf` rule, or the tanh form with a `pow`), `silu`
  (:142), `mish` (:159), `elu` (:84, `where`, `greater`, `minimum`, `expm1`, `mul`), `selu`, `celu`, `leakyRelu`, `logsigmoid`,
  `hardswish`, `softsign`; `softplus` is a `where` and a `logaddexp` although the tensor `softplus` is already one kernel.
- **Evidence.** 256 x 256, forward and backward in the same process (the machine was very loaded, so only the order is firm):
  `relu` 1.3 ms; `gelu` 3.4 to 15 ms, the tanh form 10 ms; `mish` 8.4 to 12.9 ms; `elu` 4.1 to 7.5 ms; `silu` 2.8 to 5.5 ms; `logsigmoid`
  8.4 ms; `leakyRelu` 2.5 ms. By the composites batch (`softplus`, `relu`, `tanh`'s slope, `sigmoid`'s slope as kernels) the same
  rewrite gave 1.2 to 2x on the backward pass of the tensor-level ones.
- **Who pays.** The MLP of every transformer (gelu on 4 d values a token: at 512 tokens and d = 256 that is 0.5 million
  elements a layer, 27 to 120 ms forward and backward at the measured rates against about 45 ms for the first product of that
  layer at 6 GFLOPS; an estimate), SwiGLU and GeGLU blocks, every network that does not use relu.
- **Fix.** Fused forward kernels with closed-form slopes for `gelu` (erf and tanh forms), `silu`, `mish`, `elu`/`selu`/`celu`,
  `leakyRelu`, `logsigmoid`, `hardswish`; `nn`'s `softplus` calls the tensor kernel. Same recipe as the composites batch.
- **Gain.** 3 to 8x on the backward pass of the heavy ones.
- **Risk.** Last bits (covered by the decision of 2026-11-28); `softplus` above the threshold of 20 moves by 1e-9 relative.
- **Effort.** Medium (about ten kernels, one file).

### NS-16. `correlate` and `convolve` have no FFT route (core underneath)

- **Where.** `numerics/convolution/one-d.ts` (direct loops; `fftConvolve` and `oaConvolve` exist in the same file but nothing picks
  between them, as scipy's `method: 'auto'` does); direct callers in the area: `signal/similarity.ts:495-501`
  (`crossCorrelationLag`), `signal/estimation.ts:210` (`matchedFilter`), `signal/filters/apply.ts:747` (`movingAverage` convolves with a
  box of ones), `signal/wavelets/cwt.ts:117` (one direct convolution a scale, with kernels that grow with the scale).
- **Evidence.** `crossCorrelationLag` n = 2,000 5.7 ms, n = 8,000 84 ms (exponent 1.94; an FFT correlation of 8,000 points is
  about 1 ms); `cwt` with 32 scales up to 126 and the Mexican hat: n = 2,048 120 ms, n = 8,192 552 ms (67 µs a sample); `movingAverage`
  with a window of 500, n = 32,768: 29.6 ms against 0.1 ms for a cumulative sum; `matchedFilter` with 500 taps, n = 32,768: 32.5 ms.
- **Who pays.** Template matching, lag estimation, the continuous wavelet transform, smoothing; the cost is the product of the lengths.
- **Fix.** A cost model in `convolve` and `correlate` (direct when the shorter input is under about 30 taps or the product is small,
  FFT or overlap-add otherwise, `method` as an option); a running sum for `movingAverage`; `cwt` through `fftConvolve` per scale
  or one FFT of the signal shared by all scales.
- **Gain.** 40x at n = 8,000 for lag estimation; 5 to 10x for `cwt`; 300x for long moving averages.
- **Risk.** Last bits for the FFT route (a default of `'auto'` changes bits above the threshold; the decision of 2026-11-28 covers
  it, or keep `'direct'` the default for exact callers); a running sum changes the last bits.
- **Effort.** Small.

### NS-17. `timeSeriesFeatures` computes its entropies through generic KD-tree radius queries (core underneath)

- **Where.** `timeseries/features.ts:97` (`timeSeriesFeatures`: 41 features, sample and approximate entropy among them) through
  `numerics/spatial/trees.ts:153-290` (`recurse` and `queryRadius`, which allocate at every node: audit finding 14).
- **Evidence.** One call: n = 500 16 ms, n = 1,000 53 ms, n = 2,000 143 ms, n = 3,000 359 ms (exponent 1.7, 120 µs a sample at
  3,000). Profile at n = 3,000: `queryRadius` 21% and `recurse` 18% self, the garbage collector 8%, of a call that is otherwise short.
- **Who pays.** Feature extraction for series classification and anomaly detection (one call a series; 1,000 series of 3,000
  samples take 6 minutes).
- **Fix.** Count the pairs within the tolerance in the embedded space directly (one sorted pass on the first coordinate bounds each
  point's candidates; the Chebyshev distance needs no tree in m = 2, 3), or fix the allocation in `trees.ts` (audit 14), which
  also helps k-NN. Compute the features that share a spectrum or an autocovariance once.
- **Gain.** About 10x on the call (an estimate: the two entropies are about 60% of it).
- **Risk.** None (integer counts).
- **Effort.** Small to medium.

### NS-18. LSTM and GRU cells are about 25 tensor operations a step

- **Where.** `nn/functional/recurrent.ts:110-140` (`lstmStep`: an `add`, a `split`, four activations, three `mul`s, an `add` and a
  `tanh`; `gruStep` similar), driven by `recurrent` and `scan` one step at a time.
- **Evidence.** B = 8, input 16, hidden 32: LSTM forward 112 µs a step (22.5 ms for 200 steps), forward and backward 183 µs a step;
  GRU forward and backward 100 µs a step; RNN-tanh 36 µs a step. The step does 0.1 MFLOP, about 16 µs at the product kernel's rate;
  the rest is the dispatch of about 25 small operations (3 to 5 µs each at this size, see `small-tensor-overhead.md`).
- **Who pays.** Every recurrent model and any use of `scan` with a cell; the cost grows linearly with the length and does not
  shrink with the batch.
- **Fix.** A fused cell primitive (gates and state update in one kernel, the standard closed-form backward) per cell type, or an
  arena for the small tensors of one step (`docs/design/small-tensor-arena.md` covers the allocation half).
- **Gain.** 3 to 5x on recurrent training; less on large batches.
- **Risk.** Last bits.
- **Effort.** Large (three cells, two directions, projections, packed sequences).

### NS-19. `graph()` builds edges through string keys

- **Where.** `graph/graph.ts:112-175`: for each edge a template-string key (the two node indices joined with a comma) and a `Map<string, number>` lookup (:138), an object per
  edge and per edge's data; `toUndirected`, `toDirected`, `subgraph`, `reverse` and every generator go through the same builder.
- **Evidence.** `graph(edges)` of 11,984 edges: 7.8 ms (650 ns an edge); `toDirected` 7.5 ms; `subgraph` of half the nodes 1.9 ms; the
  dense `laplacian` of 3,000 nodes 101 ms against 7 ms for `adjacencyMatrix` (it builds the diagonal and subtracts with tensor
  operations).
- **Who pays.** Construction of every graph, the generators and the conversions; the dense Laplacian
  (`eye(n) * degrees - adjacency`, three n x n temporaries: 216 MB at n = 3,000).
- **Fix.** A numeric key `u * n + v` once the node count is known (or a sort of packed pairs for duplicate detection), and a
  direct write of the dense Laplacian.
- **Gain.** 3 to 5x on construction.
- **Risk.** None.
- **Effort.** Small.

### NS-20. Vision window operations: stereo matching, non-local means, descriptor matching

- **Where.** `vision/stereo.ts` (`blockMatching`, `semiGlobalMatching`: the window cost is summed afresh at each disparity),
  `vision/denoise.ts` (`nonLocalMeans`: the patch distance is summed afresh for each search offset), `vision/matching.ts`
  (`knnMatch`, `descriptorDistance`: scalar distances in a loop).
- **Evidence.** `blockMatching` 128 x 128, 16 disparities: 91 ms (5.5 µs a pixel); `nonLocalMeans` 64 x 64, patch 5, search radius 5:
  233 ms (4,096 pixels x 121 offsets x 25 patch taps at 19 ns); `knnMatch` of 800 128-d descriptors against 800: 339 ms (4.1 ns
  a multiply-add; a matrix product runs at about 0.33 ns).
- **Who pays.** Stereo and optical-flow pipelines, denoising, feature matching (SIFT, ORB).
- **Fix.** A cost volume with box filters (an integral image of the squared differences per disparity or offset: O(1) a pixel); matching
  through the matrix-product form of the squared distance (the traced pairwise-distance primitive just merged covers the
  Euclidean case; see section 6).
- **Gain.** 5x on stereo, about 10x on non-local means, about 12x on matching.
- **Risk.** Last bits for the integral-image form and the product form.
- **Effort.** Medium.

### NS-21. Image dataset generators test each pixel against each polygon through closures

- **Where.** `datasets/images.ts` (`geometricScenes`: for every pixel, `for (const [p, sh] of shapesHere.entries())` with a `sh.inside`
  closure, then a second pass for the edges; `shapes` and `captionedShapes` similar).
- **Evidence.** `geometricScenes` (64 x 64, three polygons): 989 ms for 500 images, 5.1 s for 2,000 (about 2 ms an image, 0.5 µs a
  pixel); `shapes` 601 ms for 500 (1.2 ms an image); `captionedShapes` 152 ms for 500. The other generators with a row count run at 1 to 20 µs a
  row (the PDE-operator generators at 0.04 to 0.2 ms).
- **Who pays.** Tests and demos that generate thousands of images.
- **Fix.** Fill each polygon over its bounding box (or by scanlines) instead of testing all pixels; write the edge map in the
  same pass as the regions.
- **Gain.** About 10x.
- **Risk.** None (same inside test).
- **Effort.** Small.

### NS-22. Small items

- `bpeTokenize` is quadratic in the length of one word (500 characters 3.8 ms, 2,000 characters 65 ms; exponent 2.05): each merge
  rescans the word. Words are short after pre-tokenising, so it matters only for unsplit input; a linked list with a heap of ranks makes it O(n log n).
- `bm25Scores` and `scoreDocuments` score every document for every query: 0.45 ms a query at 2,000 documents, linear in the
  collection. A scoring pass over the postings of the query terms is O(sum of document frequencies) with the same sums.
- `simhash` takes 73 µs a document of 80 tokens (BigInt accumulation); two 32-bit halves in typed arrays would be several times faster.
- `medfilt` sorts a window of k values at every sample (1.2 µs a sample at k = 31; 24 ms for 20,000 samples); a sorted window updated by insertion is O(k) a sample.
- `ssa` takes a full SVD of the L x K trajectory matrix: n = 200 9.6 ms, n = 800 (L = 200) 408 ms (exponent 2.7); a truncated or
  randomised SVD, or FFT products for the Hankel matrix, applies when only the leading components are used.
- `damerauLevenshtein` is 5 times `levenshtein` per cell (28 against 5.2 ns); `bkSearch` at distance 2 scans most of a 4,000-word
  tree (1.3 ms a query).
- Real decoding allocates a few arrays of the vocabulary size per token (`logProbs` twice, `entropyOfLogits`); small beside the model's forward pass.

## 3. Fix batches

Batches that one agent each can fix without touching another batch's files, in order of value. "Decision" marks the ones that
need the owner (a change of results beyond the last bits, of an interface or of a default); all others are bit-identical or
covered by the standing decision on last bits (2026-11-28).

| Batch                                          | Findings                            | Files                                                                                                                                                                                         | Decision                                  | Notes                                                                                                                                                                              |
| ---------------------------------------------- | ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A. Scans and long convolutions                 | NS-2, NS-5                          | `nn/functional/state-space.ts`, `nn/functional/linear-recurrent.ts`, `nn/blocks/{state-space,mamba,recurrent-mixers,mechanics,continuous}.ts` (only where the sweep finds the per-step slice) | none                                      | Largest gain a line of change; pin gradient digests before the change as 881d79703 did. A direct causal loop first, the FFT form after the real FFT's batch rule is confirmed      |
| B. Detection boxes                             | NS-3                                | `vision/boxes.ts`, `metrics/detection.ts`                                                                                                                                                     | none                                      | Tiny; can run first or alongside any batch                                                                                                                                         |
| C. Graph algorithms                            | NS-4, NS-6, NS-13, NS-19, NS-10 (a) | `graph/traversal.ts`, `colouring-algorithms.ts`, `centrality.ts`, `measures.ts` (eccentricity, diameter), `_levels.ts`, `graph.ts`, `generators.ts`, `_build.ts`, `_neighbours.ts`            | NS-10 (b): the random stream (decision 1) | In-place state follows 45fe9095f (decision 3); keep the tie orders and pin the results with the existing tests                                                                     |
| D. Image filters and vision                    | NS-7, NS-20, NS-1 (in these files)  | `signal/image/*`, `vision/*`, `metrics/image-quality.ts`                                                                                                                                      | none                                      | The concrete fast path keeps the summation order; a running-sum box filter and the integral-image forms are optional last-bit changes. Owns every `from(fn)` site in these folders |
| E. Normalisation and activations as primitives | NS-8, NS-15                         | a new file of primitives in `tensor/ops/`, `nn/functional/{normalisation,activations}.ts`, `nn/module/normalisation.ts`                                                                       | decision 5 (where the primitives live)    | The recipe of the composites batch: fused forward, closed-form vjp, jvp, batch rule, `checkPrimitive`; regenerate pins                                                             |
| F. Matrix profile and series features          | NS-9, NS-17                         | `timeseries/{_profile,_matrix-profile,matrix-profile,scrimp,stumpi,multidimensional-profile,features}.ts`, `numerics/spatial/trees.ts`                                                        | none                                      | Reuse `prepareDiagonal`'s statistics to keep the bits; `trees.ts` is audit finding 14, check that the optim/learn review is not editing it                                         |
| G. Convolution and pooling kernels             | NS-12                               | `numerics/convolution/n-d.ts`, `nn/functional/{conv,pooling}.ts`                                                                                                                              | none                                      | Primitives with vjp, jvp, batch rule; the product kernel is untouched                                                                                                              |
| H. One-dimensional signals                     | NS-11, NS-16, NS-22 (signal parts)  | `numerics/convolution/one-d.ts` (the cost model), `signal/{similarity,estimation,decompositions}.ts`, `signal/filters/apply.ts`, `signal/wavelets/cwt.ts`                                     | decision 4 (the default of `method`)      | Run after G (same folder) or keep the cost model in this batch and leave G to `n-d.ts`                                                                                             |
| I. Graph spectral                              | NS-14                               | `graph/spectral.ts`, `resistance.ts`, `measures.ts` (algebraic connectivity), `community.ts` (`spectralBisection`)                                                                            | decision 2 (signs)                        | After batch C (shares `measures.ts`); after the numerics spectral batches settle                                                                                                   |
| J. Recurrent cells                             | NS-18                               | `nn/functional/recurrent.ts`, a new file of primitives                                                                                                                                        | decision 7 (fused cells or the arena)     | Large; measure again after the arena prototype                                                                                                                                     |
| K. Generators and text                         | NS-21, NS-22 (text parts)           | `datasets/images.ts`, `text/subword/bpe.ts`, `text/features.ts`, `text/fingerprinting.ts`                                                                                                     | none                                      | Low value; fill a gap                                                                                                                                                              |
| L. Copy sweep                                  | NS-1 (the rest)                     | the remaining `Float64Array.from(x, fn)` sites outside A to K, and the helper (`mapInto`, `zipInto` next to `ddot`)                                                                           | decision 6 (CLAUDE.md wording)            | Mechanical; do the helper and the twelve conversions first                                                                                                                         |

## 4. Decisions for the owner

1. **The random stream of the sparse random graphs (NS-10).** Geometric skipping makes `erdosRenyiGraph`, `stochasticBlockModel`, `randomDag` and
   `gnmRandomGraph` O(n + m), which draws differently for the same key (every seeded graph, and the tests and pins that use one, change).
   Keeping the draws gives 5.6x and about 10x less memory but stays O(n^2). Recommendation: do the bit-identical version now and the
   skipping version as a named option (`method: 'skip'`) that becomes the default at the next regeneration of pins.
2. **Eigenvector signs and tolerances in the spectral routines (NS-14).** An iterative solver returns vectors up to sign and to a tolerance.
   Recommendation: a fixed convention (the largest-magnitude component positive) documented in the TSDoc, a tolerance of 1e-10,
   the dense path kept below about 150 nodes.
3. **Algorithm state may be mutated in place (NS-4).** Steps that add one element should not copy the state. Precedent: 45fe9095f
   (`rademacherAlgorithm`, VMD). The contract question is whether a retained state (a checkpoint, an `observe` record, a fork) may alias a
   later one. Recommendation: yes for the arrays an algorithm owns, with checkpoints and forks copying on request (they encode when
   due, and a fit with `past: false` replays), written into `docs/structure.md` 3.3.
4. **The default of `method` in `convolve` and `correlate` (NS-16).** `'auto'` chooses FFT above a size and changes bits there.
   Recommendation: `'auto'` for the library's own callers (lag estimation, `cwt`, matched filters, moving averages), `'direct'` the default
   for user calls.
5. **Where the fused normalisation, activation and cell primitives live and whether they are exported (NS-8, NS-15, NS-18).**
   Recommendation: a file of internal primitives in `tensor/ops/` with the `nn` functions as the public face, so the API surface does not change.
6. **CLAUDE.md and `from(fn)` (NS-1).** The rule against hand-built arrays is about value containers. Recommendation: add that
   inside a private kernel a plain loop into a preallocated `Float64Array` is the sanctioned form and that `Float64Array.from(x, fn)`
   and `Array.from({ length }, fn)` are not (30 to 50 times a loop), pointing at the `mapInto` helpers.
7. **Fused recurrent cells or the small-tensor arena for LSTM and GRU (NS-18).** Recommendation: the arena first (it helps every small-tensor
   workload and is already designed); fused cells only if recurrent training still dominates afterwards.
8. **Whether the matrix-profile fix may move the distances by 1e-13 (NS-9).** Recommendation: reuse the library's rolling statistics, so
   no result moves; accept the last bits otherwise.

## 5. Looked at and found fine

Measured, with the figure:
- **The driver and the tape.** `runAlgorithm`: 0.8 µs a run and 0.11 µs a step. `bfs`, `dijkstra` and `connectedComponents` on a 10-node
  path cost 3 to 5 µs a call, 0.3 µs for the components.
- **The module layer.** `Module.apply` costs the same as the raw operations (176 against 176 µs for a 10-64-64-1 network, 64 rows);
  a training step is the product kernel's rate (about 6 GFLOPS) plus Adam (160 µs for six leaves; that belongs to the optim review);
  `fit`'s other measured per-step work (`globalNorm`, 20 µs) is 2%. Attention, linear layers and embeddings are
  product- or gather-bound: `scaledDotProductAttention` 4 x 8 x 64 x 32 at 5.2 ms for 17 MFLOP, `multiHeadAttention` linear in the
  batch, `embedding` 190 ns a token, `maskedSoftmax` and `linearAttention` quadratic or linear as expected.
- **Graphs.** The CSR build (`adjacencyCsr` 0.15 ms), `dijkstra` (77 ns an edge), `dfs` (an event an edge, 73 ns a step), `stronglyConnectedComponents`,
  `articulationPoints`, `bridges`, `minimumSpanningTree`, `pagerank`, `eigenvectorCentrality`, `hits`, `triangles`, `clustering`,
  `greedyColouring`, `maxFlow`, `labelPropagation`, the `barabasiAlbertGraph` and `wattsStrogatzGraph` generators,
  `randomWalks`, `node2vecWalks` and `neighbourSample` are linear or near it. `weisfeilerLehman` on 8,000 nodes (69 ms) hashes strings
  but is linear.
- **Signals.** `lfilter` (20 ns a sample for a 4th-order IIR, 140 ns for 101 FIR taps), `filtfilt`, `sosfilt`, `welch`, `periodogram`, `stft`,
  `istft`, `spectrogram`, `hilbert`, `resample`, `dwt`, `wavedec` and `dwt2`, `findPeaks`, `lombScargle`, `emd`, `vmd`, `burg`, `lpc`,
  `melSpectrogram`: linear, at FFT or loop speed.
- **Time series.** `acf`, `pacf`, `arimaFit` (80 ms at n = 2,000), `fitArma`, `etsFit`, `stl` (31 ms at n = 4,000), `mstl`, `garchFit`, `varFit`,
  `johansen`, `permutationEntropy`: linear.
- **Text.** `trainBpe` (20,000 words, vocabulary 4,000: 0.34 s), `trainWordPiece`, `trainUnigram`, the tokenisers (`wordTokenize`, `regexTokenize`,
  `bertPreTokenize`: 1 to 10 µs a sentence), `countVectorize` and `tfidfVectorize` (0.55 µs a token), `hashingVectorize`, `bm25` construction,
  `indexCorpus`, `countNgrams`, `ngramModel` with Kneser-Ney (2.5 µs a token), `levenshtein` (5 ns a cell), `minhash`, `nearDuplicates`,
  `qgramIndex`, `trie`, `porterStem` and `snowballStem`, `trainPunkt`, `splitSentences`, `treebankTokenize`.
- **Vision.** `gaussianBlur`, `pyrDown`, `threshold`, `equalizeHist`, `clahe`, `connectedComponentsWithStats`, `findContours`, `convexHull`,
  `approxPolyDP`, `minAreaRect`, `fast`, `orb`, `slic`, `kmeansQuantise`, `semiGlobalMatching`: per-pixel costs of 0.1 to 4 µs (the
  first two with the entry copy of NS-1).
- **Decoding.** `decodingAlgorithm` carries a cache (`scoreNext` with `cache` and `fed`), so a step feeds only the new token.
- **Datasets.** Most of the 96 generators with a row-count knob run at 1 to 20 µs a row (the PDE-operator generators at 0.04 to 0.2 ms); three image generators are the outliers (NS-21).

Read and judged fine without a separate measurement: the `Algorithm` contracts of the graph and time-series algorithms (typed
paths, one observe a step), the `nn` module registry, the cost and receptive-field functions (metadata only), `nn/init.ts`.

## 6. Overlaps with the agents at work

- **Tensor reductions and products** (merged: a4cfb0ad4 reductions over axes with a gap, edaec6986, the tiled transposes). The
  batch-norm shape (`mean` over [0, 2, 3]) was one of their cases; the batch-norm figures were re-taken on a tree that has them (main at
  2693aaf4e) and show the composite is still 4 to 10x a fused kernel. The product kernel (6 GFLOPS at every layout) is theirs; NS-12
  does not touch it.
- **FFT and the spectral and matrix-equation routines** (merged: the real FFT and mixed radix, values-only spectral routes,
  Bartels-Stewart). NS-5, NS-14 and NS-16 should call what they delivered (`fftConvolve`, `oaConvolve`, the Lanczos eigensolvers) and not
  rebuild it; NS-14 should check that `fiedlerVector` does not already take a values-only route.
- **Traced pairwise distances** (merged: the `cdist` primitive). NS-20's descriptor matching should use it; the vision matcher has its own scalar loop.
- **The reverse-mode Jacobians in `autodiff/transforms.ts`.** Not touched; NS-2 relies on the `unstack` and `split` gradients that
  881d79703 already uses.
- **The optim and learn review** (in progress, `agent-o3l7m1-revoptimlearn`). Adam's 160 µs (12 operations a leaf) and the neighbour
  search belong to it; NS-17's `trees.ts` item is audit finding 14 and should be coordinated with whoever fixes the spatial trees.
- **The three design notes** (the live run, the EP message store, the small-tensor arena). The arena (`docs/design/small-tensor-arena.md`)
  is the alternative to NS-18's fused cells and also lowers the per-operation cost behind NS-8 and NS-15.
- Core findings repeated here only where the area's own code is the cause: AT-5 (slices) is NS-2; TB-4/11/13/21 (composites) are the
  recipe for NS-8 and NS-15; audit 14 is half of NS-17.

## 7. Not examined, or only lightly

- `nn`'s adversarial attacks, pruning, quantisation, certification, SWAG, the variational layers and the generative, flow and recommender
  blocks: their steps are model forward and backward passes, so the per-step state copies (`Float64Array.from(s.x)` a step) are small
  beside them. Their `from(fn)` sites are in NS-1.
- `nn/blocks/mamba.ts`, `recurrent-mixers.ts`, `mechanics.ts` and `continuous.ts` were found by a grep for per-step slices (NS-2), not measured one by one.
- `vision` tracking, SfM, calibration, snakes, GrabCut and Haar cascades; `graph` isomorphism (exponential by nature), influence,
  percolation and opinion dynamics; `text` parsing (the CYK and Earley runs were not completed), PCFG, CRF templates and the linkage code;
  `timeseries` VECM, hierarchy reconciliation, particle filters; the real-data loaders in `datasets` (parsers of CSV, IDX and the UCI
  tables).
- Absolute figures are from a loaded machine. Relative figures taken in one process are firm; the rest should be re-taken on a quiet machine
  before they are quoted.
