# A cost model for networks from their description (NF-1)

The figures of the AI Field Notes quote the parameters, multiply-adds, output shapes and receptive fields of networks
that are never trained: VGG-16, a stack of depthwise convolutions, a video network. They are drawn while a slider moves,
so the numbers must come from arithmetic, not from a network built with its weights (VGG-16 alone is 138 M parameters,
1.1 GB as float64). This note records what the engine has, the choice and the smallest version built.

## What the engine has

- **Primitives know their shapes.** Every primitive declares `abstractEval` (output shapes and dtypes from input
  shapes). Nothing runs a whole function abstractly: the only caller outside the primitives is the zero-size fallback
  of `vmap`. There is no `evalShape` (JAX's `jax.eval_shape`) trace.
- **Modules allocate their weights when built.** Every module calls `initParams` in its constructor, so a module cannot
  exist without its weights. `parameterCount()` counts the allocated tensors.
- **Modules know their output shapes.** `outputShape(inputShape)` is written by hand for every module and needs no data.
- **Counts by running.** `layerTable`, `flops` and `memoryEstimate` (`nn/describe.ts`) run a forward pass on zeros
  and count operations from the computation graph (`functionFlops`): exact for any module, but they allocate the weights
  and the activations.
- **Receptive fields from descriptions.** `receptiveField` (`nn/receptive-field.ts`) works from `ConvLayerSpec`s
  (kernel, stride, dilation, padding) and `layerSpecs` derives those from a built module.
- **Some layers read concrete data.** Many functional layers read `.data` or call `toFlat` in their loops (graph
  layers, decoding, quantisation), so an abstract trace would stop at them.

So a module cannot be evaluated shape-only today: the weights exist before any trace starts, and an abstract trace
would have to be written and would not pass through the layers that read data.

## Decisions

**D1. Costs from a description, not from a shape-only trace of a module.**
Recommendation: pure functions over a small description of layers (`LayerSpec`: convolution, pooling, dense,
normalisation, activation, dropout, flatten, and a sequence of them), in `nn/cost.ts` beside `receptive-field.ts`.
For: arithmetic only, so it is safe on a slider drag and handles VGG-16 at no cost; the same vocabulary as
`ConvLayerSpec`, whose receptive field it reuses; testable against published counts.
Against: a second description of a network beside the modules (a spec and a module can disagree; the tests tie the two
together on small modules); layers outside the vocabulary (attention, recurrent) have no cost until added.
Alternative: an `evalShape` trace (every primitive bound abstractly) with modules built lazily (shapes now, weights on
first use). It would cover every module written from primitives, but it changes `autodiff` and the constructor of every
module, and the layers that read data still stop it. It is for later, when a note needs the cost of arbitrary modules.

**D2. Count multiply-adds, not FLOPs.**
Recommendation: `multiplyAdds` per layer (a convolution's output elements times its kernel volume times the input
channels per group; a dense layer's rows times inputs times outputs; normalisation one per element; pooling,
activations and dropout none).
For: the unit of the published tables (torchvision's model table, ptflops, fvcore), and the one the figures quote;
FLOPs are twice it when a figure wants them.
Against: `functionFlops` counts FLOPs (two per multiply-add plus elementwise operations), so the two numbers differ by
convention; the docs of both say which they count.

**D3. One example, channels first.**
Recommendation: the input shape is one example's, `[C, ...spatial]` for convolutions and pooling (PyTorch's layout
without the batch axis); a dense layer acts on the last axis, as `Linear`.
For: the costs scale linearly in the batch, so the batch adds nothing but a factor; the same shapes as the modules'
`outputShape` without the batch.
Against: a caller with a batch multiplies by hand.

**D4. The receptive field rides along.**
Recommendation: each row of a network's cost carries the receptive field (size and jump per spatial axis) while the
layers keep positions (convolution, pooling, normalisation, activations), computed by `receptiveField`; it is absent
from the first layer that mixes positions (flatten, dense) on.
For: one call gives what the convolution figures quote; no second geometry code.
Against: a global pooling layer ends the receptive field in the same way as flatten, which the rows must say.

## What was built

`nn/cost.ts`: `LayerSpec`, `layerCost(spec, input)` (parameters, multiply-adds, output shape) and
`networkCost(layers, input)` (the totals, one row per layer with its input and output shapes, parameters,
multiply-adds and receptive field). Tests: VGG-16 and AlexNet at 224 x 224 give torchvision's parameter counts exactly
(138,357,544 and 61,100,840) and its multiply-adds to the two decimals of its table (15.47 G and 0.71 G); on small
networks the parameters and output shapes equal those of the built modules (`Conv2d`, `MaxPool2d`, `Linear`,
`BatchNorm2d`), and the receptive fields those of `receptiveFieldOf` on the same modules.

Later, when a note asks: transposed and grouped convolutions in the figures' detail (the spec has `groups`), attention
and recurrent layers, residual additions and concatenations (a graph rather than a sequence), a `costSpec(module)`
that derives the description from a built module as `layerSpecs` does for receptive fields, and the LLM serving and
fine-tuning calculators, which stay in the site.
