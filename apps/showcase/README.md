# omai showcase

Run `make showcase` to open the application at `http://localhost:5320`.

The curriculum is recorded in [`src/curriculum.ts`](src/curriculum.ts). It plans 100 lessons across ten chapters, with separate lessons for fully Bayesian regression and learned corruption. Lessons 1–69 and 71, plus both companions, currently have runnable routes; the remaining entries are implementation targets. Lesson 70 remains planned because an exploratory two-coordinate EP fit did not converge reliably. An `existing model` entry identifies a reusable worker and model, but does not claim that the curriculum lesson is ready.

[`EP_AUDIT.md`](EP_AUDIT.md) records the inference and plot provenance of every runnable curriculum lesson.

## Chapter I

Lessons 1–6 have separate five-step labs. The first two calculate with Gaussian messages directly. Lessons 3–6 inspect distinct parts of a recorded clutter-model EP update: the cavity, the true mixture factor and tilted density, the moment projection, and the outgoing site. Lesson 7 assembles those operations around the actual factor graph and displays the model definition from the engine source. Lessons 8–10 introduce Beta–Bernoulli, Gamma–Poisson, and Dirichlet–categorical updates with successive observations.

The labs render their explanations and TeX before computation completes. The worker starts on page load, and the progress bar reports preparation. Scrolling or selecting a step changes the figure. The graph and density figures can be expanded into a large step-through view. Lesson 7's source panel uses syntax highlighting and focuses the lines relevant to the selected step. Adjacent lessons link directly to each other.

Charts and the graph replay use `omai-render`; equations use the library's TeX renderer through [`src/kit/Maths.tsx`](src/kit/Maths.tsx). The TeX renderer is backed by KaTeX. Buttons, cards, progress bars and dialogs use the local shadcn components in `src/components/ui/`.

## Chapter II

Lesson 11 propagates a Gaussian through an affine observation and compares EP with an independent numerical posterior. Lesson 12 observes a binary answer through a sigmoid likelihood and compares the resulting asymmetric posterior with EP's Gaussian belief. Lesson 13 studies a hard inequality and compares EP with an analytic truncated Gaussian. Lesson 14 uses an ordered-probit observation with two cut points. Lesson 15 follows a hidden discrete gate and compares its EP source probabilities with the exact two-state calculation. Lesson 16 visualises a correlated vector Gaussian before and after observing a noisy sum, and compares the EP covariance with exact Gaussian conditioning. Lesson 17 updates a coupled mean and variance using the normal–gamma message family and checks EP against the conjugate formulas after each reading.

Lesson 18 runs alpha EP at three settings on one ambiguous likelihood model and plots each final Gaussian against the same exact posterior. Lesson 19 plots the engine's recorded belief-change traces for serial, flooding, and damped serial schedules. Lesson 20 starts the same graph from five sets of site messages, then compares their converged beliefs with independent quadrature. Each lesson shows the actual model or factor-graph declaration and inference calls used by its worker.

## Chapter III

Lesson 21 asks for posterior mass in a fair-enough coin-bias interval, rather than reading only the mean. Lesson 22 follows an early head streak and later reversal through twenty separate EP fits. Lesson 23 infers two click rates and integrates the probability that B exceeds A. Lesson 24 displays the joint Dirichlet posterior on a simplex, including its negative correlation and predictive probabilities. These labs keep all five explanations visible from the start; the figure follows the selected step.

Lessons 25–28 move through known-noise measurement, unknown noise and Student-t prediction, sensors with different reliability, and event counts with unequal exposure. Each worker runs omai inference after successive observations and compares the inferred means with an independent conjugate calculation.

Lesson 29 uses the existing zero-inflated Poisson model, showing observed zeros, the plain-model fit, inferred structural-zero assignments, factor log-odds and the posterior switch probability. Lesson 30 uses the existing censored Weibull factor graph, showing failure and censoring observations, a paired factor update, uncertainty during inference, the effect of dropping censored units and the survival band. Both workers were run with their independent numerical references.

## Continuing the curriculum

The old worker-backed examples remain available in `src/stories/` as source models for later lessons. Their earlier story routes are not exposed in this application. Add a curriculum route only when that lesson has a distinct teaching sequence and its inference route has been verified. The advanced models in chapters IX and X are targets, not claims of current EP support.
