import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ResponsiveChart, useColourMode } from 'omai-render/react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from './kit/LessonLink.tsx'
import { Button } from './components/ui/button.tsx'
import { Card } from './components/ui/card.tsx'
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogTitle } from './components/ui/dialog.tsx'
import { Progress } from './components/ui/progress.tsx'
import { Tex } from './kit/Maths.tsx'
import { useStoryRun } from './kit/useStoryRun.ts'
import type { Result, Taken } from './stories/how-expectation-propagation-works/compute.ts'

type Kind = 1 | 2 | 3 | 4 | 5 | 6
type Step = { title: string; body: string; formula: string; observation: string }
type Lesson = { title: string; lede: string; question: string; steps: readonly Step[] }

const lessons: Record<Kind, Lesson> = {
  1: { title: 'A probability distribution as a message', lede: 'A message does not name a single answer. It describes which answers a factor considers plausible, and how strongly.', question: 'What information fits in one Gaussian message?', steps: [
    { title: 'Start with uncertainty', body: 'A sensor reports a location near 1.5, but its reading has standard deviation 1.2. The bell curve represents possible locations, including those away from the reported centre.', formula: String.raw`m(x)=\mathcal N(x;1.5,1.2^2)`, observation: 'The curve is a density. Its height is not a probability at one exact point; area over an interval is probability.' },
    { title: 'Read the centre', body: 'The mean describes where the message is centred. It is the weighted balance point of the curve, not a claim that the location must equal 1.5.', formula: String.raw`\mu=\mathbb E_m[x]=1.5`, observation: 'The vertical marker sits at the centre of mass of the density.' },
    { title: 'Read the spread', body: 'The standard deviation sets the scale of uncertainty. The shaded interval from 0.3 to 2.7 spans one standard deviation either side of the mean.', formula: String.raw`\sigma=1.2\qquad \sigma^2=1.44`, observation: 'The interval is descriptive, not a hard boundary: the curve continues outside it.' },
    { title: 'Change coordinates', body: 'EP stores the same Gaussian in natural parameters. Precision is the reciprocal of variance, and shift is precision multiplied by the mean.', formula: String.raw`J=1/\sigma^2=0.6944\qquad h=J\mu=1.0417`, observation: 'The curve is unchanged; only its coordinates have changed.' },
    { title: 'Why these coordinates?', body: 'In natural form the logarithm of the density is a quadratic. Multiplying messages will add their shifts and precisions. That is why the engine stores h and J rather than mean and standard deviation.', formula: String.raw`m(x)\propto\exp\!\left(hx-\tfrac12Jx^2\right)`, observation: 'One message is now ready to be combined with another.' },
  ] },
  2: { title: 'Multiplying information', lede: 'Two independent sensors express beliefs about the same unknown location. Their Gaussian messages can be combined without numerical integration.', question: 'What happens when evidence agrees or disagrees?', steps: [
    { title: 'The broad report', body: 'The first sensor centres its message at −1 but has standard deviation 2. It allows a wide range of locations.', formula: String.raw`m_1(x)=\mathcal N(x;-1,2^2)`, observation: 'The wide blue curve contributes little precision.' },
    { title: 'The focused report', body: 'The second sensor centres at 2 with standard deviation 1. Its narrower curve supplies four times the precision of the first.', formula: String.raw`m_2(x)=\mathcal N(x;2,1^2)`, observation: 'The sensors disagree on the centre; their different reliability determines the compromise.' },
    { title: 'Multiply the messages', body: 'Both messages constrain the same x. Their product has the shape of a new Gaussian. The centre moves toward the more precise sensor.', formula: String.raw`q(x)\propto m_1(x)m_2(x)`, observation: 'The combined curve peaks at 1.4 and is narrower than either input.' },
    { title: 'Add information', body: 'Gaussian multiplication is simple in natural coordinates: 0.25 + 1 = 1.25 precision, and −0.25 + 2 = 1.75 shift.', formula: String.raw`J=J_1+J_2=1.25\qquad h=h_1+h_2=1.75`, observation: 'No averaging rule was imposed; the weighted compromise follows from multiplying densities.' },
    { title: 'Convert back to a belief', body: 'Divide shift by precision to recover the mean. Invert precision to recover variance. The result is N(1.4, 0.8). The order of multiplication has no effect.', formula: String.raw`\mu=h/J=1.4\qquad \sigma=1/\sqrt J\approx0.894`, observation: 'This is the algebra the EP engine uses to assemble all incoming Gaussian messages.' },
  ] },
  3: { title: 'Removing information: the cavity', lede: 'A factor cannot judge its own contribution while that contribution is still inside the belief. The cavity asks what everyone else says.', question: 'What does the graph believe without this reading?', steps: [
    { title: 'Find the reading under review', body: 'In this six-reading clutter model, the highlighted measurement may come from the signal or from unrelated noise. The current belief already includes its previous Gaussian site.', formula: String.raw`q(x)\propto t_i(x)\prod_{j\ne i}t_j(x)`, observation: 'The observed dots are shown below the curves; their hidden signal or clutter labels are not supplied to inference.' },
    { title: 'Inspect its old contribution', body: 'The selected factor sent a Gaussian stand-in during an earlier update. Its natural parameters are recorded by the engine.', formula: String.raw`t_i(x)\propto\exp(h_i x-\tfrac12J_i x^2)`, observation: 'The stand-in is an approximation to one factor, not the complete posterior.' },
    { title: 'Remove that contribution', body: 'Divide the approximate belief by the selected site. In natural coordinates this subtracts two numbers, leaving the prior and all the other readings.', formula: String.raw`q_{\setminus i}(x)\propto q(x)/t_i(x)`, observation: 'The cavity curve is what the other factors currently believe.' },
    { title: 'See the arithmetic', body: 'The cavity shift is total shift minus the selected shift; cavity precision is total precision minus selected precision. The resulting mean and spread can change in either direction.', formula: String.raw`h_{\setminus i}=h-h_i\qquad J_{\setminus i}=J-J_i`, observation: 'Removing information is not the same as discarding the reading permanently.' },
    { title: 'Ask the right question', body: 'The cavity is the baseline for a fair re-evaluation: what does this one reading add to a belief formed without it? The next lesson applies the actual likelihood to that baseline.', formula: String.raw`\text{baseline}=q_{\setminus i}`, observation: 'This avoids counting the reading twice during its own update.' },
  ] },
  4: { title: 'Applying a factor: the tilted distribution', lede: 'The cavity is Gaussian, but the true reading likelihood is a mixture. Multiplying them exposes the shape that EP must approximate.', question: 'What does the real factor say?', steps: [
    { title: 'An ambiguous reading', body: 'The highlighted measurement might be a signal observation near x or clutter from a broad distribution centred at zero. In this model clutter has probability 0.4 and variance 10; signal readings have variance 1. The model does not know which source produced this value.', formula: String.raw`f_i(x)=(1-w)\mathcal N(y_i;x,1)+w\mathcal N(y_i;0,a)`, observation: 'Here w = 0.4 and a = 10. Both possible causes contribute to the factor value at each x.' },
    { title: 'Start from the cavity', body: 'The prior and the other measurements already constrain x. Their cavity density supplies the context in which this ambiguous reading is interpreted.', formula: String.raw`q_{\setminus i}(x)`, observation: 'The same reading can be more or less convincing depending on what the others say.' },
    { title: 'Evaluate the likelihood', body: 'At every candidate x, the engine evaluates the mixture likelihood. This is the real factor, before approximating it with a Gaussian site.', formula: String.raw`x\mapsto f_i(x)`, observation: 'The factor curve is scaled for comparison; only its relative height matters.' },
    { title: 'Form the local posterior', body: 'Multiply the cavity by the true factor and normalise. This tilted density contains the updated local information and need not be Gaussian.', formula: String.raw`\hat p_i(x)=Z_i^{-1}q_{\setminus i}(x)f_i(x)`, observation: 'The orange curve is the numerical tilted density from the recorded EP update.' },
    { title: 'Notice what changed', body: 'The difference between the cavity and tilt reveals exactly what this one observation contributed. Its shape can be asymmetric or multimodal because of the hidden signal/clutter choice.', formula: String.raw`Z_i=\int q_{\setminus i}(x)f_i(x)\,dx`, observation: 'The next lesson asks which aspects of this shape a Gaussian can preserve.' },
  ] },
  5: { title: 'Moment matching', lede: 'EP cannot store every bend in the tilted density. It selects the Gaussian with the same first two moments.', question: 'What does the approximation keep, and what does it lose?', steps: [
    { title: 'Look at the target', body: 'The tilted density is what this factor would produce if the cavity were exact. It may have shoulders that a single Gaussian cannot represent.', formula: String.raw`\hat p_i(x)`, observation: 'The orange curve is integrated by the engine rather than assumed to be Gaussian.' },
    { title: 'Locate its centre of mass', body: 'The first moment gives the mean of the tilted density. This is an integral over every candidate value, not simply the location of the highest peak.', formula: String.raw`\mu_i=\int x\hat p_i(x)\,dx`, observation: 'A shoulder can pull the centre away from the tallest peak.' },
    { title: 'Measure its spread', body: 'The second central moment measures uncertainty around that mean. It includes mass in tails or secondary regions.', formula: String.raw`v_i=\int(x-\mu_i)^2\hat p_i(x)\,dx`, observation: 'A broad tilted density leads to a broad matched Gaussian.' },
    { title: 'Project into the message family', body: 'The matched Gaussian has exactly those two moments. The original and projected curves can still have visibly different shapes.', formula: String.raw`q_{\mathrm{new}}(x)=\mathcal N(x;\mu_i,v_i)`, observation: 'The black curve is the Gaussian projection of this recorded tilt.' },
    { title: 'Name the approximation error', body: 'Moment matching preserves mean and variance; it cannot preserve asymmetry or multiple peaks. The divergence shown below quantifies this local shape difference.', formula: String.raw`\operatorname{Proj}(\hat p_i)=q_{\mathrm{new}}`, observation: 'The projection is a deliberate, inspectable loss of shape.' },
  ] },
  6: { title: 'Constructing the outgoing message', lede: 'The projected Gaussian includes both the cavity and this factor. The graph needs only the factor’s new contribution.', question: 'How does one local calculation become a graph message?', steps: [
    { title: 'Begin with the projection', body: 'The previous lesson produced a Gaussian matching the tilted density’s mean and variance. It represents the belief after applying this factor to the cavity.', formula: String.raw`q_{\mathrm{new}}(x)`, observation: 'The projected curve is a whole belief, not yet a message from one factor.' },
    { title: 'Subtract what others supplied', body: 'Divide the projection by the cavity so the outgoing message contains only this factor’s contribution.', formula: String.raw`t_i^{\mathrm{new}}(x)\propto q_{\mathrm{new}}(x)/q_{\setminus i}(x)`, observation: 'In natural parameters, division subtracts shifts and precisions.' },
    { title: 'Read the replacement site', body: 'The two natural parameters of the new site are calculated from the projected and cavity parameters. The engine records the same replacement on the graph edge.', formula: String.raw`h_i^{\mathrm{new}}=h_{\mathrm{new}}-h_{\setminus i}`, observation: 'A site can be flat or have an improper standalone shape; its role is as a factor in the product.' },
    { title: 'Check the round trip', body: 'Multiplying the cavity by the replacement site recovers the projected belief, up to normalisation. This is the algebraic check that the new message carries exactly the information intended.', formula: String.raw`q_{\setminus i}(x)t_i^{\mathrm{new}}(x)\propto q_{\mathrm{new}}(x)`, observation: 'The recorded engine message and this reconstruction agree within numerical tolerance.' },
    { title: 'Return it to the graph', body: 'The new site replaces the old one. Other factors will now see a changed cavity when their turn arrives. A full EP run repeats these local repairs across the graph.', formula: String.raw`q(x)\propto\prod_j t_j(x)`, observation: 'The final lesson shows the graph and a complete factor-by-factor sweep.' },
  ] },
}

const gaussian = (x: number, mean: number, sd: number) => Math.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI))
const fmt = (n: number | undefined) => n === undefined || !Number.isFinite(n) ? '—' : n.toFixed(3)
function metricsFor(kind: Kind, taken: Taken): readonly (readonly [string, string])[] {
  if (kind === 3) return [['belief J',fmt(taken.before.precision)],['old site J',fmt(taken.own.precision)],['cavity J',fmt(taken.cavity.precision)],['cavity mean',fmt(taken.cavity.shift/taken.cavity.precision)]]
  if (kind === 4) return [['reading',fmt(taken.point)],['clutter chance','0.400'],['clutter variance','10.000'],['tilt mean',fmt(taken.tilted.mean)]]
  if (kind === 5) return [['tilt mean',fmt(taken.tilted.mean)],['tilt sd',fmt(taken.tilted.sd)],['matched mean',fmt(taken.matched.shift/taken.matched.precision)],['shape gap',fmt(taken.divergence)]]
  return [['site shift',fmt(taken.standIn.shift)],['site precision',fmt(taken.standIn.precision)],['matched mean',fmt(taken.matched.shift/taken.matched.precision)],['engine gap',fmt(taken.engineGap)]]
}

function LessonFigure({ kind, step, taken, observations }: { kind: Kind; step: number; taken: Taken | undefined; observations: readonly number[] | undefined }) {
  const mode = useColourMode()
  const build = useCallback((figure: Figure) => {
    const x = kind <= 2 ? Array.from({ length: 241 }, (_, i) => -6 + i * .05) : [...(taken?.grid ?? [])]
    const own = taken?.own
    const bell = (shift: number, precision: number) => precision > 0 ? x.map(v => gaussian(v, shift / precision, 1 / Math.sqrt(precision))) : x.map(() => 0)
    const sets = kind === 1 ? [
      { name: 'Gaussian message', y: x.map(v => gaussian(v, 1.5, 1.2)), colour: 'tab0' },
    ] : kind === 2 ? [
      { name: 'broad sensor', y: x.map(v => gaussian(v, -1, 2)), colour: 'tab0' },
      ...(step >= 1 ? [{ name: 'focused sensor', y: x.map(v => gaussian(v, 2, 1)), colour: 'tab1' }] : []),
      ...(step >= 2 ? [{ name: 'combined belief', y: x.map(v => gaussian(v, 1.4, Math.sqrt(.8))), colour: 'fg' }] : []),
    ] : taken === undefined ? [] : kind === 3 ? [
      ...(step <= 2 ? [{ name: 'current belief', y: bell(taken.before.shift, taken.before.precision), colour: 'fgSecondary' }] : []),
      ...(step === 1 ? [{ name: 'old site', y: bell(own?.shift ?? 0, own?.precision ?? 0), colour: 'tab1' }] : []),
      ...(step >= 2 ? [{ name: 'cavity', y: [...taken.cavityDensity], colour: 'tab0' }] : []),
    ] : kind === 4 ? [
      ...(step >= 1 ? [{ name: 'cavity', y: [...taken.cavityDensity], colour: 'tab0' }] : []),
      ...(step === 0 || step === 2 ? [{ name: 'true factor', y: [...taken.factorValues], colour: 'fgSecondary' }] : []),
      ...(step >= 3 ? [{ name: 'tilted density', y: [...taken.tiltedDensity], colour: 'tab1' }] : []),
    ] : kind === 5 ? [
      { name: 'tilted density', y: [...taken.tiltedDensity], colour: 'tab1' },
      ...(step >= 3 ? [{ name: 'matched Gaussian', y: [...taken.matchedDensity], colour: 'fg' }] : []),
    ] : [
      ...(step <= 1 ? [{ name: 'projected belief', y: [...taken.matchedDensity], colour: 'tab1' }] : []),
      ...(step >= 1 ? [{ name: 'cavity', y: [...taken.cavityDensity], colour: 'tab0' }] : []),
      ...(step >= 2 && taken.standIn.precision > 0 ? [{ name: 'replacement site', y: bell(taken.standIn.shift, taken.standIn.precision), colour: 'fg' }] : []),
      ...(step >= 3 ? [{ name: 'reassembled belief', y: [...taken.matchedDensity], colour: 'tab1' }] : []),
    ]
    const top = Math.max(.1, ...sets.flatMap(s => s.y))
    const guides = kind === 1 ? [
      ...(step >= 1 ? [{ x: [1.5,1.5], y: [0,top], name: 'mean = 1.5', colour: 'tab1', width: 1.8 }] : []),
      ...(step >= 2 ? [{ x: [.3,.3], y: [0,top*.6], name: 'one sd below', colour: 'fgSecondary', width: 1.4 }, { x: [2.7,2.7], y: [0,top*.6], name: 'one sd above', colour: 'fgSecondary', width: 1.4 }] : []),
    ] : []
    return cartesian([lines([...sets.map(s => ({ x, y: s.y, name: s.name, colour: s.colour, width: 2.6 })), ...guides], { mode }), ...(kind > 2 && taken !== undefined ? [points([
      { x: [...(observations ?? [])], y: (observations ?? []).map(() => top * .04), name: 'observed readings', colour: 'fgSecondary', size: 7 },
      { x: [taken.point], y: [top * .04], name: 'reading under review', colour: 'tab1', size: 14 },
    ], { mode })] : [])], { mode, figure, x: { label: kind <= 2 ? 'unknown location x' : 'unknown signal location x', limits: [x[0] ?? -6, x.at(-1) ?? 6] }, y: { label: 'density', limits: [0, top * 1.13], show: false }, legend: true, tooltip: false })
  }, [kind, step, taken, observations, mode])
  return <ResponsiveChart aspect={1.65} narrowAspect={1.1} build={build} />
}

export function FoundationsLab({ kind }: { kind: Kind }) {
  const lesson = lessons[kind]
  const [step, setStep] = useState(0)
  const [expanded, setExpanded] = useState(false)
  const sections = useRef<(HTMLElement | null)[]>([])
  const seeds: Record<Kind, number> = { 1: 37, 2: 37, 3: 37, 4: 19, 5: 47, 6: 23 }
  const run = useStoryRun<Result>(() => new Worker(new URL('./stories/how-expectation-propagation-works/worker.ts', import.meta.url), { type: 'module' }), seeds[kind])
  useEffect(() => { if (kind > 2) run.start() }, [kind, run.start])
  useEffect(() => {
    const observer = new IntersectionObserver(entries => {
      const visible = entries.filter(e => e.isIntersecting).sort((a,b) => Math.abs(a.boundingClientRect.top-window.innerHeight*.38)-Math.abs(b.boundingClientRect.top-window.innerHeight*.38))[0]
      const index = visible === undefined ? -1 : sections.current.indexOf(visible.target as HTMLElement)
      if (index >= 0) setStep(index)
    }, { rootMargin: '-22% 0px -55% 0px' })
    sections.current.forEach(section => { if (section !== null) observer.observe(section) })
    return () => observer.disconnect()
  }, [])
  const go = (index: number) => {
    const next = Math.max(0, Math.min(4, index))
    setStep(next)
    sections.current[next]?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }
  const current = lesson.steps[step]
  const taken = run.result?.taken
  const progress = kind <= 2 ? 100 : run.phase === 'done' ? 100 : run.phase === 'running' ? ({ 'Making the measurements': 12, 'Passing messages, one factor at a time': 38, 'Reading one update in detail': 68, 'Reading the beliefs sweep by sweep': 88 } as Record<string, number>)[run.status] ?? 5 : 0
  return <main className="lab-page foundation-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter I · Lesson {String(kind).padStart(2,'0')} of 10</p><h1>{lesson.title}</h1><p>{lesson.lede}</p><div className="lab-preparation"><div><span role="status">{kind <= 2 ? 'Ready · analytic Gaussian calculation' : run.phase === 'done' ? `Ready · recorded EP run, ${run.result?.sweeps ?? 0} sweeps` : run.phase === 'error' ? run.error : run.status || 'Starting the inference worker'}</span></div><Progress value={progress} aria-label="Computation preparation"/><small>{kind <= 2 ? 'Numbers follow directly from Gaussian arithmetic.' : 'Figures use the actual recorded factor update.'}</small></div></div>
    <div className="foundation-question"><p className="eyebrow">The question</p><h2>{lesson.question}</h2>{kind > 2 ? <p>Six readings: {run.result?.points.map(fmt).join(' · ') ?? 'the observations will appear when inference is ready'}. The model hides which are signal and which are clutter.</p> : null}</div>
    <div className="journey-layout"><div className="journey-text"><p className="eyebrow">Five connected steps · select a step or scroll</p>{lesson.steps.map((item,i)=><section key={item.title} ref={el => {sections.current[i]=el}} className={`journey-step ${step===i?'active':''}`} role="button" tabIndex={0} aria-current={step===i?'step':undefined} onClick={()=>go(i)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go(i)}}}><div className="journey-step-number">{String(i+1).padStart(2,'0')}</div><div><h2>{item.title}</h2><p>{item.body}</p><div className="journey-formula" role="math"><Tex>{item.formula}</Tex></div></div></section>)}</div>
      <aside className="journey-figure"><Card><div className="journey-figure-head"><span>Figure · step {step+1} of 5</span><strong>{current?.title}</strong></div>{kind <= 2 || taken !== undefined ? <LessonFigure kind={kind} step={step} taken={taken} observations={run.result?.points}/> : <div className="journey-chart-empty"><span>q(x)</span><p>Preparing the recorded density curves.</p></div>}<p className="foundation-observation">{current?.observation}</p>{kind <= 2 || taken !== undefined ? <div className="foundation-metrics">{(kind===1 ? [['mean','1.500'],['sd','1.200'],['shift h','1.042'],['precision J','0.694']] : kind===2 ? [['sensor 1 precision','0.250'],['sensor 2 precision','1.000'],['product mean','1.400'],['product sd','0.894']] : metricsFor(kind,taken as Taken)).map(([label,value])=><div key={label}><span>{label}</span><strong>{value}</strong></div>)}</div> : null}<div className="journey-controls"><Button variant="outline" onClick={()=>go(step-1)} disabled={step===0}>← Previous</Button><Button variant="outline" onClick={()=>go(step+1)} disabled={step===4}>Next →</Button><Button onClick={()=>setExpanded(true)}>⛶ Expand figure</Button></div></Card></aside></div>
    <Dialog open={expanded} onOpenChange={setExpanded}><DialogContent className="foundation-dialog"><div className="model-dialog-head"><div><DialogTitle>{lesson.title}</DialogTitle><DialogDescription>Step {step+1} of 5 · {current?.title}</DialogDescription></div><DialogClose/></div><div className="model-dialog-body"><div className="model-dialog-copy"><p className="eyebrow">0{step+1} · focused view</p><h2>{current?.title}</h2><p>{current?.body}</p><div className="journey-formula" role="math"><Tex>{current?.formula ?? ''}</Tex></div><p>{current?.observation}</p><div className="journey-controls"><Button variant="outline" onClick={()=>setStep(n=>Math.max(0,n-1))} disabled={step===0}>← Previous</Button><Button onClick={()=>setStep(n=>Math.min(4,n+1))} disabled={step===4}>Next →</Button></div></div><Card className="foundation-dialog-figure">{kind <= 2 || taken !== undefined ? <LessonFigure kind={kind} step={step} taken={taken} observations={run.result?.points}/> : <div className="journey-chart-empty"><span>q(x)</span><p>Preparing the recorded density curves.</p></div>}</Card></div></DialogContent></Dialog>
    <nav className="journey-next" aria-label="Continue learning"><Link to={kind===1?'/':'/lab/ep/'+(kind-1)} className="back-link">← {kind===1?'Curriculum':'Previous lesson'}</Link><Link to={'/lab/ep/'+(kind+1)}>Next: {kind===6?'one complete EP update':lessons[(kind+1) as Kind].title} →</Link></nav>
  </main>
}
