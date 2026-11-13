import { cssText } from 'omai-render/theme'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { ColourToggle } from '../../site/src/shell/ColourToggle.tsx'
import { Link } from './kit/LessonLink.tsx'
import { usePath } from '../../site/src/shell/router.ts'
import { legacyLessonPath } from './curriculum.ts'
import { Splash } from './Splash.tsx'
import { EpLab } from './EpLab.tsx'
import { FoundationsLab } from './FoundationsLab.tsx'
import { ConjugateLab } from './ConjugateLab.tsx'
import { FactorLab } from './FactorLab.tsx'
import { GateLab } from './GateLab.tsx'
import { JointLab } from './JointLab.tsx'
import { PairLab } from './PairLab.tsx'
import { ControlLab } from './ControlLab.tsx'
import { EvidenceLab } from './EvidenceLab.tsx'
import { DieLab } from './DieLab.tsx'
import { MeasurementLab } from './MeasurementLab.tsx'
import { AdvancedLab } from './AdvancedLab.tsx'
import { RegressionLab } from './RegressionLab.tsx'
import { ClassificationLab } from './ClassificationLab.tsx'
import { MulticlassLab } from './MulticlassLab.tsx'
import { OrdinalLab } from './OrdinalLab.tsx'
import { CensoredLab } from './CensoredLab.tsx'
import { PoolingLab } from './PoolingLab.tsx'
import { SchoolsLab } from './SchoolsLab.tsx'
import { RandomSlopesLab } from './RandomSlopesLab.tsx'
import { RatingsLab } from './RatingsLab.tsx'
import { RankingLab } from './RankingLab.tsx'
import { PopulationABLab } from './PopulationABLab.tsx'
import { HyperGridLab } from './HyperGridLab.tsx'
import { CorrelatedOutcomesLab } from './CorrelatedOutcomesLab.tsx'
import { WishartLab } from './WishartLab.tsx'
import { MultiOutcomeRegressionLab } from './MultiOutcomeRegressionLab.tsx'
import { FaultyMachineLab } from './FaultyMachineLab.tsx'
import { OutlierAssignmentLab } from './OutlierAssignmentLab.tsx'
import { TwoPopulationLab } from './TwoPopulationLab.tsx'
import { Cluster2DLab } from './Cluster2DLab.tsx'
import { OldFaithfulLab } from './OldFaithfulLab.tsx'
import { MixtureModesLab } from './MixtureModesLab.tsx'
import { MixtureRegressionLab } from './MixtureRegressionLab.tsx'
import { StickLab } from './StickLab.tsx'
import { EffectiveComponentsLab } from './EffectiveComponentsLab.tsx'
import { MeanPrecisionMixtureLab } from './MeanPrecisionMixtureLab.tsx'
import { PolynomialLab } from './PolynomialLab.tsx'
import { SplineLab } from './SplineLab.tsx'
import { NeuronLab } from './NeuronLab.tsx'
import { GpPriorLab } from './GpPriorLab.tsx'
import { GpRegressionLab } from './GpRegressionLab.tsx'
import { GpLengthLab } from './GpLengthLab.tsx'
import { GpClassificationLab } from './GpClassificationLab.tsx'
import { FourierLab } from './FourierLab.tsx'
import { LatentCoordinatesLab } from './LatentCoordinatesLab.tsx'
import { RandomWalkLab } from './RandomWalkLab.tsx'
import './styles.css'

// omai-render's theme tokens as CSS variables, light on :root and dark under the `dark` class (as the site's shell writes them).
const THEME_CSS = `${cssText('light', ':root')}\n${cssText('dark', '.dark')}`

function App() {
  const path = legacyLessonPath(usePath())
  const isLab = path === '/lab/ep' || path === '/lab/ep/7' || path === '/story/how-expectation-propagation-works'
  const foundation = /^\/lab\/ep\/([1-6])\/?$/.exec(path)
  const conjugate = /^\/lab\/conjugate\/(8|9|10)\/?$/.exec(path)
  const factor = /^\/lab\/factor\/(11|12|13|14)\/?$/.exec(path)
  return (
    <div className="min-h-screen bg-bg text-fg">
      <style>{THEME_CSS}</style>
      <header className="showcase-header">
        <Link to="/" className="showcase-brand">
          <span className="brand-mark">o</span>
          omai <span>showcase</span>
        </Link>
        <Link to="/lab/ep/1" className="header-lab">EP laboratory ↗</Link>
        <div className="ml-auto">
          <ColourToggle />
        </div>
      </header>
      {conjugate !== null ? <ConjugateLab key={conjugate[1]} kind={Number(conjugate[1]) as 8 | 9 | 10} /> : factor !== null ? <FactorLab key={factor[1]} kind={Number(factor[1]) as 11 | 12 | 13 | 14} /> : path === '/lab/gate/15' ? <GateLab /> : path === '/lab/joint/16' ? <JointLab /> : path === '/lab/pair/17' ? <PairLab /> : /^\/lab\/control\/(18|19|20)$/.test(path) ? <ControlLab key={path} kind={Number(path.split('/').at(-1)) as 18 | 19 | 20} /> : /^\/lab\/evidence\/(21|22|23)$/.test(path) ? <EvidenceLab key={path} kind={Number(path.split('/').at(-1)) as 21 | 22 | 23} /> : path === '/lab/die/24' ? <DieLab /> : /^\/lab\/measurement\/(25|26|27|28)$/.test(path) ? <MeasurementLab key={path} kind={Number(path.split('/').at(-1)) as 25 | 26 | 27 | 28} /> : /^\/lab\/advanced\/(29|30)$/.test(path) ? <AdvancedLab key={path} kind={Number(path.split('/').at(-1)) as 29 | 30} /> : path === '/lab/time/71' ? <RandomWalkLab /> : path === '/lab/functions/69' ? <LatentCoordinatesLab /> : path === '/lab/functions/68' ? <FourierLab /> : path === '/lab/functions/67' ? <GpClassificationLab /> : path === '/lab/functions/66' ? <GpLengthLab /> : path === '/lab/functions/65' ? <GpRegressionLab /> : path === '/lab/functions/64' ? <GpPriorLab /> : path === '/lab/functions/63' ? <NeuronLab /> : path === '/lab/functions/62' ? <SplineLab /> : path === '/lab/functions/61' ? <PolynomialLab /> : path === '/lab/latent/60' ? <MeanPrecisionMixtureLab /> : path === '/lab/latent/59' ? <EffectiveComponentsLab /> : path === '/lab/latent/58' ? <StickLab /> : path === '/lab/latent/57' ? <MixtureRegressionLab /> : path === '/lab/latent/56' ? <MixtureModesLab /> : path === '/lab/latent/55' ? <OldFaithfulLab /> : path === '/lab/latent/54' ? <Cluster2DLab /> : path === '/lab/latent/53' ? <TwoPopulationLab /> : path === '/lab/latent/52' ? <OutlierAssignmentLab /> : path === '/lab/latent/51' ? <FaultyMachineLab /> : path === '/lab/hierarchy/50' ? <MultiOutcomeRegressionLab /> : path === '/lab/hierarchy/49' ? <WishartLab /> : path === '/lab/hierarchy/48' ? <CorrelatedOutcomesLab /> : path === '/lab/hierarchy/47' ? <HyperGridLab /> : path === '/lab/hierarchy/46' ? <PopulationABLab /> : path === '/lab/hierarchy/45' ? <RankingLab /> : path === '/lab/hierarchy/44' ? <RatingsLab /> : path === '/lab/hierarchy/43' ? <RandomSlopesLab /> : path === '/lab/schools/42' ? <SchoolsLab /> : path === '/lab/pooling/41' ? <PoolingLab /> : path === '/lab/classification/40' ? <CensoredLab /> : path === '/lab/classification/39' ? <OrdinalLab /> : path === '/lab/classification/38' ? <MulticlassLab /> : /^\/lab\/classification\/(36|37)$/.test(path) ? <ClassificationLab key={path} kind={Number(path.split('/').at(-1)) as 36 | 37} /> : path === '/lab/regression/31-unknown' ? <RegressionLab key={path} kind={31} variant="unknown" /> : path === '/lab/regression/35-learned' ? <RegressionLab key={path} kind={35} variant="learned-corruption" /> : /^\/lab\/regression\/(31|32|33|34|35)$/.test(path) ? <RegressionLab key={path} kind={Number(path.split('/').at(-1)) as 31 | 32 | 33 | 34 | 35} /> : foundation !== null ? <FoundationsLab key={foundation[1]} kind={Number(foundation[1]) as 1 | 2 | 3 | 4 | 5 | 6} /> : isLab ? <EpLab /> : <Splash />}
    </div>
  )
}

const root = document.getElementById('root')
if (root === null) throw new Error('index.html has no #root element')
createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
