import type { MultivariateNormal } from 'omai-engine/dists'
import { epRoute } from 'omai-engine/probprog/inference'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toArray, toFlat } from 'omai-engine/tensor'
import { session } from 'omai-engine/trace'
import { serveStory } from './kit/protocol.ts'

type Pair = readonly [number, number]
type Matrix = readonly [Pair,Pair]
export interface JointResult {
  readonly priorMean: Pair
  readonly priorCovariance: Matrix
  readonly exactMean: Pair
  readonly exactCovariance: Matrix
  readonly epMean: Pair
  readonly epCovariance: Matrix
  readonly observation: number
  readonly converged: boolean
  readonly sweeps: number
}

function compute(_seed:number,say:(status:string)=>void):JointResult {
  const priorCovariance:Matrix=[[1,0.8],[0.8,1]]
  const observation=1.5
  say('Defining a joint Gaussian variable')
  const model=defineModel('correlated pair',m=>{
    const coordinate=m.range('coordinate',{size:2,labels:['first','second']})
    const theta=m.latent('theta',d.multivariateNormal([0,0],{covariance:priorCovariance}),{dims:[coordinate]})
    m.observe('sum',d.normal(theta.sum(coordinate),0.5),m.data('sum',{role:'response'}))
  })
  const bound=model.bind({sum:observation})
  say('Passing vector-valued EP messages')
  const route=epRoute(bound)
  if(route.via!=='ep') throw new Error(`No plain EP route: ${route.verdict.reason}`)
  const run=session(route.method,{steps:60,mode:'eager',config:{tol:1e-10},logs:'off'})
  const posterior=route.method.posterior?.(run.state,run.config)
  if(posterior===undefined) throw new Error('No joint posterior')
  const joint=posterior.marginal('theta') as MultivariateNormal
  const epMean=toFlat(joint.loc) as unknown as Pair
  const epCovariance=toArray(joint.covariance()) as Matrix
  say('Checking the exact Gaussian conditioning')
  const denominator=3.6+0.25
  const gain=1.8/denominator
  const exactMean:Pair=[gain*observation,gain*observation]
  const cross=1.8*1.8/denominator
  const exactCovariance:Matrix=[[1-cross,0.8-cross],[0.8-cross,1-cross]]
  return {priorMean:[0,0],priorCovariance,exactMean,exactCovariance,epMean,epCovariance,observation,converged:run.status==='converged',sweeps:run.t}
}

serveStory(self,compute)
