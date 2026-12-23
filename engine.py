"""SimuVerse: bounded scenario planning, empirical demand forecast, robust inventory policy."""
import math
import numpy as np
from sklearn.linear_model import Ridge
TITLE='SimuVerse AI'
def demo():
    rng=np.random.default_rng(92)
    history=[int(max(0,100+0.22*t+15*np.sin(2*np.pi*t/7)+rng.normal(0,7))) for t in range(160)]
    return {'history':history,'initial_stock':145,'capacity':150,'lead_time':2,'horizon':21,'scenarios':160,'seed':17,'holding_cost':1.1,'shortage_cost':9,'order_cost':2,'demand_shock':0.25,'disruption_probability':0.15,'risk_weight':0.65,'budget':12}
def num(c,k,lo,hi,integer=False):
    v=c.get(k)
    if type(v) not in ((int,) if integer else (int,float)) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError(f'{k} must be in [{lo}, {hi}]')
    return v
def features(t):return np.column_stack((t,np.sin(2*np.pi*t/7),np.cos(2*np.pi*t/7)))
def forecast(history,horizon):
    y=np.asarray(history,float);t=np.arange(len(y));split=len(y)-14
    candidates={'seasonal naive':np.resize(y[split-7:split],14),'ridge trend + weekday':Ridge(alpha=2).fit(features(t[:split]),y[:split]).predict(features(t[split:]))}
    scores={k:float(np.mean(abs(y[split:]-v))) for k,v in candidates.items()}
    best=min(scores,key=scores.get)
    model=Ridge(alpha=2).fit(features(t),y)
    prediction=np.resize(y[-7:],horizon) if best=='seasonal naive' else model.predict(features(np.arange(len(y),len(y)+horizon)))
    fitted=np.resize(y[:7],len(y)) if len(y)<14 else (y[:-7] if best=='seasonal naive' else model.predict(features(t)))
    errors=y[7:]-fitted if best=='seasonal naive' else y-fitted
    return np.maximum(prediction,0),max(float(np.std(errors)),1),scores,best
def worlds(m,sd,c,seed):
    rng=np.random.default_rng(seed); n=c['scenarios']; h=c['horizon']
    stress=rng.random((n,1))<.35
    demand=np.maximum(0,np.rint(m[None,:]*(1+c['demand_shock']*stress)+rng.normal(0,sd,(n,h))))
    disruption=rng.random((n,h))<c['disruption_probability']
    return demand,disruption
def upper_tail_mean(cost,alpha=.9):
    """Empirical expected shortfall: fractional boundary weight for finite samples."""
    a=np.sort(np.asarray(cost,float))[::-1];mass=len(a)*(1-alpha)
    whole=int(math.floor(mass+1e-12));fraction=max(0,mass-whole)
    return float((a[:whole].sum()+(fraction*a[whole] if whole<len(a) else 0))/mass)
def evaluate(policy,demand,disruption,c):
    n,h=demand.shape;inventory=np.full(n,c['initial_stock'],float); pipeline=np.zeros((n,h+c['lead_time']+1));cost=np.zeros(n);lost=np.zeros(n);ordering=np.zeros(n)
    for t in range(h):
        inventory+=pipeline[:,t]
        served=np.minimum(demand[:,t],inventory);inventory-=served;short=demand[:,t]-served;lost+=short
        position=inventory+pipeline[:,t+1:].sum(axis=1)
        order=np.minimum(np.maximum(policy-position,0),c['capacity']*np.where(disruption[:,t],.35,1))
        if t+c['lead_time']<h:pipeline[:,t+c['lead_time']]+=order
        else:order[:]=0
        ordering+=order;cost+=c['holding_cost']*inventory+c['shortage_cost']*short+c['order_cost']*order
    q=float(np.quantile(cost,.9));tail=upper_tail_mean(cost); fill=1-float(lost.sum()/max(demand.sum(),1))
    return {'target':int(policy),'mean_cost':round(float(cost.mean()),3),'p90_cost':round(q,3),'tail_cost':round(tail,3),'fill_rate_pct':round(100*fill,3),'objective':round(float(cost.mean())+c['risk_weight']*(tail-float(cost.mean())),3)}
def run(c):
    if not isinstance(c,dict):raise ValueError('Expected JSON object')
    history=c.get('history')
    if not isinstance(history,list) or not 35<=len(history)<=4000 or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=100000 for v in history):raise ValueError('History needs 35–4000 nonnegative finite daily demands')
    for k,lo,hi,it in [('initial_stock',0,100000,False),('capacity',1,100000,False),('lead_time',1,7,True),('horizon',7,60,True),('scenarios',30,500,True),('seed',0,2**31-2,True),('holding_cost',0,10000,False),('shortage_cost',.01,10000,False),('order_cost',0,10000,False),('demand_shock',0,2,False),('disruption_probability',0,1,False),('risk_weight',0,1,False),('budget',5,20,True)]:num(c,k,lo,hi,it)
    trace=[]
    def log(tool,reason):trace.append({'tool':tool,'reason':reason,'status':'complete'})
    m,sd,scores,best=forecast(history,c['horizon']);log('forecast',f'Chronological validation selected {best}')
    train=worlds(m,sd,c,c['seed']);log('scenario_generator','Sample common demand shocks and supplier disruptions')
    baseline=max(1,int(np.mean(m)*(c['lead_time']+1)));targets=sorted(set(max(1,int(baseline*f)) for f in [.7,1,1.2,1.5,1.8]))
    evaluated={}
    for target in targets[:max(1,c['budget']-3)]:evaluated[target]=evaluate(target,*train,c)
    if baseline not in evaluated:evaluated[baseline]=evaluate(baseline,*train,c)
    log('policy_search','Evaluate order-up-to targets using common random worlds')
    remaining=max(0,c['budget']-len(evaluated)-2)
    if remaining:
        center=min(evaluated,key=lambda t:evaluated[t]['objective'])
        probes=sorted(set(max(1,int(center*f)) for f in [.85,.925,1.075,1.15])-set(evaluated))
        for t in probes[:remaining]:evaluated[t]=evaluate(t,*train,c)
        log('adaptive_refinement','Refine policy around lowest risk-adjusted cost')
    chosen=min(evaluated,key=lambda t:evaluated[t]['objective'])
    hold=worlds(m,sd,c,c['seed']+1)
    selected=evaluate(chosen,*hold,c); reference=evaluate(baseline,*hold,c);log('independent_validation','Compare selected policy against baseline in unseen simulated worlds')
    stress=dict(c,demand_shock=min(2,c['demand_shock']+.30),disruption_probability=min(1,c['disruption_probability']+.20))
    stressed=evaluate(chosen,*worlds(m,sd,stress,c['seed']+2),stress);log('adversarial_stress','Apply stronger demand/supply shocks in a separate scenario set')
    gain=100*(reference['objective']-selected['objective'])/max(reference['objective'],1e-12)
    return {'status':'Validated' if selected['objective']<=reference['objective'] else 'Needs review','metrics':{'Selected target':chosen,'Holdout mean cost':selected['mean_cost'],'Holdout fill rate %':selected['fill_rate_pct'],'Risk-adjusted improvement %':round(gain,2),'Stress fill rate %':stressed['fill_rate_pct']},'summary':f'Forecast: {best}. Selected order-up-to target {chosen}; baseline {baseline}. Independent scenario validation objective improvement: {gain:.2f}%.','trace':trace,'tables':{'Forecast validation':[{'model':k,'MAE':round(v,3)} for k,v in scores.items()],'Search candidates':list(evaluated.values()),'Independent scenarios':[dict(scenario='Baseline',**reference),dict(scenario='Selected',**selected),dict(scenario='Stronger shocks',**stressed)]},'chart':{'title':'Demand forecast (units/day)','labels':[str(i+1) for i in range(len(m))],'values':m.round(2).tolist()},'limitations':['Forecast and policy evaluation use synthetic default history and simulated future worlds. No real supplier validation.','Lost-sales inventory model; cost units are user-defined.','Scenario search is bounded, not globally optimal. Tail cost is empirical expected shortfall of the worst 10%, with fractional boundary weight.','No GPU or live LLM needed.']}
