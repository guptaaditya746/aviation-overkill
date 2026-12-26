import numpy as np
from hierarchy import hierarchy
from statistical import transform,structural,regression,gaussian,trend_model
from learning import learning

GROUPS={
'bench':'naive drift ets_reference ridge_reference',
'hierarchy':'annual semi quarter bottom rolling mint lad adaptive window_blend',
'growth':'drift_growth linear exp logistic gompertz analog piecewise flat robust accelerate',
'regime':'pelt binary online cusum rolling_break markov hmm',
'regression':'fourier hinge spline huber lasso elastic quantile pooled regime ar sarimax',
'structural':'ets arima sarima ucm dlm student',
'decomposition':'stl mstl ssa wavelet emd',
'gaussian':'gp gp_break',
'tree':'extra cat lgb xgb ridge_ml',
'neural':'mlp gru nbeats'}
GROUPS={k:v.split() for k,v in GROUPS.items()}
SPACE=dict(window=[36,48,60,72,84,96,120,144,180,216],
           scale=['raw','log','sqrt','box'],k=[1,2,3,4,5,6],
           damp=[.8,.85,.9,.95,.98,1.],alpha=[.0001,.001,.01,.1,.5,1.],
           profile=['last','median','analog','bayes','functional','dynamic','weighted'],
           growth=GROUPS['growth'],dynamic=[True,False],calendar=[True,False],
           breaks=[0,1,2,3,4],season=['add','mul'],decay=[.9,.95,.98,.995,1.],
           strategy=['direct','hybrid','pooled','multi','recursive'])
KEYS={'hierarchy':'profile growth damp alpha','growth':'profile damp alpha',
      'regime':'growth damp','regression':'k dynamic calendar damp alpha decay breaks',
      'structural':'k dynamic decay season damp','decomposition':'k growth damp',
      'gaussian':'k alpha','tree':'strategy k alpha','neural':'k alpha','bench':''}

def config(group,method,params):
    c=dict(group=group,method=method,seed=746)
    if group=='bench':
        return c
    for key in ['window','scale']+KEYS[group].split():
        c[key]=params[key]
    if group in ('hierarchy','growth','regime','tree','neural'):
        c['scale']='raw'
    if group in ('tree','neural'):
        c['window']=max(84,c['window'])
    if group=='growth':
        c['growth']=method
    return c

def forecast(y,c):
    group,m=c['group'],c['method']
    y=np.asarray(y,dtype=float)
    if group=='bench':
        if m=='naive':
            return np.tile(y[-12:],3)
        if m=='drift':
            return np.tile(y[-12:],3)+(y[-12:].mean()-y[:12].mean())/(len(y)//12-1)*np.arange(1,4).repeat(12)
        if m=='ets_reference':
            return structural(y,dict(method='ets',damp=1.,season='mul'))
        return regression(y[-60:],dict(method='pooled',damp=1.,alpha=.01,decay=1.))
    history=y[-c['window']:]
    c=dict(c,offset=len(y)-len(history))
    x,inv=transform(history,c['scale'])
    if group in ('hierarchy','growth'):
        pred=hierarchy(x,dict(c,method='annual') if group=='growth' else c)
    elif group=='regime':
        pred=trend_model(x,dict(c,method='rolling') if m=='rolling_break' else c)
    elif group=='regression':
        pred=regression(x,c)
    elif group=='structural':
        pred=structural(x,c)
    elif group=='gaussian':
        pred=gaussian(x,c)
    elif group=='decomposition':
        pred=trend_model(x,c)
    else:
        pred=learning(x,c)
    return inv(np.asarray(pred))
