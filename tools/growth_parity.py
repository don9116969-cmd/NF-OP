"""Offline acceptance gate. Run from NF-OP with the original research extracts."""
from pathlib import Path
import sys
import duckdb
import numpy as np
import pandas as pd
if not __debug__:
    raise RuntimeError("Run parity with assertions enabled")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.growth import model as gm
from src.strategies.nifty_cond60 import signals
O=ROOT/'outputs'
F=O/'frozen_extended'
A=O/'B_risk'
B=O/'bn_finalists'
C=O/'B_recovery'
cal=pd.read_csv(A/'calendar.csv')
starts=dict(zip(cal.day,cal.t))
candidates=pd.read_csv(A/'candidates.csv').query('strategy!="Volume"')
marks=pd.read_csv(A/'marks.csv')
db=duckdb.connect(str(ROOT/'scratch/nfop_research.duckdb'),read_only=True)
db.execute("set timezone='Asia/Kolkata';set threads=3")
early=pd.read_csv(ROOT/'scratch/options_pre2026/S2_train_spot.csv',usecols=['day','m','close'])
late=db.sql("select day,m,close from spot where day between '2026' and '2026-06-30' and m between 0 and 374").df()
spot=pd.concat([early,late],ignore_index=True)
spot['timestamp']=pd.to_datetime(spot.day)+pd.to_timedelta(spot.m+555,unit='m')
nf=signals(spot,pd.Timestamp('2026-07-01'))
ev={(t.strftime('%Y-%m-%d'),t.hour*60+t.minute-555):side for t,(side,_) in nf.items() if t.year>=2023}
expected=pd.read_csv(F/'S2_signals.csv').query('qualified and day>="2023" and day<"2026-07"')
assert ev=={(r.day,r.m):r.option_type for r in expected.itertuples()},len(ev)
print('NIFTY signals',len(ev))
def contract(r):
    return r.strategy,r.entry[:10],r.side,r.strike,r.expiry,r.lot
for part in ('train','test'):
    a=pd.read_csv(B/(part+'.csv'))
    sp=np.load(B/(part+'_spot.npy'),mmap_mode='r')
    q=np.load(B/(part+'_quotes.npy'),mmap_mode='r')
    found={1:set(),2:set()}
    for j,v in enumerate(a.itertuples()):
        if v.day>'2026-06-30' or not 1<=v.dte<=10 or j+1>=len(a) or a.expiry.iloc[j+1]!=v.expiry:continue
        bars=dict(enumerate(sp[j,:360,:4]))
        def quote(k,s,t):
            i=(k-v.anchor)//100+20
            return float(q[j,int(s=='PE'),i,t,3]) if 0<=i<=40 else 0.
        for m,s in gm.SIGNALS.items():
            side=gm.bank_signal(s,bars,(v.prevhi,v.prevlo),quote)
            if not side:continue
            for cost in (1,2):
                for i in (range(41) if side=='CE' else reversed(range(41))):
                    strike=v.anchor+100*(i-20)
                    if gm.rank(s,side,bars[m][3],strike) is None:continue
                    path=q[j,int(side=='PE'),i]
                    if gm.eligible(s,float(path[m,3]),float(path[m,4]),v.qty,cost):
                        if 0<float(path[m+1,0])*(1+.005*cost)*v.qty<=gm.LIMIT[s]:
                            found[cost].add((s,v.day,side,strike,v.expiry,v.qty))
                        break
    for cost in (1,2):
        ref={contract(r) for r in candidates.itertuples() if r.strategy!='NIFTY' and r.cost==cost and (r.entry<'2026')==(part=='train')}
        assert found[cost]==ref,(part,cost,found[cost]^ref)
        print('Bank signals & contracts',part,cost,len(ref))
picks=pd.read_csv(F/'S2_picks.csv').merge(expected[['id','day','m']],on='id')
for r in candidates.query('strategy=="NIFTY"').itertuples():
    k=picks[(picks.day==r.entry[:10])&(picks.m==r.en%375-1)&(picks['mode']==('actual' if r.cost==1 else 'double'))]
    assert len(k)==1 and k.iloc[0].strike==r.strike and ev[r.entry[:10],r.en%375-1]==r.side
frames=[]
for (nfgroup,exp),v in candidates.groupby([candidates.strategy=='NIFTY','expiry']):
    file=F/'S2.parquet' if nfgroup else B/'chain'/(exp+'.parquet')
    db.register('pos',v)
    frames.append(db.sql(f"""select distinct rid,b.day,b.m,b.open,b.high,b.low,b.close,b.volume from '{file}' b
        join pos a on b.strike=a.strike and b.option_type=a.side {'and b.expiry=a.expiry' if nfgroup else ''}
        and b.day between substr(a.entry,1,10) and substr(a.exit,1,10) where b.volume>0""").df())
z=pd.concat(frames,ignore_index=True)
z['t']=z.day.map(starts)+z.m
z=marks[['rid','t']].merge(z,on=['rid','t']).sort_values(['t','rid'])
paths={i:v for i,v in z.groupby('rid')}
def stamp(d,m):
    h,n=divmod(int(m)+555,60)
    return f'{d} {h:02d}:{n:02d}'
def replay(cost,shadow=False,pair=False):
    b=gm.book(shadow)
    v=candidates[candidates.cost==cost]
    if pair:
        v=v[v.strategy.isin(['NIFTY','BN1'])]
    events=sorted((u,k,r.rid,r) for r in v.itertuples() for k,u in enumerate((r.en,r.ex)))
    trades=[];positions={}
    for u,k,i,r in events:
        s=r.strategy
        if k==0:
            x=paths[i].iloc[0]
            assert x.t==r.en
            ep=float(x.open if s=='NIFTY' else np.float32(x.open))*(1+.005*cost)
            assert abs(ep-r.ep)<.0001
            p=gm.enter(b,s,r.entry,r.side,r.strike,r.expiry,r.lot,ep,r.liq,cost)
            if p:positions[i]=p
            continue
        if i not in positions:continue
        p=positions.pop(i)
        for x in paths[i].itertuples():
            ts=stamp(x.day,x.m)
            why=p['pending'] or ('time' if gm.timed(p,x.day,x.m) else '')
            raw=float(x.open if s=='NIFTY' else np.float32(x.open))
            if not why:
                why=gm.barrier(p,x.low,x.high)
                if why:raw=p['target'] if why=='target' else min(raw,p['stop'])
            if why:
                xp=raw*(1-.005*cost)
                assert ts==r.exit and abs(xp-r.xp)<.0001,(i,s,ts,r.exit,xp,r.xp,why,r.reason)
                tr=gm.settle(b,s,ts,xp,why,cost)
                trades.append((i,tr['lots'],tr['net']))
                break
            gm.advance(p,ts,float(x.high if s=='NIFTY' else np.float32(x.high)),x.low,x.close,ev.get((x.day,x.m),p['side'])!=p['side'],cost)
        else:raise AssertionError((i,s,r.exit,p))
    assert not positions and not b['positions']
    got=pd.DataFrame(trades,columns=['rid','lots','net']).sort_values('rid')
    if pair:
        return got
    if shadow:
        ref=pd.read_csv(A/'trades.csv').query('name=="limited2026" and scenario==@cost and lots>0')
    else:ref=pd.read_csv(C/'candidate.csv').query('cost==@cost')
    ref=ref.sort_values('rid')
    assert list(got.rid)==list(ref.rid) and list(got.lots)==list(ref.lots)
    diff=got.net.values-ref.net.values
    if max(abs(diff))>=.0001:
        print(ref.assign(diff=diff).loc[abs(diff)>=.0001,['rid','strategy','net','diff']].to_string(index=False))
    assert max(abs(diff))<.0001
    print('Shadow' if shadow else 'Growth',cost,len(got),round(got.net.sum(),2))
    return got
if __name__=='__main__':
    for cost in (1,2):
        for shadow in (False,True):replay(cost,shadow)
