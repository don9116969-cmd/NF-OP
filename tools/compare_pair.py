"""Run from NF-OP with original local historical extracts. No live API calls."""
import numpy as np
import pandas as pd
from itertools import groupby
from zipfile import ZipFile, ZIP_DEFLATED
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import growth_parity as g

out=g.O/"pair_vs_growth"
out.mkdir(exist_ok=True)
base=75000
days=pd.DatetimeIndex(pd.to_datetime(g.cal.day))
metrics=[];daily=[];trades=[];monthly=[];annual=[];by_slot=[];stress=[];reasons=[]
def trim(x):
    return x.sum()-x.nlargest((len(x)+19)//20).sum()

def basic(df):
    x=df.net
    w=x[x>0];l=x[x<=0]
    streak=[(a,len(list(b))) for a,b in groupby(x>0)]
    return dict(trades=len(x),wins=len(w),losses=len(l),net=x.sum(),ex_top5pct=trim(x),
                win_pct=100*len(w)/len(x),profit_factor=w.sum()/-l.sum() if l.sum() else np.nan,
                gross_win=w.sum(),gross_loss=l.sum(),avg_win=w.mean(),avg_loss=l.mean(),
                payoff=w.mean()/-l.mean(),expectancy=x.mean(),median=x.median(),
                best=x.max(),worst=x.min(),win_streak=max([b for a,b in streak if a]+[0]),
                loss_streak=max([b for a,b in streak if not a]+[0]))

def dd(eq):
    p=np.maximum.accumulate(np.maximum(base,eq))
    return (p-eq).max(),100*(1-eq/p).max()

for cost in [1,2]:
    for name in ["Pair","Growth"]:
        tag=dict(book=name,cost=cost)
        a=g.replay(cost,pair=name=="Pair").merge(g.candidates,on="rid").sort_values(["ex","rid"])
        a["balance"]=base+a.net.cumsum()
        a["year"]=a.exit.str[:4]
        a["month"]=a.exit.str[:7]
        a["charges"]=a.fees*a.lots
        a["qty"]=a.lots*a.lot
        a["duration_days"]=(pd.to_datetime(a.exit)-pd.to_datetime(a.entry)).dt.total_seconds()/86400
        z=g.marks.merge(a[["rid","lots","qty","en","ex","expiry","strike","side","strategy"]],on="rid").sort_values(["rid","t"])
        z["delta"]=z.groupby("rid").val.diff().fillna(z.val)*z.lots
        path=base+z.groupby("t").delta.sum().cumsum()
        assert abs(path.iloc[-1]-a.balance.iloc[-1])<.03
        marked=pd.Series(path.reindex(g.cal.t+374,method="ffill").fillna(base).values,index=days)
        ret=marked.pct_change().fillna(marked.iloc[0]/base-1)
        pk=marked.cummax().clip(lower=base)
        under=100*(marked/pk-1)
        day_pnl=marked.diff().fillna(marked.iloc[0]-base)
        m=a.groupby("month").net.sum().reindex(days.strftime("%Y-%m").unique(),fill_value=0)
        monthly.extend([{**tag,"month":t,"net":v,"trades":(a.month==t).sum()} for t,v in m.items()])
        for yr,v in a.groupby("year"):
            annual.append({**tag,"year":yr,**basic(v)})
        for s,v in a.groupby("strategy"):
            by_slot.append({**tag,"strategy":s,**basic(v)})
        for s,v in a.groupby("reason"):
            reasons.append({**tag,"exit_reason":s,"trades":len(v),"net":v.net.sum()})
        z["session"]=z.t.astype(int)//375
        gap=z.groupby(["rid","session"]).agg(o=("open","first"),cl=("close","last"),qty=("qty","first"),first=("t","first"),last=("t","last")).reset_index()
        prev=gap.groupby("rid").cl.shift()
        gap["value"]=prev*gap.qty
        gap["gap"]=(gap.o-prev)*gap.qty
        gap["late"]=(gap["first"]%375!=0)|(gap.groupby("rid")["last"].shift()%375!=374)
        nights=gap.dropna().groupby("session")[["value","gap"]].sum()
        bars=z[(z.t==z.en)|(z.t==z.ex)].copy()
        bars["index"]=np.where(bars.strategy=="NIFTY","N","B")
        frac=bars.groupby(["index","expiry","strike","side","t"]).qty.transform("sum")/bars.volume
        dd_cash,dd_pct=dd(path.values)
        if name=="Growth":
            ref=pd.read_csv(g.C/"metrics.csv").query("plan=='Scale5_2026' and cost==@cost").iloc[0]
            assert abs(dd_pct-ref.pct)<.001 and abs(a.net.sum()-ref.net)<.01
        cagr=100*((marked.iloc[-1]/base)**(365.25/(days[-1]-days[0]).days)-1)
        x=a.net
        d=day_pnl[day_pnl.abs()>.005]
        closed_days=a.groupby(a.exit.str[:10]).net.sum()
        metrics.append({**tag,**basic(a), "start":base,"final":marked.iloc[-1],"return_pct":100*x.sum()/base,
                 "cagr_pct":cagr,"mtm_dd_inr":dd_cash,"mtm_dd_pct":dd_pct,
                 "closed_dd_pct":dd(a.balance.values)[1],"daily_dd_pct":-under.min(),
                 "ulcer_daily_pct":np.sqrt(np.mean(under**2)),
                 "underwater_sessions":max([len(list(b)) for k,b in groupby(under<-.00001) if k]+[0]),
                 "sharpe":np.sqrt(252)*ret.mean()/ret.std(),"sortino":np.sqrt(252)*ret.mean()/np.sqrt(np.mean(ret.clip(upper=0)**2)),
                 "calmar":cagr/dd_pct,"romad":x.sum()/dd_cash,"green_months":(m>0).sum(),"months":len(m),
                 "avg_month":m.mean(),"best_month":m.max(),"worst_month":m.min(),"trades_per_month":len(a)/len(m),
                 "best_day_mtm":d.max(),"worst_day_mtm":d.min(),"ex_top5pct_active_mtm_days":trim(d),
                 "ex_top5pct_exit_days":trim(closed_days),"ex_top2":x.sum()-x.nlargest(2).sum(),
                 "ex_top5":x.sum()-x.nlargest(5).sum(),"ex_top10":x.sum()-x.nlargest(10).sum(),
                 "fees":a.charges.sum(),"avg_lots":a.lots.mean(),"max_lots":a.lots.max(),
                 "avg_hold_days":a.duration_days.mean(),"max_hold_days":a.duration_days.max(),
                 "nights":len(nights),"worst_gap":nights.gap.min(),"worst5_gap_mean":nights.gap.nsmallest(5).mean(),
                 "peak_overnight":nights.value.max(),"p95_overnight":nights.value.quantile(.95),
                 "imperfect_boundaries":gap.dropna().late.sum(),"peak_bar_participation":frac.max(),
                 "volume_violations":(frac>1).sum()})
        for period,v in [("2023-25",a[a.year<"2026"]),("2026 H1",a[a.year=="2026"])]:
            stress.append({**tag,"period":period,**basic(v)})
        daily.append(pd.DataFrame(dict(day=days,equity=marked.values,drawdown_pct=under.values,net=day_pnl.values,**tag)))
        trades.append(a.assign(book=name))
tables=dict(metrics=pd.DataFrame(metrics),annual=pd.DataFrame(annual),monthly=pd.DataFrame(monthly),
            daily=pd.concat(daily),trades=pd.concat(trades),strategies=pd.DataFrame(by_slot),
            periods=pd.DataFrame(stress),exit_reasons=pd.DataFrame(reasons))
for key,table in tables.items():
    table.to_csv(out/(key+".csv"),index=False,float_format="%.6f")
print(tables["metrics"].T.round(3).to_string())
print(tables["annual"].iloc[:,:8].round(2).to_string(index=False))
colors={"Pair":"#006963","Growth":"#994500"}
for which in ("compare","Pair","Growth"):
    fig,axs=plt.subplots(2,1,figsize=(12,7),height_ratios=[2.3,1],sharex=True)
    fig.subplots_adjust(left=.085,right=.97,bottom=.14,top=.83,hspace=.11)
    fig.text(.085,.93,{"compare":"NIFTY Cond60 + BN-1   vs   Portfolio B Growth","Pair":"NIFTY Cond60 + BN-1","Growth":"Portfolio B Growth"}[which],fontsize=19,weight="bold",color="#14283b")
    fig.text(.085,.875,"Options only    /    INR 75,000 shared    /    Daily marked equity    /    Jan 2023 – Jun 2026",fontsize=11)
    for ax in axs:
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",alpha=.25)
        ax.axvspan(pd.Timestamp("2026-01-01"),days[-1],color="#e8eef3")
        ax.set_xlim(days[0],days[-1])
    for (book,cost),v in tables["daily"].groupby(["book","cost"],sort=False):
        if which not in ("compare",book):continue
        style=dict(c=colors[book],lw=1.7 if cost==1 else 1.3,ls="-" if cost==1 else "--")
        axs[0].plot(v.day,v.equity,**style,label=f"{book}  {cost}×   {v.equity.iloc[-1]:,.0f}")
        axs[1].plot(v.day,v.drawdown_pct,**style)
    axs[0].legend(frameon=False,ncol=2,loc="upper left")
    axs[0].yaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x/1000:.0f}k"))
    axs[1].yaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:.0f}%"))
    axs[1].set_ylabel("Daily drawdown")
    fig.text(.085,.04,"Shaded region shows previously reviewed 2026 history. Intraday drawdowns can exceed the daily values shown.",fontsize=10)
    fig.savefig(out/(which+".png"),dpi=155)
    plt.close(fig)
with ZipFile(out/"comparison.zip","w",ZIP_DEFLATED) as f:
    for file in [*out.glob("*.csv"),*out.glob("*.png")]:
        f.write(file,file.name)
