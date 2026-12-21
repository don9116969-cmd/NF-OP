"""Read-only, chat-scoped paper dashboard. Network and plotting stay off the tick loop."""
import csv
import json
import io
import os
import queue
import threading
import time
from datetime import date
from pathlib import Path
import requests

from . import model as gm
from .paper_depth import ist_now

MENU = ("/status /portfolio /positions /today /weekly /monthly /strategies "
        "/equity /risk /trades /stats /shadow /futures /health /help")
HEADER = "📝 NF-OP · PAPER\n"
BUTTONS = {
    "📊 Status":"/status", "📍 Positions":"/positions",
    "💰 Today":"/today", "💼 Balance":"/portfolio",
    "📈 Equity":"/equity", "📋 Trades":"/trades",
}
ALIASES = {
    "📊 Live Status & PnL":"/status", "📜 Today's Trades":"/today",
    "💼 Portfolio Balance":"/portfolio", "📖 Trade Journal":"/trades",
    "📑 All Trade Logs":"/trades", "📥 Download Journal Files":"/files",
}


def keyboard():
    labels = list(BUTTONS)
    return dict(keyboard=[labels[i:i+2] for i in range(0,len(labels),2)],
                resize_keyboard=True,is_persistent=True)


def command(text):
    text = text.strip()
    if text.startswith("/"):
        return text.split()[0].split("@")[0].lower()
    return BUTTONS.get(text) or ALIASES.get(text)


def stats(rows):
    if not rows:
        return "No exits yet"
    wins = [r["net"] for r in rows if r["net"]>0]
    net = sum(r["net"] for r in rows)
    loss = sum(wins)-net
    pf = f"{sum(wins)/loss:.2f}" if loss>.001 else "—"
    return f"{len(rows)} trades · ₹{net:+,.2f} · WR {len(wins)/max(1,len(rows)):.1%} · PF {pf}"


def describe(p):
    mark = p.get("mark")
    line = f"{p['strategy']} · {p['symbol']} ×{p['lots']}\n₹{p['ep']:.2f} · Stop ₹{p['stop']:.2f}"
    if mark is not None and p.get("asof"):
        pnl = (mark-p["ep"])*p["lot"]*p["lots"]
        line += f"\nBid ₹{mark:.2f} · gross ₹{pnl:+,.2f} · {p['asof']} IST"
    if p.get("pending"):
        line += "\n⏳ Exit pending · "+p["pending"]
    return line


def report(state,cmd,day):
    if state.get("mode")!="unified":
        return options_report(state,cmd,day)
    help_text = ("📊 /status   📍 /positions   💼 /portfolio\n"
                 "💰 /today   /weekly   /monthly\n"
                 "📈 /equity   /stats   /risk\n"
                 "📋 /trades   /strategies   /futures   /health")
    if cmd=="/files":
        return "File download unavailable. Use /trades for recent exits."
    if cmd=="/shadow":
        return "Shadow book inactive. Use /strategies."
    if cmd in ("/start","/help"):
        return help_text
    f = state.get("f1")
    if not f:
        return "⏳ Loading F1 and options…"
    b = state["growth"]
    pos = f["position"]
    options = list(b["positions"].values())
    label = "Options · NIFTY / BN-1 / E4 / Buffer"
    total = b["balance"]+f["balance"]
    equity = f"💼 Closed equity ₹{total:,.2f}"
    future = "⚪ F1 · Flat"
    if pos:
        future = (f"🔵 F1 · {pos['direction']} {pos['symbol']} ×{pos['lots']}\n"
                  f"Entry ₹{pos['entry_p']:,.2f} · Spot stop ₹{pos['sl_p']:,.2f}")
        if pos.get("mark") is not None and pos.get("lot_size"):
            gross = (pos["mark"]-pos["entry_p"])*pos["lots"]*pos["lot_size"]
            if pos["direction"]=="SHORT":
                gross = -gross
            future += f"\nGross ₹{gross:+,.2f} at ₹{pos['mark']:,.2f} · {pos['asof']} IST"
    cursor = str(f.get("cursor") or "pending").replace("T"," ")[:16]
    if cmd=="/futures":
        return f"{future}\nChecked through {cursor} IST\nClosed ₹{f['balance']:,.2f}"
    if pos and "mark" not in pos:
        future += f"\nLast check · {cursor} IST"
    if cmd=="/positions":
        return future+"\n\n"+label+"\n"+("\n\n".join(map(describe,options)) or "⚪ Flat")
    if cmd=="/portfolio":
        return (f"{equity}\n\n{label}\n₹{b['balance']:,.2f} · {len(options)} open\n"
                f"F1 · ₹{f['balance']:,.2f} · {int(bool(pos))} open\nSeparate pools")
    audit = state.get("audit",{})
    health = state.get("health","Starting").split(" · ")
    if cmd=="/health":
        return (f"📡 {' · '.join(health[:2])}\nF1 through {cursor} IST\n"
                f"Rate limits this shift · {state.get('history_requests',{}).get('throttles',0)}\n"+
                "\n".join(t[-5:]+"  "+r+(" · "+state.get("scan_errors",{}).get(t,"unknown") if r=="data error" else "") for t,r in sorted(audit.items())))
    rows = sorted(b["history"]+[dict(r,strategy="F1") for r in f["history"]],key=lambda r:r["exit"])
    if cmd in ("/trades","/journal"):
        return "📋 Recent exits\n"+("\n".join(
            f"{r['exit'][:10]} · {r['strategy']} · {r['symbol']} ₹{r['net']:+,.2f}" for r in rows[-8:]) or "None yet")
    if cmd=="/strategies":
        lines = ["📋 Closed results"]
        for name in (*gm.SLOTS,"F1"):
            sub = [r for r in rows if r["strategy"]==name]
            name = "BN-1" if name=="BN1" else name
            lines.append(f"{name} · {len(sub)} exits · ₹{sum(r['net'] for r in sub):+,.2f}")
        return "\n".join(lines)
    if cmd=="/risk":
        used = sum(p["premium"] for p in options)
        return (f"🛡 Options premium ₹{used:,.0f} / ₹{gm.capacity(b):,.0f}\n"
                f"F1 margin ₹{pos['cost'] if pos else 0:,.0f}\n"+future+
                ("\n⏸ NIFTY paused" if b["paused"] else "")+
                (f"\n⏸ BN-1 until {b['until']}" if b["until"]>str(day) else ""))
    if cmd in ("/stats","/equity"):
        return equity+"\nOptions · "+stats(b["history"])+"\nF1 · "+stats(f["history"])
    def group(d):
        return d.isocalendar()[:2] if cmd=="/weekly" else (d.year,d.month) if cmd=="/monthly" else d
    closed = [r for r in rows if group(date.fromisoformat(r["exit"][:10]))==group(day)]
    net = sum(r["net"] for r in closed)
    title = {"/weekly":"Week","/monthly":"Month"}.get(cmd,"Today")
    line = f"💰 {title} · ₹{net:+,.2f} closed · {len(closed)} exits"
    if cmd in ("/today","/weekly","/monthly"):
        opt = sum(r["net"] for r in closed if r["strategy"]!="F1")
        return (f"{line}\n{label}\n₹{opt:+,.2f} · {len(options)} open\n"
                f"F1 · ₹{net-opt:+,.2f} · {int(bool(pos))} open")
    if cmd in ("/status","/summary","/pnl"):
        note = "⏸ Entries paused" if state.get("entry_pause") else " · ".join(health[:2])
        return f"{line}\n{equity}\n\n{future}\n{label} · {len(options)} open\n📡 {note}"
    return help_text


def options_report(state,cmd,day):
    b = state["growth"]
    rows = b["history"]
    pos = list(b["positions"].values())
    value = sum(p["premium"] for p in pos)
    free = b["balance"]-sum(p["reserved"] for p in pos)
    mtm = sum((p.get("mark",p["ep"])-p["ep"])*p["lot"]*p["lots"] for p in pos)
    overview = (f"Closed ₹{b['balance']:,.2f} · return {b['balance']/gm.BASE-1:+.2%}\n"
                f"Free ₹{free:,.0f} · premium ₹{value:,.0f} / ₹{gm.capacity(b):,.0f}\n"
                f"{len(pos)} open · last gross MTM ₹{mtm:+,.2f}")
    if cmd in ("/status","/portfolio","/pnl","/summary"):
        counts = state.get("history_requests",{})
        recent = sorted(state.get("audit",{}).items())[-1:]
        last = "".join(f"\nLast scan {t} · {result}" for t,result in recent)
        return (overview+"\n"+stats(rows)+"\n"+state.get("health","Starting")+
                f"\nHistory · {counts.get('reads',0)} reads · {counts.get('throttles',0)} throttles"
                +last+"\n/help")
    if cmd=="/positions":
        return "\n\n".join(map(describe,pos)) or "Flat"
    if cmd in ("/weekly","/monthly","/today"):
        def period(d):
            return d.isocalendar()[:2] if cmd=="/weekly" else (d.year,d.month) if cmd=="/monthly" else d
        subset = [p for p in rows if period(date.fromisoformat(p["exit"][:10]))==period(day)]
        return f"{cmd[1:]} · through {day} IST\n"+stats(subset)+"\n"+overview
    if cmd=="/strategies":
        return "\n".join(s+" · "+stats([r for r in rows if r["strategy"]==s]) for s in gm.SLOTS)
    if cmd=="/shadow":
        other = state["shadow"]
        return ("Growth "+stats(rows)+f"\nRisk-managed ₹{other['balance']:,.2f} · "+
                stats(other["history"])+"\n"+"\n".join(map(describe,other["positions"].values())))
    if cmd in ("/trades","/journal"):
        return "\n".join(f"{r['exit']} {r['strategy']} {r['symbol']} ×{r['lots']} "
                         f"{r['reason']} ₹{r['net']:+,.2f}" for r in rows[-10:]) or "No exits yet"
    if cmd in ("/risk","/stats","/equity"):
        top = gm.BASE
        worst = 0
        for r in rows:
            top = max(top,r["balance"])
            worst = max(worst,1-r["balance"]/top)
        ex = sum(sorted(r["net"] for r in rows)[:len(rows)-(len(rows)+19)//20])
        return (overview+"\n"+stats(rows)+f"\nClosed DD now {1-b['balance']/top:.2%} · max {worst:.2%}"
                f"\nEx best 5% ₹{ex:+,.2f} · premium at risk ₹{value:,.2f}"
                f"\nNIFTY paused {b['paused']} · BN1 resume {b['until'] or 'unrestricted'}")
    if cmd=="/futures" and state.get("mode")!="unified":
        path = Path("data/futures_journal.csv")
        if path.exists():
            with path.open(encoding="utf-8-sig") as f:
                journal = list(csv.DictReader(f))
            return "F1 at checkout · separate\n"+stats([{"net":float(r["net_pnl"])} for r in journal])
        return "F1 journal unavailable"
    return MENU


def chart(state):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8,4),tight_layout=True)
    if state.get("mode")=="unified" and state.get("f1"):
        for ax,title,base,rows in zip(fig.subplots(1,2),("Options","F1"),
                                      (gm.BASE,state["f1"]["base"]),
                                      (state["growth"]["history"],state["f1"]["history"])):
            balances = [base]
            for row in rows:
                balances.append(balances[-1]+row["net"])
            ax.step(range(len(balances)),balances,where="post",marker=".",color="#006963")
            ax.set(title=title,xlabel="Closed trade",ylabel="INR")
            ax.ticklabel_format(style="plain",useOffset=False)
        out = io.BytesIO()
        fig.savefig(out,format="png")
        return out.getvalue()
    ax = fig.subplots()
    for key in ("growth","shadow"):
        ax.step(range(1+len(state[key]["history"])),[gm.BASE]+[r["balance"] for r in state[key]["history"]],
                where="post",label=key)
    ax.set(title=gm.VERSION+" · paper",xlabel="Closed trade per book",ylabel="INR")
    ax.legend()
    out = io.BytesIO()
    fig.savefig(out,format="png")
    return out.getvalue()


def futures_note():
    """Read the separate F1 journal without sharing its capital or trading process."""
    try:
        if os.getenv("GROWTH_CHECKPOINT")=="main":
            url = "https://api.github.com/repos/"+os.environ["GITHUB_REPOSITORY"]+"/contents/data/active_positions.json"
            resp = requests.get(url,params={"ref":"main"},timeout=4,
                                headers={"Authorization":"Bearer "+os.environ["GITHUB_TOKEN"],
                                         "Accept":"application/vnd.github.raw+json"})
            resp.raise_for_status()
            f = resp.json().get("f1")
        else:
            f = json.loads(Path("data/active_positions.json").read_bytes()).get("f1")
        if not f:
            return "\nF1 journal · flat"
        return (f"\nF1 journal · {f['direction']} {f['symbol']} @ ₹{float(f['entry_p']):,.2f}"
                f" · recorded SL ₹{float(f['sl_p']):,.2f}")
    except Exception:
        return "\nF1 journal unavailable"


class Telegram:
    def __init__(self,read):
        self.read = read
        self.chat = os.environ["TELEGRAM_CHAT_ID"]
        self.url = "https://api.telegram.org/bot"+os.environ["TELEGRAM_BOT_TOKEN"]+"/"
        self.polling = self.delivered = self.replied = False
        self.confirmed = {}
        self.messages = queue.Queue()
        self.send = self.messages.put
        for target in (self.poll,self.deliver):
            threading.Thread(target=target,daemon=True).start()

    def deliver(self):
        while True:
            message = self.messages.get()
            try:
                if isinstance(message,tuple):
                    cmd,state = message[:2]
                    text = report(state,cmd,ist_now().date())
                    if state.get("mode")!="unified" and cmd in ("/positions","/status","/futures"):
                        text += futures_note()
                else:
                    cmd,text = "",message
                for attempt in range(3):
                    try:
                        if cmd=="/equity":
                            r = requests.post(self.url+"sendPhoto",data=dict(chat_id=self.chat,caption=HEADER+text),
                                              files={"photo":("equity.png",chart(state),"image/png")},timeout=10)
                        else:
                            r = requests.post(self.url+"sendMessage",data=dict(chat_id=self.chat,text=HEADER+text[:3900],
                                reply_markup=json.dumps(keyboard())),timeout=10)
                        if r.json()["ok"]:
                            if isinstance(message,tuple) and len(message)==3:
                                print("Telegram command accepted",message[2])
                            self.delivered = True
                            if cmd and isinstance(message,tuple) and len(message)==3:
                                self.replied = True
                                if cmd in MENU.split():
                                    self.confirmed[cmd] = ist_now().isoformat(timespec="seconds")
                            print("Telegram API accepted", "dashboard" if cmd else "notification")
                            break
                    except Exception:
                        pass
                    time.sleep(2)
                else:
                    print("Telegram delivery failed")
            except Exception as exc:
                print("Dashboard",type(exc).__name__)
            finally:
                self.messages.task_done()

    def poll(self):
        offset = 0
        while True:
            try:
                response = requests.get(self.url+"getUpdates",params=dict(offset=offset,timeout=15),timeout=22)
                updates = response.json()["result"]
                if not self.polling:
                    print("Telegram command polling online")
                self.polling = True
                for u in updates:
                    offset = u["update_id"]+1
                    msg = u.get("message",{})
                    if str(msg.get("chat",{}).get("id"))!=self.chat or time.time()-msg.get("date",0)>300:
                        continue
                    cmd = command(msg.get("text",""))
                    if cmd:
                        print("Telegram command received",u["update_id"])
                        self.send((cmd,self.read(),u["update_id"]))
            except Exception as exc:
                print("Telegram polling unavailable",type(exc).__name__)
                self.polling = False
                time.sleep(5)
