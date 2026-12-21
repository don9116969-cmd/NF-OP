"""Read-only GitHub watchdog. Never consumes Telegram updates or writes a ledger."""
import datetime as dt
import io
import json
import os
from pathlib import Path
import re
import time
import zipfile

import requests

DAYS = ("2026-12-22","2026-12-23","2026-12-24","2026-12-28")
IST = dt.timezone(dt.timedelta(hours=5,minutes=30))
ROOT = "https://api.github.com/repos/"+os.getenv("GITHUB_REPOSITORY","don9116969-cmd/NF-OP")
SLOTS = {**{m:"NIFTY" for m in range(14,285,30)},339:"E4",354:"BN1",359:"Buffer"}


def api(path, raw=False):
    for attempt in range(3):
        try:
            r = requests.get(ROOT+"/"+path,headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"]},
                             timeout=25)
            r.raise_for_status()
            return r.content if raw else r.json()
        except requests.RequestException:
            if attempt==2:
                raise RuntimeError("GitHub evidence unavailable") from None
            time.sleep(3)


def notify(text):
    url="https://api.telegram.org/bot"+os.environ["TELEGRAM_BOT_TOKEN"]+"/sendMessage"
    for _ in range(3):
        try:
            result=requests.post(url,data=dict(chat_id=os.environ["TELEGRAM_CHAT_ID"],text=text[:3950]),timeout=12).json()
            if result.get("ok"):
                return
            time.sleep(min(30,int(result.get("parameters",{}).get("retry_after",2))))
        except Exception:
            time.sleep(3)
    raise RuntimeError("Telegram did not accept audit report")


def health(state,now):
    day=str(now.date())
    m=now.hour*60+now.minute-555
    issues=[]
    try:
        age=(now.replace(tzinfo=None)-dt.datetime.fromisoformat(state["health"][:16])).total_seconds()
        if age>1200 or age<0:
            return ["No recent paper checkpoint. Check runner and handoff."]
    except (KeyError,ValueError):
        return ["Missing heartbeat"]
    if not state.get("telegram",{}).get("polling"):
        issues.append("Telegram polling unavailable at last checkpoint")
    if "REST fallback" in state["health"]:
        issues.append("WebSocket offline at checkpoint")
    if m>=170 and state.get("handoff")!=day:
        issues.append("Morning handoff missing")
    for i,name in SLOTS.items():
        stamp=day+" "+(dt.datetime.combine(now.date(),dt.time(9,15))+dt.timedelta(minutes=i)).strftime("%H:%M")
        if m>=i+15 and state.get("audit",{}).get(stamp,"missed") in (
                "data error","missed","paused or timed out","awaiting quote"):
            issues.append(name+" unresolved "+stamp[-5:])
    target=min(m,350)
    cursor=state.get("f1",{}).get("cursor")
    if target>=20 and (not cursor or dt.datetime.fromisoformat(cursor) <
                       dt.datetime.combine(now.date(),dt.time(9,15))+dt.timedelta(minutes=target-20)):
        issues.append("F1 cursor delayed")
    return issues


def logs(day):
    runs=api("actions/workflows/trading_bot.yml/runs?created="+day+"&per_page=100")["workflow_runs"]
    issues=[]
    evidence=[]
    received,answered=set(),set()
    active=False
    for run in runs:
        if run["head_branch"]!="main":
            continue
        jobs=api("actions/runs/"+str(run["id"])+"/jobs?per_page=100")["jobs"]
        for j in jobs:
            monitor=next((s for s in j.get("steps",[]) if s["name"]=="Monitor read-only market data"),None)
            if j["status"]!="completed":
                active=True
                continue
            if j["conclusion"]=="skipped":
                continue
            if j["conclusion"]!="success":
                issues.append("Failed job "+str(j["id"]))
            if not monitor or monitor["conclusion"]=="skipped":
                continue
            try:
                text=api("actions/jobs/"+str(j["id"])+"/logs",True).decode(errors="replace")
                text=text.split("Monitor read-only market data")[-1] if "Monitor read-only market data" in text else text
                # Unit test output can precede the live step.
                text=text.split("python -u -m src.growth.runner")[-1]
                received.update(re.findall(r"Telegram command received (\d+)",text))
                answered.update(re.findall(r"Telegram command accepted (\d+)",text))
                evidence.append(dict(id=j["id"],revision=run["head_sha"][:8],
                    throttles=text.count("[History] throttled"),reconnects=max([0]+[int(n) for n in re.findall(r"'reconnects': (\d+)",text)]),
                    full_errors=text.count("[Depth] fallback deferred"),
                    failures=text.count("Telegram delivery failed"),poll_errors=text.count("Telegram polling unavailable"),
                    commands=text.count("Telegram command received"),accepted=text.count("Telegram command accepted"),
                    feeds=text.count("[Feed]"),alerts=text.count("Telegram API accepted notification")))
            except Exception:
                issues.append("Logs unavailable "+str(j["id"]))
    if received-answered:
        issues.append(f"{len(received-answered)} command(s) lack acceptance evidence")
    if any(not r["feeds"] for r in evidence):
        issues.append("Missing stream diagnostics")
    if len(evidence)!=2:
        issues.append("Expected two market job logs, found "+str(len(evidence)))
    return evidence,issues,active or any(r["status"]!="completed" for r in runs)


def previous_report(day):
    """Accept only this scheduled workflow's main-branch reports."""
    runs=api(f"actions/workflows/paper_audit.yml/runs?branch=main&event=schedule&created={day}&per_page=100")
    valid={r["id"] for r in runs["workflow_runs"] if r["head_branch"]=="main"
           and r["head_repository"]["full_name"]==os.environ["GITHUB_REPOSITORY"]}
    items=api(f"actions/artifacts?name=nfop-audit-{day}&per_page=100")["artifacts"]
    pending=None
    for item in items:
        if item["expired"] or item["workflow_run"]["id"] not in valid:
            continue
        with zipfile.ZipFile(io.BytesIO(api(f"actions/artifacts/{item['id']}/zip",True))) as z:
            saved=json.loads(z.read("audit.json"))
        if saved["day"]==day and saved.get("report"):
            if saved.get("accepted"):
                return saved
            pending=saved
    return pending


def deliver(record):
    path=Path("audit.json")
    record["accepted"]=False
    path.write_text(json.dumps(record,indent=2))
    notify(record.get("brief") or record["report"])
    record["accepted"]=True
    path.write_text(json.dumps(record,indent=2))
    print("Telegram accepted paper report",record["day"])


def earlier():
    artifacts=api("actions/artifacts?per_page=100")["artifacts"]
    lines=[]
    for day in DAYS[:-1]:
        try:
            item=next(a for a in artifacts if a["name"]=="nfop-audit-"+day and not a["expired"]
                      and a["workflow_run"]["head_branch"]=="main")
            with zipfile.ZipFile(io.BytesIO(api("actions/artifacts/"+str(item["id"])+"/zip",True))) as z:
                old=json.loads(z.read("audit.json"))
                lines.append(day+" · "+old["summary"][:160])
        except Exception:
            lines.append(day+" · unavailable")
    return lines


def main():
    now=dt.datetime.now(IST)
    day=str(now.date())
    if day not in DAYS:
        return
    state=json.loads(Path("data/growth.json").read_bytes())
    title="NF-OP paper audit · "+day+" IST"
    if os.environ["MODE"]!="close":
        if not dt.time(9,20)<=now.time()<dt.time(15,46):
            return
        issues=health(state,now)
        counts=state.get("history_requests",{})
        print(title,issues,counts)
        if counts.get("throttles",0) and not issues and now.minute>=45:
            issues.append("History throttling observed this shift. Check fallback coverage.")
        if issues:
            notify("\n".join([title,*issues,"History throttles this shift · "+str(counts.get("throttles","unknown"))]))
        return
    if now.time()<dt.time(16):
        raise RuntimeError("Too early for closing audit")
    try:
        saved=previous_report(day)
    except Exception as exc:
        print("Prior delivery check unavailable",type(exc).__name__)
        saved=None
    if saved:
        if saved.get("accepted"):
            print("Telegram already accepted this report",day)
        else:
            deliver(saved)
        return
    issues=health(state,now.replace(hour=15,minute=35))
    rows=[]
    checks=[]
    try:
        rows,warnings,active=logs(day)
        issues.extend(warnings)
        if active:
            issues.append("Market workflow still active. No second broker login.")
        else:
            from .reconcile import replay
            replay(now.date(),state,checks,issues)
    except Exception as exc:
        issues.append("Incomplete audit · "+type(exc).__name__)
    totals={k:sum(r[k] for r in rows) for k in ("throttles","reconnects","full_errors","failures","poll_errors","commands","accepted","alerts")}
    if totals["commands"]!=totals["accepted"] or totals["failures"]:
        issues.append("Check Telegram deliveries")
    if totals["throttles"] or totals["full_errors"]:
        issues.append("Review feed fallbacks against decision coverage")
    if totals["poll_errors"]:
        issues.append("Telegram polling interruptions")
    if len(checks)<5:
        issues.append("Market replay incomplete")
    summary=f"{len(checks)} strategy checks · {len(issues)} flags · {totals['throttles']} history throttles · {totals['accepted']}/{totals['commands']} command replies"
    lines=[title,summary,*checks,*issues,
           f"Job logs {len(rows)} · reconnects {totals['reconnects']} · FULL errors {totals['full_errors']} · Telegram poll errors {totals['poll_errors']} · failed sends {totals['failures']}",
           "Counts cover available logs. Telegram acceptance only. Candle replay cannot verify bid/ask fills."]
    if day==DAYS[-1]:
        try:
            lines.extend(["Session review",*earlier(),day+" · "+summary])
        except Exception:
            lines.append("Earlier summaries unavailable. See daily artifacts.")
    report="\n".join(lines)
    status = f"⚠️ {len(issues)} flags" if issues else "✅ No flags"
    replies = f"{totals['accepted']}/{totals['commands']}" if totals["commands"] else "none requested"
    brief = [f"📝 Paper audit · {day} · {status}",
             f"🔎 Strategies checked {len(checks)}/5 · Rate limits {totals['throttles']}",
             f"💬 Replies accepted · {replies}",*issues]
    if "Session review" in lines:
        brief.extend(lines[lines.index("Session review"):])
    brief.append("Full replay in Actions · order book unverified")


    print(report)
    with open(os.environ["GITHUB_STEP_SUMMARY"],"a") as f:
        f.write(report.replace("\n","  \n"))
    deliver(dict(day=day,brief="\n".join(brief),summary=summary,checks=checks,issues=issues,jobs=rows,report=report))


if __name__=="__main__":
    main()
