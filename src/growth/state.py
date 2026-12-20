"""Atomic local checkpoint plus optimistic, single-file GitHub updates."""
import base64
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import requests
from . import model as gm

PATH = Path("data/growth.json")


def initial():
    return dict(version=gm.VERSION,growth=gm.book(),shadow=gm.book(True),seen=[],alerts=[])


def load(path=PATH):
    state = json.loads(path.read_bytes())
    if state["version"]!=gm.VERSION:
        raise ValueError("unexpected ledger")
    for key in ("growth","shadow"):
        b = state[key]
        if b["shadow"]!=(key=="shadow") or abs(b["balance"]-gm.BASE-sum(r["net"] for r in b["history"]))>.001:
            raise ValueError("ledger reconciliation failed")
        if any(p["strategy"]!=s or not p["token"].isdigit() for s,p in b["positions"].items()):
            raise ValueError("position reconciliation failed")
    return state


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()


class Store:
    def __init__(self,warn,path=PATH):
        self.path = path
        self.warn = warn
        self.last = blob(path.read_bytes())
        self.dirty = threading.Event()
        self.failed = False
        self.cloud = os.getenv("GROWTH_CHECKPOINT")=="main" and os.getenv("GITHUB_REF")=="refs/heads/main"
        if self.cloud:
            self.url = "https://api.github.com/repos/"+os.environ["GITHUB_REPOSITORY"]+"/contents/data/growth.json"
            self.headers = {"Authorization":"Bearer "+os.environ["GITHUB_TOKEN"]}
            self.thread = threading.Thread(target=self.worker,daemon=True)
            self.thread.start()

    def save(self,state,publish=True):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state,indent=2,allow_nan=False)+"\n",encoding="utf8")
        tmp.replace(self.path)
        if self.cloud and publish:
            self.dirty.set()

    def sync(self):
        data = self.path.read_bytes()
        sha = blob(data)
        if sha==self.last:
            return
        body = dict(branch="main",sha=self.last,message="Paper Growth checkpoint [skip ci]",
                    content=base64.b64encode(data).decode())
        r = requests.put(self.url,headers=self.headers,json=body,timeout=15)
        if not r.ok:
            # A lost response can leave the remote at the correct SHA.
            check = requests.get(self.url,headers=self.headers,params={"ref":"main"},timeout=10)
            if check.json().get("sha")!=sha:
                raise RuntimeError("checkpoint rejected")
        self.last = sha

    def worker(self):
        while self.dirty.wait():
            self.dirty.clear()
            try:
                self.sync()
                self.failed = False
            except Exception:
                if not self.failed:
                    self.warn("Checkpoint failed. Entries suspended until sync recovers.")
                self.failed = True
                self.dirty.set()
                time.sleep(10)

    def flush(self):
        if self.cloud:
            end = time.monotonic()+80
            while self.last!=blob(self.path.read_bytes()):
                if time.monotonic()>end:
                    raise RuntimeError("ledger sync failed. Inspect workflow artifact")
                time.sleep(.3)
