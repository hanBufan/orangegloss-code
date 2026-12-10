"""Read the subscription's rate-limit state with one tiny `claude -p` call (Haiku, a few tokens).

`claude -p --output-format json` emits a `rate_limit_event` whose `unifiedWindows` give the utilisation (0-1) and
reset time of the five-hour and seven-day windows. Each probe is appended to data/runs/usage_log.jsonl.

Usage: python silver/usage_probe.py            # print and log
       from usage_probe import probe, rate_info, Guard          # in annotation scripts

Requires the Claude Code CLI (`claude`) on PATH and logged in. The teacher calls of every annotation script go through
`claude -p`; Guard keeps a run below a share of the CLI's five-hour and seven-day usage windows.
"""
import json, os, subprocess, tempfile, time
from pathlib import Path

LOG = (Path(os.environ.get("GLOSS_WORK", ".")).resolve() / "data") / "runs" / "usage_log.jsonl"

# --- Optional: API key first, subscription second ----------------------------------------------------------------------
# If TEACHER_API_KEY_FILE names a file whose last line is KEY or NAME=KEY, scripts that use call_env() pass that key to the
# claude -p child through its environment only (never printed or logged). When a call fails because the credit is gone (or
# the key is refused), the flag file below is written and every process falls back to the CLI login from its next call on.
# Without TEACHER_API_KEY_FILE all calls use the CLI login.
KEY_FILE = Path(os.environ["TEACHER_API_KEY_FILE"]) if os.environ.get("TEACHER_API_KEY_FILE") else None
API_STATE = LOG.parent / "api_key_state.json"       # exists = stop using the key
API_SPEND = LOG.parent / "api_spend.jsonl"          # one line per API-key call: time, cost, script
_KEY = []
_USES_KEY = [False]      # set once this process has sent a call through the API key


def _api_key():
    if not _KEY:
        try:
            line = [x for x in KEY_FILE.read_text().splitlines() if x.strip()][-1] if KEY_FILE else ""
            _KEY.append(line.split("=", 1)[1].strip().strip("\"'") if "=" in line else line.strip())
        except Exception:
            _KEY.append("")
    return _KEY[0]


def api_active():
    """True while annotation calls should go to the API key instead of the subscription."""
    return bool(_api_key()) and not API_STATE.exists()


def call_env():
    """(env, used_api) for subprocess.run(..., env=env) of an annotation `claude -p` call."""
    import os
    e = dict(os.environ)
    if api_active():
        e["ANTHROPIC_API_KEY"] = _api_key()
        _USES_KEY[0] = True
        return e, True
    e.pop("ANTHROPIC_API_KEY", None)
    return e, False


def api_done(used_api, stdout, returncode=0, note=""):
    """Call after every annotation call. Logs the API spend. Returns True when the call failed because the API credit
    is used up or the key is refused: the caller must then repeat the call (call_env() now gives the subscription)."""
    if not used_api:
        return False
    import re
    cost, err, text = None, returncode != 0, ""
    try:
        ev = json.loads(stdout)
        res = [e for e in (ev if isinstance(ev, list) else [ev]) if isinstance(e, dict) and e.get("type") == "result"]
        if res:
            cost, err, text = res[-1].get("total_cost_usd"), err or bool(res[-1].get("is_error")), str(res[-1].get("result"))
    except Exception:
        err, text = True, (stdout or "")[-2000:]
    try:
        with API_SPEND.open("a") as f:
            f.write(json.dumps({"t": int(time.time()), "cost": cost, "error": bool(err), "note": note}) + "\n")
    except Exception:
        pass
    if err and re.search(r"credit balance|billing|insufficient|invalid x-api-key|invalid api key|authentication_error|"
                         r"permission_error|usage limit|spend limit|workspace.{0,40}limit", text, re.I):
        try:
            API_STATE.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": text[:300].replace(_api_key(), "<key>")}))
        except Exception:
            pass
        return True
    return False


def api_spent():
    try:
        return sum((json.loads(l).get("cost") or 0) for l in API_SPEND.open())
    except Exception:
        return 0.0


def rate_info(events):
    """Pull {five_hour: {utilization, resetsAt}, seven_day: {...}} out of a claude -p event list, or None."""
    if not isinstance(events, list):
        return None
    for e in reversed(events):
        if e.get("type") == "rate_limit_event":
            info = e.get("rate_limit_info") or {}
            w = info.get("unifiedWindows") or {}
            if not w and info.get("rateLimitType"):
                w = {info["rateLimitType"]: {"utilization": info.get("utilization"), "resetsAt": info.get("resetsAt")}}
            return {k: {"utilization": v.get("utilization"), "resetsAt": v.get("resetsAt")} for k, v in w.items()}
    return None


def probe(note=""):
    cmd = ["claude", "-p", "--model", "claude-haiku-5-5", "--tools", "", "--strict-mcp-config",
           "--no-session-persistence", "--output-format", "json", "--verbose"]
    # --verbose: with newer CLI versions `--output-format json` alone prints only the result object;
    # the event list with the rate_limit_event comes only with --verbose.
    import os
    env = dict(os.environ); env.pop("ANTHROPIC_API_KEY", None)        # the probe always reads the subscription
    r = subprocess.run(cmd, input="say ok", capture_output=True, text=True, timeout=300, cwd=tempfile.gettempdir(), env=env)
    try:
        info = rate_info(json.loads(r.stdout))
    except Exception:
        info = None
    rec = {"t": int(time.time()), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note, "windows": info,
           "raw_error": None if info else r.stdout[-300:]}
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


if __name__ == "__main__":
    import sys
    rec = probe(" ".join(sys.argv[1:]))
    for k, v in (rec["windows"] or {}).items():
        left = (v["resetsAt"] - rec["t"]) / 3600 if v.get("resetsAt") else float("nan")
        print(f"{k}: {v['utilization']:.0%} used, resets {time.strftime('%a %H:%M', time.localtime(v['resetsAt']))} (in {left:.1f} h)")
    if not rec["windows"]:
        print("no rate-limit event:", rec["raw_error"])
    print(f"api key: {'in use' if api_active() else 'not in use'}; spent so far ${api_spent():.2f}"
          + (f"; stopped: {API_STATE.read_text()[:200]}" if API_STATE.exists() else ""))


class Guard:
    """Keeps annotation runs under a share of the usage windows.

    update(events) is fed every claude -p event list; check() is called before each request. When the five-hour
    window reaches max_5h the run either stops (wait=False) or sleeps until the window resets (wait=True). When the
    seven-day window reaches max_week the run always stops.
    """

    def __init__(self, max_5h=0.80, max_week=0.90, wait=False):
        import threading
        self.max_5h, self.max_week, self.wait = max_5h, max_week, wait
        self.lock = threading.Lock()
        self.win = {}
        self.stop = threading.Event()
        self.reason = ""
        self.last = time.time()          # time of the last five-hour reading (or of start)
        self.STALE, self.BLIND = 600, 1800

    def update(self, events):
        info = rate_info(events)
        if info:
            self.win.update({k: v for k, v in info.items() if v.get("utilization") is not None})
            if (info.get("five_hour") or {}).get("utilization") is not None:
                self.last = time.time()

    def check(self):
        """Returns False when the run must stop."""
        with self.lock:
            if self.stop.is_set():
                return False
            if api_active() and (_USES_KEY[0] or not self.win):
                # this process sends its calls to the API key, so the subscription windows are not being used.
                # (A script that never calls call_env() keeps the normal guard once it has a window reading.)
                self.last = time.time()
                return True
            # A script whose claude -p call returns no rate_limit_event (no --verbose) never refreshes the window:
            # after 10 min without a reading, probe; after 30 min without one, stop rather than run blind.
            if time.time() - self.last > self.STALE:
                self.update_from_probe()
                if time.time() - self.last > self.BLIND:
                    self.reason = "no usage reading for 30 min (guard blind)"
                    self.stop.set()
                    return False
            wk = self.win.get("seven_day", {})
            if (wk.get("utilization") or 0) >= self.max_week:
                self.reason = f"seven-day window at {wk['utilization']:.0%}"
                self.stop.set()
                return False
            h = self.win.get("five_hour", {})
            if (h.get("utilization") or 0) >= self.max_5h:
                if not self.wait or not h.get("resetsAt"):
                    self.reason = f"five-hour window at {h['utilization']:.0%}"
                    self.stop.set()
                    return False
                secs = max(0, h["resetsAt"] - time.time()) + 120
                print(f"five-hour window at {h['utilization']:.0%}; sleeping {secs / 60:.0f} min until it resets", flush=True)
                time.sleep(secs)
                self.win.pop("five_hour", None)
                self.update_from_probe()
            return True

    def update_from_probe(self):
        rec = probe("guard")
        if rec["windows"]:
            self.win.update(rec["windows"])
            if (rec["windows"].get("five_hour") or {}).get("utilization") is not None:
                self.last = time.time()
