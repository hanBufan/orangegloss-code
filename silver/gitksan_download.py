"""Download Gitksan teaching material from sites whose robots.txt allows it (checked 2026-11-25). curl with timeouts, 2 s between requests."""
import os
import re, subprocess, sys, time, urllib.parse
from pathlib import Path
OUT = (Path(os.environ.get("GLOSS_WORK", ".")).resolve() / "data") / "external" / "gitksan"
B = "https://www.gitxsansimalgyax.com"
def get(u, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and p.stat().st_size: return "have"
    u = urllib.parse.quote(u, safe=":/%~?=&")
    r = subprocess.run(["curl", "-sSfL", "-m", "400", "--connect-timeout", "15", "-A", "research-fetch/1.0", "-o", str(p) + ".part", u], capture_output=True, text=True)
    if r.returncode == 0: Path(str(p) + ".part").rename(p)
    time.sleep(2); return "ok" if r.returncode == 0 else "FAIL " + r.stderr.strip()[:100]
jobs = [(f"{B}/{p}", OUT / "simalgyax" / p) for p in ("books--resources.html", "other-resources.html")]
for u, p in jobs: print(get(u, p), u, flush=True)
links = set()
for _, p in jobs:
    if p.exists(): links |= set(re.findall(r'href="(/uploads/[^"]+\.(?:pdf|docx?))"', p.read_text(errors="replace")))
W = "https://gwesschool.ca/wp-content/uploads/"
jobs = [(B + u, OUT / "simalgyax" / Path(u).name) for u in sorted(links)] + \
 [(W + x, OUT / "gwes" / Path(x).name) for x in ("2025/12/CONVERSATIONAL-GITXSAN-BOOKLET.pdf", "2025/12/WILP-LILIGIT-FEAST-MANUAL.pdf", "2026/02/Gitxsan-Language-flash-cards-32-2.pdf")] + \
 [("https://www.sfu.ca/mathcatcher/StoriesMovies/TheOldTotemPole/TheOldTotemPoleGitxsan.html", OUT / "sfu/totem_git.html"),
  ("https://www.sfu.ca/~vjungic/Small-Number/sec_SN_07_Git.html", OUT / "sfu/sec_SN_07_Git.html"),
  ("https://kispioxschool.ca/gitxsanimx/", OUT / "kispiox/gitxsanimx.html"),
  ("https://web.archive.org/web/20170507114720id_/http://lingserver.arts.ubc.ca/linguistics/research/Gitxsan_group", OUT / "ubc_wayback/Gitxsan_group.html")]
for u, p in jobs: print(get(u, p), u, flush=True)
