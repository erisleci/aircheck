"""Extract 16 kHz mono audio and fetch hard-of-hearing English subtitles for the test films."""

import gzip
import os
import re
import subprocess
import time
from pathlib import Path

import httpx
from films import FILMS

W = Path(os.environ.get("VOICE_PROTO_DIR", "/srv/scratch/voice-proto")) / "work"
W.mkdir(exist_ok=True)
LAB = re.compile(r"^(?:-\s*)?(?:\[([A-Z][A-Za-z .'-]{1,25})\]|([A-Z][A-Z .'-]{1,25}):)\s", re.M)

c = httpx.Client(timeout=60, follow_redirects=True, headers={"User-Agent": "TemporaryUserAgent"})
procs = []
for name, (path, imdb) in FILMS.items():
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=index,codec_type:stream_tags=language",
         "-of", "compact", path], capture_output=True, text=True).stdout
    print(name, probe.strip().replace("\n", " | "))
    if not (W / f"{name}.wav").exists():
        procs.append(subprocess.Popen(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", path, "-map", "0:a:0",
             "-ac", "1", "-ar", "16000", str(W / f"{name}.wav")]))
    subs = c.get(f"https://rest.opensubtitles.org/search/imdbid-{int(imdb[2:])}"
                 "/sublanguageid-eng").json()
    best = None
    for s in [s for s in subs if s.get("SubHearingImpaired") == "1"][:6]:
        try:
            txt = gzip.decompress(c.get(s["SubDownloadLink"]).content).decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            print("  skip", e)
            continue
        n = len(LAB.findall(txt))
        print(f"  {s['SubFileName']}  labels={n}  cues={txt.count('-->')}")
        if best is None or n > best[0]:
            best = (n, txt)
        time.sleep(2)
    (W / f"{name}.srt").write_text(best[1])
for p in procs:
    p.wait()
print("done")
