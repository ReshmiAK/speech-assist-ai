"""Download a SMALL, balanced subset of SEP-28k (instead of all 32 GB).

Steps:  pick episodes -> pick clips -> download only those episodes -> cut 3 s clips.
Needs only soundfile + scipy (no ffmpeg/wget). MP3 episodes only.

  python evaluation/prepare_sep28k.py --select-only          # just show the plan
  python evaluation/prepare_sep28k.py                        # download + cut
  python evaluation/prepare_sep28k.py --per-class 300 --max-episodes 60

SEP-28k labels are CC BY-NC 4.0 (non-commercial); the audio belongs to the podcasters.
Do not redistribute the clips - use them for local evaluation/training only.
"""
import argparse
import csv
import math
import os
import random
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

CLASSES = ["Prolongation", "Block", "SoundRep", "WordRep", "Interjection"]
SR = 16000


def read_labels(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({k.strip(): v.strip() for k, v in r.items()})
    return rows


def read_episodes(path):
    """{(show, epidx): url}"""
    out = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.reader(fh, skipinitialspace=True):
            if len(r) >= 5:
                out[(r[3].strip(), r[4].strip())] = r[2].strip()
    return out


def usable(r):
    return all(int(r[k]) < 2 for k in ("Music", "NoSpeech", "PoorAudioQuality", "Unsure",
                                       "DifficultToUnderstand"))


def positives(r):
    return [c for c in CLASSES if int(r[c]) >= 2]      # >=2 of 3 annotators agree


def is_fluent(r):
    return int(r["NoStutteredWords"]) >= 2 and not positives(r)


def plan(rows, episodes, per_class, n_fluent, max_eps, seed, min_eps=20):
    by_ep = defaultdict(list)
    for r in rows:
        if usable(r):
            by_ep[(r["Show"], r["EpId"])].append(r)
    # only MP3 episodes (no ffmpeg available), and only ones we have a URL for
    cand = {k: v for k, v in by_ep.items() if ".mp3" in episodes.get(k, "")}
    # no single episode (= few speakers) may supply more than its share of each class
    cap_pos, cap_fl = math.ceil(per_class / min_eps), math.ceil(n_fluent / min_eps)
    need = {c: per_class for c in CLASSES}
    need["fluent"] = n_fluent
    chosen = []
    while len(chosen) < max_eps and any(v > 0 for v in need.values()):
        best, gain = None, 0.0
        for k, clips in cand.items():
            if k in chosen:
                continue
            cnt = defaultdict(int)
            for r in clips:
                for c in positives(r):
                    cnt[c] += 1
                if is_fluent(r):
                    cnt["fluent"] += 1
            g = sum(min(max(need[c], 0), cnt[c], cap_fl if c == "fluent" else cap_pos)
                    / (per_class if c != "fluent" else n_fluent) for c in need)
            if g > gain:
                best, gain = k, g
        if best is None:
            break
        chosen.append(best)
        got = defaultdict(int)
        for r in cand[best]:
            for c in positives(r):
                if got[c] < cap_pos:
                    got[c] += 1
                    need[c] -= 1
            if is_fluent(r) and got["fluent"] < cap_fl:
                got["fluent"] += 1
                need["fluent"] -= 1

    rng = random.Random(seed)
    have = defaultdict(int)
    picked = []
    clips = [r for k in chosen for r in cand[k]]
    rng.shuffle(clips)
    ep_have = defaultdict(int)                       # (episode, class) -> clips taken
    for r in clips:
        k, pos = (r["Show"], r["EpId"]), positives(r)
        ok = [c for c in pos if have[c] < per_class and ep_have[(k, c)] < cap_pos]
        if ok:
            picked.append(r)
            for c in pos:
                have[c] += 1
                ep_have[(k, c)] += 1
        elif (not pos and is_fluent(r) and have["fluent"] < n_fluent
              and ep_have[(k, "fluent")] < cap_fl):
            picked.append(r)
            have["fluent"] += 1
            ep_have[(k, "fluent")] += 1
    return chosen, picked, dict(have)


def download(url, dest: Path):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research download)"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)


def to_16k_mono(path: Path):
    """Decode an MP3 in blocks -> 16 kHz mono float32 (keeps memory low)."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    with sf.SoundFile(str(path)) as f:
        sr = f.samplerate
        g = math.gcd(SR, sr)
        up, down = SR // g, sr // g
        block = down * 2000                      # whole number of resampler steps
        out = []
        while True:
            data = f.read(block, dtype="float32", always_2d=True)
            if len(data) == 0:
                break
            mono = data.mean(axis=1)
            if sr != SR:
                mono = resample_poly(mono, up, down).astype("float32")
            out.append(mono)
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=r"D:\datasets\sep28k\repo")
    ap.add_argument("--out", default=r"D:\datasets\sep28k")
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--fluent", type=int, default=600)
    ap.add_argument("--max-episodes", type=int, default=60)
    ap.add_argument("--min-episodes", type=int, default=20,
                    help="spread over at least this many episodes (speaker variety)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select-only", action="store_true")
    a = ap.parse_args()

    repo, out = Path(a.repo), Path(a.out)
    rows = read_labels(repo / "SEP-28k_labels.csv")
    episodes = read_episodes(repo / "SEP-28k_episodes.csv")
    chosen, picked, have = plan(rows, episodes, a.per_class, a.fluent, a.max_episodes, a.seed,
                                a.min_episodes)
    print(f"{len(chosen)} episodes, {len(picked)} clips selected: {have}")
    shows = defaultdict(int)
    for k in chosen:
        shows[k[0]] += 1
    print("episodes per show:", dict(shows))
    if a.select_only:
        return

    raw, clips_dir = out / "raw", out / "clips"
    raw.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)
    import soundfile as sf

    by_ep = defaultdict(list)
    for r in picked:
        by_ep[(r["Show"], r["EpId"])].append(r)

    manifest = []
    for n, key in enumerate(chosen, 1):
        clips = by_ep.get(key, [])
        todo = [r for r in clips
                if not (clips_dir / f"{r['Show']}_{r['EpId']}_{r['ClipId']}.wav").exists()]
        if todo:
            mp3 = raw / f"{key[0]}_{key[1]}.mp3"
            t0 = time.time()
            try:
                if not mp3.exists():
                    download(episodes[key], mp3)
                audio = to_16k_mono(mp3)
            except Exception as e:                    # dead link, bad file, ...
                print(f"[{n}/{len(chosen)}] SKIP {key}: {e}")
                if mp3.exists():
                    mp3.unlink()
                continue
            for r in todo:
                seg = audio[int(r["Start"]):int(r["Stop"])]
                if len(seg) < SR:                     # clip lies outside the file
                    continue
                sf.write(clips_dir / f"{r['Show']}_{r['EpId']}_{r['ClipId']}.wav", seg, SR,
                         subtype="PCM_16")
            mp3.unlink()                              # keep disk use small
            print(f"[{n}/{len(chosen)}] {key[0]}/{key[1]}: {len(todo)} clips, "
                  f"{time.time() - t0:.0f}s")
        for r in clips:
            f = clips_dir / f"{r['Show']}_{r['EpId']}_{r['ClipId']}.wav"
            if f.exists():
                manifest.append({"file": str(f), **{c: r[c] for c in CLASSES},
                                 "NoStutteredWords": r["NoStutteredWords"]})

    with open(out / "subset_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["file"] + CLASSES + ["NoStutteredWords"])
        w.writeheader()
        w.writerows(manifest)
    print(f"done: {len(manifest)} clips -> {out / 'subset_manifest.csv'}")


if __name__ == "__main__":
    sys.exit(main())
