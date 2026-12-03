"""Run one PODSAGE session from the command line and print the live event stream.

  python scripts/demo.py --learner maya --topic "photosynthesis" [--profile fast|full] [--no-audio]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from podsage.runtime import Runtime  # noqa: E402


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner", default="maya")
    ap.add_argument("--topic", default="photosynthesis")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--no-audio", action="store_true")
    a = ap.parse_args()
    rt = Runtime()
    print("startup:", await rt.startup(warm=False))
    sid = rt.orchestrator.start(a.learner, a.topic, profile=a.profile, render_audio=not a.no_audio)
    async for ev in rt.bus.stream(sid):
        if ev.get("stage") != "keepalive":
            print(f"[{ev['stage']:>15}] {ev['message'][:220]}")
    res = rt.orchestrator.get(sid)
    if res.get("status") != "complete":
        print(res.get("error"), res.get("traceback"))
        return
    st = res["selected_story"]
    print("\n=== STORY:", st["title"], f"({st['spec']['form']})\n", st["text"])
    print("\n=== FICTIONAL ELEMENTS:", st["fictional_elements"])
    print("\n=== SCRIPT")
    for seg in res["selected_script"]["segments"]:
        print(f"-- {seg['title']}")
        for t in seg["turns"]:
            cue = " ".join(x for x in (t["beat"] if t["beat"] != "none" else "", t["reaction"] and f"(other: {t['reaction']})") if x)
            print(f"   {t['speaker']:>5}: {t['text']} {cue}")
    print("\n=== AUDIO", (res.get("audio") or {}).get("url") or res["audio"].get("reason"))
    print("\n=== ASSESSMENT")
    for it in res["prequestions"] + res["assessment"]:
        print(f"  {it['id']} {it['type']}: {it['stem']}  {it['options']}  ans={it['correct_index']}")
    print("\n=== METRICS\n", json.dumps(res["metrics"], indent=1, default=str)[:4000])
    await rt.shutdown()


asyncio.run(main())
