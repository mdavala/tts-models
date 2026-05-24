#!/usr/bin/env python3
"""VibeVoice-Realtime-0.5B benchmark.
Non-streaming (full WAV returned) — TTFB = total E2E synthesis time.
Measures RTF, req/s, and SLA pass rates.
"""
from __future__ import annotations
import argparse, asyncio, statistics, sys, time
from dataclasses import dataclass
from typing import List, Optional
import aiohttp

DEFAULT_TEXT = (
    "Your order has been confirmed and will arrive by tomorrow evening. "
    "Our support team is available 24 hours a day, seven days a week."
)
DEFAULT_VOICE  = "en-carter_man"
PCM_BYTES_PER_SEC = 24_000 * 2   # WAV PCM_16 @ 24kHz = 48000 bytes/sec
WAV_HEADER_BYTES  = 44
MIN_BYTES = 20_000


@dataclass
class Result:
    idx: int
    total_s: float
    bytes_received: int
    status: Optional[int]
    error: Optional[str] = None

    @property
    def ok(self):
        return self.error is None and self.status == 200 \
               and self.bytes_received >= MIN_BYTES

    @property
    def audio_s(self):
        return max(0, self.bytes_received - WAV_HEADER_BYTES) / PCM_BYTES_PER_SEC


async def one_request(session, url, text, voice, idx) -> Result:
    form = aiohttp.FormData()
    form.add_field("text", text)
    form.add_field("voice", voice)
    form.add_field("stream", "false")
    t0 = time.perf_counter()
    try:
        async with session.post(url, data=form) as resp:
            body = await resp.read()
            total_s = time.perf_counter() - t0
            if resp.status != 200:
                return Result(idx, total_s, 0, resp.status,
                              f"HTTP {resp.status}: {body[:200]}")
            return Result(idx, total_s, len(body), resp.status)
    except Exception as e:
        return Result(idx, time.perf_counter() - t0, 0, None, str(e))


def pct(xs, p):
    if not xs: return float("nan")
    xs = sorted(xs)
    k = max(0, min(len(xs)-1, int(round(p*(len(xs)-1)))))
    return xs[k]

def fmt(xs, ms=True):
    if not xs: return "n/a"
    s, u = (1000, "ms") if ms else (1, "s")
    return (f"p50={pct(xs,.50)*s:7.1f}{u}  p95={pct(xs,.95)*s:7.1f}{u}  "
            f"p99={pct(xs,.99)*s:7.1f}{u}  mean={statistics.mean(xs)*s:7.1f}{u}  "
            f"max={max(xs)*s:7.1f}{u}")


async def run_once(url, n, text, voice):
    connector = aiohttp.TCPConnector(limit=n*2, limit_per_host=n*2)
    timeout   = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=300)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as s:
        t_wall = time.perf_counter()
        results = await asyncio.gather(
            *[asyncio.create_task(one_request(s, url, text, voice, i))
              for i in range(n)])
        wall_s = time.perf_counter() - t_wall
    return list(results), wall_s


def report(label, results, wall_s):
    sep = "=" * 68
    ok   = [r for r in results if r.ok]
    fail = [r for r in results if not r.ok]
    print(f"\n{sep}\n  {label}\n{sep}")
    print(f"  Completed : {len(ok)}/{len(results)}   Failed: {len(fail)}")

    if fail:
        reasons = {}
        for r in fail:
            k = (r.error or f"HTTP {r.status}")[:80]
            reasons[k] = reasons.get(k, 0) + 1
        for k, v in sorted(reasons.items(), key=lambda x: -x[1]):
            print(f"    {v:3d}x {k}")

    rps     = len(ok) / wall_s if wall_s else 0
    audio_x = sum(r.audio_s for r in ok) / wall_s if wall_s else 0
    avg_audio = sum(r.audio_s for r in ok) / max(len(ok), 1)

    print(f"\n  Throughput:")
    print(f"    Wall time          : {wall_s:.2f}s")
    print(f"    Req/s              : {rps:.2f}")
    print(f"    Audio generated/s  : {audio_x:.2f}x realtime")
    print(f"    Avg audio/response : {avg_audio:.1f}s  "
          f"({sum(r.bytes_received for r in ok)//max(len(ok),1)//1024:.0f} KB avg)")

    totals = [r.total_s for r in ok]
    print(f"\n  E2E synthesis latency (TTFB = full synthesis, non-streaming path):")
    print(f"    {fmt(totals, ms=True)}")
    print(f"\n  SLA pass rates:")
    for budget_ms in [500, 1000, 1500, 2000, 3000, 5000]:
        rate = sum(1 for t in totals if t*1000 <= budget_ms) / max(len(totals),1) * 100
        flag = "✅" if rate == 100 else ("⚠️ " if rate >= 80 else "❌")
        print(f"    {flag}  ≤{budget_ms:5d}ms : {rate:5.1f}%")

    sizes = [r.bytes_received for r in ok]
    if sizes:
        print(f"\n  WAV bytes: min={min(sizes)}  "
              f"median={int(statistics.median(sizes))}  max={max(sizes)}")

    return len(ok) == len(results)


async def main_async(args):
    try:
        async with aiohttp.ClientSession() as s:
            async with s.get(f"{args.url}/health",
                             timeout=aiohttp.ClientTimeout(total=5)) as r:
                health = await r.json()
                print(f"Health : {health['status']}  |  "
                      f"Model: {health['model']}")
                print(f"Voices : {', '.join(health.get('voices', []))}")
    except Exception as e:
        print(f"ERROR: server unreachable — {e}"); return 1

    steps = [int(x) for x in args.sweep.split(",")] if args.sweep \
            else [args.concurrency]
    summary = []
    all_ok  = True

    for n in steps:
        results, wall_s = await run_once(
            f"{args.url}/v1/text-to-speech", n, args.text, args.voice)
        ok = report(f"concurrency={n}", results, wall_s)
        all_ok = all_ok and ok
        ok_r   = [r for r in results if r.ok]
        totals = [r.total_s for r in ok_r]
        rps    = len(ok_r) / wall_s if wall_s else 0
        ax     = sum(r.audio_s for r in ok_r) / wall_s if wall_s else 0
        summary.append((n, len(ok_r), len(results), rps,
                        pct(totals,.50)*1000, pct(totals,.95)*1000, ax))

    if len(steps) > 1:
        print(f"\n{'='*68}")
        print(f"  SWEEP SUMMARY — VibeVoice-Realtime-0.5B (H100)")
        print(f"{'='*68}")
        print(f"{'Concurrency':>12}  {'Pass':>8}  {'Req/s':>6}  "
              f"{'p50 E2E':>10}  {'p95 E2E':>10}  {'AudioX':>7}")
        print("-"*68)
        for n, ok_n, tot, rps, p50, p95, ax in summary:
            print(f"{n:>12}  {ok_n:>4}/{tot:<3}  {rps:>6.2f}  "
                  f"{p50:>8.0f}ms  {p95:>8.0f}ms  {ax:>6.2f}x")
        print(f"{'='*68}")
        print("  Note: E2E = full synthesis time (lock serializes requests)")
        print("  RTF at c=1 from smoke test: ~0.49 (2x faster than realtime)")

    return 0 if all_ok else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8082")
    p.add_argument("--concurrency", type=int, default=10)
    p.add_argument("--sweep", default=None, help="e.g. 1,5,10,25,50")
    p.add_argument("--text", default=DEFAULT_TEXT)
    p.add_argument("--voice", default=DEFAULT_VOICE)
    return asyncio.run(main_async(p.parse_args()))

if __name__ == "__main__":
    sys.exit(main())
