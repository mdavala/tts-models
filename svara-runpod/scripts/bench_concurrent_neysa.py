#!/usr/bin/env python3
"""Concurrent load benchmark for Svara TTS streaming endpoint.

Fires N requests in parallel against /v1/text-to-speech with stream=true and
asserts that every request returns non-empty PCM audio of at least
MIN_BYTES_PER_REQUEST. Reports TTFB, total-time percentiles, throughput
(req/s), and audio seconds generated per second.

Usage:
    python scripts/bench_concurrent.py --concurrency 50
    python scripts/bench_concurrent.py --concurrency 50 --url http://localhost:8080
    python scripts/bench_concurrent.py --sweep 1,5,10,25,50,100

The 50-concurrent run is the gate before pushing to RunPod: all 50 must return
non-empty audio.
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from dataclasses import dataclass
from typing import List, Optional

import aiohttp


DEFAULT_TEXT = (
    "The quick brown fox jumps over the lazy dog. Pack my box with five "
    "dozen liquor jugs. Sphinx of black quartz, judge my vow."
)
DEFAULT_VOICE = "en_male"

# 24 kHz mono int16 = 48000 bytes/sec. The default text is ~7s of audio, so
# anything under 20 KB indicates the response was truncated or empty.
MIN_BYTES_PER_REQUEST = 20_000

# PCM format constants: 24kHz mono int16
PCM_BYTES_PER_SECOND = 24_000 * 2  # 48000 bytes/sec


@dataclass
class Result:
    idx: int
    ttfb_s: Optional[float]
    total_s: float
    bytes_received: int
    status: Optional[int]
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return (
            self.error is None
            and self.status == 200
            and self.bytes_received >= MIN_BYTES_PER_REQUEST
        )

    @property
    def audio_seconds(self) -> float:
        """Duration of audio returned in seconds."""
        return self.bytes_received / PCM_BYTES_PER_SECOND


async def one_request(
    session: aiohttp.ClientSession,
    url: str,
    text: str,
    voice: str,
    idx: int,
    max_tokens: Optional[int],
) -> Result:
    form = aiohttp.FormData()
    form.add_field("text", text)
    form.add_field("voice", voice)
    form.add_field("stream", "true")
    if max_tokens is not None:
        form.add_field("max_tokens", str(max_tokens))

    t0 = time.perf_counter()
    ttfb_s: Optional[float] = None
    total_bytes = 0
    status: Optional[int] = None
    error: Optional[str] = None

    try:
        async with session.post(url, data=form) as resp:
            status = resp.status
            if status != 200:
                body = await resp.text()
                error = f"HTTP {status}: {body[:200]}"
                return Result(idx, None, time.perf_counter() - t0, 0, status, error)

            async for chunk in resp.content.iter_any():
                if not chunk:
                    continue
                if ttfb_s is None:
                    ttfb_s = time.perf_counter() - t0
                total_bytes += len(chunk)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"

    return Result(idx, ttfb_s, time.perf_counter() - t0, total_bytes, status, error)


def percentiles(xs: List[float], unit_ms: bool = True) -> str:
    if not xs:
        return "n/a"
    xs_sorted = sorted(xs)

    def pct(p: float) -> float:
        k = max(0, min(len(xs_sorted) - 1, int(round(p * (len(xs_sorted) - 1)))))
        return xs_sorted[k]

    scale = 1000 if unit_ms else 1
    unit = "ms" if unit_ms else "s"
    return (
        f"p50={pct(0.50)*scale:7.1f}{unit}  "
        f"p95={pct(0.95)*scale:7.1f}{unit}  "
        f"p99={pct(0.99)*scale:7.1f}{unit}  "
        f"mean={statistics.mean(xs_sorted)*scale:7.1f}{unit}  "
        f"max={max(xs_sorted)*scale:7.1f}{unit}"
    )


async def run_once(
    base_url: str,
    concurrency: int,
    text: str,
    voice: str,
    max_tokens: Optional[int],
) -> tuple[List[Result], float]:
    """Returns (results, wall_time_seconds)."""
    url = base_url.rstrip("/") + "/v1/text-to-speech"
    connector = aiohttp.TCPConnector(limit=concurrency * 2, limit_per_host=concurrency * 2)
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=180)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        tasks = [
            asyncio.create_task(one_request(session, url, text, voice, i, max_tokens))
            for i in range(concurrency)
        ]
        t_wall = time.perf_counter()
        results = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t_wall
    return list(results), wall_s


def report(label: str, results: List[Result], wall_s: float) -> bool:
    sep = "=" * 68
    ok      = [r for r in results if r.ok]
    failed  = [r for r in results if not r.ok]
    n       = len(results)

    print(f"\n{sep}")
    print(f"  {label}")
    print(sep)

    # ── Pass / fail ────────────────────────────────────────────────────────
    print(f"  Completed : {len(ok)}/{n}   Failed: {len(failed)}")

    if failed:
        reasons: dict[str, int] = {}
        for r in failed:
            if r.error:
                key = r.error.split("\n")[0][:80]
            elif r.status != 200:
                key = f"HTTP {r.status}"
            else:
                key = f"short: {r.bytes_received}B < {MIN_BYTES_PER_REQUEST}B"
            reasons[key] = reasons.get(key, 0) + 1
        print(f"  Errors:")
        for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print(f"    {v:3d}× {k}")

    # ── Throughput ─────────────────────────────────────────────────────────
    req_per_s = len(ok) / wall_s if wall_s > 0 else 0.0

    # Total audio seconds generated by successful requests
    total_audio_s = sum(r.audio_seconds for r in ok)
    audio_per_wall_s = total_audio_s / wall_s if wall_s > 0 else 0.0

    print(f"\n  Throughput:")
    print(f"    Wall time          : {wall_s:.2f}s")
    print(f"    Req/s (completed)  : {req_per_s:.2f}")
    print(f"    Audio generated/s  : {audio_per_wall_s:.2f}x realtime")
    print(f"    Avg audio/response : {total_audio_s/max(len(ok),1):.1f}s  "
          f"({sum(r.bytes_received for r in ok)//max(len(ok),1)//1024:.0f} KB avg)")

    # ── TTFB ──────────────────────────────────────────────────────────────
    ttfbs = [r.ttfb_s for r in ok if r.ttfb_s is not None]
    print(f"\n  TTFB (time-to-first-audio-byte, streaming):")
    print(f"    {percentiles(ttfbs, unit_ms=True)}")

    # TTFB pass rates — key voice-agent SLA thresholds
    if ttfbs:
        for budget_ms in [200, 300, 500, 1000, 1500]:
            rate = sum(1 for t in ttfbs if t * 1000 <= budget_ms) / len(ttfbs) * 100
            flag = "✅" if rate == 100.0 else ("⚠️ " if rate >= 80 else "❌")
            print(f"    {flag}  ≤{budget_ms:4d}ms pass rate : {rate:5.1f}%")

    # ── Total response time ────────────────────────────────────────────────
    totals = [r.total_s for r in ok]
    print(f"\n  Total response time (full PCM received):")
    print(f"    {percentiles(totals, unit_ms=True)}")

    # ── Bytes ─────────────────────────────────────────────────────────────
    sizes = [r.bytes_received for r in ok]
    if sizes:
        print(f"\n  PCM bytes received:")
        print(
            f"    min={min(sizes):>7d}  "
            f"median={int(statistics.median(sizes)):>7d}  "
            f"max={max(sizes):>7d}"
        )

    return len(ok) == n


async def main_async(args: argparse.Namespace) -> int:
    # Health check
    try:
        async with aiohttp.ClientSession() as s:
            async with s.get(
                f"{args.url.rstrip('/')}/health",
                timeout=aiohttp.ClientTimeout(total=5),
            ) as r:
                print(f"Server health: {await r.json()}")
    except Exception as e:
        print(f"ERROR: {args.url} unreachable — {e}")
        return 1

    if args.sweep:
        steps = [int(s) for s in args.sweep.split(",")]
        all_passed = True

        # Summary table header
        print(f"\n{'Concurrency':>12}  {'Pass':>8}  {'Req/s':>6}  "
              f"{'TTFB p50':>10}  {'TTFB p95':>10}  {'Total p50':>10}  {'AudioX':>7}")
        print("-" * 72)

        summary_rows = []

        for n in steps:
            results, wall_s = await run_once(args.url, n, args.text, args.voice, args.max_tokens)
            passed = report(f"concurrency={n}", results, wall_s)
            all_passed = all_passed and passed

            ok = [r for r in results if r.ok]
            ttfbs = [r.ttfb_s for r in ok if r.ttfb_s is not None]
            totals = [r.total_s for r in ok]
            req_s = len(ok) / wall_s if wall_s else 0
            audio_x = sum(r.audio_seconds for r in ok) / wall_s if wall_s else 0

            def p(xs, p_): 
                if not xs: return float('nan')
                xs = sorted(xs)
                k = max(0, min(len(xs)-1, int(round(p_*(len(xs)-1)))))
                return xs[k]

            summary_rows.append((n, len(ok), len(results), req_s,
                                  p(ttfbs, 0.50)*1000, p(ttfbs, 0.95)*1000,
                                  p(totals, 0.50)*1000, audio_x))

        # Print summary table at the end
        print(f"\n{'=' * 72}")
        print("  SWEEP SUMMARY")
        print(f"{'=' * 72}")
        print(f"{'Concurrency':>12}  {'Pass':>8}  {'Req/s':>6}  "
              f"{'TTFB p50':>10}  {'TTFB p95':>10}  {'Total p50':>10}  {'AudioX':>7}")
        print("-" * 72)
        for row in summary_rows:
            n, ok_n, total_n, rps, t50, t95, tot50, ax = row
            print(f"{n:>12}  {ok_n:>4}/{total_n:<3}  {rps:>6.2f}  "
                  f"{t50:>8.0f}ms  {t95:>8.0f}ms  {tot50:>8.0f}ms  {ax:>6.2f}x")
        print(f"{'=' * 72}")
        print("  TTFB = time-to-first-audio-byte (streaming)  |  AudioX = realtime multiplier")

        return 0 if all_passed else 1

    results, wall_s = await run_once(
        args.url, args.concurrency, args.text, args.voice, args.max_tokens
    )
    passed = report(f"concurrency={args.concurrency}", results, wall_s)
    return 0 if passed else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://localhost:8080", help="FastAPI base URL")
    p.add_argument("--concurrency", type=int, default=50, help="Parallel requests")
    p.add_argument(
        "--sweep",
        default=None,
        help="Comma-separated concurrency steps, e.g. 1,5,10,25,50,100",
    )
    p.add_argument("--text", default=DEFAULT_TEXT)
    p.add_argument("--voice", default=DEFAULT_VOICE)
    p.add_argument("--max-tokens", type=int, default=None)
    args = p.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
