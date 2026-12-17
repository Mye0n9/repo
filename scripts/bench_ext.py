#!/usr/bin/env python3
"""Thin wrapper around the official client (docs/2627/client/bench.py), which is left untouched.

Adds knobs the official script only exposes as constants:
  --rate R          Poisson arrival rate (bench.RATE_RPS, default 0.1)
  --books 5,14,...  InfiniteBench book ids (bench.BOOK_IDS). CHANGES THE QUESTIONS: the generator
                    draws next-sentence/fill-blank questions from one RNG stream over the book
                    list, so a different list gives different questions under the same request id.
  --only-books ...  generate with the official book list, then keep only these books' requests.
                    Use this for subsets that must stay comparable with full runs.
  --max-requests N  keep only the first N generated requests (quick smoke tests)
  --serial          "offline single run": send requests one at a time, each after the previous
                    finished. This is how the SLO reference (10x TTFT/TPOT) is measured.
All other arguments (--base-url, --tokenizer, --out, --seed, --model) go to bench.py as is.
"""
import argparse
import os
import sys
import time

CLIENT_DIR = os.environ.get("AISC_CLIENT_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "docs", "2627", "client")
sys.path.insert(0, os.path.abspath(CLIENT_DIR))

import bench  # noqa: E402  (official client)


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--rate", type=float)
    ap.add_argument("--books")
    ap.add_argument("--only-books")
    ap.add_argument("--max-requests", type=int)
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--stage")
    ours, rest = ap.parse_known_args()

    if ours.rate is not None:
        bench.RATE_RPS = ours.rate
    if ours.books:
        bench.BOOK_IDS = [int(x) for x in ours.books.split(",") if x]
    if ours.stage:
        bench.STAGE = ours.stage

    if ours.only_books or ours.max_requests:
        orig_build = bench.build_requests
        keep = {int(x) for x in ours.only_books.split(",") if x} if ours.only_books else None

        def build_requests(tokenizer, seed):
            reqs = orig_build(tokenizer, seed)
            if keep is not None:
                reqs = [r for r in reqs if r["ref"] in keep]
            return reqs[:ours.max_requests] if ours.max_requests else reqs
        bench.build_requests = build_requests

    if ours.serial:
        async def run_serial(base_url, model, reqs):
            import aiohttp
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600),
                                             connector=aiohttp.TCPConnector(limit=0)) as session:
                async with session.get(f"{base_url}/v1/models") as resp:
                    resp.raise_for_status()
                print(f"[bench_ext] serial run: {len(reqs)} requests, one at a time", flush=True)
                start = time.perf_counter()
                for i, req in enumerate(reqs):
                    await bench.send_request(session, base_url, model, req)
                    print(f"[bench_ext] {i + 1}/{len(reqs)} {req['id']} in={req['input_tokens']} "
                          f"e2e={req['done'] - req['sent']:.1f}s err={req['error']}", flush=True)
            return start
        bench.run = run_serial

    sys.argv = [sys.argv[0]] + rest
    bench.main()


if __name__ == "__main__":
    main()
