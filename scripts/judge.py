#!/usr/bin/env python3
"""Judge a local run against the AISC 26/27 rules.

  python scripts/judge.py --run results/<run> --baseline results/<baseline_serial_run>

The baseline must be a *serial* run (bench_ext.py --serial) of configs/baseline.env with the same
seed/books. It serves as both references the rules define:
  - accuracy baseline (BF16 model + BF16 KV): mean >= 95%, every request >= 60% (matched by id)
  - SLO reference ("offline single run"): TTFT and TPOT <= 10x

The rules do not say whether the SLO is per request or on an aggregate, so both are reported;
PASS needs the stricter per-request check. Also checked: 0 errors, GPU memory peak <= cap,
readiness <= 15 min (from meta.json / gpu_mem.json written by run_local_eval.sh).
"""
import argparse
import json
import statistics
import sys
from pathlib import Path


def load(run_dir):
    run_dir = Path(run_dir)
    reqs = {}
    with open(run_dir / "requests.jsonl") as f:
        for line in f:
            r = json.loads(line)
            reqs[r["id"]] = r
    tasks = json.loads((run_dir / "tasks.json").read_text())
    for t in tasks["stages"][0]["requests"]:
        reqs[t["id"]].update(ttft_ms=t["ttft_ms"], tpot_ms=t["tpot_ms"])
    summary = json.loads((run_dir / "summary.json").read_text())["overall"]
    extra = {}
    for name in ("meta.json", "gpu_mem.json"):
        p = run_dir / name
        if p.exists():
            extra.update(json.loads(p.read_text()))
    return reqs, summary, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--baseline", required=True, nargs="+",
                    help="serial reference run dir(s); several are merged by request id "
                         "(e.g. the short-book baseline + a long-book reference)")
    ap.add_argument("--common-only", action="store_true",
                    help="judge only requests present in both (partial check, never ELIGIBLE)")
    ap.add_argument("--acc-mean", type=float, default=0.95)
    ap.add_argument("--acc-req", type=float, default=0.60)
    ap.add_argument("--slo-x", type=float, default=10.0)
    ap.add_argument("--gpu-cap-gib", type=float, default=24.0)
    ap.add_argument("--ready-limit-s", type=float, default=900.0)
    ap.add_argument("--show", type=int, default=5, help="worst offenders to list per check")
    a = ap.parse_args()

    run, run_sum, run_extra = load(a.run)
    base = {}
    for b in a.baseline:
        base.update(load(b)[0])
    checks = []  # (name, ok, detail)

    missing = sorted(set(base) - set(run))
    extra = sorted(set(run) - set(base))
    if a.common_only:
        checks.append(("same request set", False,
                       f"--common-only: judged {len(set(run) & set(base))} common requests; "
                       f"skipped run-only={len(extra)} base-only={len(missing)}"))
    elif missing or extra:
        checks.append(("same request set", False, f"missing={missing[:5]} extra={extra[:5]} (use same --seed/--books)"))
    ids = [i for i in run if i in base]
    # Same id must mean the same question: the generator's questions depend on the book list
    # (bench_ext.py --books vs --only-books), and an id match alone once hid that.
    diff_q = [i for i in ids if run[i].get("gold") != base[i].get("gold")]
    checks.append(("same questions (gold) per id", not diff_q,
                   f"{len(diff_q)} ids differ, e.g. {diff_q[:3]} -- generate both with the official "
                   f"book list (--only-books for subsets)" if diff_q else f"{len(ids)} ids match"))
    ids = [i for i in ids if i not in diff_q]

    # 1) errors
    errs = [(i, run[i]["error"]) for i in ids if run[i]["error"]]
    checks.append(("errors == 0", not errs, f"{len(errs)} errors " + "; ".join(f"{i}: {e}" for i, e in errs[:a.show])))

    # 2) accuracy
    ok_ids = [i for i in ids if run[i]["score"] is not None and base[i]["score"] is not None]
    if ok_ids:
        m_run = statistics.mean(run[i]["score"] for i in ok_ids)
        m_base = statistics.mean(base[i]["score"] for i in ok_ids)
        ratio = m_run / m_base if m_base else float("inf")
        checks.append((f"mean accuracy >= {a.acc_mean:.0%} of baseline", ratio >= a.acc_mean,
                       f"run={m_run:.4f} base={m_base:.4f} ratio={ratio:.3f}"))
        bad = sorted(((run[i]["score"] / base[i]["score"], i) for i in ok_ids
                      if base[i]["score"] > 0 and run[i]["score"] < a.acc_req * base[i]["score"]))
        checks.append((f"each request >= {a.acc_req:.0%} of baseline", not bad,
                       f"{len(bad)} below; " + "; ".join(f"{i} ratio={r:.2f}" for r, i in bad[:a.show])))
        # Not a rule, an early warning: short-answer tasks are near-binary under ROUGE.
        warn = [i for i in ok_ids if base[i]["score"] > 0 and run[i]["score"] < 0.8 * base[i]["score"]]
        if warn:
            print(f"[warn] {len(warn)} requests under 80% of baseline (margin is thin): {warn[:a.show]}")

    # 3) SLO
    for metric in ("ttft_ms", "tpot_ms"):
        pairs = [(i, run[i][metric], base[i][metric]) for i in ids
                 if run[i][metric] is not None and base[i][metric] is not None]
        if not pairs:
            checks.append((f"{metric} SLO", False, "no data"))
            continue
        over = sorted(((r / b, i, r, b) for i, r, b in pairs if r > a.slo_x * b), reverse=True)
        worst = max(pairs, key=lambda p: p[1] / p[2])
        checks.append((f"{metric} <= {a.slo_x:g}x single-run (per request)", not over,
                       f"{len(over)} over; worst {worst[0]} {worst[1]:.0f} vs ref {worst[2]:.0f} "
                       f"({worst[1] / worst[2]:.1f}x)"))
        mr, mb = statistics.mean(p[1] for p in pairs), statistics.mean(p[2] for p in pairs)
        vals = sorted(p[1] for p in pairs)
        p99 = vals[min(len(vals) - 1, -(-len(vals) * 99 // 100) - 1)]
        print(f"[info] {metric}: run mean={mr:.0f} p99={p99:.0f} | single-run mean={mb:.0f} "
              f"-> aggregate ratio {mr / mb:.2f}x (threshold {a.slo_x:g}x)")

    # 4) GPU memory and readiness (only if the runner recorded them)
    if "gpu_mem_peak_mib" in run_extra:
        peak = run_extra["gpu_mem_peak_mib"] / 1024
        checks.append((f"GPU memory peak <= {a.gpu_cap_gib:g}GiB", peak <= a.gpu_cap_gib,
                       f"peak={peak:.2f}GiB (whole device, nvidia-smi)"))
    if "ready_s" in run_extra:
        checks.append((f"ready <= {a.ready_limit_s:.0f}s", run_extra["ready_s"] is not None
                       and run_extra["ready_s"] <= a.ready_limit_s, f"ready_s={run_extra['ready_s']}"))

    print(f"\n== judge: {a.run}  (baseline {a.baseline})")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<42} {detail}")
    verdict = all(ok for _, ok, _ in checks)
    print(f"\n  QPS(req/s)={run_sum['req_throughput']}  out_tok/s={run_sum['output_tok_throughput']}  "
          f"duration={run_sum['duration_s']}s")
    print(f"  VERDICT: {'ELIGIBLE' if verdict else 'NOT ELIGIBLE'}")

    out = {"run": a.run, "baseline": a.baseline, "eligible": verdict,
           "qps": run_sum["req_throughput"], "output_tok_throughput": run_sum["output_tok_throughput"],
           "checks": [{"name": n, "ok": o, "detail": d} for n, o, d in checks]}
    (Path(a.run) / "judge.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    sys.exit(0 if verdict else 1)


if __name__ == "__main__":
    main()
