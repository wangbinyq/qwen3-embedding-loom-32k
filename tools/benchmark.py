#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark synthetic HTTP requests. Optional comparison servers must already be running."""

import argparse
import json
import math
import random
import statistics
from contextlib import nullcontext
from pathlib import Path

from fixtures import Corpus, LONG, SHORT
from runner import Engine, cosine, digest, require, temporary_server

# lengths, rows per request, measured rounds and warm-up rounds per length
SUITES = {
    "short": (SHORT, 1, 120, 6),
    "long": (LONG, 1, 6, 1),
    "batch": ((20, 85), 8, 18, 3),
}


def orders(names, reverse):
    if len(names) == 1:
        return [names]
    if len(names) == 2:
        return [names[::-1], names] if reverse else [names, names[::-1]]
    baseline, strict, reference = names
    sequence = []
    for a in ([baseline, strict, reference], [strict, reference, baseline],
              [reference, baseline, strict]):
        sequence.extend([a[::-1], a] if reverse else [a, a[::-1]])
    return sequence


def percentile(values, p):
    values = sorted(values)
    x = (len(values)-1)*p
    i = math.floor(x)
    return values[i] + (x-i)*(values[math.ceil(x)]-values[i])


def summarize(n, rows, records):
    ms = {k: [r["results"][k]["ns"]/1e6 for r in records] for k in records[0]["results"]}
    for name, t in ms.items():
        p50 = statistics.median(t)
        result = {
            "engine": name, "tokens_per_row": n, "rows": rows, "samples": len(t),
            "p50_ms": p50, "p95_ms": percentile(t, .95), "p99_ms": percentile(t, .99),
            "min_ms": min(t), "max_ms": max(t), "rows_per_second_at_p50": rows*1000/p50,
            "cv_pct": 100*statistics.stdev(t)/statistics.mean(t) if len(t) > 1 else None,
        }
        if name != "strict":
            result.update(
                reference_over_strict_p50=p50/statistics.median(ms["strict"]),
                strict_wins=sum(a < b for a, b in zip(ms["strict"], t)),
                min_cosine=min(r["results"][name]["cosine_to_strict"] for r in records),
            )
        print(json.dumps(result, allow_nan=False), flush=True)


def run(args, strict, output):
    engines = {}
    if args.baseline_port:
        engines["baseline"] = Engine(args.baseline_port, args.baseline_model)
    engines["strict"] = strict
    if args.reference_port:
        engines["reference"] = Engine(args.reference_port, args.reference_model)
    require(len({e.port for e in engines.values()}) == len(engines), "Use distinct ports")
    schedule = orders(list(engines), args.reverse)
    corpus = Corpus(args.directory)
    lengths, rows, default_rounds, warm = SUITES[args.suite]
    rounds = default_rounds if args.rounds is None else args.rounds
    require(rounds > 0 and rounds % len(schedule) == 0,
            f"Select a positive multiple of {len(schedule)} rounds to balance request order")
    measured = {n: [] for n in lengths}
    for r in range(-warm, rounds):
        bucket = list(lengths)
        random.Random(5712+r).shuffle(bucket)
        for n in bucket:
            texts = [corpus.sample(n, r, i, args.offset) for i in range(rows)]
            ids = [corpus.encode(t) for t in texts]
            order = schedule[(r+2*lengths.index(n)) % len(schedule)]
            results, vectors = {}, {}
            for name in order:
                vectors[name], results[name] = engines[name].embed(
                    texts if rows > 1 else texts[0], [n]*rows
                )
            for name in order:
                if name != "strict":
                    results[name]["cosine_to_strict"] = min(
                        cosine(x, y) for x, y in zip(vectors[name], vectors["strict"], strict=True)
                    )
            item = dict(suite=args.suite, tokens_per_row=n, rows=rows, round=r, order=order,
                        ids_sha256=digest(ids), results=results)
            if output:
                print(json.dumps(item, allow_nan=False), file=output, flush=True)
            if r >= 0:
                measured[n].append(item)
    for n, records in measured.items():
        summarize(n, rows, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="rdna://0")
    parser.add_argument("--suite", choices=SUITES, default="short")
    parser.add_argument("--rounds", type=int, help="Override measured rounds per length")
    parser.add_argument("--reverse", action="store_true", help="Reverse engine order for each pair")
    parser.add_argument("--offset", type=int, default=48000, help="Short and batch seed offset")
    parser.add_argument("--baseline-port", type=int, help="Existing original Loom loopback port")
    parser.add_argument("--baseline-model", default="Qwen/Qwen3-Embedding-0.6B-GGUF")
    parser.add_argument("--reference-port", type=int, help="Existing reference loopback port")
    parser.add_argument("--reference-model", default="qwen3-embedding-0.6b")
    parser.add_argument("--output", type=Path, help="New JSONL file with warm-ups and timings")
    args = parser.parse_args()
    log = args.output.open("x", encoding="utf-8") if args.output else nullcontext()
    with log as output, temporary_server(args.directory, args.device) as strict:
        run(args, strict, output)


if __name__ == "__main__":
    main()
