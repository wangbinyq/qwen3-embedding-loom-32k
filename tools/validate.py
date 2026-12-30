#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run a temporary loopback server, exercise the model and check strict row isolation."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fixtures import Corpus, EOS, LONG, SHORT
from runner import cosine, digest, require, temporary_server

# SHA-256 of the normalized JSON vector array for round 0 on the reference gfx1151.
# These are hashes of synthetic test outputs, never inputs to inference.
GOLDEN = {
    7: "6529680730614c6ae753dda8cfae725fc5d99164b8a519472c6d9f9d87adcdd1",
    20: "a17ee2fbc5c31c6fcf3b017bf6c67fe69f2a6cfe6546d041b0a995e356159e5d",
    45: "5230a343125d67e83d20ebc49cd051ab9e942b4bf9e010baa52047f6a1502453",
    85: "d00503bb82f0ac9d91f90c81bcf2305d4201ef16176b7fcd56ef6bba8923f013",
    8192: "dc07abf68046558d37bde268f9b9b6bdf7cd4f66c36e611fb2e9b69bf318422d",
    16384: "1a83c494723749d718adbbdd3c45df1c2abf21f097ff213bea0849b1ffdbd7db",
    20213: "f99a4d85ea5c80a60cd927d85eb171cfa15297d07bdfccc2516ce28a30e192e6",
    32768: "f7cde8fc9bce3e45ed1a968f98ba1a076a9b9fd6c4c0cf728e04327023a77e54",
}

# Matched synthetic query/document pairs in English and Chinese.
TOPICS = (
    ("周六能到图书馆借书吗？",
     "市图书馆周六照常开放，上午九点至下午五点可借阅馆藏。"),
    ("超过期限的书怎么归还？",
     "图书馆逾期还书可以走自助还书机，归还后请确认记录。"),
    ("如何把自行车带上高铁？",
     "高铁站提供自行车托运服务，装箱后由行李车运送。"),
    ("长途骑车怎样避免轮胎漏气？",
     "出发前检查自行车外胎有无尖石，给内胎打足气，备好补胎片。"),
    ("高温季节番茄什么时候浇水？",
     "炎热的夏天，菜园里的番茄宜在清晨浇水。"),
    ("怎样避免番茄在运输中受压？",
     "成熟的西红柿装入有隔层的周转箱，运输中不要堆得过高。"),
    ("秋天哪些鸟类会向南迁徙？",
     "每到秋季，大雁和燕子结伴南飞，前往温暖的地区越冬。"),
    ("近海观测站怎样记录风速？",
     "海岸气象站用风速仪每十分钟采集一次海面风速和风向。"),
    ("How can the archive preserve old paper photographs?",
     "For long term photo storage the archive uses acid free sleeves away from heat and sunlight."),
    ("Where can I look up old city maps?",
     "The city archive has digitized its historic street maps. Search the map collection by year."),
    ("Which instrument is played with black and white keys?",
     "A piano has a keyboard made up of white and black keys."),
    ("How do I replace the skin of my drum?",
     "Loosen the tension rods around the rim before lifting off the worn drum head."),
    ("How does a rocket reach orbit?",
     "A launch vehicle burns fuel in several stages to lift a satellite and accelerate it to orbital speed."),
    ("How does a satellite send pictures to Earth?",
     "An antenna transmits image data from the satellite to a ground receiver."),
    ("What determines the cost of borrowing money?",
     "The interest rate charged by a bank determines how much a borrower pays on a loan."),
    ("Where do salmon lay eggs?",
     "Returning salmon swim upstream to lay their eggs on a gravel bed in fresh river water."),
)


def validate(engine, corpus, full, golden):
    def send(label, payload, counts, **kwargs):
        vectors, meta = engine.embed(payload, counts, **kwargs)
        print(json.dumps({"case": label, **meta}), flush=True)
        return vectors

    def counts(texts):
        return [len(corpus.encode(t)) for t in texts]

    def singles(texts):
        return [send("single", text, counts([text]))[0] for text in texts]

    def check_batch(texts, label):
        expected = singles(texts)
        actual = send(label, texts, counts(texts))
        require(actual == expected, f"{label}: packed and individual vectors differ")
        return actual

    for n in SHORT + (LONG if full else ()):
        text = corpus.sample(n, 0)
        ids = corpus.encode(text)
        vectors = send(f"text-{n}", text, [n])
        if golden:
            require(digest(vectors) == GOLDEN[n], f"Different reference output at {n}")
        if n in SHORT or n == 32768:
            require(send(f"ids-{n}", ids, [n]) == vectors, "Text and ID results differ")
        if n == 20:
            small = send("prefix", text, [n], dimensions=64)[0]
            prefix = vectors[0][:64]
            z = math.hypot(*prefix)
            require(max(abs(a-b/z) for a, b in zip(small, prefix)) < 2e-6, "Prefix mismatch")
            no_eos = send("explicit-no-eos", ids[:-1], [n-1])[0]
            require(no_eos != vectors[0], "Removing the explicit EOS had no effect")

    for ns in [(65, 127, 63), (129, 128, 64), (17, 7, 9)]:
        batch = [corpus.document(n, seed=n) for n in ns]
        expected = check_batch(batch, "misaligned")
        changed = [corpus.document(n, seed=3*n+17) if i != 1 else batch[i]
                   for i, n in enumerate(ns)]
        other = send("changed-neighbors", changed, counts(changed))
        require(other[1] == expected[1], "Middle row changed with its neighbors")
        ids = [corpus.encode(text) for text in batch]
        require(send("packed-ids", ids, counts(batch)) == expected, "Packed ID mismatch")

    queries, docs = zip(*TOPICS)
    rows = check_batch(list(queries + docs), "bilingual")
    hits = 0
    for i, query in enumerate(rows[:len(queries)]):
        scores = [cosine(query, doc) for doc in rows[len(queries):]]
        hits += max(range(len(docs)), key=scores.__getitem__) == i
    print(f"Synthetic retrieval top-1: {hits}/{len(queries)}")
    require(hits == len(queries), "Synthetic top-1 changed")

    def concurrent(i):
        idx = [(j+i) % len(rows) for j in range(1+i*3)]
        texts = [(queries + docs)[j] for j in idx]
        actual, _ = engine.embed(texts, counts(texts))
        require(actual == [rows[j] for j in idx], "Concurrent batch changed")
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(concurrent, range(16)))

    if full:
        lengths = [4097, 20213, 17, 8441]
        check_batch([corpus.document(n, seed=1701+i) for i, n in enumerate(lengths)],
                    "packed-32768")
        edge = corpus.encode(corpus.document(512, seed=124))
        single = send("one-512", edge, [512])
        packed = send("64x512", [edge]*64, [512]*64)
        require(packed == single*64, "64-row limit mismatch")
        send("excess-64-rows", [edge]*63 + [[317]+edge], [512]*63+[513], reject=True)

    excess = corpus.document(32769)
    send("excess-text", excess, [32769], reject=True)
    send("excess-ids", corpus.encode(excess), [32769], reject=True)
    send("excess-mixed", [corpus.document(32762), corpus.document(7)], [32762, 7], reject=True)
    send("too-many-rows", [[EOS]]*65, [1]*65, reject=True)
    send("invalid-vocabulary-id", [151669], [1], reject=True)
    send("after-rejections", corpus.sample(7, 0), [7])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--full", action="store_true", help="Run the long and full-capacity cases too")
    parser.add_argument("--golden", action="store_true", help="Require the exact gfx1151 reference hashes")
    parser.add_argument("--device", default="rdna://0")
    args = parser.parse_args()
    with temporary_server(args.directory, args.device) as server:
        validate(server, Corpus(args.directory), args.full, args.golden)
    print("Validation passed. Temporary server stopped.")


if __name__ == "__main__":
    main()
