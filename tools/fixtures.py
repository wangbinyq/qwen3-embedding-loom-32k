# SPDX-License-Identifier: Apache-2.0
"""Deterministic synthetic inputs. Every requested length includes one terminal EOS."""

import random

from tokenizers import Tokenizer

from runner import require

EOS = 151643
SHORT = (7, 20, 45, 85)
LONG = (8192, 16384, 20213, 32768)
CLAUSES = (
    "The river flows past the old stone bridge where fish swim in the clear water",
    "The engine burns fuel as a rocket flies into space carrying a new star map",
    "The piano and drum play a song while the band sings in the city park",
    "The bank reports higher interest rates as oil prices fall in major markets",
    "The train moves through the green valley and stops near the lake every day",
    "The library is open every day so people can read books about science and art",
)
ALT = "hospital health patients doctors medical treatment medicine heart disease nurse care blood surgery cancer therapy".split()
WORDS = "lake river green black blue winter spring bench garden dog fish red orange read map water bird coast train hotel flower garden cat".split()


class Corpus:
    def __init__(self, directory):
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        words = set(" ".join(CLAUSES).split() + ALT + WORDS)
        self.vocab = sorted(w for w in words if len(self.encode(" " + w)) == 2)

    def encode(self, text):
        ids = self.tokenizer.encode(text).ids
        require(ids and ids[-1] == EOS and ids.count(EOS) == 1, "Unexpected EOS")
        return ids

    def document(self, n, seed=20261229, change=None):
        rng = random.Random(seed)
        words = []
        while len(words) < n - 1:
            words.extend(rng.choice(CLAUSES).split())
        words = words[:n-1]
        if change:
            width = min(512, (n-1)//4)
            start = 0 if change == "head" else n-1-width
            words[start:start+width] = [ALT[i % len(ALT)] for i in range(width)]
        text = " " + " ".join(words)
        require(len(self.encode(text)) == n, "Document length mismatch")
        return text

    def sample(self, n, r, row=0, offset=48000):
        if n in LONG:
            if r == 3:
                words = random.Random(719).choices(WORDS, k=n-1)
            elif n >= 20213 and r in (1, 2):
                return self.document(n, change="head" if r == 1 else "tail")
            else:
                return self.document(n, seed=20261229+r)
        else:
            rng = random.Random(f"gfx1151:s{r+offset}:t{n}:b{row}")
            words = rng.choices(self.vocab, k=n-1)
        text = " " + " ".join(words)
        require(len(self.encode(text)) == n, "Sample length mismatch")
        return text
