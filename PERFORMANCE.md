# Synthetic performance checks

The test machine used an AMD Ryzen AI Max+ 395, Radeon 8060S (gfx1151), Linux x86-64. HRX Loom 0.3.0 ran Q8_0 with four workers and a fixed pool. The machine had other workloads. Each duration covers a synchronous loopback HTTP request through JSON decoding. Inputs are synthetic and include one EOS per row. Models process the full input with no chunk averaging, truncation or output memoization.

## This release (strict)

One isolated server per suite. Run the following from the checkout in the environment described in the [README](README.md). Each optional output file must be new.

```bash
python tools/benchmark.py ../qwen3-runtime --suite short --output short.jsonl
python tools/benchmark.py ../qwen3-runtime --suite batch --output batch.jsonl
python tools/benchmark.py ../qwen3-runtime --suite long --output long.jsonl
```

Warm-ups per length are 6 short, 3 batch and 1 long. Measured requests use distinct inputs. Batch times cover all eight rows in one request. The last column divides rows per request by the median request duration. P95 and P99 use linear interpolation. For six samples they are close to the maximum.

| Tokens per row | Rows | Samples | P50 ms | P95 ms | P99 ms | CV | Rows/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 1 | 120 | 6.053 | 8.936 | 9.772 | 18.0% | 165.20 |
| 20 | 1 | 120 | 6.520 | 8.892 | 9.272 | 16.6% | 153.38 |
| 45 | 1 | 120 | 6.288 | 9.116 | 9.599 | 17.0% | 159.04 |
| 85 | 1 | 120 | 9.385 | 11.953 | 12.164 | 13.5% | 106.55 |
| 20 | 8 | 18 | 17.949 | 21.385 | 21.577 | 8.5% | 445.71 |
| 85 | 8 | 18 | 47.441 | 49.323 | 49.608 | 3.5% | 168.63 |
| 8192 | 1 | 6 | 927.667 | 960.078 | 960.901 | 3.8% | 1.08 |
| 16384 | 1 | 6 | 2543.042 | 2632.308 | 2641.285 | 2.1% | 0.39 |
| 20213 | 1 | 6 | 3582.054 | 3666.199 | 3666.683 | 2.0% | 0.28 |
| 32768 | 1 | 6 | 7802.838 | 7941.993 | 7950.704 | 1.2% | 0.13 |

## Earlier paired experiment

The earlier **candidate** used the same single-row program as strict. Its packed kernel retained the original 32K implementation’s row grouping. This repository ships only **strict**, which removes the measured sensitivity to neighboring rows. The comparison baseline below was an earlier 32K adaptation of the upstream 4K model. Neither previous build is bundled.

For each input, three servers were resident together and received identical text in rotating order, using all six permutations. The reference was llama.cpp build 13741, ROCm0, GPU offload of all layers, Flash Attention on, last pooling, batch and microbatch both 2048, one slot, RAM cache disabled, context shifting disabled. Context size and the process-local qwen3.context_length were both 33024 to leave headroom for a full 32768. The disk checkpoint was unchanged.

| Tokens | Pairs | Original 32K P50 ms | Candidate P50 ms | llama.cpp P50 ms | Original / candidate | llama / candidate |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 120 | 7.66 | 5.95 | 10.24 | 1.29× | 1.72× |
| 20 | 120 | 7.76 | 5.97 | 11.18 | 1.30× | 1.87× |
| 45 | 120 | 8.10 | 6.16 | 11.97 | 1.31× | 1.94× |
| 85 | 120 | 15.47 | 10.62 | 18.66 | 1.46× | 1.76× |
| 8192 | 6 | 1973.35 | 966.20 | 2469.38 | 2.04× | 2.56× |
| 16384 | 6 | 7006.12 | 2640.82 | 7438.85 | 2.65× | 2.82× |
| 20213 | 6 | 12145.75 | 3728.97 | 11036.29 | 3.26× | 2.96× |
| 32768 | 6 | 36405.50 | 8051.87 | 26533.99 | 4.52× | 3.30× |

Candidate beat both baselines in all 24 long pairs. The candidate and original single-row output vectors matched element for element in 480 short and 24 long comparisons. A subsequent strict replay matched all 24 long vectors. For batches, strict matched 336 independently computed original rows including warm-ups. Small deviations from the original packed result are expected.

A separate round of 120 pairs per short length under heavier load measured strict medians of 15.72, 15.77, 16.13 and 20.52 ms, respectively, versus 20.11, 20.43, 20.54 and 30.72 ms for the simultaneous original baseline. Individual peaks can still be slower. Do not divide numbers from different runs to infer speedups. No 100× speedup was achieved.

To compare against your own local servers, add --baseline-port and/or --reference-port to the benchmark command. Set --baseline-model and --reference-model to their registered IDs. The script starts only strict and targets loopback addresses. Use --offset 96000 --reverse to reproduce the second short series. The timing tool records raw durations, vector and input hashes, and cosine similarity for optional comparisons.

## Numerical limits

In the earlier comparison, 9 of 24 long vectors had cosine similarity below 0.995 versus llama.cpp. The minimum was 0.972240 for a 32K random-word stress input. The original 32K implementation had the same difference. On eight synthetic probes against those 24 long documents, top-1 matched the original in 8/8 cases and llama.cpp in 5/8. These are agreement checks without real-world relevance labels. Evaluate retrieval on your own distribution before mixing representations.
