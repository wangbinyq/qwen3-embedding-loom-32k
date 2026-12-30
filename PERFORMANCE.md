# v0.3.0 performance and validation

The 32,768-token confirmation run measured **4,934.572 ms** for v0.3.0 and **6,664.617 ms** for [strict](https://github.com/wangbinyq/qwen3-embedding-loom-32k/commit/bf9e5c0b4c5c25d5c05827d46917a3a17ccdb5d5). Each figure is the median of six measured requests. Median latency fell by 26.0% and all six pairs favored v0.3.0.

## Single-row confirmation

The machine ran Linux x86-64 on an AMD Ryzen AI Max+ 395 with Radeon 8060S graphics (gfx1151). HRX Loom 0.3.0 used four workers and a fixed pool. All models used the same Q8_0 checkpoint, tokenizer and 1,024-dimensional output. Each synthetic text includes one EOS in its token count. Each measurement covers a synchronous loopback HTTP request through JSON decoding. The client contacted each server directly.

The original 32K adaptation, strict and v0.3.0 ran in independent processes. Each received the same input, one at a time. Process starts rotated the ports and request order. Short lengths used six starts and 36 warm-ups per length. Long lengths used three starts and three warm-ups per length. The table excludes warm-ups. The machine was shared and a separate service received traffic during the long run. The measurements show the observed range on this machine. In particular, six observations give little information about tail latency.

| Tokens per row incl. EOS | Rows | Samples | Strict P50 ms | v0.3.0 P50 ms | v0.3.0 P95 ms | v0.3.0 range ms |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 1 | 180 | 4.631 | 3.855 | 8.059 | 3.439–9.314 |
| 20 | 1 | 180 | 4.683 | 3.872 | 8.029 | 3.468–10.075 |
| 45 | 1 | 180 | 4.805 | 4.312 | 8.849 | 3.805–9.636 |
| 85 | 1 | 180 | 7.777 | 5.356 | 10.665 | 4.630–13.152 |
| 8192 | 1 | 6 | 743.882 | 563.183 | 576.947 | 546.174–578.663 |
| 16384 | 1 | 6 | 2101.808 | 1555.296 | 1658.515 | 1519.894–1688.537 |
| 20213 | 1 | 6 | 2935.773 | 2138.975 | 2232.783 | 2089.537–2247.866 |
| 32768 | 1 | 6 | 6664.617 | 4934.572 | 5165.332 | 4791.281–5181.556 |

### All six 32,768-token pairs

| Pair | Strict ms | v0.3.0 ms |
|---:|---:|---:|
| 1 | 6654.874 | 5181.556 |
| 2 | 6674.360 | 4985.538 |
| 3 | 6633.363 | 5116.662 |
| 4 | 6654.226 | 4791.281 |
| 5 | 6677.309 | 4819.281 |
| 6 | 6689.661 | 4883.606 |

P95 uses linear interpolation. Server preparation across the three long-suite starts took a median 1,273.886 ms for v0.3.0 and 1,062.760 ms for strict. These times cover compilation and loading separately from the request timings.

## Batch measurements

A separate paired run used the same GPU program and locked assets. It included three starts per suite, with nine warm-ups per length for eight rows and three for 64 rows. Each duration covers the whole batch. Compare implementations within a row of the table.

| Tokens per row incl. EOS | Rows | Samples | Strict P50 ms | v0.3.0 P50 ms | v0.3.0 P95 ms | v0.3.0 range ms |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 8 | 54 | 12.492 | 12.334 | 13.545 | 11.278–14.062 |
| 85 | 8 | 54 | 36.706 | 33.459 | 34.305 | 31.582–35.953 |
| 7 | 64 | 18 | 83.737 | 73.005 | 81.345 | 40.357–84.197 |
| 20 | 64 | 18 | 130.377 | 112.977 | 123.054 | 72.828–148.562 |
| 45 | 64 | 18 | 232.831 | 186.818 | 193.752 | 142.563–208.143 |
| 85 | 64 | 18 | 377.995 | 304.380 | 327.669 | 273.502–358.822 |

## Output agreement

All 864 short and 36 long outputs in the single-row confirmation matched strict element for element, including warm-ups. All 1,008 eight-row and 5,376 64-row outputs also matched strict. The 5,472 measured batch rows matched independent single-row results. Additional tests covered 46 boundary lengths and 30 changes to neighboring rows. These are synthetic agreement checks. Retrieval quality for a specific application requires a representative evaluation set.

## Repeating local checks

From the environment and prepared directory in the [README](README.md), run any of these commands. The tool starts one server and writes a new file for each run.

```bash
python tools/benchmark.py ../qwen3-runtime --suite short --output short.jsonl
python tools/benchmark.py ../qwen3-runtime --suite batch --output batch.jsonl
python tools/benchmark.py ../qwen3-runtime --suite long --output long.jsonl
```

The tool's defaults cover 120 short, 18 eight-row and six long requests per length, after 6, 3 and 1 warm-ups respectively. These commands give a single-start check. The measurements above used multiple starts and an additional 64-row suite. Use `--baseline-port` and `--baseline-model qwen3-embedding-0.6b` for an existing loopback server running the strict baseline. The JSON key `strict` still denotes the runtime started by the tool, which is the current revision when invoked here. Only compare paired timings within a run.
