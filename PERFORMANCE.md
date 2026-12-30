# Synthetic performance checks

The test machine used an AMD Ryzen AI Max+ 395, Radeon 8060S (gfx1151), Linux x86-64. HRX Loom 0.3.0 ran Q8_0 with four workers and a fixed pool. The machine had other workloads. Each duration covers a synchronous loopback HTTP request through JSON decoding. Inputs are synthetic and include one EOS per row. Models process the full input with no chunk averaging, truncation or output memoization.

## Paired measurements for `f7730fdb`

The strict baseline is commit `bf9e5c0b4c5c25d5c05827d46917a3a17ccdb5d5`. Each pair used identical input in the same session. Three independent local processes ran the original 32K adaptation, strict and this revision. Requests ran serially, rotating ports and order across process starts. Timings exclude warm-ups and gateway traffic. Each batch takes one request. Counts below are per model and length.

- Short inputs used six starts, 36 warm-ups and 180 measured requests.
- Long inputs used three starts, three warm-ups and six measured requests.
- Eight-row and 64-row batches used three starts each, with 9 and 3 warm-ups respectively.

| Tokens per row incl. EOS | Rows | Samples | Strict P50 ms | This P50 ms | This P95 ms | This range ms |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 1 | 180 | 6.403 | 5.251 | 7.486 | 4.382–9.716 |
| 20 | 1 | 180 | 6.207 | 5.391 | 7.599 | 4.378–10.096 |
| 45 | 1 | 180 | 6.592 | 6.011 | 8.840 | 5.044–12.782 |
| 85 | 1 | 180 | 9.580 | 8.036 | 10.521 | 6.380–15.531 |
| 8192 | 1 | 6 | 977.827 | 768.029 | 795.727 | 718.978–804.146 |
| 16384 | 1 | 6 | 2733.616 | 2151.262 | 2284.344 | 2028.475–2305.228 |
| 20213 | 1 | 6 | 3763.767 | 2903.410 | 3051.941 | 2840.442–3064.469 |
| 32768 | 1 | 6 | 8196.127 | 6483.226 | 6749.307 | 6252.981–6782.988 |
| 20 | 8 | 54 | 26.184 | 24.252 | 32.163 | 15.991–34.099 |
| 85 | 8 | 54 | 61.829 | 54.377 | 69.957 | 42.013–77.857 |
| 7 | 64 | 18 | 89.896 | 80.056 | 101.340 | 75.547–104.799 |
| 20 | 64 | 18 | 153.301 | 128.142 | 155.824 | 123.236–161.027 |
| 45 | 64 | 18 | 272.832 | 218.038 | 252.021 | 210.908–262.587 |
| 85 | 64 | 18 | 466.035 | 368.261 | 385.104 | 359.108–413.121 |

At 32,768 tokens this revision took 6252.981, 6438.356, 6415.260, 6648.262, 6528.096 and 6782.988 ms. The median fell from 8196.127 to 6483.226 ms (20.9% lower). All six paired requests finished faster. The ratio of medians was 1.26× and the median of the six paired ratios was 1.27×. P95 uses linear interpolation and is close to the maximum for six observations. Load and process startup affect timings. For example, the new program took a median 1317.714 ms to prepare across the three long-suite starts, versus 907.121 ms for strict.

Full JSON vectors matched strict element for element for 864 short, 36 long, 1,008 eight-row and 5,376 64-row outputs, including warm-ups. The 5,472 measured batch rows also matched per-row runs. Separate checks covered 46 boundary lengths and 30 changes to neighboring rows. Synthetic results cannot establish application retrieval quality.

## Repeating local checks

From the environment and prepared directory in the [README](README.md), run any of these commands. The tool starts one server and writes a new file for each run.

```bash
python tools/benchmark.py ../qwen3-runtime --suite short --output short.jsonl
python tools/benchmark.py ../qwen3-runtime --suite batch --output batch.jsonl
python tools/benchmark.py ../qwen3-runtime --suite long --output long.jsonl
```

The tool's defaults cover 120 short, 18 eight-row and six long requests per length, after 6, 3 and 1 warm-ups respectively. These commands give a single-start check. The table above used multiple starts and an additional 64-row suite. Use `--baseline-port` and `--baseline-model qwen3-embedding-0.6b` for an existing loopback server running the previous checkout. The JSON key `strict` still denotes the runtime started by the tool, which is the current revision when invoked here. Only compare paired timings within a run.

## Numerical limits

In a separate historical comparison of an earlier 32K candidate, 9 of 24 long vectors had cosine similarity below 0.995 versus llama.cpp. The minimum was 0.972240 for a 32K random-word stress input. The original 32K implementation had the same difference. On eight synthetic probes against those 24 long documents, top-1 matched the original in 8/8 cases and llama.cpp in 5/8. These are agreement checks without real-world relevance labels. Evaluate retrieval on your own distribution before mixing representations.
