# Qwen3-Embedding-0.6B · 32K on AMD HRX Loom

[Measurements](PERFORMANCE.md) · [Changes and attribution](NOTICE) · [Apache-2.0](LICENSE)

Run Qwen3-Embedding-0.6B on an AMD GPU with the original **Q8_0 GGUF**. Release **v0.3.0** (`3696ef94`) preserves strict row isolation and was tested on a Ryzen AI Max+ 395 with Radeon 8060S graphics (gfx1151). It exposes an OpenAI-compatible `POST /v1/embeddings` endpoint on loopback.

- **32,768 tokens** per input and per batch, including the final EOS. Send 1–64 rows.
- Full causal attention over each row. Last-token pooling with L2 normalization of the requested 1–1,024 dimensions.
- Separate single-row and multi-row programs. Packed attention starts each row at its own origin and never reads an adjacent row's keys or values.
- No requantization. The GPU rearranges the existing Q8_0 blocks at load time. The checkpoint and tokenizer are downloaded separately or supplied locally. Git contains the programs, manifests, documentation and test tools.

At 32,768 tokens including EOS, the median of six direct loopback requests was **4,934.572 ms** for v0.3.0 and **6,664.617 ms** for the original strict revision in the same run. See [measurements and limitations](PERFORMANCE.md) for all six pairs, the test conditions and shorter inputs. Other GPU targets have not been validated.

## 1. Install

Use Linux x86-64 with an AMD GPU accessible to Loom's `rdna://` backend. The tested HRX Loom 0.3.0 wheel targets glibc 2.39 or newer and requires Python 3.12+. These instructions use Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone --branch v0.3.0 --single-branch https://github.com/wangbinyq/qwen3-embedding-loom-32k.git
cd qwen3-embedding-loom-32k
# If using a source archive, start here from the extracted directory.
printf '%s  %s\n' 3696ef94850873a9c5c498ea1bdbf476c4f2acfc57923752229d709e43d35350 program/embed_gpu.loom \
  405c15f8347f9de4a1087e7389dea8757668016c2d92b17065b388034a4f0fe4 model.json.lock | sha256sum -c -
uv venv --python 3.14 .venv
. .venv/bin/activate
UV_HTTP_TIMEOUT=420 uv pip install --only-binary :all: -r requirements.txt
```

Alternatively, use a new Python virtual environment and `python -m pip install -r requirements.txt`. Use the activated environment for all commands below.

## 2. Prepare one runtime

Choose **one** of the following commands. The output directory must be new. Keep it outside this source tree.

```bash
# Download both pinned files from Qwen on Hugging Face.
python tools/prepare.py ../qwen3-runtime

# Or reuse an existing checkpoint and download just the tokenizer.
python tools/prepare.py ../qwen3-runtime --gguf "$GGUF"

# Or use two local files with no download.
python tools/prepare.py ../qwen3-runtime --gguf "$GGUF" --tokenizer "$TOKENIZER"
```

Set `GGUF` and `TOKENIZER` to the corresponding file paths when using local assets. A local GGUF stays in place and the runtime links to it. Keep that file available. A local tokenizer is copied. Preparation stages the files in a temporary directory and checks the Loom lock before making the runtime available.

| External file | Pinned download | Size in bytes | SHA-256 |
| --- | --- | ---: | --- |
| Q8_0 | [Qwen3-Embedding-0.6B-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/370f27d7550e0def9b39c1f16d3fbaa13aa67728/Qwen3-Embedding-0.6B-Q8_0.gguf) | 639150592 | `06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439` |
| Tokenizer | [tokenizer.json](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/resolve/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/tokenizer.json) | 11423705 | `def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a` |

Verify the assembled directory offline at any time. The check compares the packaged sources with this checkout and verifies both assets and all four Loom programs using [model.json.lock](model.json.lock).

```bash
python tools/prepare.py ../qwen3-runtime --check
```

## 3. Test

The tests start a temporary server on an unused loopback port and stop it when finished. They generate synthetic inputs locally. Use `--device` to select a different visible device if needed.

```bash
python tools/validate.py ../qwen3-runtime
python tools/validate.py ../qwen3-runtime --full
```

The first command tests short sentences, explicit IDs, 64-dimensional prefix normalization, neighboring rows, 16 concurrent-workload requests, 16 bilingual retrieval pairs and invalid requests. `--full` adds 8,192, 16,384, 20,213 and 32,768-token single inputs, full mixed batches and 64 rows of 512 IDs. Add `--golden` for exact comparison with the stored SHA-256 digests of the synthetic reference vectors. Bitwise matches can be sensitive to the GPU, compiler and runtime.

## 4. Serve

Run this in the foreground on a free loopback port. The service provides no built-in authentication. Keep it local.

```bash
loom-serve --model=../qwen3-runtime/serve.json \
  --device=rdna://0 --pool_backing=fixed --workers=4 \
  --listen=127.0.0.1:18080 --heartbeat_ms=0
```

In a second terminal, check `data[0].loom.registration` for `ready` before sending requests. Stop the foreground service with Ctrl+C.

```bash
curl --noproxy '*' -fsS http://127.0.0.1:18080/v1/status
curl --noproxy '*' -fsS http://127.0.0.1:18080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-embedding-0.6b","input":["The library is open on Saturday.","A document about library hours."],"dimensions":1024}'
```

[serve.json](serve.json) selects the short model name. The model card retains the upstream identifier. The API accepts a string, a list of strings, token IDs, or a list of token ID arrays. Text tokenization adds the publisher's EOS (151643). Explicit IDs are used exactly as supplied. For matching text and ID tests, include EOS once at the end of each ID array. Counts in `usage` cover the entire request. Over-limit requests are rejected with HTTP 400.

The server does not prepend instructions to queries. When an instruction is wanted, supply it in the text as described in the [Qwen model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B).

## Changes from the upstream 4K package

The model card and lock cover four complete Loom sources. Loom compiles these files directly. No code generator is needed to assemble or run the package. Both the single-row and packed paths use twelve capacity buckets, causal attention, compensated rotary position calculations and normalized last-token embeddings.

The runtime includes two extra single-row stages for 1–32 and 65–96 tokens. The server reports 30 compiled commands, including 26 embedding stages and four Q8_0 placement commands. At load time, these commands move the scale bytes and integer codes into device layouts for this checkpoint. The GGUF stays read-only.

Version 0.3.0 chooses matrix multiplication tiles by sequence length. For long inputs, it reverses the order of query workgroups while each query still reads its keys in increasing order.

The batch path uses separate query tile origins and aligned K/V storage for each row. In the last layer, the single-row path computes the output tile containing the final token while retaining the full attention context. This package targets gfx1151. See [NOTICE](NOTICE) for the modified files.

## Attribution

Derived from [aegisofpaean's 4K Loom package at 286c7b80](https://huggingface.co/aegisofpaean/Qwen3-Embedding-0.6B-GGUF-loom/tree/286c7b80dd7f98f1069a90b6c5c013eef7802490). See [NOTICE](NOTICE) for upstream revisions and modifications, and [LICENSE](LICENSE) for Apache-2.0. The programs specialize the upstream implementation for gfx1151. Qwen supplies the external model and tokenizer. [HRX Loom](https://pypi.org/project/hrx-loom/0.3.0/) and [Hugging Face Tokenizers](https://pypi.org/project/tokenizers/0.23.3/) are separate runtime dependencies with their own licenses.
