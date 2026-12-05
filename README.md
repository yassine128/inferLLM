Build command: cmake --build build --config Release -j

## GPT-2 Small

`inferllm::GPT2Model` loads the standard GPT-2 Small `config.json` and
`model.safetensors` from a model directory and runs all 12 transformer blocks
on the active CUDA device. The block orchestration and cuBLAS projections are
in `src/core`; CUDA operations such as layer normalization and causal attention
are in `kernels`.

The model files are provided by the `models/gpt2` submodule. If its weight file
is a Git LFS pointer, install Git LFS and run `git lfs pull` from that
submodule's directory before loading the model.

```cpp
#include <inferllm/model/gpt2.hpp>

auto model = inferllm::GPT2Model::load("models/gpt2");
const std::vector<int> inputIds = {15496, 995};
const std::vector<float> logits = model.forward(inputIds);
```

`forward` accepts 1–1024 GPT-2 token IDs and returns the vocabulary logits for
the final input token. The output projection uses GPT-2's tied token embeddings.
For incremental generation, the caller owns a `GPT2KVCache` and passes it into
the cached overload:

```cpp
#include <inferllm/model/gpt2.hpp>
#include <algorithm>
#include <iterator>

auto model = inferllm::GPT2Model::load("models/gpt2");
const std::vector<int> inputIds = {15496, 995};
auto cache = model.create_kv_cache();
auto logits = model.forward(inputIds, cache);  // Prefill the prompt.
const int nextToken = static_cast<int>(std::distance(
    logits.begin(), std::max_element(logits.begin(), logits.end())));
logits = model.forward(std::vector<int>{nextToken}, cache);  // Append only new IDs.
cache.reset();  // Reuse it for a new prompt.
```

The cache keeps per-layer K/V tensors on the GPU (72 MiB for GPT-2 Small) and
belongs to the model that created it. The first call fills it with the prompt;
later calls must pass only newly generated token IDs. The uncached overload
remains available as a reference path.

The CLI generates up to 50 greedy tokens for the supplied prompt:

```powershell
build\Release\inferllm_cli.exe "Once upon a time"
```

## GPT-2 first-token benchmark

Build and run the benchmark with:

```powershell
cmake -S . -B build -DINFERLLM_CUDA_ARCHITECTURES=75
cmake --build build --config Release --target gpt2_ttft_benchmark
.\build\Release\gpt2_ttft_benchmark.exe
```

The benchmark runs one warm-up and five measured repetitions for each prompt.
TTFT includes prompt tokenization, one `forward` pass, selecting the
highest-logit token, and decoding it. Decode latency measures 20 subsequent
tokens after prefill, including `forward` and argmax for each token. Tokenizer,
model, and cache initialization are excluded; model loading is reported
separately. The benchmark checks that cached and uncached greedy token
sequences match.

### KV-cache comparison

Measured on an NVIDIA GeForce GTX 1660 SUPER (6 GB), Release build targeting
SM 7.5, with GPT-2 Small SafeTensors weights. Values are averages of five runs
per prompt; decode latency is per token.

| Input | Prompt tokens | Uncached TTFT | Cached TTFT | Uncached decode | Cached decode | Decode speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hello` | 1 | 2.96 ms | 3.09 ms | 3.93 ms/token | 2.92 ms/token | 1.34x |
| `Once upon a time, in a small village, a curious child discovered a hidden door.` | 18 | 4.53 ms | 4.41 ms | 5.80 ms/token | 2.92 ms/token | 1.98x |
| `In a quiet laboratory, a small team carefully measured the performance of an early language model. They tested several different prompt lengths, recorded each first-token latency, and compared the results to understand how the initial implementation behaved on a single graphics card.` | 49 | 9.39 ms | 9.22 ms | 9.82 ms/token | 3.07 ms/token | 3.20x |
| **Overall average (15 measured runs)** | — | **5.63 ms** | **5.57 ms** | **6.52 ms/token** | **2.97 ms/token** | **2.19x** |

Model loading took 715.52 ms in this run. Each caller-owned cache uses about
72 MiB and was allocated outside the timed regions. As expected, caching barely
changes TTFT because the prompt still needs a full prefill; the measured gain
is in later token decoding, where the uncached path recomputes the full history.