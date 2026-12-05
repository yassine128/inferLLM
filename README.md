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
TTFT here includes prompt tokenization, one full `forward` pass, selecting the
highest-logit token, and decoding that token. It excludes tokenizer/model
initialization; model loading is reported separately. This measures the
first-token prefill path, not subsequent token generation.

### Baseline results

Measured on an NVIDIA GeForce GTX 1660 SUPER (6 GB), Release build targeting
SM 7.5, with the GPT-2 Small SafeTensors weights:

| Input | Prompt tokens | Average TTFT |
| --- | ---: | ---: |
| `Hello` | 1 | 3.17 ms |
| `Once upon a time, in a small village, a curious child discovered a hidden door.` | 18 | 4.63 ms |
| `In a quiet laboratory, a small team carefully measured the performance of an early language model. They tested several different prompt lengths, recorded each first-token latency, and compared the results to understand how the initial implementation behaved on a single graphics card.` | 49 | 9.68 ms |
| **Overall average (15 measured runs)** | — | **5.83 ms** |

Model loading took 744.82 ms in this run and is not included in the TTFT
averages. These are machine-specific baseline measurements for the current
unoptimized implementation; it recomputes the full prompt and does not use a
KV cache.