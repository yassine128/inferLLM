#include <inferllm/model/gpt2.hpp>
#include <inferllm/tokenizer/tokenizer.hpp>

#include <algorithm>
#include <chrono>
#include <exception>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kRepetitions = 5;
constexpr int kDecodeTokens = 20;

struct PromptCase {
    const char* name;
    const char* text;
};

struct DecodeRun {
    std::vector<int> generatedIds;
    double milliseconds = 0.0;
};

int argmax(const std::vector<float>& logits) {
    if (logits.empty()) {
        throw std::runtime_error("GPT-2 returned no output logits.");
    }
    return static_cast<int>(
        std::distance(logits.begin(),
                      std::max_element(logits.begin(), logits.end())));
}

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

double measure_ttft(const PromptCase& testCase,
                    const inferllm::Tokenizer& tokenizer,
                    const inferllm::GPT2Model& model,
                    inferllm::GPT2KVCache* cache) {
    if (cache != nullptr) cache->reset();
    const auto start = Clock::now();
    const std::vector<int> inputIds = tokenizer.encode(testCase.text);
    const std::vector<float> logits =
        cache == nullptr ? model.forward(inputIds)
                         : model.forward(inputIds, *cache);
    const int firstToken = argmax(logits);
    static_cast<void>(tokenizer.decode({firstToken}));
    return elapsed_ms(start, Clock::now());
}

DecodeRun measure_uncached_decode(const std::vector<int>& promptIds,
                                  const inferllm::GPT2Model& model) {
    std::vector<int> history = promptIds;
    std::vector<float> logits = model.forward(history);
    int nextToken = argmax(logits);
    history.push_back(nextToken);

    DecodeRun run;
    run.generatedIds.reserve(kDecodeTokens + 1);
    run.generatedIds.push_back(nextToken);
    const auto start = Clock::now();
    for (int step = 0; step < kDecodeTokens; ++step) {
        logits = model.forward(history);
        nextToken = argmax(logits);
        history.push_back(nextToken);
        run.generatedIds.push_back(nextToken);
    }
    run.milliseconds = elapsed_ms(start, Clock::now());
    return run;
}

DecodeRun measure_cached_decode(const std::vector<int>& promptIds,
                                const inferllm::GPT2Model& model,
                                inferllm::GPT2KVCache& cache) {
    cache.reset();
    std::vector<float> logits = model.forward(promptIds, cache);
    int nextToken = argmax(logits);

    DecodeRun run;
    run.generatedIds.reserve(kDecodeTokens + 1);
    run.generatedIds.push_back(nextToken);
    const auto start = Clock::now();
    for (int step = 0; step < kDecodeTokens; ++step) {
        logits = model.forward(std::vector<int>{nextToken}, cache);
        nextToken = argmax(logits);
        run.generatedIds.push_back(nextToken);
    }
    run.milliseconds = elapsed_ms(start, Clock::now());
    return run;
}

}  // namespace

int main() {
    try {
        inferllm::Tokenizer tokenizer("models/gpt2/vocab.json",
                                      "models/gpt2/merges.txt");
        const auto loadStart = Clock::now();
        auto model = inferllm::GPT2Model::load("models/gpt2");
        const double modelLoadMs = elapsed_ms(loadStart, Clock::now());
        auto cache = model.create_kv_cache();

        const std::vector<PromptCase> cases = {
            {"short", "Hello"},
            {"medium",
             "Once upon a time, in a small village, a curious child discovered "
             "a hidden door."},
            {"long",
             "In a quiet laboratory, a small team carefully measured the "
             "performance of an early language model. They tested several "
             "different prompt lengths, recorded each first-token latency, "
             "and compared the results to understand how the initial "
             "implementation behaved on a single graphics card."}};

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Model load: " << modelLoadMs << " ms\n";
        std::cout << "TTFT includes tokenization, one forward pass, argmax, "
                     "and decoding; model load is excluded.\n";
        std::cout << "Decode latency measures the next " << kDecodeTokens
                  << " tokens after prefill; it includes forward and argmax.\n";
        std::cout << "Warm-up: 1 decode run per prompt; measured repetitions: "
                  << kRepetitions << "\n\n";

        double totalUncachedTtftMs = 0.0;
        double totalCachedTtftMs = 0.0;
        double totalUncachedDecodeMs = 0.0;
        double totalCachedDecodeMs = 0.0;
        int totalSamples = 0;

        for (const PromptCase& testCase : cases) {
            const std::vector<int> promptIds = tokenizer.encode(testCase.text);
            if (promptIds.empty() || promptIds.size() + kDecodeTokens + 1 >= 1024) {
                throw std::runtime_error(std::string("Invalid benchmark prompt: ") +
                                         testCase.name);
            }

            const DecodeRun uncachedWarmup =
                measure_uncached_decode(promptIds, model);
            const DecodeRun cachedWarmup =
                measure_cached_decode(promptIds, model, cache);
            if (uncachedWarmup.generatedIds != cachedWarmup.generatedIds) {
                throw std::runtime_error(
                    std::string("Cached and uncached warm-up tokens differ for ") +
                    testCase.name);
            }

            double caseUncachedTtftMs = 0.0;
            double caseCachedTtftMs = 0.0;
            double caseUncachedDecodeMs = 0.0;
            double caseCachedDecodeMs = 0.0;

            for (int repetition = 0; repetition < kRepetitions; ++repetition) {
                caseUncachedTtftMs +=
                    measure_ttft(testCase, tokenizer, model, nullptr);
                caseCachedTtftMs +=
                    measure_ttft(testCase, tokenizer, model, &cache);

                const DecodeRun uncached =
                    measure_uncached_decode(promptIds, model);
                const DecodeRun cached =
                    measure_cached_decode(promptIds, model, cache);
                if (uncached.generatedIds != cached.generatedIds) {
                    throw std::runtime_error(
                        std::string("Cached and uncached tokens differ for ") +
                        testCase.name);
                }

                caseUncachedDecodeMs +=
                    uncached.milliseconds / kDecodeTokens;
                caseCachedDecodeMs += cached.milliseconds / kDecodeTokens;
                ++totalSamples;
            }

            totalUncachedTtftMs += caseUncachedTtftMs;
            totalCachedTtftMs += caseCachedTtftMs;
            totalUncachedDecodeMs += caseUncachedDecodeMs;
            totalCachedDecodeMs += caseCachedDecodeMs;

            std::cout << testCase.name
                      << ": prompt_tokens=" << promptIds.size()
                      << ", uncached_TTFT_ms="
                      << caseUncachedTtftMs / kRepetitions
                      << ", cached_TTFT_ms="
                      << caseCachedTtftMs / kRepetitions
                      << ", uncached_decode_ms/token="
                      << caseUncachedDecodeMs / kRepetitions
                      << ", cached_decode_ms/token="
                      << caseCachedDecodeMs / kRepetitions
                      << ", decode_speedup="
                      << caseUncachedDecodeMs / caseCachedDecodeMs << "x\n";
        }

        const double mean = static_cast<double>(totalSamples);
        const double averageUncachedDecodeMs =
            totalUncachedDecodeMs / mean;
        const double averageCachedDecodeMs = totalCachedDecodeMs / mean;
        std::cout << "\nOverall average TTFT: uncached="
                  << totalUncachedTtftMs / mean
                  << " ms, cached=" << totalCachedTtftMs / mean << " ms\n";
        std::cout << "Overall average decode latency: uncached="
                  << averageUncachedDecodeMs
                  << " ms/token, cached=" << averageCachedDecodeMs
                  << " ms/token, speedup="
                  << averageUncachedDecodeMs / averageCachedDecodeMs << "x\n";
        std::cout << "Samples per mode: " << totalSamples << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
