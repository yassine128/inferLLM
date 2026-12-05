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
constexpr int kEndOfTextToken = 50256;
constexpr int kRepetitions = 5;

struct PromptCase {
    const char* name;
    const char* text;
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

}  // namespace

int main() {
    try {
        inferllm::Tokenizer tokenizer("models/gpt2/vocab.json",
                                      "models/gpt2/merges.txt");
        const auto loadStart = Clock::now();
        auto model = inferllm::GPT2Model::load("models/gpt2");
        const double modelLoadMs = elapsed_ms(loadStart, Clock::now());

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
        std::cout << "Warm-up: 1 per prompt; measured repetitions: "
                  << kRepetitions << "\n\n";

        double totalMs = 0.0;
        int totalSamples = 0;
        for (const PromptCase& testCase : cases) {
            const std::vector<int> warmupIds = tokenizer.encode(testCase.text);
            if (warmupIds.empty() || warmupIds.size() >= 1024) {
                throw std::runtime_error(std::string("Invalid benchmark prompt: ") +
                                         testCase.name);
            }
            static_cast<void>(model.forward(warmupIds));

            double caseTotalMs = 0.0;
            int firstToken = kEndOfTextToken;
            for (int repetition = 0; repetition < kRepetitions; ++repetition) {
                const auto start = Clock::now();
                const std::vector<int> inputIds = tokenizer.encode(testCase.text);
                const std::vector<float> logits = model.forward(inputIds);
                firstToken = argmax(logits);
                static_cast<void>(tokenizer.decode({firstToken}));
                const double sampleMs = elapsed_ms(start, Clock::now());
                caseTotalMs += sampleMs;
                totalMs += sampleMs;
                ++totalSamples;
            }

            std::cout << testCase.name << ": prompt_tokens=" << warmupIds.size()
                      << ", avg_TTFT_ms=" << caseTotalMs / kRepetitions
                      << ", first_token_id=" << firstToken << '\n';
        }

        std::cout << "\nOverall average TTFT: " << totalMs / totalSamples
                  << " ms (" << totalSamples << " measured prompts)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
