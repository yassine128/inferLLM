#include <inferllm/common/version.hpp>
#include <inferllm/model/gpt2.hpp>
#include <inferllm/tokenizer/tokenizer.hpp>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kEndOfTextToken = 50256;
constexpr std::size_t kMaxNewTokens = 50;
constexpr std::size_t kContextLength = 1024;

std::string prompt_from_arguments(int argc, char** argv) {
    if (argc == 1) return "Hello World!";

    std::string prompt;
    for (int i = 1; i < argc; ++i) {
        if (!prompt.empty()) prompt += ' ';
        prompt += argv[i];
    }
    return prompt;
}

}  // namespace

int main(int argc, char** argv) {
    std::cout << "inferLLM " << inferllm::version() << '\n';
    try {
        const std::string prompt = prompt_from_arguments(argc, argv);
        auto tokenizer = inferllm::Tokenizer(
            "models/gpt2/vocab.json", "models/gpt2/merges.txt");
        std::vector<int> inputIds = tokenizer.encode(prompt);
        if (inputIds.empty()) {
            throw std::runtime_error("The prompt produced no GPT-2 tokens.");
        }
        if (inputIds.size() >= kContextLength) {
            throw std::runtime_error(
                "The prompt leaves no room for generation in GPT-2's "
                "1024-token context.");
        }

        auto model = inferllm::GPT2Model::load("models/gpt2");
        auto cache = model.create_kv_cache();
        std::vector<float> logits = model.forward(inputIds, cache);
        std::vector<int> generatedIds;
        generatedIds.reserve(kMaxNewTokens);
        for (std::size_t i = 0; i < kMaxNewTokens; ++i) {
            const auto best = std::max_element(logits.begin(), logits.end());
            if (best == logits.end()) {
                throw std::runtime_error("GPT-2 returned no output logits.");
            }

            const int nextToken =
                static_cast<int>(std::distance(logits.begin(), best));
            if (nextToken == kEndOfTextToken) break;

            generatedIds.push_back(nextToken);
            if (i + 1 == kMaxNewTokens ||
                cache.cached_tokens() == kContextLength) {
                break;
            }
            logits = model.forward(std::vector<int>{nextToken}, cache);
        }

        std::cout << prompt << tokenizer.decode(generatedIds) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Inference failed: " << error.what() << '\n';
        return 1;
    }
}