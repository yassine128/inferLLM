#include <inferllm/common/version.hpp>
#include <inferllm/tokenizer/tokenizer.hpp>
#include <iostream>

int main() {
    std::cout << "inferLLM " << inferllm::version() << '\n';
    auto tokenizer = inferllm::Tokenizer("models/gpt2/vocab.json", "models/gpt2/merges.txt");
    auto encoded = tokenizer.encode("Hello World!");
    auto decoded = tokenizer.decode(encoded);
    std::cout << decoded << std::endl;
    return 0;
}