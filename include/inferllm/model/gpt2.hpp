#pragma once

#include <filesystem>
#include <memory>
#include <vector>

namespace inferllm {

class GPT2Model {
public:
    static GPT2Model load(const std::filesystem::path& modelDirectory);

    GPT2Model(GPT2Model&&) noexcept;
    GPT2Model& operator=(GPT2Model&&) noexcept;
    ~GPT2Model();

    GPT2Model(const GPT2Model&) = delete;
    GPT2Model& operator=(const GPT2Model&) = delete;

    std::vector<float> forward(const std::vector<int>& inputIds) const;

private:
    struct Impl;
    explicit GPT2Model(std::unique_ptr<Impl> impl);

    std::unique_ptr<Impl> impl_;
};

}  // namespace inferllm
