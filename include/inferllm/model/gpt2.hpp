#pragma once

#include <inferllm/kv_cache/gpt2_kv_cache.hpp>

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

    // The returned cache is caller-owned and bound to this model.
    GPT2KVCache create_kv_cache() const;

    std::vector<float> forward(const std::vector<int>& inputIds) const;
    // An empty cache is prefetched; subsequent calls accept only new token IDs.
    std::vector<float> forward(const std::vector<int>& inputIds,
                               GPT2KVCache& cache) const;

private:
    struct Impl;
    explicit GPT2Model(std::unique_ptr<Impl> impl);
    std::vector<float> forward_impl(const std::vector<int>& inputIds,
                                    GPT2KVCache* cache) const;

    std::unique_ptr<Impl> impl_;
};

}  // namespace inferllm
