#pragma once

#include <cstddef>
#include <memory>

namespace inferllm {

class GPT2Model;

class GPT2KVCache {
public:
    GPT2KVCache(GPT2KVCache&&) noexcept;
    GPT2KVCache& operator=(GPT2KVCache&&) noexcept;
    ~GPT2KVCache();

    GPT2KVCache(const GPT2KVCache&) = delete;
    GPT2KVCache& operator=(const GPT2KVCache&) = delete;

    std::size_t cached_tokens() const noexcept;
    void reset() noexcept;

private:
    struct Impl;
    explicit GPT2KVCache(std::shared_ptr<const void> modelIdentity);

    float* keys_for_layer(std::size_t layer);
    float* values_for_layer(std::size_t layer);
    bool belongs_to(const std::shared_ptr<const void>& modelIdentity) const noexcept;
    void append(std::size_t tokenCount);

    std::unique_ptr<Impl> impl_;

    friend class GPT2Model;
};

}  // namespace inferllm
