#include <inferllm/kv_cache/gpt2_kv_cache.hpp>

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace inferllm {
namespace {

constexpr std::size_t kLayerCount = 12;
constexpr std::size_t kContextLength = 1024;
constexpr std::size_t kHiddenSize = 768;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

}  // namespace

struct GPT2KVCache::Impl {
    explicit Impl(std::shared_ptr<const void> modelIdentity)
        : owner(std::move(modelIdentity)) {
        const std::size_t count = kLayerCount * kContextLength * kHiddenSize;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&keys),
                              count * sizeof(float)),
                   "Allocating GPT-2 key cache");
        try {
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&values),
                                  count * sizeof(float)),
                       "Allocating GPT-2 value cache");
        } catch (...) {
            cudaFree(keys);
            keys = nullptr;
            throw;
        }
    }

    ~Impl() {
        if (keys != nullptr) cudaFree(keys);
        if (values != nullptr) cudaFree(values);
    }

    float* keys = nullptr;
    float* values = nullptr;
    std::weak_ptr<const void> owner;
    std::size_t length = 0;
};

GPT2KVCache::GPT2KVCache(std::shared_ptr<const void> modelIdentity)
    : impl_(std::make_unique<Impl>(modelIdentity)) {}

GPT2KVCache::GPT2KVCache(GPT2KVCache&&) noexcept = default;
GPT2KVCache& GPT2KVCache::operator=(GPT2KVCache&&) noexcept = default;
GPT2KVCache::~GPT2KVCache() = default;

std::size_t GPT2KVCache::cached_tokens() const noexcept {
    return impl_ ? impl_->length : 0;
}

void GPT2KVCache::reset() noexcept {
    if (impl_) impl_->length = 0;
}

float* GPT2KVCache::keys_for_layer(std::size_t layer) {
    if (!impl_ || layer >= kLayerCount) {
        throw std::out_of_range("GPT-2 key cache layer is out of range.");
    }
    return impl_->keys + layer * kContextLength * kHiddenSize;
}

float* GPT2KVCache::values_for_layer(std::size_t layer) {
    if (!impl_ || layer >= kLayerCount) {
        throw std::out_of_range("GPT-2 value cache layer is out of range.");
    }
    return impl_->values + layer * kContextLength * kHiddenSize;
}

bool GPT2KVCache::belongs_to(
    const std::shared_ptr<const void>& modelIdentity) const noexcept {
    return impl_ && !impl_->owner.expired() &&
           impl_->owner.lock() == modelIdentity;
}

void GPT2KVCache::append(std::size_t tokenCount) {
    if (!impl_ || tokenCount > kContextLength - impl_->length) {
        throw std::length_error("GPT-2 KV cache exceeds its 1024-token capacity.");
    }
    impl_->length += tokenCount;
}

}  // namespace inferllm
