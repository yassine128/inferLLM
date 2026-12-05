#include <inferllm/model/gpt2.hpp>

#include "core/gpt2_kernels.cuh"

#include <nlohmann/json.hpp>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

using json = nlohmann::json;

namespace inferllm {
namespace {

constexpr int kVocabularySize = 50257;
constexpr int kContextLength = 1024;
constexpr int kHiddenSize = 768;
constexpr int kHeadCount = 12;
constexpr int kLayerCount = 12;
constexpr int kIntermediateSize = 3072;
constexpr float kLayerNormEpsilon = 1.0e-5f;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

void check_cublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) +
                                 " failed with cuBLAS status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

template <typename T>
class BasicDeviceBuffer {
public:
    BasicDeviceBuffer() = default;
    explicit BasicDeviceBuffer(std::size_t count) {
        if (count != 0) {
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&data_),
                                  count * sizeof(T)),
                       "Allocating GPU tensor");
        }
    }
    ~BasicDeviceBuffer() {
        if (data_ != nullptr) cudaFree(data_);
    }

    BasicDeviceBuffer(BasicDeviceBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)) {}
    BasicDeviceBuffer& operator=(BasicDeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (data_ != nullptr) cudaFree(data_);
            data_ = std::exchange(other.data_, nullptr);
        }
        return *this;
    }

    BasicDeviceBuffer(const BasicDeviceBuffer&) = delete;
    BasicDeviceBuffer& operator=(const BasicDeviceBuffer&) = delete;

    T* get() { return data_; }
    const T* get() const { return data_; }

private:
    T* data_ = nullptr;
};

using DeviceBuffer = BasicDeviceBuffer<float>;
using DeviceIntBuffer = BasicDeviceBuffer<int>;

struct TensorInfo {
    std::string dtype;
    std::vector<std::size_t> shape;
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
};

class SafeTensorsReader {
public:
    explicit SafeTensorsReader(const std::filesystem::path& path)
        : path_(path), file_(path, std::ios::binary) {
        if (!file_) {
            throw std::runtime_error("Cannot open model weights: " +
                                     path.string());
        }

        char prefix[32]{};
        file_.read(prefix, sizeof(prefix));
        if (file_.gcount() >= 19 &&
            std::string(prefix, 19) == "version https://git") {
            throw std::runtime_error(
                "Model weights are Git LFS pointer files; fetch the GPT-2 "
                "weights with `git lfs pull` in models/gpt2.");
        }

        file_.clear();
        file_.seekg(0, std::ios::end);
        const std::streamoff fileSize = file_.tellg();
        file_.seekg(0, std::ios::beg);
        if (fileSize < static_cast<std::streamoff>(sizeof(std::uint64_t))) {
            throw std::runtime_error("Invalid SafeTensors file: " +
                                     path.string());
        }

        std::uint64_t headerSize = 0;
        file_.read(reinterpret_cast<char*>(&headerSize), sizeof(headerSize));
        if (!file_ || headerSize > static_cast<std::uint64_t>(fileSize) -
                                       sizeof(std::uint64_t) ||
            headerSize > 100ULL * 1024ULL * 1024ULL) {
            throw std::runtime_error("Invalid SafeTensors header: " +
                                     path.string());
        }

        std::string header(static_cast<std::size_t>(headerSize), '\0');
        file_.read(header.data(), static_cast<std::streamsize>(header.size()));
        if (!file_) {
            throw std::runtime_error("Cannot read SafeTensors header: " +
                                     path.string());
        }
        const json metadata = json::parse(header);
        dataStart_ = sizeof(std::uint64_t) + headerSize;
        dataSize_ = static_cast<std::uint64_t>(fileSize) - dataStart_;

        for (const auto& [name, value] : metadata.items()) {
            if (name == "__metadata__") continue;
            TensorInfo info;
            info.dtype = value.at("dtype").get<std::string>();
            info.shape = value.at("shape").get<std::vector<std::size_t>>();
            const auto offsets =
                value.at("data_offsets").get<std::array<std::uint64_t, 2>>();
            info.begin = offsets[0];
            info.end = offsets[1];
            if (info.begin > info.end || info.end > dataSize_) {
                throw std::runtime_error("Invalid data range for tensor " +
                                         name);
            }
            tensors_.emplace(name, std::move(info));
        }
    }

    std::vector<float> read(const std::string& name,
                            const std::vector<std::size_t>& expectedShape) {
        const auto tensor = tensors_.find(name);
        if (tensor == tensors_.end()) {
            throw std::runtime_error("Missing GPT-2 weight: " + name);
        }
        const TensorInfo& info = tensor->second;
        if (info.shape != expectedShape) {
            throw std::runtime_error("Unexpected shape for GPT-2 weight " +
                                     name);
        }

        std::size_t count = 1;
        for (const std::size_t dimension : info.shape) {
            if (dimension == 0 ||
                count > std::numeric_limits<std::size_t>::max() / dimension) {
                throw std::runtime_error("Invalid tensor shape for " + name);
            }
            count *= dimension;
        }

        const std::size_t elementSize =
            info.dtype == "F32" ? sizeof(float)
                                : (info.dtype == "F16" ? sizeof(std::uint16_t)
                                                       : 0);
        if (elementSize == 0 || info.end - info.begin != count * elementSize) {
            throw std::runtime_error("Unsupported or malformed GPT-2 weight " +
                                     name + " (dtype " + info.dtype + ")");
        }

        std::vector<float> values(count);
        file_.clear();
        file_.seekg(static_cast<std::streamoff>(dataStart_ + info.begin),
                    std::ios::beg);
        if (info.dtype == "F32") {
            file_.read(reinterpret_cast<char*>(values.data()),
                       static_cast<std::streamsize>(count * sizeof(float)));
        } else {
            std::vector<std::uint16_t> halfValues(count);
            file_.read(reinterpret_cast<char*>(halfValues.data()),
                       static_cast<std::streamsize>(count *
                                                    sizeof(std::uint16_t)));
            if (!file_) {
                throw std::runtime_error("Cannot read GPT-2 weight: " + name);
            }
            for (std::size_t i = 0; i < count; ++i) {
                values[i] = half_to_float(halfValues[i]);
            }
        }
        if (!file_) {
            throw std::runtime_error("Cannot read GPT-2 weight: " + name);
        }
        return values;
    }

private:
    static float half_to_float(std::uint16_t half) {
        const std::uint32_t sign =
            static_cast<std::uint32_t>(half & 0x8000U) << 16;
        std::uint32_t exponent = (half >> 10) & 0x1fU;
        std::uint32_t mantissa = half & 0x03ffU;
        std::uint32_t bits = sign;

        if (exponent == 0) {
            if (mantissa != 0) {
                int unbiasedExponent = -14;
                while ((mantissa & 0x0400U) == 0) {
                    mantissa <<= 1;
                    --unbiasedExponent;
                }
                mantissa &= 0x03ffU;
                bits |= static_cast<std::uint32_t>(unbiasedExponent + 127)
                        << 23;
                bits |= mantissa << 13;
            }
        } else if (exponent == 0x1fU) {
            bits |= 0x7f800000U | (mantissa << 13);
        } else {
            bits |= (exponent + (127 - 15)) << 23;
            bits |= mantissa << 13;
        }

        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    std::filesystem::path path_;
    std::ifstream file_;
    std::uint64_t dataStart_ = 0;
    std::uint64_t dataSize_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

DeviceBuffer load_device_tensor(
    SafeTensorsReader& reader, const std::string& name,
    const std::vector<std::size_t>& shape) {
    std::vector<float> hostValues = reader.read(name, shape);
    DeviceBuffer deviceValues(hostValues.size());
    check_cuda(cudaMemcpy(deviceValues.get(), hostValues.data(),
                          hostValues.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               ("Uploading GPT-2 weight " + name).c_str());
    return deviceValues;
}

void validate_config(const std::filesystem::path& configPath) {
    std::ifstream file(configPath);
    if (!file) {
        throw std::runtime_error("Cannot open GPT-2 config: " +
                                 configPath.string());
    }
    const json config = json::parse(file);
    const bool isSmall =
        config.value("model_type", std::string()) == "gpt2" &&
        config.value("vocab_size", 0) == kVocabularySize &&
        config.value("n_positions", 0) == kContextLength &&
        config.value("n_ctx", 0) == kContextLength &&
        config.value("n_embd", 0) == kHiddenSize &&
        config.value("n_head", 0) == kHeadCount &&
        config.value("n_layer", 0) == kLayerCount &&
        std::abs(config.value("layer_norm_epsilon", 0.0f) -
                 kLayerNormEpsilon) < 1.0e-9f;
    if (!isSmall) {
        throw std::runtime_error(
            "The supplied config is not the supported GPT-2 Small config.");
    }
}

}  // namespace

struct GPT2Model::Impl {
    struct Linear {
        DeviceBuffer weight;
        DeviceBuffer bias;
    };

    struct Block {
        DeviceBuffer ln1Weight;
        DeviceBuffer ln1Bias;
        Linear attention;
        Linear attentionProjection;
        DeviceBuffer ln2Weight;
        DeviceBuffer ln2Bias;
        Linear feedForward;
        Linear feedForwardProjection;
    };

    std::shared_ptr<const void> cacheIdentity = std::make_shared<const int>(0);
    cublasHandle_t cublas = nullptr;
    DeviceBuffer tokenEmbeddings;
    DeviceBuffer positionEmbeddings;
    DeviceBuffer finalNormWeight;
    DeviceBuffer finalNormBias;
    std::array<Block, kLayerCount> blocks;

    Impl() { check_cublas(cublasCreate(&cublas), "Creating cuBLAS handle"); }

    ~Impl() {
        if (cublas != nullptr) cublasDestroy(cublas);
    }

    void linear(const float* input, const Linear& layer, float* output,
                int rows, int inputSize, int outputSize) const {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        check_cublas(
            cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, outputSize, rows,
                        inputSize, &alpha, layer.weight.get(), outputSize,
                        input, inputSize, &beta, output, outputSize),
            "Running GPT-2 linear layer");
        detail::add_bias(output, layer.bias.get(), rows, outputSize);
    }
};

GPT2Model::GPT2Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GPT2Model::GPT2Model(GPT2Model&&) noexcept = default;
GPT2Model& GPT2Model::operator=(GPT2Model&&) noexcept = default;
GPT2Model::~GPT2Model() = default;

GPT2KVCache GPT2Model::create_kv_cache() const {
    if (!impl_) throw std::logic_error("GPT2Model has been moved from.");
    return GPT2KVCache(impl_->cacheIdentity);
}

GPT2Model GPT2Model::load(const std::filesystem::path& modelDirectory) {
    validate_config(modelDirectory / "config.json");
    SafeTensorsReader reader(modelDirectory / "model.safetensors");
    auto impl = std::make_unique<Impl>();

    impl->tokenEmbeddings = load_device_tensor(
        reader, "wte.weight", {kVocabularySize, kHiddenSize});
    impl->positionEmbeddings = load_device_tensor(
        reader, "wpe.weight", {kContextLength, kHiddenSize});

    for (int index = 0; index < kLayerCount; ++index) {
        const std::string prefix = "h." + std::to_string(index) + ".";
        Impl::Block& block = impl->blocks[index];
        block.ln1Weight =
            load_device_tensor(reader, prefix + "ln_1.weight", {kHiddenSize});
        block.ln1Bias =
            load_device_tensor(reader, prefix + "ln_1.bias", {kHiddenSize});
        block.attention.weight = load_device_tensor(
            reader, prefix + "attn.c_attn.weight", {kHiddenSize, 3 * kHiddenSize});
        block.attention.bias = load_device_tensor(
            reader, prefix + "attn.c_attn.bias", {3 * kHiddenSize});
        block.attentionProjection.weight = load_device_tensor(
            reader, prefix + "attn.c_proj.weight",
            {kHiddenSize, kHiddenSize});
        block.attentionProjection.bias = load_device_tensor(
            reader, prefix + "attn.c_proj.bias", {kHiddenSize});
        block.ln2Weight =
            load_device_tensor(reader, prefix + "ln_2.weight", {kHiddenSize});
        block.ln2Bias =
            load_device_tensor(reader, prefix + "ln_2.bias", {kHiddenSize});
        block.feedForward.weight = load_device_tensor(
            reader, prefix + "mlp.c_fc.weight",
            {kHiddenSize, kIntermediateSize});
        block.feedForward.bias = load_device_tensor(
            reader, prefix + "mlp.c_fc.bias", {kIntermediateSize});
        block.feedForwardProjection.weight = load_device_tensor(
            reader, prefix + "mlp.c_proj.weight",
            {kIntermediateSize, kHiddenSize});
        block.feedForwardProjection.bias = load_device_tensor(
            reader, prefix + "mlp.c_proj.bias", {kHiddenSize});
    }

    impl->finalNormWeight = load_device_tensor(
        reader, "ln_f.weight", {kHiddenSize});
    impl->finalNormBias = load_device_tensor(
        reader, "ln_f.bias", {kHiddenSize});
    return GPT2Model(std::move(impl));
}

std::vector<float> GPT2Model::forward(const std::vector<int>& inputIds) const {
    return forward_impl(inputIds, nullptr);
}

std::vector<float> GPT2Model::forward(const std::vector<int>& inputIds,
                                      GPT2KVCache& cache) const {
    return forward_impl(inputIds, &cache);
}

std::vector<float> GPT2Model::forward_impl(const std::vector<int>& inputIds,
                                           GPT2KVCache* cache) const {
    if (!impl_) throw std::logic_error("GPT2Model has been moved from.");
    if (cache != nullptr && !cache->belongs_to(impl_->cacheIdentity)) {
        throw std::invalid_argument(
            "GPT-2 KV cache was created by a different model.");
    }
    if (inputIds.empty() || inputIds.size() > kContextLength) {
        throw std::invalid_argument(
            "GPT-2 input must contain between 1 and 1024 token IDs.");
    }
    const int pastLength =
        cache == nullptr ? 0 : static_cast<int>(cache->cached_tokens());
    if (pastLength + static_cast<int>(inputIds.size()) > kContextLength) {
        throw std::invalid_argument(
            "GPT-2 input exceeds the remaining KV cache context.");
    }
    for (const int token : inputIds) {
        if (token < 0 || token >= kVocabularySize) {
            throw std::invalid_argument("GPT-2 input contains an invalid token ID.");
        }
    }

    const int sequenceLength = static_cast<int>(inputIds.size());
    const std::size_t hiddenCount =
        static_cast<std::size_t>(sequenceLength) * kHiddenSize;
    const std::size_t intermediateCount =
        static_cast<std::size_t>(sequenceLength) * kIntermediateSize;
    DeviceIntBuffer deviceIds(inputIds.size());
    DeviceBuffer hidden(hiddenCount);
    DeviceBuffer normalized(hiddenCount);
    DeviceBuffer qkv(hiddenCount * 3);
    DeviceBuffer query(hiddenCount);
    DeviceBuffer key(hiddenCount);
    DeviceBuffer value(hiddenCount);
    DeviceBuffer attention(hiddenCount);
    DeviceBuffer residual(hiddenCount);
    DeviceBuffer feedForward(intermediateCount);
    DeviceBuffer logits(kVocabularySize);

    check_cuda(cudaMemcpy(deviceIds.get(), inputIds.data(),
                          inputIds.size() * sizeof(int),
                          cudaMemcpyHostToDevice),
               "Uploading GPT-2 input IDs");
    detail::add_embeddings(deviceIds.get(), impl_->tokenEmbeddings.get(),
                           impl_->positionEmbeddings.get(), hidden.get(),
                           sequenceLength, kHiddenSize, pastLength);

    for (std::size_t layerIndex = 0; layerIndex < impl_->blocks.size();
         ++layerIndex) {
        const Impl::Block& block = impl_->blocks[layerIndex];
        detail::layer_norm(hidden.get(), block.ln1Weight.get(),
                           block.ln1Bias.get(), normalized.get(),
                           sequenceLength, kHiddenSize, kLayerNormEpsilon);
        impl_->linear(normalized.get(), block.attention, qkv.get(),
                      sequenceLength, kHiddenSize, 3 * kHiddenSize);
        float* layerKeys =
            cache == nullptr ? nullptr : cache->keys_for_layer(layerIndex);
        float* layerValues =
            cache == nullptr ? nullptr : cache->values_for_layer(layerIndex);
        detail::split_qkv(qkv.get(), query.get(), key.get(), value.get(),
                          sequenceLength, kHiddenSize, kHeadCount, layerKeys,
                          layerValues, cache == nullptr ? 0 : kContextLength,
                          pastLength);
        const float* attentionKeys =
            cache == nullptr ? key.get() : layerKeys;
        const float* attentionValues =
            cache == nullptr ? value.get() : layerValues;
        const int keyCapacity =
            cache == nullptr ? sequenceLength : kContextLength;
        detail::causal_attention(
            query.get(), attentionKeys, attentionValues, attention.get(),
            sequenceLength, kHiddenSize, kHeadCount, pastLength, keyCapacity);
        impl_->linear(attention.get(), block.attentionProjection, residual.get(),
                      sequenceLength, kHiddenSize, kHiddenSize);
        detail::add_residual(hidden.get(), residual.get(), hidden.get(),
                             static_cast<int>(hiddenCount));

        detail::layer_norm(hidden.get(), block.ln2Weight.get(),
                           block.ln2Bias.get(), normalized.get(),
                           sequenceLength, kHiddenSize, kLayerNormEpsilon);
        impl_->linear(normalized.get(), block.feedForward, feedForward.get(),
                      sequenceLength, kHiddenSize, kIntermediateSize);
        detail::gelu_new(feedForward.get(),
                         static_cast<int>(intermediateCount));
        impl_->linear(feedForward.get(), block.feedForwardProjection,
                      residual.get(), sequenceLength, kIntermediateSize,
                      kHiddenSize);
        detail::add_residual(hidden.get(), residual.get(), hidden.get(),
                             static_cast<int>(hiddenCount));
    }

    detail::layer_norm(hidden.get(), impl_->finalNormWeight.get(),
                       impl_->finalNormBias.get(), normalized.get(),
                       sequenceLength, kHiddenSize, kLayerNormEpsilon);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const float* finalToken =
        normalized.get() + static_cast<std::size_t>(sequenceLength - 1) *
                               kHiddenSize;
    check_cublas(
        cublasSgemm(impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N, kVocabularySize,
                    1, kHiddenSize, &alpha, impl_->tokenEmbeddings.get(),
                    kHiddenSize, finalToken, kHiddenSize, &beta, logits.get(),
                    kVocabularySize),
        "Computing GPT-2 logits");

    std::vector<float> hostLogits(kVocabularySize);
    check_cuda(cudaMemcpy(hostLogits.data(), logits.get(),
                          hostLogits.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "Downloading GPT-2 logits");
    if (cache != nullptr) cache->append(inputIds.size());
    return hostLogits;
}

}  // namespace inferllm
