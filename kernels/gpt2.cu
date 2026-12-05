#include "core/gpt2_kernels.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace inferllm::detail {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxContext = 1024;

void check_launch(const char* operation) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(error));
    }
}

__global__ void embeddings_kernel(const int* inputIds,
                                  const float* tokenEmbeddings,
                                  const float* positionEmbeddings,
                                  float* output, int sequenceLength,
                                  int hiddenSize, int positionOffset) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = sequenceLength * hiddenSize;
    if (index >= count) return;

    const int inputPosition = index / hiddenSize;
    const int position = positionOffset + inputPosition;
    const int column = index % hiddenSize;
    const int token = inputIds[inputPosition];
    output[index] = tokenEmbeddings[token * hiddenSize + column] +
                    positionEmbeddings[position * hiddenSize + column];
}

__global__ void layer_norm_kernel(const float* input, const float* weight,
                                  const float* bias, float* output, int columns,
                                  float epsilon) {
    const int row = blockIdx.x;
    const int thread = threadIdx.x;
    __shared__ float reduction[kThreads];

    float sum = 0.0f;
    for (int column = thread; column < columns; column += blockDim.x) {
        sum += input[row * columns + column];
    }
    reduction[thread] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (thread < stride) reduction[thread] += reduction[thread + stride];
        __syncthreads();
    }
    const float mean = reduction[0] / columns;

    float squaredDifference = 0.0f;
    for (int column = thread; column < columns; column += blockDim.x) {
        const float difference = input[row * columns + column] - mean;
        squaredDifference += difference * difference;
    }
    reduction[thread] = squaredDifference;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (thread < stride) reduction[thread] += reduction[thread + stride];
        __syncthreads();
    }
    const float inverseStd = rsqrtf(reduction[0] / columns + epsilon);

    for (int column = thread; column < columns; column += blockDim.x) {
        const int index = row * columns + column;
        output[index] = (input[index] - mean) * inverseStd * weight[column] +
                        bias[column];
    }
}

__global__ void split_qkv_kernel(const float* input, float* query, float* key,
                                 float* value, int sequenceLength,
                                 int hiddenSize, int headSize,
                                 float* cacheKeys, float* cacheValues,
                                 int cacheCapacity, int positionOffset) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = sequenceLength * hiddenSize;
    if (index >= count) return;

    const int position = index / hiddenSize;
    const int column = index % hiddenSize;
    const int source = position * (3 * hiddenSize) + column;
    const int head = column / headSize;
    const int offset = (head * sequenceLength + position) * headSize +
                       (column % headSize);
    query[offset] = input[source];
    key[offset] = input[source + hiddenSize];
    value[offset] = input[source + 2 * hiddenSize];
    if (cacheKeys != nullptr) {
        const int cacheOffset =
            (head * cacheCapacity + positionOffset + position) * headSize +
            (column % headSize);
        cacheKeys[cacheOffset] = input[source + hiddenSize];
        cacheValues[cacheOffset] = input[source + 2 * hiddenSize];
    }
}

__global__ void causal_attention_kernel(const float* query, const float* key,
                                        const float* value, float* output,
                                        int sequenceLength, int hiddenSize,
                                        int headCount, int pastLength,
                                        int keyCapacity) {
    const int head = blockIdx.x;
    const int position = blockIdx.y;
    const int absolutePosition = pastLength + position;
    const int headSize = hiddenSize / headCount;
    const int thread = threadIdx.x;
    const float scale = rsqrtf(static_cast<float>(headSize));
    __shared__ float scores[kMaxContext];
    __shared__ float reduction[kThreads];

    float localMaximum = -1.0e30f;
    for (int attended = thread; attended <= absolutePosition;
         attended += blockDim.x) {
        const int queryOffset =
            (head * sequenceLength + position) * headSize;
        const int keyOffset = (head * keyCapacity + attended) * headSize;
        float score = 0.0f;
        for (int column = 0; column < headSize; ++column) {
            score += query[queryOffset + column] * key[keyOffset + column];
        }
        score *= scale;
        scores[attended] = score;
        localMaximum = fmaxf(localMaximum, score);
    }
    reduction[thread] = localMaximum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (thread < stride) {
            reduction[thread] =
                fmaxf(reduction[thread], reduction[thread + stride]);
        }
        __syncthreads();
    }
    const float maximum = reduction[0];

    float localSum = 0.0f;
    for (int attended = thread; attended <= absolutePosition;
         attended += blockDim.x) {
        scores[attended] = expf(scores[attended] - maximum);
        localSum += scores[attended];
    }
    reduction[thread] = localSum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (thread < stride) reduction[thread] += reduction[thread + stride];
        __syncthreads();
    }
    const float denominator = reduction[0];

    for (int column = thread; column < headSize; column += blockDim.x) {
        float result = 0.0f;
        for (int attended = 0; attended <= absolutePosition; ++attended) {
            const int valueOffset =
                (head * keyCapacity + attended) * headSize + column;
            result += (scores[attended] / denominator) * value[valueOffset];
        }
        output[position * hiddenSize + head * headSize + column] = result;
    }
}

__global__ void add_bias_kernel(float* output, const float* bias, int rows,
                                int columns) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < rows * columns) output[index] += bias[index % columns];
}

__global__ void gelu_new_kernel(float* values, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const float value = values[index];
    const float cubic = 0.044715f * value * value * value;
    values[index] =
        0.5f * value * (1.0f + tanhf(0.7978845608028654f * (value + cubic)));
}

__global__ void add_residual_kernel(const float* left, const float* right,
                                    float* output, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) output[index] = left[index] + right[index];
}

}  // namespace

void add_embeddings(const int* inputIds, const float* tokenEmbeddings,
                    const float* positionEmbeddings, float* output,
                    int sequenceLength, int hiddenSize, int positionOffset) {
    const int count = sequenceLength * hiddenSize;
    embeddings_kernel<<<(count + kThreads - 1) / kThreads, kThreads>>>(
        inputIds, tokenEmbeddings, positionEmbeddings, output, sequenceLength,
        hiddenSize, positionOffset);
    check_launch("GPT-2 embedding kernel");
}

void layer_norm(const float* input, const float* weight, const float* bias,
                float* output, int rows, int columns, float epsilon) {
    layer_norm_kernel<<<rows, kThreads>>>(input, weight, bias, output, columns,
                                          epsilon);
    check_launch("GPT-2 layer normalization kernel");
}

void split_qkv(const float* input, float* query, float* key, float* value,
               int sequenceLength, int hiddenSize, int headCount,
               float* cacheKeys, float* cacheValues, int cacheCapacity,
               int positionOffset) {
    const int count = sequenceLength * hiddenSize;
    split_qkv_kernel<<<(count + kThreads - 1) / kThreads, kThreads>>>(
        input, query, key, value, sequenceLength, hiddenSize,
        hiddenSize / headCount, cacheKeys, cacheValues, cacheCapacity,
        positionOffset);
    check_launch("GPT-2 QKV split kernel");
}

void causal_attention(const float* query, const float* key, const float* value,
                      float* output, int sequenceLength, int hiddenSize,
                      int headCount, int pastLength, int keyCapacity) {
    dim3 grid(static_cast<unsigned int>(headCount),
              static_cast<unsigned int>(sequenceLength));
    causal_attention_kernel<<<grid, kThreads>>>(query, key, value, output,
                                                 sequenceLength, hiddenSize,
                                                 headCount, pastLength,
                                                 keyCapacity);
    check_launch("GPT-2 causal attention kernel");
}

void add_bias(float* output, const float* bias, int rows, int columns) {
    const int count = rows * columns;
    add_bias_kernel<<<(count + kThreads - 1) / kThreads, kThreads>>>(
        output, bias, rows, columns);
    check_launch("GPT-2 linear bias kernel");
}

void gelu_new(float* values, int count) {
    gelu_new_kernel<<<(count + kThreads - 1) / kThreads, kThreads>>>(values,
                                                                    count);
    check_launch("GPT-2 GELU kernel");
}

void add_residual(const float* left, const float* right, float* output,
                  int count) {
    add_residual_kernel<<<(count + kThreads - 1) / kThreads, kThreads>>>(
        left, right, output, count);
    check_launch("GPT-2 residual kernel");
}

}  // namespace inferllm::detail
