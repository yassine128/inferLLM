#pragma once

namespace inferllm::detail {

void add_embeddings(const int* inputIds, const float* tokenEmbeddings,
                    const float* positionEmbeddings, float* output,
                    int sequenceLength, int hiddenSize, int positionOffset);
void layer_norm(const float* input, const float* weight, const float* bias,
                float* output, int rows, int columns, float epsilon);
void split_qkv(const float* input, float* query, float* key, float* value,
               int sequenceLength, int hiddenSize, int headCount,
               float* cacheKeys, float* cacheValues, int cacheCapacity,
               int positionOffset);
void causal_attention(const float* query, const float* key, const float* value,
                      float* output, int sequenceLength, int hiddenSize,
                      int headCount, int pastLength, int keyCapacity);
void add_bias(float* output, const float* bias, int rows, int columns);
void gelu_new(float* values, int count);
void add_residual(const float* left, const float* right, float* output,
                  int count);

}  // namespace inferllm::detail
