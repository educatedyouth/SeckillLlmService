#pragma once
#pragma once
#include <string>
#include <vector>
#include "llama.h"
#include <iostream>

class LlmEngine {
public:
    static LlmEngine& getInstance() {
        static LlmEngine instance;
        return instance;
    }

    bool init(const std::string& modelPath, int n_gpu_layers, int n_ctx, int max_batch);

    // 核心 Batch 推理接口
    std::vector<std::string> inferBatch(const std::vector<std::string>& prompts, int max_gen_len = 64);

    float*inferBatchGetVecs(const std::vector<std::string>& prompts);
    void free();

private:
    LlmEngine() = default;
    ~LlmEngine() { free(); }

    llama_model* model = nullptr;
    llama_context* ctx = nullptr;

    // 用于 Batch 管理的资源
    int n_ctx = 0;
    int n_batch = 0;

    // 辅助：分词
    std::vector<llama_token> tokenize(const std::string& text, bool add_bos);

    // 辅助：简单的 Greedy 采样 (为了性能)
    llama_token sample(llama_context* ctx, int idx, const std::vector<llama_token>& last_tokens);
};