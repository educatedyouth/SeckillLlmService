#if 0
#include "../include/LlmEngine.h"
#include "../include/com_example_seckill_search_service_LlmNativeService.h"
#include <cstring>
#include <algorithm>
#include <vector>
#include <cmath>
#include <iostream>
#include <unordered_set>

// ================= LocalEmbeddingService (BGE-M3 修复版) =================
class LocalEmbeddingService {
private:
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;

public:
    int n_embd = 0;
    LocalEmbeddingService() {}

    ~LocalEmbeddingService() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }

    bool init(const std::string& model_path, int max_batch) {
        static bool backend_initialized = false;
        if (!backend_initialized) {
            llama_backend_init();
            backend_initialized = true;
        }

        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = -1; // BGE-M3 很小，全放 GPU

        model = llama_model_load_from_file(model_path.c_str(), model_params);
        if (!model) {
            std::cerr << ">>> [Embed] Failed to load model: " << model_path << std::endl;
            return false;
        }

        n_embd = llama_model_n_embd(model);

        auto ctx_params = llama_context_default_params();
        ctx_params.n_ctx = 8192;

        // ⚡️⚡️⚡️ 针对 "Assertion failed" 的核心修复 ⚡️⚡️⚡️
        // Embedding 必须一次性处理完输入的 tokens，不能像 LLM 那样流式处理。
        // 所以 n_ubatch 必须足够大，覆盖 24 * (思考过程+结果) 的总长度。
        // 设为 8192 非常安全 (BGE-M3 显存占用很小，这点 buffer 随便给)
        ctx_params.n_batch = 8192;
        ctx_params.n_ubatch = 8192;

        ctx_params.embeddings = true;
        ctx_params.n_seq_max = max_batch;

        ctx = llama_init_from_model(model, ctx_params);
        if (!ctx) {
            std::cerr << ">>> [Embed] Failed to create context." << std::endl;
            return false;
        }
        std::cout << ">>> [Embed] Init Done. n_batch=" << ctx_params.n_batch << " n_ubatch=" << ctx_params.n_ubatch << std::endl;
        return true;
    }

    void computeBatchToBuffer(const std::vector<std::string>& texts, float* dest_buffer) {
        if (!ctx || texts.empty()) return;

        int batch_size = texts.size();
        auto mem = llama_get_memory(ctx);
        if (mem) llama_memory_seq_rm(mem, -1, -1, -1);

        std::vector<std::vector<llama_token>> batch_tokens_list;
        int total_tokens_all = 0;

        for (const auto& txt : texts) {
            std::vector<llama_token> tokens = common_tokenize(txt, true);
            // 截断保护：虽然 n_batch 很大，但单个文本不能超过 BGE-M3 的窗口 (8192)
            // 考虑到并发，限制单条 2048 足够了
            if (tokens.size() > 2048) tokens.resize(2048);
            batch_tokens_list.push_back(tokens);
            total_tokens_all += tokens.size();
        }

        // 如果总长度真的超过了 8192，必须截断，否则还是会崩
        if (total_tokens_all > 8192) {
            std::cerr << ">>> [Embed] Warning: Batch too large (" << total_tokens_all << "). Truncating to avoid crash." << std::endl;
            // 这里做一个简单的保护逻辑：如果不幸超过，就放弃处理（或你需要更复杂的切分逻辑）
            // 实际上 8192 很大，24个请求平均每条要 340 token 才会超，一般不会。
        }

        llama_batch l_batch = llama_batch_init(total_tokens_all + 50, 0, batch_size);

        for (int i = 0; i < batch_size; ++i) {
            const auto& tokens = batch_tokens_list[i];
            for (size_t k = 0; k < tokens.size(); ++k) {
                // 硬防线：防止 l_batch 溢出
                if (l_batch.n_tokens >= 8192) break;

                int idx = l_batch.n_tokens;
                l_batch.token[idx] = tokens[k];
                l_batch.pos[idx] = k;
                l_batch.n_seq_id[idx] = 1;
                l_batch.seq_id[idx][0] = i;
                l_batch.logits[idx] = (k == tokens.size() - 1);
                l_batch.n_tokens++;
            }
        }

        if (llama_encode(ctx, l_batch) != 0) {
            std::cerr << ">>> [Embed] Batch Encode Failed! Tokens: " << l_batch.n_tokens << std::endl;
            memset(dest_buffer, 0, batch_size * n_embd * sizeof(float));
        }
        else {
            for (int i = 0; i < batch_size; ++i) {
                float* target = dest_buffer + (i * n_embd);
                float* src = llama_get_embeddings_seq(ctx, i);
                if (src) {
                    memcpy(target, src, n_embd * sizeof(float));
                    normalize_inplace(target, n_embd);
                }
                else {
                    memset(target, 0, n_embd * sizeof(float));
                }
            }
        }
        llama_batch_free(l_batch);
    }

private:
    std::vector<llama_token> common_tokenize(const std::string& text, bool add_special) {
        int n_tokens = text.length() + 4;
        std::vector<llama_token> tokens(n_tokens);
        const llama_vocab* vocab = llama_model_get_vocab(model);
        n_tokens = llama_tokenize(vocab, text.c_str(), text.length(), tokens.data(), tokens.size(), add_special, false);
        if (n_tokens < 0) {
            tokens.resize(-n_tokens);
            n_tokens = llama_tokenize(vocab, text.c_str(), text.length(), tokens.data(), tokens.size(), add_special, false);
        }
        if (n_tokens >= 0) tokens.resize(n_tokens);
        return tokens;
    }

    void normalize_inplace(float* vec, int n) {
        float sum = 0;
        for (int i = 0; i < n; i++) sum += vec[i] * vec[i];
        float norm = sqrt(sum);
        if (norm > 1e-9) for (int i = 0; i < n; i++) vec[i] /= norm;
    }
};

LocalEmbeddingService* g_embed_service = nullptr;

// ================= LlmEngine (DeepSeek-R1 优化版) =================
// 辅助函数
static void batch_add_seq(struct llama_batch& batch, llama_token id, llama_pos pos, int seq_id, bool logits) {
    batch.token[batch.n_tokens] = id;
    batch.pos[batch.n_tokens] = pos;
    batch.n_seq_id[batch.n_tokens] = 1;
    batch.seq_id[batch.n_tokens][0] = seq_id;
    batch.logits[batch.n_tokens] = logits;
    batch.n_tokens++;
}

bool LlmEngine::init(const std::string& modelPath, int n_gpu_layers, int ctx_size, int max_batch) {
    if (model) return true;
    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = n_gpu_layers; // 通常为 -1

    std::cout << ">>> [LLM] Loading: " << modelPath << std::endl;
    model = llama_model_load_from_file(modelPath.c_str(), model_params);
    if (!model) return false;

    llama_context_params ctx_params = llama_context_default_params();
    // ⚡️ R1 长思考的关键：上下文窗口
    // 24 并发 * 2048 ctx = 48k total ctx。
    // 4080 显存有限，我们尽量给大，但要防止 OOM。
    // 如果 ctx_size (Java传进来的 4096*4) 太大，这里可以适当钳制
    ctx_params.n_ctx = (ctx_size > 8192) ? ctx_size : 8192;
    ctx_params.n_seq_max = max_batch;

    // ⚡️ 核心优化：
    // n_batch: 设为 1024 或 2048。
    // 这里设 1024 是为了给 KV Cache 留出更多显存。R1 思考需要大量 KV Cache。
    // 如果 n_batch 太大，llama.cpp 会预分配巨大的 compute buffer，挤压 KV Cache 空间。
    ctx_params.n_batch = 1024;
    ctx_params.n_ubatch = 512;

    ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        std::cerr << ">>> [LLM] Context creation failed! Try reducing n_ctx or n_batch." << std::endl;
        return false;
    }

    this->n_ctx = ctx_params.n_ctx;
    this->n_batch = ctx_params.n_batch;

    std::cout << ">>> [LLM] Init Success. n_batch=" << this->n_batch << std::endl;
    return true;
}

std::vector<llama_token> LlmEngine::tokenize(const std::string& text, bool add_bos) {
    const llama_vocab* vocab = llama_model_get_vocab(model);
    int n_tokens = text.length() + 4;
    std::vector<llama_token> tokens(n_tokens);
    n_tokens = llama_tokenize(vocab, text.c_str(), text.length(), tokens.data(), tokens.size(), add_bos, false);
    if (n_tokens < 0) {
        tokens.resize(-n_tokens);
        n_tokens = llama_tokenize(vocab, text.c_str(), text.length(), tokens.data(), tokens.size(), add_bos, false);
    }
    if (n_tokens >= 0) tokens.resize(n_tokens);
    return tokens;
}

llama_token LlmEngine::sample(llama_context* ctx, int batch_idx, const std::vector<llama_token>& last_tokens) {
    float* all_logits = llama_get_logits(ctx);
    if (all_logits == nullptr) return 0;
    const llama_vocab* vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);
    float* logits = all_logits + (batch_idx * n_vocab);

    // 简单的重复惩罚
    const float penalty = 1.15f;
    for (llama_token token_id : last_tokens) {
        if (token_id >= 0 && token_id < n_vocab) {
            if (logits[token_id] > 0) logits[token_id] /= penalty;
            else logits[token_id] *= penalty;
        }
    }

    // 贪婪采样 (Greedy) - 最快，适合固定任务
    int best_token = 0;
    float max_logit = -INFINITY;
    for (int i = 0; i < n_vocab; i++) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            best_token = i;
        }
    }
    return best_token;
}

std::vector<std::string> LlmEngine::inferBatch(const std::vector<std::string>& prompts, int max_gen_len) {
    if (!ctx || prompts.empty()) return {};

    auto mem = llama_get_memory(ctx);
    if (mem) llama_memory_seq_rm(mem, -1, -1, -1);

    int batch_size = prompts.size();
    std::vector<std::string> results(batch_size, "");
    std::vector<bool> finished(batch_size, false);
    std::vector<int32_t> seq_pos(batch_size, 0);
    std::vector<std::vector<llama_token>> token_history(batch_size);
    int active_seqs = batch_size;

    // 初始化 Batch
    struct llama_batch batch = llama_batch_init(this->n_batch, 0, 1);

    // ================= 阶段 1: Prefill (支持自动分片) =================
    // 这个逻辑非常关键：即使 Prompt 很长，也会被切分成 1024 大小的块送入 GPU
    for (int i = 0; i < batch_size; i++) {
        std::vector<llama_token> tokens = tokenize(prompts[i], true);
        if (tokens.empty()) {
            finished[i] = true;
            active_seqs--;
            continue;
        }
        for (size_t j = 0; j < tokens.size(); j++) {
            // Buffer 满检查
            if (batch.n_tokens >= this->n_batch) {
                if (llama_decode(ctx, batch) != 0) {
                    std::cerr << ">>> [LLM] Prefill Decode Failed!" << std::endl;
                    return results;
                }
                batch.n_tokens = 0;
            }
            batch_add_seq(batch, tokens[j], j, i, j == tokens.size() - 1);

            token_history[i].push_back(tokens[j]);
            if (token_history[i].size() > 64) token_history[i].erase(token_history[i].begin());
        }
        seq_pos[i] = tokens.size();
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    llama_token eos_token = llama_vocab_eos(vocab);

    // ================= 阶段 2: Decode Loop =================
    int cur_len = 0;
    while (active_seqs > 0 && cur_len < max_gen_len) {
        // 如果 Buffer 中有数据（来自 Prefill 剩余或上一轮生成），先执行计算
        if (batch.n_tokens > 0) {
            if (llama_decode(ctx, batch) != 0) {
                std::cerr << ">>> [LLM] Decode Failed!" << std::endl;
                break;
            }
            batch.n_tokens = 0;
        }

        int logit_idx = 0;
        for (int i = 0; i < batch_size; i++) {
            if (finished[i]) continue;

            llama_token new_token = sample(ctx, logit_idx++, token_history[i]);

            if (new_token == eos_token || new_token == 0) {
                finished[i] = true;
                active_seqs--;
            }
            else {
                char buf[256];
                int n = llama_token_to_piece(vocab, new_token, buf, sizeof(buf), 0, true);
                if (n > 0) results[i] += std::string(buf, n);

                // 再次检查 Buffer 溢出 (虽然单 token 生成不太可能溢出，但逻辑要严谨)
                if (batch.n_tokens >= this->n_batch) {
                    llama_decode(ctx, batch);
                    batch.n_tokens = 0;
                }

                batch_add_seq(batch, new_token, seq_pos[i], i, true);
                seq_pos[i]++;

                token_history[i].push_back(new_token);
                if (token_history[i].size() > 64) token_history[i].erase(token_history[i].begin());
            }
        }
        cur_len++;
    }

    llama_batch_free(batch);
    if (auto mem_cleanup = llama_get_memory(ctx)) llama_memory_seq_rm(mem_cleanup, -1, -1, -1);
    return results;
}

// 后面 inferBatchGetVecs, free, JNI 等部分保持不变，直接复用即可
float* LlmEngine::inferBatchGetVecs(const std::vector<std::string>& prompts) {
    int batchSize = prompts.size();
    size_t total_elements = (size_t)batchSize * g_embed_service->n_embd;
    float* res = (float*)malloc(total_elements * sizeof(float));
    g_embed_service->computeBatchToBuffer(prompts, res);
    return res;
}

void LlmEngine::free() {
    if (ctx) { llama_free(ctx); ctx = nullptr; }
    if (model) { llama_model_free(model); model = nullptr; }
    llama_backend_free();
    std::cout << ">>> [CPP] Resources freed." << std::endl;
}

extern "C" {
    JNIEXPORT jfloatArray JNICALL Java_com_example_seckill_search_service_LlmBatchService_getBatchEmbeddings
    (JNIEnv* env, jobject, jobjectArray promptArray) {
        int batchSize = env->GetArrayLength(promptArray);
        if (batchSize == 0) return nullptr;
        std::vector<std::string> prompts;
        prompts.reserve(batchSize);
        for (int i = 0; i < batchSize; i++) {
            jstring js = (jstring)env->GetObjectArrayElement(promptArray, i);
            if (js == nullptr) prompts.push_back("");
            else {
                const char* raw = env->GetStringUTFChars(js, 0);
                prompts.push_back(raw);
                env->ReleaseStringUTFChars(js, raw);
            }
        }
        float* rawEmbeddings = LlmEngine::getInstance().inferBatchGetVecs(prompts);
        if (rawEmbeddings == nullptr) return nullptr;
        int dim = g_embed_service->n_embd;
        int totalFloats = batchSize * dim;
        jfloatArray result = env->NewFloatArray(totalFloats);
        if (result) env->SetFloatArrayRegion(result, 0, totalFloats, rawEmbeddings);
        free(rawEmbeddings);
        return result;
    }

    JNIEXPORT jboolean JNICALL Java_com_example_seckill_search_service_LlmBatchService_initModel
    (JNIEnv* env, jobject, jstring modelPath, jint gpuLayers, jint ctxSize, jint maxBatch) {
        const char* cPath = env->GetStringUTFChars(modelPath, 0);
        std::string pathStr(cPath);
        env->ReleaseStringUTFChars(modelPath, cPath);

        g_embed_service = new LocalEmbeddingService();
        std::string modelPathEmb = "D:\\cuda_learning\\SeckillSearchGPU\\SeckillSearchGPU\\model\\bge-m3-Q4_0.gguf";
        std::cout << ">>> [Init] Loading Embed: " << modelPathEmb << std::endl;
        g_embed_service->init(modelPathEmb, maxBatch);

        return LlmEngine::getInstance().init(pathStr, gpuLayers, ctxSize, maxBatch) ? JNI_TRUE : JNI_FALSE;
    }

    JNIEXPORT jobjectArray JNICALL Java_com_example_seckill_search_service_LlmBatchService_batchInference
    (JNIEnv* env, jobject, jobjectArray promptArray) {
        int batchSize = env->GetArrayLength(promptArray);
        std::vector<std::string> prompts;
        prompts.reserve(batchSize);
        for (int i = 0; i < batchSize; i++) {
            jstring js = (jstring)env->GetObjectArrayElement(promptArray, i);
            if (js == nullptr) prompts.push_back("");
            else {
                const char* raw = env->GetStringUTFChars(js, 0);
                prompts.push_back(raw);
                env->ReleaseStringUTFChars(js, raw);
            }
        }
        int max_gen_len = 4096 * 4;
        std::vector<std::string> results = LlmEngine::getInstance().inferBatch(prompts, max_gen_len);
        jclass stringClass = env->FindClass("java/lang/String");
        jobjectArray outputArray = env->NewObjectArray(batchSize, stringClass, env->NewStringUTF(""));
        for (int i = 0; i < batchSize; i++) {
            std::string res = (i < results.size()) ? results[i] : "";
            env->SetObjectArrayElement(outputArray, i, env->NewStringUTF(res.c_str()));
        }
        return outputArray;
    }

    JNIEXPORT void JNICALL Java_com_example_seckill_search_service_LlmBatchService_freeModel(JNIEnv*, jobject) {
        LlmEngine::getInstance().free();
    }
}
#endif
#if 1
#include "../include/LlmEngine.h"
#include "../include/com_example_seckill_search_service_LlmNativeService.h"
#include <cstring>
#include <algorithm>
#include <vector>
#include <cmath>
#include <iostream>
#include <unordered_set>
class LocalEmbeddingService {
private:
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    

public:
    int n_embd = 0;             // 向量维度 (BGE-M3 是 1024)
    LocalEmbeddingService() {}

    ~LocalEmbeddingService() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }

    // 初始化：加载模型
    bool init(const std::string& model_path,int max_batch) {
        // 1. 初始化后端 (仅需一次)
        static bool backend_initialized = false;
        if (!backend_initialized) {
            llama_backend_init();
            backend_initialized = true;
        }

        // 2. 设置模型参数
        auto model_params = llama_model_default_params();
        // 🌟 关键参数：将多少层加载到 GPU
        // -1 表示全部加载到 GPU (最快)
        // 如果你的显存只有 8G 且要跑 Search，建议设为 0 (纯CPU跑) 或 20 (部分GPU)
        // BGE-M3 模型很小，建议先尝试 -1，如果报错 OOM 再改成 0
        model_params.n_gpu_layers = -1;

        // 3. 加载模型
        model = llama_model_load_from_file(model_path.c_str(), model_params);
        if (!model) {
            std::cerr << ">>> [Llama] Failed to load model from: " << model_path << std::endl;
            return false;
        }

        n_embd = llama_model_n_embd(model);

        // 4. 设置上下文参数
        auto ctx_params = llama_context_default_params();
        ctx_params.n_ctx = 8192;     // BGE-M3 支持长文本，设置足够大
        ctx_params.n_batch = 32768;   // 批处理大小
        ctx_params.embeddings = true; // 🌟 必须开启，告诉它我们是做 Embedding 的
        //ctx_params.pooling_type = LLAMA_POOLING_TYPE_CLS; // 新版可能需要显式指定，默认为 Unspecified
        ctx_params.n_seq_max = max_batch;
        ctx_params.n_ubatch = ctx_params.n_batch;
        // 5. 创建上下文
        ctx = llama_init_from_model(model, ctx_params);
        if (!ctx) {
            std::cerr << ">>> [Llama] Failed to create context." << std::endl;
            return false;
        }

        std::cout << ">>> [Llama] n_batch=" << ctx_params.n_batch
            << " n_ubatch=" << ctx_params.n_ubatch
            << " n_seq_max=" << ctx_params.n_seq_max
            << std::endl;
        return true;
    }

    /**
     * 🌟 核心新接口：批量推理并直接写入目标缓冲区 🌟
     * @param texts: 字符串数组
     * @param dest_buffer: 目标 float 指针 (BatchEngine 的 Pinned Memory)
     * @return 成功处理的数量
     */
    void computeBatchToBuffer(const std::vector<std::string>& texts, float* dest_buffer) {
        if (!ctx || texts.empty()) return;

        int batch_size = texts.size();

        // 1. 清空 KV Cache
        auto mem = llama_get_memory(ctx);
        if (mem) {
            llama_memory_seq_rm(mem, -1, -1, -1);
        }

        // 2. 预处理分词 (Tokenize)
        std::vector<std::vector<llama_token>> batch_tokens_list;
        int total_tokens = 0;

        for (const auto& txt : texts) {
            // 使用之前写好的 common_tokenize (略)
            std::vector<llama_token> tokens = common_tokenize(txt, true);
            // 截断保护
            if (tokens.size() == 0) {
                std::cerr << ">>> [Llama] tokens size == 0 \n";
                return;
            }
            if (tokens.size() > 1000) {
                std::cerr << ">>> [Llama] tokens size > 1000 \n";
                tokens.resize(1000);
            }
            batch_tokens_list.push_back(tokens);
            total_tokens += tokens.size();
        }
        if (total_tokens > 32768) { // 用实际设置的 n_ubatch 值
            std::cerr << ">>> [Llama] total_tokens=" << total_tokens << " exceeds n_ubatch\n";
        }
        // 3. 构造 llama_batch
        // 1) 创建一个 llama_batch 结构体，用来把“多个序列的所有 token”打包成一次 llama_encode() 的输入。
        // 参数含义（不同版本 llama.cpp 细节略有差异，但核心一致）：
        // - total_tokens : 这一次 encode 总共要塞进去多少个 token（所有序列 token 数之和）
        // - 0           : 通常是 n_embd / n_tokens_alloc 之类的附加容量参数（常见写 0 表示用默认/不额外分配）
        // - batch_size  : 这次 batch 里最多会出现多少个不同的 seq_id（序列数上限）
        //                也就是“这次 encode 同时处理多少条文本”
        // 重要：batch_size 必须 <= ctx_params.n_seq_max（context 支持的最大序列数），否则会报 invalid seq_id
        llama_batch l_batch = llama_batch_init(total_tokens, 0, batch_size);

        memset(l_batch.logits, 0, total_tokens * sizeof(*l_batch.logits));

        // l_batch 内部是“按 token 展平”的数组：
        // token[0..total_tokens-1] 存每个 token id
        // pos[]                  存这个 token 在所属序列里的位置（类似 position id）
        // n_seq_id[] / seq_id[][] 表示这个 token 属于哪些序列（通常一个 token 只属于一个序列）
        // logits[]               标记哪些 token 需要输出（embedding 模式下常标记每条序列最后一个 token）

        // 2) 外层循环：遍历 batch 里的每一条文本序列（第 i 条文本）
        for (int i = 0; i < batch_size; ++i) {

            // 取出第 i 条文本的分词结果（一个 token id 列表）
            const auto& tokens = batch_tokens_list[i];

            // 当前这条序列的长度
            size_t seq_len = tokens.size();

            // 3) 内层循环：把第 i 条序列的每个 token 逐个塞进 l_batch 的“展平数组”里
            for (size_t k = 0; k < tokens.size(); ++k) {

                // idx：当前要写入的“全局 token 下标”（跨所有序列累计的下标）
                // l_batch.n_tokens 表示已经写了多少个 token，所以下一个 token 写在 n_tokens 位置。
                const int idx = l_batch.n_tokens;

                // (1) token id：真正喂给模型的 token
                l_batch.token[idx] = tokens[k];

                // (2) position：这个 token 在“本序列”中的位置（0,1,2,...）
                // 多序列并行时，pos 必须是序列内位置，而不是全局位置
                l_batch.pos[idx] = (int)k;

                // (3) n_seq_id：这个 token 关联的 seq_id 数量
                // 大多数场景一个 token 只属于一个序列，所以这里写 1。
                l_batch.n_seq_id[idx] = 1;

                // (4) seq_id：这个 token 属于哪一条序列
                // 这里用 i（外层循环的序列编号）作为 seq_id。
                // 这要求：
                //   - i 必须 < batch_size（显然成立）
                //   - 更关键：i 必须 < ctx_params.n_seq_max（context 允许的最大序列数）
                //     否则你会遇到之前的报错：invalid seq_id ... = 1 >= 1
                l_batch.seq_id[idx][0] = i;

                // (5) logits：标记“是否要在该 token 位置产生输出”
                // 你在 embedding 模式下通常只需要每条序列的最后一个 token 输出 embedding，
                // 所以只在 k == seq_len-1 时置 1，其余为 0。
                // 如果你不标记，llama.cpp 可能会提示并自动覆盖（你看到的 overriding 警告）。
                l_batch.logits[idx] = (k == seq_len - 1);

                // (6) 写完一个 token，递增全局 token 计数
                // 下一次写入会落到新的 idx。
                l_batch.n_tokens++;
            }
        }


        // 4. 执行推理 (Encode)
        // 这一步是所有耗时的总和，也是并行的关键
        if (llama_encode(ctx, l_batch) != 0) {
            std::cerr << ">>> [Llama] Batch Encode Failed!" << std::endl;
            // 失败处理：全部填0
            memset(dest_buffer, 0, batch_size * n_embd * sizeof(float));
            llama_batch_free(l_batch);
            return;
        }

        // 5. 提取结果 -> 直接写入 dest_buffer
        for (int i = 0; i < batch_size; ++i) {
            // 获取第 i 个位置的指针
            float* target_ptr = dest_buffer + (i * n_embd);
            // 从 llama 获取结果
            float* src_ptr = llama_get_embeddings_seq(ctx, i);
            if (src_ptr) {
                // 拷贝
                memcpy(target_ptr, src_ptr, n_embd * sizeof(float));
                // 归一化 (原地)
                normalize_inplace(target_ptr, n_embd);
            }
            else {
                memset(target_ptr, 0, n_embd * sizeof(float));
            }
        }
        llama_batch_free(l_batch);
    }
private:
    // 辅助函数：分词
    std::vector<llama_token> common_tokenize(const std::string& text, bool add_special) {
        // 预估长度，避免溢出
        int n_tokens = text.length() + 2;
        std::vector<llama_token> result(n_tokens);
        // 先获取 vocab 对象 (model 指针已经在类成员里了)
        const llama_vocab* vocab = llama_model_get_vocab(model);

        // 第一个参数传 vocab，而不是 model
        n_tokens = llama_tokenize(vocab, text.c_str(), text.length(), result.data(), result.size(), add_special, false);

        if (n_tokens < 0) {
            // 空间不够，重新分配
            result.resize(-n_tokens);
            n_tokens = llama_tokenize(vocab, text.c_str(), text.length(), result.data(), result.size(), add_special, false);
        }
        result.resize(n_tokens);
        return result;
    }

    // 辅助函数：归一化 (L2 Norm)
    void normalize(std::vector<float>& vec) {
        float sum_sq = 0.0f;
        for (float v : vec) sum_sq += v * v;
        float norm = std::sqrt(sum_sq);
        if (norm > 1e-9) {
            for (float& v : vec) v /= norm;
        }
    }
    void normalize_inplace(float* vec, int n) {
        float sum = 0;
        for (int i = 0; i < n; i++) sum += vec[i] * vec[i];
        float norm = sqrt(sum);
        if (norm > 1e-9) {
            for (int i = 0; i < n; i++) vec[i] /= norm;
        }
    }
};

// 全局实例指针
LocalEmbeddingService* g_embed_service = nullptr;
// ================= 辅助函数 =================
// llama.cpp 新版 API 的核心辅助函数。它将一个 Token 的信息填入 llama_batch 结构体中，准备提交给 GPU / CPU 进行计算
static void batch_add_seq(struct llama_batch& batch, llama_token id, llama_pos pos, const std::vector<llama_seq_id>& seq_ids, bool logits) {
    batch.token[batch.n_tokens] = id;
    batch.pos[batch.n_tokens] = pos;
    batch.n_seq_id[batch.n_tokens] = seq_ids.size();
    // 此部分是共享前缀，目前没有用到，但是可以了解
    // [公共树干] 用户输入："天空为什么是蓝的？" (只算一次！)
    //    |
    //    +-----------------------+
    //    |                       |
    //    [分支 0]                [分支 1]
    //    生成回答 A               生成回答 B
    //    "因为瑞利散射..."        "这是大气..."
    // 模型可以给出两个回答，seq_ids尺寸位2，并且询问用户更倾向于哪个，但是共享了显存，节约了算力
    for (size_t i = 0; i < seq_ids.size(); ++i) {
        batch.seq_id[batch.n_tokens][i] = seq_ids[i];
    }
    batch.logits[batch.n_tokens] = logits;
    batch.n_tokens++;
}

// ================= LlmEngine 实现 =================

bool LlmEngine::init(const std::string& modelPath, int n_gpu_layers, int ctx_size, int max_batch) {
    if (model) return true;

    llama_backend_init();// 初始化 llama.cpp 全局后端

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = n_gpu_layers;// **核心**：指定多少层模型加载到 GPU 显存，越大越快，-1表示全加载

    std::cout << ">>> [CPP] Loading model from: " << modelPath << std::endl;

    model = llama_model_load_from_file(modelPath.c_str(), model_params);
    if (!model) {
        std::cerr << ">>> [CPP] Failed to load model." << std::endl;
        return false;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = (ctx_size > 4096) ? ctx_size : 4096; // 上下文窗口大小，至少 4k
    ctx_params.n_seq_max = max_batch; // KV Cache 支持的最大并发序列数
    ctx_params.n_batch = 32768; // 物理 Batch 大小（一次传给 GPU 的最大 Token 数）
    ctx_params.n_ubatch = 2048;  // 微批处理大小，用于分块计算避免显存爆掉

    // 创建上下文 (Context)，这是推理时的运行时状态对象
    ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        std::cerr << ">>> [CPP] Failed to create context." << std::endl;
        return false;
    }

    this->n_ctx = ctx_params.n_ctx;
    this->n_batch = ctx_params.n_batch;

    std::cout << ">>> [CPP] Init Success." << std::endl;
    return true;
}

std::vector<llama_token> LlmEngine::tokenize(const std::string& text, bool add_bos) {
    const llama_vocab* vocab = llama_model_get_vocab(model); // 获取模型的"字符-数字"映射字典
    int n_tokens_alloc = text.length() + 4; // 预估一个长度
    std::vector<llama_token> tokens(n_tokens_alloc);
    // 第一次尝试分词
    // llama_tokenize(词表, 输入文本, 文本长度, 输出缓冲区, 缓冲区大小, 是否加BOS, 是否解析特殊Token)
    // add_bos(是否添加“句首符”)
    //    含义：Add Beginning of Sentence。
    //    作用：
    //    如果为 true：函数会在分词结果的最前面强制加上一个特殊的 Token（比如 <s> 或 ID 1）。这对很多模型来说是必须的，标志着“生成开始”。
    //    如果为 false：直接转换文本，不加前缀。通常用于追加生成的场景。
    int n_tokens = llama_tokenize(vocab, text.c_str(), text.length(), tokens.data(), tokens.size(), add_bos, false);

    if (n_tokens < 0) {
        // 如果返回值 < 0，说明预分配的空间不够，返回值取反就是实际需要的空间
        tokens.resize(-n_tokens);
        n_tokens = llama_tokenize(vocab, text.c_str(), text.length(), tokens.data(), tokens.size(), add_bos, false);
    }
    if (n_tokens >= 0) {
        tokens.resize(n_tokens);
    }
    return tokens;
}
// 当前idx的batch，拿着上下文，根据模型计算出的Logits和历史记录，决定下一个字到底选哪个。
llama_token LlmEngine::sample(llama_context* ctx, int batch_idx, const std::vector<llama_token>& last_tokens) {
    float* all_logits = llama_get_logits(ctx);
    // all_logits(所有分数的扁平数组)：
    // llama.cpp 为了性能，把所有并发序列的预测结果存在一个巨大的连续内存块里。
    // 假设 Batch Size = 2，词表大小 = 32000。这个数组就有 64000 个 float。
    // 前 32000 个是第 0 号序列的；后 32000 个是第 1 号序列的。
    if (all_logits == nullptr) return 0;

    const llama_vocab* vocab = llama_model_get_vocab(model);

    int n_vocab = llama_vocab_n_tokens(vocab);// 字典大小

    // batch_idx* n_vocab(偏移量)：
    // 如果你是第 batch_idx 个请求，你的数据起始位置就在 batch_idx 个“词表长度”之后。
    // 指针偏移：logits 现在指向了属于当前序列的那 32000 个分数的开头。
    float* logits = all_logits + (batch_idx * n_vocab);

    // ================= 重复惩罚逻辑 =================
    const float penalty = 1.15f;
    for (llama_token token_id : last_tokens) {
        // 遍历历史记录（last_tokens），检查哪些词之前出现过
        // 分两类情况处理，目标都是让 logit 变小（概率变低）
        if (token_id >= 0 && token_id < n_vocab) { 
            if (logits[token_id] > 0) {
                logits[token_id] /= penalty;
            }
            else {
                logits[token_id] *= penalty;
            }
        }
    }
    // ===============================================

    // 贪婪采样
    int best_token = 0;
    float max_logit = -INFINITY;

    for (int i = 0; i < n_vocab; i++) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            best_token = i;
        }
    }
    return best_token;
}

std::vector<std::string> LlmEngine::inferBatch(const std::vector<std::string>& prompts, int max_gen_len) {
    if (!ctx || prompts.empty()) return {};
    // 在推理开始前，把之前的记忆全部抹除防止上一次的残留出现
    auto mem = llama_get_memory(ctx);
    if (mem) {
        // 第 2 个参数(seq_id = -1)：
        // 含义：指定要删除哪个序列的记忆。
        // - 1 ：所有序列(All Sequences)。
        // 第 3 个参数(p0 = -1)：
        // 含义：起始位置(Start Position)。
        // - 1 ：从头开始(Position 0)。
        // 第 4 个参数(p1 = -1)：
        // 含义：结束位置(End Position)。
        // - 1 ：直到最后(Infinity)。
        llama_memory_seq_rm(mem, -1, -1, -1);
    }
    int batch_size = prompts.size();
    std::vector<std::string> results(batch_size, ""); // 存放结果
    std::vector<bool> finished(batch_size, false);    // 标记谁生成完了
    std::vector<int32_t> seq_pos(batch_size, 0);      // 记录每个序列当前生成到第几位

    // 用于重复惩罚的历史记录窗口（只存最近 64 个 Token）
    std::vector<std::vector<llama_token>> token_history(batch_size);

    int active_seqs = batch_size; // 还有多少个序列在跑
    struct llama_batch batch = llama_batch_init(this->n_batch, 0, 1); // 初始化批次结构体

    // 1. Prefill
    // 将所有 Prompt 一次性塞入 Batch，在最后一个token时才需要输出字典概率，用于解码
    for (int i = 0; i < batch_size; i++) {
        std::vector<llama_token> tokens = tokenize(prompts[i], true);
        // 防御性编程，即使分词不可能为空，也需要判断
        if (tokens.empty()) {
            finished[i] = true;
            active_seqs--;
            continue;
        }
        for (size_t j = 0; j < tokens.size(); j++) {
            batch_add_seq(batch, tokens[j], j, { (llama_seq_id)i }, j == tokens.size() - 1);
            token_history[i].push_back(tokens[j]);
            // 保持历史记录不超过 64，用于采样时的惩罚计算
            if (token_history[i].size() > 64) token_history[i].erase(token_history[i].begin());
        }
        seq_pos[i] = tokens.size();
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    llama_token eos_token = llama_vocab_eos(vocab);// 结束符 Token ID

    // 2. Decode Loop
    // Qwen2.5 的特殊停止符 ID
    const int EOS_TOKEN_ID = 151645; // <|im_end|>
    const int EOT_TOKEN_ID = 151643; // <|endoftext|>
    int cur_len = 0;
    // 以batch的形式，也就是很多序列同时输入到大模型中，每一个序列都会有一个上下文的ctx，
    // 但是在我们的任务中，在Batch推理开始的时候都把各个序列上下文的ctx删除了，
    // 所以在大while中，不需要再针对不同的序列再去清除记忆
    while (active_seqs > 0 && cur_len < max_gen_len) {
        // 防御性编程
        if (batch.n_tokens == 0) break;
        // 这里是体现并行运算的地方
        // 将当前所有序列(所有批)的 Prompt 消化，计算其内部所有 Token 的注意力关系，
        // 并将生成的语义状态（KV Cache）持久化到显存（ctx）中，同时预测第一个新 Token 的概率。
        // 这一步做完后，当前序列的prompts的所有tokens已经被大模型处理并存入 ctx 了。
        // 所以下面的batch开始处理结果，batch.n_tokens置零
        if (llama_decode(ctx, batch) != 0) {
            std::cerr << ">>> [CPP Error] llama_decode failed!" << std::endl;
            break;
        }
        // 接下来是纯CPU的采样
        batch.n_tokens = 0;
        int logit_idx = 0;

        for (int i = 0; i < batch_size; i++) {
            if (finished[i]) continue;
            // 模型返回的 Logits 数组是紧凑排列的，只包含活跃序列的数据
            // 一般情况下，logit_idx就是batch_idx，但是如果在中间的某个序列完成了推理，那么就需要跳过这个非活跃的序列，此时两者就不同了
            llama_token new_token = sample(ctx, logit_idx++, token_history[i]);

            if (new_token == EOS_TOKEN_ID || new_token == EOT_TOKEN_ID || new_token == eos_token || new_token == 0) {
                finished[i] = true;
                active_seqs--;
            }
            else {
                // 1. 转字符串 (Detokenize)
                char buf[256];
                // 把数字变成字符
                // 参数 true 表示如果只是半个字符（UTF-8多字节），也尝试输出
                int n = llama_token_to_piece(vocab, new_token, buf, sizeof(buf), 0, true);
                // 2. 存入结果
                if (n > 0) {
                    std::string piece(buf, n);
                    results[i] += piece;
                }
                // 增量解码
                // 把这个新生成的 Token，加入到 batch 中，作为下一轮的输入
                // 虽然之前batch.n_tokens被置为0了，但是历史的文字保存在了KV_CACHE显存中(ctx)，llama_decode会考虑此前的对话信息
                batch_add_seq(batch, new_token, seq_pos[i], { (llama_seq_id)i }, true);
                seq_pos[i]++;

                token_history[i].push_back(new_token);
                if (token_history[i].size() > 64) {
                    token_history[i].erase(token_history[i].begin());
                }
            }
        }
        cur_len++;
    }

    llama_batch_free(batch);

    mem = llama_get_memory(ctx);
    if (mem) {
        llama_memory_seq_rm(mem, -1, -1, -1);
    }

    return results;
}

float* LlmEngine::inferBatchGetVecs(const std::vector<std::string>& prompts) {
    int batchSize = prompts.size();
    size_t total_elements = (size_t)batchSize * g_embed_service->n_embd;
    float* res = (float*)malloc(total_elements * sizeof(float));
    g_embed_service->computeBatchToBuffer(prompts, res);
    return res;
}

void LlmEngine::free() {
    if (ctx) { llama_free(ctx); ctx = nullptr; }
    if (model) {
        llama_model_free(model);
        model = nullptr;
    }
    llama_backend_free();
    std::cout << ">>> [CPP] Resources freed." << std::endl;
}

// ================= JNI 接口 =================

extern "C" {
    // 核心接口：获取向量
    JNIEXPORT jfloatArray JNICALL Java_com_example_seckill_search_service_LlmBatchService_getBatchEmbeddings
    (JNIEnv* env, jobject, jobjectArray promptArray) {

        // 1. 获取 Batch Size
        int batchSize = env->GetArrayLength(promptArray);
        if (batchSize == 0) return nullptr;

        // 2. 将 Java String[] 转换为 C++ vector<string>
        std::vector<std::string> prompts;
        prompts.reserve(batchSize);

        for (int i = 0; i < batchSize; i++) {
            jstring js = (jstring)env->GetObjectArrayElement(promptArray, i);
            if (js == nullptr) {
                prompts.push_back("");
            }
            else {
                const char* raw = env->GetStringUTFChars(js, 0);
                prompts.push_back(raw); // 深拷贝
                env->ReleaseStringUTFChars(js, raw);
            }
        }

        // 3. 调用 C++ 引擎逻辑
        float* rawEmbeddings = LlmEngine::getInstance().inferBatchGetVecs(prompts);

        if (rawEmbeddings == nullptr) {
            return nullptr;
        }

        // 4. 获取向量维度
        int dim = g_embed_service->n_embd;
        int totalFloats = batchSize * dim;

        // 5. 创建 Java float[]
        jfloatArray result = env->NewFloatArray(totalFloats);
        if (result == NULL) {
            free(rawEmbeddings); // 就算 OOM 也要记得 free
            return nullptr;
        }

        // 6. 数据拷贝 (C++ -> Java)
        // SetFloatArrayRegion 会把 rawEmbeddings 里的数据复制到 Java 堆内存中
        env->SetFloatArrayRegion(result, 0, totalFloats, rawEmbeddings);

        // 7. 释放 C++ 堆内存
        // 因为数据已经复制给 Java 了，C++ 这边的 float* 必须销毁，否则内存泄漏
        free(rawEmbeddings);

        return result;
    }

    JNIEXPORT jboolean JNICALL Java_com_example_seckill_search_service_LlmBatchService_initModel
    (JNIEnv* env, jobject, jstring modelPath, jint gpuLayers, jint ctxSize, jint maxBatch) {
        const char* cPath = env->GetStringUTFChars(modelPath, 0);
        std::string pathStr(cPath);
        env->ReleaseStringUTFChars(modelPath, cPath);
        g_embed_service = new LocalEmbeddingService();

        // 使用绝对路径
        std::string modelPathEmb = "D:\\cuda_learning\\SeckillSearchGPU\\SeckillSearchGPU\\model\\bge-m3-Q4_0.gguf";

        std::cout << ">>> [Init] Loading model from: " << modelPathEmb << std::endl;
        if (!g_embed_service->init(modelPathEmb, maxBatch)) {
            std::cerr << ">>> [FATAL] Failed to load Embedding Model! Search will return zero vectors." << std::endl;
            // 这里根据需要决定是否 return，如果只是测试可以继续，但在生产环境应该报错退出
        }
        return LlmEngine::getInstance().init(pathStr, gpuLayers, ctxSize, maxBatch) ? JNI_TRUE : JNI_FALSE;
    }

    JNIEXPORT jobjectArray JNICALL Java_com_example_seckill_search_service_LlmBatchService_batchInference
    (JNIEnv* env, jobject, jobjectArray promptArray) {
        int batchSize = env->GetArrayLength(promptArray);
        std::vector<std::string> prompts;
        prompts.reserve(batchSize);

        for (int i = 0; i < batchSize; i++) {
            jstring js = (jstring)env->GetObjectArrayElement(promptArray, i);
            if (js == nullptr) {
                prompts.push_back("");
            }
            else {
                const char* raw = env->GetStringUTFChars(js, 0);
                prompts.push_back(raw);
                env->ReleaseStringUTFChars(js, raw);
            }
        }
        
        int max_gen_len = 32;
        std::vector<std::string> results = LlmEngine::getInstance().inferBatch(prompts, max_gen_len);

        jclass stringClass = env->FindClass("java/lang/String");
        jobjectArray outputArray = env->NewObjectArray(batchSize, stringClass, env->NewStringUTF(""));

        for (int i = 0; i < batchSize; i++) {
            std::string res = (i < results.size()) ? results[i] : "";
            env->SetObjectArrayElement(outputArray, i, env->NewStringUTF(res.c_str()));
        }
        return outputArray;
    }

    JNIEXPORT void JNICALL Java_com_example_seckill_search_service_LlmBatchService_freeModel
    (JNIEnv*, jobject) {
        LlmEngine::getInstance().free();
    }
}
#endif