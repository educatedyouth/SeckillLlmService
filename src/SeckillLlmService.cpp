#include "../include/LlmEngine.h"
#include "../include/com_example_seckill_search_service_LlmNativeService.h"
#include <cstring>
#include <algorithm>
#include <vector>
#include <cmath>
#include <iostream>
#include <unordered_set>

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
    ctx_params.n_batch = 16384; // 物理 Batch 大小（一次传给 GPU 的最大 Token 数）
    ctx_params.n_ubatch = 512;  // 微批处理大小，用于分块计算避免显存爆掉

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

            if (new_token == eos_token || new_token == 0) {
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
    JNIEXPORT jboolean JNICALL Java_com_example_seckill_search_service_LlmBatchService_initModel
    (JNIEnv* env, jobject, jstring modelPath, jint gpuLayers, jint ctxSize, jint maxBatch) {
        const char* cPath = env->GetStringUTFChars(modelPath, 0);
        std::string pathStr(cPath);
        env->ReleaseStringUTFChars(modelPath, cPath);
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
            std::cout << prompts[i] << std::endl;
        }
        
        int max_gen_len = std::max(4096, max_gen_len);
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