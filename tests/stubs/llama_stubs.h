#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include <set>

// Minimal llama.cpp API surface for testing
// These types and functions are stubs - they mimic llama.cpp's interface
// without requiring actual llama.cpp linking

// Forward declarations matching llama.cpp types
struct llama_model {};
struct llama_context {};
struct llama_memory_i {};  // KV cache memory
using llama_memory_t = llama_memory_i*;  // a handle, null for a context without memory, as in llama.h
struct llama_vocab {};      // Vocabulary handle
struct llama_sampler {};    // Sampler chain (new API commit b6451+)

// Type aliases matching llama.cpp
using llama_seq_id = int32_t;
using llama_pos = int32_t;
using llama_token = int32_t;

struct llama_embd {
    const float* data;
    size_t n_rows;  // number of embedding rows in data
    size_t n_embd;  // size of one row
};

enum llama_process_type {
    LLAMA_PROCESS_TYPE_ENCODE,
    LLAMA_PROCESS_TYPE_DECODE,
};

// One entry of a stub mixed batch as llama_process received it.
struct StubBatchEntry {
    bool is_row = false;
    llama_token token = -1;
    std::vector<float> row;
    std::vector<llama_pos> pos;
    bool output = false;
};

// Special token constants
#define LLAMA_TOKEN_NULL -1

// Batch structure matching llama.cpp
struct llama_batch {
    int32_t n_tokens;
    llama_token* token;
    float* embd;
    llama_pos* pos;
    int32_t* n_seq_id;
    llama_seq_id** seq_id;
    int8_t* logits;
};
// The real struct's shape, exactly: liblloyal guards it with a static_assert.
// The stub keeps each batch's capacity beside the struct, not inside it.

// How the model's tensors are brought into memory (llama.cpp b10000+)
enum llama_load_mode {
    LLAMA_LOAD_MODE_AUTO       = -1,
    LLAMA_LOAD_MODE_NONE       =  0,
    LLAMA_LOAD_MODE_MMAP       =  1,
    LLAMA_LOAD_MODE_MLOCK      =  2,
    LLAMA_LOAD_MODE_MMAP_MLOCK =  3,
    LLAMA_LOAD_MODE_DIRECT_IO  =  4,
};

// Model parameters structure matching llama.cpp
struct llama_model_params {
    int n_gpu_layers = -1;                            // Number of layers to offload to GPU (-1 = all)
    enum llama_load_mode load_mode = LLAMA_LOAD_MODE_AUTO;  // How to load the model
};

// Context parameters structure matching llama.cpp
struct llama_context_params {
    uint32_t n_ctx = 512;      // Context size
    uint32_t n_batch = 512;    // Batch size
};

// Sampler chain parameters (new API commit b6451+)
struct llama_sampler_chain_params {
    bool no_perf = true;       // Don't collect performance stats
};

// Token data structure for sampling (used by grammar sampler)
struct llama_token_data {
    llama_token id;  // Token ID
    float logit;     // Log-probability
    float p;         // Probability after softmax
};

// Token data array structure for sampling
struct llama_token_data_array {
    llama_token_data* data;
    size_t size;
    int64_t selected;  // Index of selected token (-1 = none)
    bool sorted;       // Whether array is sorted by probability
};

// Logit bias structure for static token biases
struct llama_logit_bias {
    llama_token token;
    float bias;
};

// Minimal llama.cpp API functions
extern "C" {
    // Model loading and cleanup
    llama_model* llama_model_load_from_file(const char* path, llama_model_params params);
    void llama_model_free(llama_model* model);
    size_t llama_model_size(const llama_model* model);

    // Context creation and cleanup
    llama_context* llama_init_from_model(llama_model* model, llama_context_params params);
    void llama_free(llama_context* ctx);
    uint32_t llama_n_ctx(const llama_context* ctx);  // Get context size
    uint32_t llama_n_seq_max(const llama_context* ctx);  // Get max sequences

    // Default parameters
    llama_model_params llama_model_default_params();
    llama_context_params llama_context_default_params();

    // KV cache memory operations
    llama_memory_t llama_get_memory(llama_context* ctx);
    bool llama_memory_seq_rm(llama_memory_t mem, llama_seq_id seq, llama_pos p0, llama_pos p1);
    llama_pos llama_memory_seq_pos_max(llama_memory_t mem, llama_seq_id seq);
    void llama_memory_clear(llama_memory_t mem, bool clear_kv);  // Phase 3: clear KV cache
    void llama_memory_seq_cp(llama_memory_t mem, llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1);  // System 2: branch copy
    void llama_memory_seq_keep(llama_memory_t mem, llama_seq_id seq);  // System 2: prune other sequences

    // Per-sequence state operations
    size_t llama_state_seq_get_size(llama_context* ctx, llama_seq_id seq);
    size_t llama_state_seq_get_data(llama_context* ctx, uint8_t* dst, size_t size, llama_seq_id seq);
    size_t llama_state_seq_set_data(llama_context* ctx, const uint8_t* src, size_t size, llama_seq_id seq);

    // File I/O operations (stub implementations for testing)
    // NOTE: Signature matches real llama.cpp (filepath before seq_id)
    size_t llama_state_seq_save_file(llama_context* ctx, const char* filepath, llama_seq_id seq_id, const llama_token* tokens, size_t n_token_count);
    size_t llama_state_seq_load_file(llama_context* ctx, const char* filepath, llama_seq_id dest_seq_id, llama_token* tokens_out, size_t n_token_capacity, size_t* n_token_count_out);

    // Global state operations (fallback)
    size_t llama_state_get_size(llama_context* ctx);
    size_t llama_state_get_data(llama_context* ctx, uint8_t* dst, size_t size);
    size_t llama_state_set_data(llama_context* ctx, const uint8_t* src, size_t size);

    // Batch operations
    llama_batch llama_batch_init(int32_t n_tokens, int32_t embd, int32_t n_seq_max);
    void llama_batch_free(llama_batch batch);

    // Decode operations
    int llama_decode(llama_context* ctx, llama_batch batch);

    // Attention mode (used by the embedding rail's non-causal bracket)
    void llama_set_causal_attn(llama_context* ctx, bool causal);
    bool llama_get_causal_attn(const llama_context* ctx);

    // The mixed batch: tokens and embedding rows as entries of one dispatch
    struct llama_batch_ext;
    llama_batch_ext* llama_batch_ext_init(llama_context* ctx);
    void llama_batch_ext_free(llama_batch_ext* batch);
    int32_t llama_batch_ext_add_token(llama_batch_ext* batch, llama_seq_id seq_id, llama_token id);
    int32_t llama_batch_ext_add_embd(llama_batch_ext* batch, llama_seq_id seq_id, llama_embd embd);
    bool llama_batch_ext_set_pos(llama_batch_ext* batch, int32_t idx, const llama_pos* pos);
    bool llama_batch_ext_set_output_embd(llama_batch_ext* batch, int32_t idx, bool value);
    bool llama_batch_ext_set_output_logits(llama_batch_ext* batch, int32_t idx, bool value);
    int32_t llama_process(llama_context* ctx, enum llama_process_type type, llama_batch_ext* batch);

    // Tokenization operations
    int llama_tokenize(
        const llama_vocab* vocab,
        const char* text,
        int32_t text_len,
        llama_token* tokens,
        int32_t n_tokens_max,
        bool add_special,
        bool parse_special
    );

    int llama_detokenize(
        const llama_vocab* vocab,
        const llama_token* tokens,
        int32_t n_tokens,
        char* text,
        int32_t text_len,
        bool remove_special,
        bool unparse_special
    );

    int llama_token_to_piece(
        const llama_vocab* vocab,
        llama_token token,
        char* buf,
        int32_t length,
        int32_t lstrip,
        bool special
    );

    // Context parameters
    uint32_t llama_n_batch(const llama_context* ctx);
    uint32_t llama_n_ubatch(const llama_context* ctx);

    // Sampling operations
    float* llama_get_logits_ith(llama_context* ctx, int32_t i);
    int llama_vocab_n_tokens(const llama_vocab* vocab);
    bool llama_vocab_is_eog(const llama_vocab* vocab, llama_token token);
    const llama_vocab* llama_model_get_vocab(const llama_model* model);

    // Chat template and special tokens
    const char* llama_model_chat_template(const llama_model* model, const char* name);
    llama_token llama_vocab_bos(const llama_vocab* vocab);
    llama_token llama_vocab_eos(const llama_vocab* vocab);
    llama_token llama_vocab_eot(const llama_vocab* vocab);
    bool llama_vocab_get_add_bos(const llama_vocab* vocab);
    bool llama_vocab_get_add_eos(const llama_vocab* vocab);

    // Sampler operations (new API commit b6451+)
    llama_sampler_chain_params llama_sampler_chain_default_params();
    llama_sampler* llama_sampler_chain_init(llama_sampler_chain_params params);
    void llama_sampler_chain_add(llama_sampler* chain, llama_sampler* smpl);
    int llama_sampler_chain_n(llama_sampler* chain);
    llama_sampler* llama_sampler_chain_remove(llama_sampler* chain, int32_t i);
    llama_sampler* llama_sampler_init_greedy();
    llama_sampler* llama_sampler_init_temp(float temp);
    llama_sampler* llama_sampler_init_dist(uint32_t seed);
    llama_sampler* llama_sampler_init_top_k(int32_t k);
    llama_sampler* llama_sampler_init_top_p(float p, size_t min_keep);
    llama_sampler* llama_sampler_init_min_p(float p, size_t min_keep);
    llama_sampler* llama_sampler_init_typical(float p, size_t min_keep);
    llama_sampler* llama_sampler_init_penalties(
        int32_t n_vocab,
        int32_t penalty_last_n,
        float penalty_repeat,
        float penalty_freq,
        float penalty_present
    );
    llama_token llama_sampler_sample(llama_sampler* smpl, llama_context* ctx, int32_t idx);
    void llama_sampler_free(llama_sampler* smpl);
    llama_sampler* llama_sampler_clone(llama_sampler* smpl);  // System 2: clone for fork

    // Grammar sampler operations (for vendored common_sampler)
    llama_sampler* llama_sampler_init_grammar(const llama_vocab* vocab, const char* grammar_str, const char* grammar_root);
    llama_sampler* llama_sampler_init_grammar_lazy_patterns(
        const llama_vocab* vocab, const char* grammar_str, const char* grammar_root,
        const char** trigger_patterns, size_t num_trigger_patterns,
        const llama_token* trigger_tokens, size_t num_trigger_tokens);
    void llama_sampler_apply(llama_sampler* smpl, llama_token_data_array* cur_p);
    void llama_sampler_accept(llama_sampler* smpl, llama_token token);
    void llama_sampler_reset(llama_sampler* smpl);

    // Model introspection (for vendored common_sampler)
    const llama_model* llama_get_model(const llama_context* ctx);
    int32_t llama_model_n_embd_inp(const llama_model* model);

    // Embedding operations
    int32_t llama_model_n_embd(const llama_model* model);
    int32_t llama_model_n_embd_out(const llama_model* model);
    int32_t llama_pooling_type(const llama_context* ctx);
    float* llama_get_embeddings(llama_context* ctx);
    float* llama_get_embeddings_seq(llama_context* ctx, llama_seq_id seq);
    float* llama_get_embeddings_ith(llama_context* ctx, int32_t idx);
}

// Pooling type constants matching llama.cpp
#define LLAMA_POOLING_TYPE_NONE 0
#define LLAMA_POOLING_TYPE_MEAN 1
#define LLAMA_POOLING_TYPE_CLS 2
#define LLAMA_POOLING_TYPE_LAST 3

// Test control structure for configuring stub behavior
struct LlamaStubConfig {
    // Model operations
    bool model_load_succeeds = true;           // Controls if llama_model_load_from_file returns valid pointer
    size_t model_size = 4ULL * 1024 * 1024 * 1024;  // Default: 4GB model

    // Context operations
    bool context_init_succeeds = true;         // Controls if llama_init_from_model returns valid pointer
    uint32_t n_seq_max = 8;                    // Max sequences for tenancy

    // KV cache operations
    llama_pos pos_max = -1;                    // Max position in KV cache (-1 = empty)
    bool rm_ok = true;                         // Whether llama_memory_seq_rm succeeds

    // Sequence removal tracking — mirrors the seq_cp fields below, so a test
    // can assert that a failed decode rolled back exactly what it wrote.
    bool seq_rm_called = false;
    int seq_rm_call_count = 0;
    llama_seq_id seq_rm_seq = -1;
    llama_pos seq_rm_p0 = -1;
    llama_pos seq_rm_p1 = -1;

    // Sequence copy tracking (System 2)
    bool seq_cp_called = false;
    int seq_cp_call_count = 0;
    llama_seq_id seq_cp_src = -1;
    llama_seq_id seq_cp_dst = -1;
    llama_pos seq_cp_p0 = -1;
    llama_pos seq_cp_p1 = -1;

    // Sequence keep tracking (System 2)
    bool seq_keep_called = false;
    int seq_keep_call_count = 0;
    llama_seq_id seq_keep_seq = -1;

    // Per-sequence state operations
    size_t per_seq_size = 0;                   // Per-sequence state size (0 = triggers fallback)
    size_t per_seq_rw = 0;                     // Per-sequence read/write bytes (0 = triggers fallback)

    // Global state operations (fallback)
    size_t global_size = 0;                    // Global state size
    size_t global_rw = 0;                      // Global read/write bytes

    // Sampler operations. The stub grammar refuses the tokens named here (their logit becomes -INFINITY)
    // and records the size of every candidate array it was applied to, so a test can tell a whole-vocabulary
    // mask (n_vocab) from a one-token check (1). The stub chain picks the finite candidate with the highest
    // logit, so a sample is deterministic.
    std::set<llama_token> grammar_rejects;
    std::vector<size_t> grammar_apply_sizes;

    // Batch/Decode operations
    bool batch_init_succeeds = true;           // Controls if llama_batch_init succeeds
    int decode_result = 0;                     // 0=success, <0=failure (every call)
    int decode_call_count = 0;                 // Track number of decode calls
    // Fail exactly ONE call — the Nth (1-based) — with `decode_fail_rc`, so a
    // test can put the failure on a LATER chunk of a chunked operation and
    // assert what the earlier chunks left behind. 0 = disabled.
    int decode_fail_on_call = 0;
    int decode_fail_rc = 1;                    // llama.h: 1 = no KV slot for the batch
    int batch_free_call_count = 0;             // Track RAII cleanup

    // Causal-attention bracket (decode::embd for non-causal projectors).
    // `causal_attn` is the live state; the log records every transition so a
    // test can assert the bracket opened before the decode and closed after —
    // including on the error path.
    bool causal_attn = true;
    std::vector<bool> causal_attn_log;

    // A context without memory (an embedding model's) reports a null handle.
    bool has_memory = true;

    // The mixed batch and llama_process. Positions per row entry, as the
    // model's position type decides upstream (4 under M-RoPE).
    int32_t n_pos_per_embd = 1;
    int process_result = 0;
    int process_call_count = 0;
    std::vector<StubBatchEntry> last_process_entries;

    // Batch geometry reported by llama_n_batch / llama_n_ubatch. Settable so a
    // test can force an oversized non-causal block, which decode::embd must
    // reject rather than silently split across dispatches.
    uint32_t n_batch = 512;
    uint32_t n_ubatch = 512;

    // Row width the resident model expects, as reported by
    // llama_model_n_embd_inp. 0 means "no opinion" — decode::embd then skips
    // the width check, which is what most stub tests want.
    int32_t n_embd_inp = 0;

    // Sequence ID tracking (for multi-sequence tests)
    llama_seq_id last_batch_seq_id = -1;       // Last seq_id seen in batch (first token)
    llama_seq_id all_batches_used_seq_id = -1; // -1=unset, -2=mixed, else=consistent seq_id

    // Tokenization operations (two-pass simulation)
    std::vector<llama_token> tokenize_result;  // Tokens to return
    bool tokenize_succeeds = true;             // Controls if tokenization succeeds

    // Detokenization operations (two-pass simulation)
    std::string detokenize_result;             // Text to return for batch detokenization
    bool detokenize_succeeds = true;           // Controls if detokenization succeeds

    // token_to_piece (two-pass simulation for single token)
    std::string token_piece;                   // Piece for single token
    bool token_piece_succeeds = true;          // Controls if token_to_piece succeeds

    // Sampling operations
    std::vector<float> logits;                 // Logits array for greedy sampling
    int vocab_size_value = 0;                  // Vocabulary size
    std::set<llama_token> eog_tokens;          // End-of-generation tokens
    llama_token sample_result = 1;             // Token returned by llama_sampler_sample

    // Sampler clone tracking (System 2)
    bool sampler_clone_called = false;
    llama_sampler* sampler_clone_result = nullptr;

    // Chat template and special tokens
    std::string chat_template;                 // Model's chat template string
    llama_token bos_token = 1;                 // Beginning-of-sequence token
    llama_token eos_token = 2;                 // End-of-sequence token
    llama_token eot_token = 3;                 // End-of-turn token

    // File I/O operations
    size_t file_write_bytes = 0;               // Bytes written by state_seq_save_file
    size_t file_read_bytes = 0;                // Bytes read by state_seq_load_file
    size_t file_token_count = 0;               // Tokens in file
    bool file_operation_succeeds = true;       // Controls if file ops succeed

    // Embedding operations
    int32_t n_embd = 0;                        // Embedding dimension (0 = no embeddings)
    // Width of what the model outputs, as llama_model_n_embd_out reports it.
    // 0 means the same as n_embd, as llama.cpp answers for a model without its own.
    int32_t n_embd_out = 0;
    int32_t pooling_type = LLAMA_POOLING_TYPE_NONE;  // Pooling type
    std::vector<float> embeddings;             // Embedding values to return
    bool embeddings_available = false;         // Controls if llama_get_embeddings returns valid ptr
};

// Global stub configuration accessor
LlamaStubConfig& llamaStubConfig();

// Reset stub to default configuration (call before each test)
void resetStubConfig();
