#pragma once

// SPDX-License-Identifier: LicenseRef-FSL-1.1-Apache-2.0
// Copyright 2026 Lloyal Labs


/**
 * @file branch.hpp
 * @brief Branch Primitive for Tree Search and Multi-Sequence Generation
 *
 * Consolidates all forkable state into a single handle-based API:
 * - KV cache sequence (via kv::seq_cp)
 * - Sampler chain (penalties, PRNG, top-k/p filters)
 * - Grammar constraints (GBNF parser state)
 * - Metrics (model + sampling perplexity trackers)
 * - Logits snapshot (captured distribution for deferred sampling)
 * - Logit bias (static token-level adjustments)
 *
 * Handle design:
 * - Handle = (generation << 16) | index
 * - Generation counter prevents ABA bugs on slot reuse
 * - Freelist enables branch pooling without malloc churn
 *
 * KV cache constraint:
 * - Each live branch occupies one llama_seq_id in the KV cache
 * - Max simultaneous branches = llama_n_seq_max(ctx) (<= 256)
 * - Slot table (65535) > n_seq_max — slots are abundant, leases are scarce
 * - kv::tenancy manages seq_id lifecycle (allocate/evict/retain/drain)
 *
 * Fork semantics:
 * - fork() clones: KV, grammar, sampler chain, metrics, logits, logit_bias
 * - fork() does NOT clone: steer callback (captures references, unsafe to copy)
 * - Each branch is fully independent after fork. On a recurrent layer the
 *   child shares the parent's recurrent cell until one of them decodes, which
 *   copies it; attention cells stay shared, tagged by both sequences.
 * - fast_forward(parent, child) keeps a child's work in the parent's place;
 *   prune(child) discards it. Together with fork() that is a checkpoint.
 *
 * These primitives compose into inference patterns including:
 * - Best-of-N sampling (fork N candidates, select by perplexity)
 * - Speculative decoding (draft/verify with branch fork/prune)
 * - Tree search (expand/backup/select with grammar priors)
 * - Beam search (top-k branches at each step)
 *
 * @example Basic usage (best-of-N)
 * @code
 *   store.init_tenancy(ctx);
 *   auto root = branch::create(ctx, model, store, prompt_len, params);
 *   branch::force_snapshot_logits(root, store);
 *
 *   auto child = branch::fork(root, store);
 *   auto token = branch::sample(child, store);
 *   branch::accept_token(child, token, store);
 *   branch::step(child, token, store);
 *
 *   branch::prune(child, store);          // RESTRICT leaf prune
 *   store.retainOnly(root);               // Keep winner, nuke rest
 * @endcode
 */

#include "boundaries.hpp"
#include "common.hpp"
#include "decode.hpp"
#include "grammar.hpp"
#include "kv.hpp"
#include "logits.hpp"
#include "metrics.hpp"
#include "sampler.hpp"

#include <llama/llama.h>
#include <algorithm>  // std::remove
#include <cassert>    // assert
#include <cmath>      // std::exp, std::log, std::isinf, std::isfinite
#include <cstdint>
#include <cstring>    // std::memcpy
#include <ctime>      // std::time
#include <deque>      // std::deque (pointer stability for BranchStore)
#include <functional> // std::function
#include <limits>     // std::numeric_limits
#include <memory>
#include <mutex>
#include <span>       // std::span (C++20)
#include <stdexcept>  // std::runtime_error
#include <string>     // std::to_string
#include <unordered_map>
#include <utility>    // std::pair, std::exchange
#include <vector>

namespace lloyal::branch {

// ===== HANDLE TYPE =====

/**
 * @brief Opaque handle to a branch slot
 *
 * Encoded as (generation << 16) | index:
 * - Upper 16 bits: generation counter (prevents ABA bugs on slot reuse)
 * - Lower 16 bits: slot index (max 65535 branches)
 * - Value 0 is reserved as the invalid/null handle
 */
using BranchHandle = uint32_t;

constexpr BranchHandle INVALID_HANDLE = 0;  ///< Null handle sentinel
constexpr llama_seq_id NO_LEASE = kv::NO_LEASE;  ///< Branch has no KV residency
constexpr int DEFAULT_N_BATCH = 512;        ///< Default batch size for decode operations
constexpr uint32_t GEN_SHIFT = 16;          ///< Bit shift for generation field
constexpr uint32_t INDEX_MASK = 0xFFFF;     ///< Mask for slot index field

/**
 * @brief Snapshot of KV cache pressure from BranchStore
 *
 * cells_used is incremented on every decode (decode_each, decode_scatter,
 * decode_embd, add_cells_used) and reset to zero on bulk operations:
 * drain(), init_tenancy(), and when the last active branch is released.
 * retainOnly() resets it to the surviving branch's position plus its
 * embedding-row slack (img_slack_total).
 *
 * Decremented on release: each pruned branch subtracts its unique cells —
 * (position - fork_head) + img_slack_own, the slack covering embedding-row
 * prefills whose cells exceed their position advance. Pressure recovers as
 * branches are freed.
 */
struct KvPressure {
  uint32_t n_ctx;       ///< Total KV capacity
  uint32_t cells_used;  ///< Cells allocated since last reset
  uint32_t remaining;   ///< n_ctx - cells_used (clamped to 0)
};

/**
 * @brief Extract slot index from a branch handle
 * @param h Branch handle
 * @return Slot index (lower 16 bits)
 */
inline uint16_t handle_index(BranchHandle h) {
  return static_cast<uint16_t>(h & INDEX_MASK);
}

/**
 * @brief Extract generation counter from a branch handle
 * @param h Branch handle
 * @return Generation counter (upper 16 bits)
 */
inline uint16_t handle_generation(BranchHandle h) {
  return static_cast<uint16_t>(h >> GEN_SHIFT);
}

/**
 * @brief Construct a branch handle from index and generation
 * @param index Slot index (0–65535)
 * @param generation Generation counter
 * @return Encoded branch handle
 */
inline BranchHandle make_handle(uint16_t index, uint16_t generation) {
  return (static_cast<uint32_t>(generation) << GEN_SHIFT) | index;
}

// ===== REGISTRY HANDLE TYPES =====

/// Handle to a sampler chain in BranchStore's registry (0 = invalid/none)
using SamplerChainHandle = int32_t;

/// Handle to a grammar sampler in BranchStore's registry (0 = invalid/none)
using GrammarHandle = int32_t;

/// Handle to a metrics tracker in BranchStore's registry (0 = invalid/none)
using MetricsHandle = int32_t;

/**
 * @brief RAII entry for a sampler chain in the registry
 *
 * Owns the llama_sampler* and tracks whether the chain ends with dist (stochastic)
 * or greedy. Move-only to prevent double-free.
 */
struct SamplerChainEntry {
  llama_sampler* chain = nullptr;
  bool has_dist = false;   ///< True if chain ends with dist (temp > 0), false if greedy

  SamplerChainEntry() = default;
  ~SamplerChainEntry() { if (chain) sampler::free_chain(chain); }

  SamplerChainEntry(SamplerChainEntry&& o) noexcept
      : chain(o.chain), has_dist(o.has_dist) { o.chain = nullptr; }
  SamplerChainEntry& operator=(SamplerChainEntry&& o) noexcept {
    if (this != &o) {
      if (chain) sampler::free_chain(chain);
      chain = o.chain; has_dist = o.has_dist; o.chain = nullptr;
    }
    return *this;
  }
  SamplerChainEntry(const SamplerChainEntry&) = delete;
  SamplerChainEntry& operator=(const SamplerChainEntry&) = delete;
};

/**
 * @brief RAII entry for a grammar sampler in the registry
 *
 * Owns the llama_sampler* for GBNF grammar constraints. Move-only.
 */
struct GrammarEntry {
  llama_sampler* sampler = nullptr;

  GrammarEntry() = default;
  ~GrammarEntry() { if (sampler) grammar::free_sampler(sampler); }

  GrammarEntry(GrammarEntry&& o) noexcept : sampler(o.sampler) { o.sampler = nullptr; }
  GrammarEntry& operator=(GrammarEntry&& o) noexcept {
    if (this != &o) {
      if (sampler) grammar::free_sampler(sampler);
      sampler = o.sampler; o.sampler = nullptr;
    }
    return *this;
  }
  GrammarEntry(const GrammarEntry&) = delete;
  GrammarEntry& operator=(const GrammarEntry&) = delete;
};

/**
 * @brief The resolved sampling params a branch's chain was built from
 *
 * Every field is a value, the seed included: the chain is built FROM this
 * record, so it says exactly what the chain draws with, and
 * set_sampler_params() compares like with like to skip a rebuild. Satisfies
 * SamplingParamsLike for re-creation.
 */
struct CachedSamplingParams {
  float temperature = 0.8f;
  int32_t top_k = 40;
  float top_p = 0.95f;
  float typical_p = 1.0f;
  float min_p = 0.05f;
  float penalty_repeat = 1.0f;
  float penalty_freq = 0.0f;
  float penalty_present = 0.0f;
  int32_t penalty_last_n = 64;
  uint32_t seed = 0;
  bool operator==(const CachedSamplingParams&) const = default;
};

/**
 * @brief Resolve sampling params into the record a chain is built from
 *
 * Every field takes the same default as sampler::create_chain(), except the
 * seed, which has no default of its own: the caller says what an absent seed
 * means. At creation it is a fresh clock seed; at set_sampler_params() it is
 * the seed the chain already has, so a call that names no seed keeps it.
 *
 * @param p           Any SamplingParamsLike type; fields may be optional
 * @param absent_seed The seed an absent `p.seed` resolves to
 */
template <SamplingParamsLike P>
inline CachedSamplingParams snapshot_params(const P& p, uint32_t absent_seed) {
  using ::lloyal::detail::as_value;
  return CachedSamplingParams{
    as_value(p.temperature, 0.8f),
    as_value(p.top_k, static_cast<int32_t>(40)),
    as_value(p.top_p, 0.95f),
    as_value(p.typical_p, 1.0f),
    as_value(p.min_p, 0.05f),
    as_value(p.penalty_repeat, 1.0f),
    as_value(p.penalty_freq, 0.0f),
    as_value(p.penalty_present, 0.0f),
    as_value(p.penalty_last_n, static_cast<int32_t>(64)),
    as_value(p.seed, absent_seed),
  };
}

/// A fresh seed for a chain created without one.
inline uint32_t clock_seed() { return static_cast<uint32_t>(std::time(nullptr)); }

// ===== BRANCH STATE =====
// ===== KV LEDGER =====

/// One position run of media cells: an M-RoPE image places many cells at one
/// temporal position, while a 1D-RoPE/SWA image places one cell per position.
struct LedgerRun {
  llama_pos position = 0;
  uint32_t cells = 0;
  bool operator==(const LedgerRun&) const = default;
};

/// One immutable record in a branch's KV ledger. `p0`/`p1` are the half-open
/// position span the media or eviction covered. `runs` is populated for media
/// whose cells outnumber its position advance (M-RoPE); an empty `runs` on a
/// Media record means one cell per position (1D-RoPE/SWA).
struct LedgerRecord {
  enum class Kind { Media, Evicted };
  Kind kind = Kind::Media;
  llama_pos p0 = 0;
  llama_pos p1 = 0;
  std::vector<LedgerRun> runs;
  bool operator==(const LedgerRecord&) const = default;
};

/// A persistent, immutable ledger node. `fork` shares the chain by copying the
/// head pointer; `fast_forward` swaps heads; new records prepend a node.
struct LedgerNode {
  LedgerRecord record;
  std::shared_ptr<const LedgerNode> next;
};

/// Drop a ledger head, unlinking a uniquely-owned tail iteratively so a long
/// chain cannot recurse through `~shared_ptr`.
inline void drop_ledger(std::shared_ptr<const LedgerNode>& head) {
  std::shared_ptr<const LedgerNode> node = std::move(head);
  while (node && node.use_count() == 1) {
    auto* mutable_node = const_cast<LedgerNode*>(node.get());
    auto next = std::move(mutable_node->next);
    node.reset();
    node = std::move(next);
  }
}


/**
 * @brief Consolidated mutable state for a single branch
 *
 * Each branch encapsulates all state needed for independent generation:
 *
 * Forkable state (cloned by fork()):
 * - KV cache sequence (via llama_memory_seq_cp)
 * - Sampler chain (handle into BranchStore registry)
 * - Grammar constraints (handle into BranchStore registry)
 * - Boundary tracker (token boundary detection)
 * - Metrics (handle into BranchStore registry)
 * - Logits snapshot (captured distribution for deferred sampling)
 * - Logit bias (static token-level adjustments)
 *
 * Non-forkable state (NOT cloned by fork()):
 * - steer_fn (dynamic callback — may capture references, unsafe to copy)
 *
 * Sampling application order in sample():
 *   Grammar → Logit Bias → Steer → Sampler Chain
 * or, with grammar_sample_first: Logit Bias → Steer → Sampler Chain → Grammar check of the pick,
 * falling back to the first order only when the pick is refused.
 */
struct BranchState {
  llama_context* ctx = nullptr;       ///< Llama context (not owned, must outlive branch)
  const llama_model* model = nullptr; ///< Llama model (not owned, must outlive branch)

  llama_seq_id seq_id = NO_LEASE;  ///< KV cache sequence identifier (NO_LEASE when inactive)
  llama_pos position = 0;    ///< Current decode position in the sequence
  llama_pos fork_head = 0;   ///< Parent's position at fork time (0 for root branches)

  /// Counts every change to the state fast_forward() moves: decodes, logits,
  /// sampling, grammar and bias. Compared for equality only, so a fork can tell
  /// whether its parent is still the branch it was forked from.
  uint64_t revision = 0;
  /// The parent's revision at fork time (0 for root branches).
  uint64_t fork_revision = 0;
  /// A decode failed and left the KV ahead of these books (see
  /// decode::leaves_branch_intact). Prune and replay; a fork shares the damage
  /// and inherits the mark.
  bool poisoned = false;

  void poison() {
    poisoned = true;
    ++revision;
  }

  /// Embedding-row slack: cells beyond position-delta from decode_embd()
  /// (an M-RoPE image adds nx*ny cells but advances position by max(nx,ny)).
  /// `own` = slack accrued on THIS branch since its fork (release() adds it
  /// to the position-delta when subtracting unique cells); `total` =
  /// inherited + own for the whole prefix (retainOnly()'s winner absorbs the
  /// prefix via fork_head=0 and needs it). fork() copies total, zeroes own.
  uint32_t img_slack_own = 0;
  uint32_t img_slack_total = 0;

  /// Cells below this position were not placed/booked by the store (a branch
  /// created at start_pos > 0 starts with floor == start_pos). Release,
  /// retainOnly and evict all account relative to it.
  llama_pos floor = 0;
  /// Evicted cells, travelling like embedding slack: `own` is what this
  /// branch evicted since its fork; `total` is inherited + own. `release`
  /// subtracts own; `retainOnly` promotes total to own.
  uint32_t evicted_own = 0;
  uint32_t evicted_total = 0;
  /// Persistent immutable chain of media and evicted records.
  std::shared_ptr<const LedgerNode> ledger;

  SamplerChainHandle sampler_chain = 0;  ///< Handle into BranchStore's sampler registry
  GrammarHandle grammar = 0;             ///< Handle into BranchStore's grammar registry
  /// Grammar order for sample(): false masks the whole vocabulary before the chain (exact under
  /// truncation); true lets the chain pick first and asks the grammar about that one token, masking
  /// only when it is refused. Reset to false whenever a grammar is attached; cloned by fork().
  bool grammar_sample_first = false;

  CachedSamplingParams cached_params;    ///< Params used to create current chain (for memoization)

  boundaries::BoundaryTracker* boundary_tracker = nullptr;  ///< Token boundary detector (owned, optional)

  std::vector<llama_logit_bias> logit_bias;  ///< Static token biases, cloned on fork
  std::function<void(llama_token_data_array&)> steer_fn;  ///< Dynamic logit callback, NOT cloned on fork

  MetricsHandle metrics = 0;  ///< Handle into BranchStore's metrics registry

  llama_token last_token = -1;                   ///< Last token returned by sample()
  std::vector<llama_token_data> last_candidates; ///< Filtered candidates from last sample()

  std::vector<float> logits_snapshot;  ///< Captured logit distribution (n_vocab floats)
  bool has_logits = false;             ///< True once logits_snapshot holds a live distribution: capture_logits(), set_logits(), or a fork that cloned it

  /**
   * Copy the logits at batch row `index` into this branch's private snapshot.
   * The context's buffer is shared and overwritten by the next llama_decode;
   * the snapshot is what sample()/get_logits() read. A branch with no vocab
   * has nowhere to put them — refused loud, never copied into an empty buffer.
   */
  void capture_logits(int32_t index) {
    const float* raw = logits::get(ctx, index);  // throws if ctx is null or no logits at index
    if (n_vocab <= 0 || logits_snapshot.size() < static_cast<size_t>(n_vocab)) {
      throw std::runtime_error("branch: cannot capture logits, branch has no vocab (n_vocab=" +
                               std::to_string(n_vocab) + ")");
    }
    std::memcpy(logits_snapshot.data(), raw, static_cast<size_t>(n_vocab) * sizeof(float));
    has_logits = true;
  }

  /// Reusable scratch buffer for sampling (avoids O(n_vocab) allocs per sample call).
  ///
  /// Memory footprint per branch for large vocab models (128k tokens):
  /// - logits_snapshot: n_vocab * 4 bytes (~512KB)
  /// - candidates_buffer: n_vocab * sizeof(llama_token_data) (~1.5–2MB)
  /// - last_candidates: typically ~40 entries with top_k=40 (~480 bytes)
  ///
  /// @todo Move to per-thread or SessionContext scratch arena for deep search trees.
  std::vector<llama_token_data> candidates_buffer;

  int n_batch = DEFAULT_N_BATCH;  ///< Batch size for decode operations
  int n_vocab = 0;    ///< Vocabulary size (cached for buffer pre-allocation)

  uint16_t generation = 0;  ///< Slot generation counter (for ABA prevention)
  bool in_use = false;      ///< True when slot is allocated to an active branch

  // Topology — maintained by fork/prune/pruneSubtree
  BranchHandle parent = INVALID_HANDLE;     ///< Parent branch (INVALID_HANDLE if root)
  std::vector<BranchHandle> children;       ///< Child branches forked from this one
};

// ===== BATCHED DECODE ITEM TYPES =====

/**
 * @brief Item for decode_each: one token per branch
 *
 * Replaces parallel (handle[], token[]) arrays with a single struct,
 * eliminating length-mismatch bugs structurally.
 */
struct DecodeEachItem {
  BranchHandle handle;
  llama_token token;
};

/**
 * @brief Item for decode_scatter: variable tokens per branch
 *
 * Uses std::span for zero-copy non-owning view of tokens.
 * Structural wins over parallel arrays:
 * - Can't have a handle without its tokens
 * - span::size() is size_t — negative counts impossible
 * - `tokens` is a non-owning view (pointer + length). If `size() > 0`,
 *   `data()` must point to valid, dereferenceable memory.
 *
 * @warning Caller must keep the pointed-to token data alive until
 *          decode_scatter() returns. Do not pass spans of temporaries.
 */
struct DecodeScatterItem {
  BranchHandle handle;
  std::span<const llama_token> tokens;
};

/// What a heterogeneous prefill consumed. `cells` is KV cells added (the
/// pressure cost); `advance` is how far the branch position moved. They
/// differ when an EMBD segment's n_pos < n_rows.
struct MediaSpan {
  int32_t input = -1;
  llama_pos p0 = 0;
  llama_pos p1 = 0;
};

struct DecodeSegmentsResult {
  int64_t cells = 0;
  llama_pos advance = 0;
  /** Media spans landed by this prefill, attributed to their input index. */
  std::vector<MediaSpan> media;
};

/**
 * A handle may appear at most once per batched call: each item's start
 * position is read from its branch when the batch is built and advances only
 * after dispatch, so two items for one branch would collide on position —
 * two tokens on one cell, or overlapping runs. The rule is stated here once
 * for every path that batches by handle (decode_each, decode_scatter, and a
 * binding's cohort that dispatches one branch at a time). One pass; a cohort
 * is at most n_seq_max wide. INVALID_HANDLE entries are skipped — an empty
 * item occupies no cells and cannot collide with anything.
 *
 * @throws std::runtime_error naming both indices of the first repeat
 */
inline void require_distinct_handles(std::span<const BranchHandle> handles, const char* who) {
  std::unordered_map<BranchHandle, size_t> first;
  first.reserve(handles.size());
  for (size_t i = 0; i < handles.size(); ++i) {
    if (handles[i] == INVALID_HANDLE) continue;
    const auto [it, inserted] = first.emplace(handles[i], i);
    if (!inserted) {
      throw std::runtime_error(std::string(who) + " - duplicate handle at indices " +
                               std::to_string(it->second) + " and " + std::to_string(i) +
                               " (sequential calls required for multiple runs per branch)");
    }
  }
}

// ===== BRANCH STORE (HANDLE TABLE) =====

/**
 * @brief Handle table and batched decode orchestrator for branch management
 *
 * Provides two concerns:
 *
 * **Slot management** — A pool of BranchState slots addressed by opaque handles
 * with generation counters for ABA prevention. Slot 0 is permanently reserved
 * (handle 0 = INVALID_HANDLE). Auto-grows by doubling up to 65535 slots.
 * Methods: allocate(), release(), get().
 *
 * **Batched decode** — Orchestrates multi-branch GPU dispatches that amortize
 * llama_decode() overhead across N branches. Each method validates handles,
 * builds the appropriate decode primitive's input, dispatches, captures logits
 * into per-branch snapshots, and advances positions atomically.
 * Methods: decode_each(), decode_scatter().
 *
 * Batched decode methods vs free-function decode:
 * | Method              | Tokens/branch | Chunking    | Logit capture |
 * |---------------------|---------------|-------------|---------------|
 * | decode_each()       | 1             | No (1 call) | Per-branch    |
 * | decode_scatter()    | Variable      | Auto        | Per-branch    |
 * | branch::step()                   | 1 | No       | Single branch |
 *
 * @warning **n_seq_max constraint:** Each live branch consumes one KV cache
 *          sequence ID (llama_seq_id) managed by kv::tenancy. Call
 *          init_tenancy(ctx) after context creation to set the ceiling.
 *          The hard limit is `llama_n_seq_max(ctx)` (typically 256).
 *          allocate() acquires both a slot and a lease atomically;
 *          release()/drain() return both resources symmetrically.
 *
 * @warning Thread safety: External synchronization required. The store holds
 *          no lock: callers must not touch a branch, or the shared context,
 *          while native work on it is in flight.
 *
 * @see branch::create() to initialize a branch in this store
 * @see branch::fork() to clone a branch into a new sequence
 * @see branch::prune() / branch::destroy() for teardown
 */
class BranchStore {
public:
  /**
   * @brief Construct a branch store with initial slot capacity
   * @param initial_capacity Number of slots to pre-allocate (minimum 2)
   */
  explicit BranchStore(size_t initial_capacity = 16) {
    // Ensure minimum capacity of 2 (slot 0 reserved + at least 1 usable)
    if (initial_capacity < 2) {
      initial_capacity = 2;
    }
    slots_.resize(initial_capacity);
    // Slot 0 is reserved (handle 0 = invalid)
    slots_[0].in_use = true;
    slots_[0].generation = 0xFFFF;  // Never valid

    // Initialize freelist with remaining slots
    // NOTE: Use i-- > 1 pattern to avoid size_t underflow
    for (size_t i = initial_capacity; i-- > 1; ) {
      freelist_.push_back(static_cast<uint16_t>(i));
    }
  }

  /// @brief Destructor — frees CPU resources. drain() must be called first
  /// while the llama_context is still alive.
  ~BranchStore() {
    if (tenancy_.ctx != nullptr) {
      LLOYAL_LOG_DEBUG("[BranchStore] WARNING: not drained before destruction");
    }
    for (size_t i = 1; i < slots_.size(); ++i) {
      if (slots_[i].in_use) {
        free_branch_resources(slots_[i]);
      }
      drop_ledger(slots_[i].ledger);
    }
  }

  /// Result of allocate(): a slot handle + its leased seq_id.
  struct Allocation { BranchHandle handle; llama_seq_id seq_id; };

  /**
   * @brief Allocate a branch slot + KV lease atomically
   *
   * Acquires a seq_id from tenancy, then a slot from the freelist.
   * If either fails, both are rolled back cleanly.
   *
   * @return {handle, seq_id}, or {INVALID_HANDLE, -1} if exhausted
   */
  Allocation allocate() {
    if (tenancy_.ctx == nullptr) return {INVALID_HANDLE, NO_LEASE};  // drained
    llama_seq_id seq = kv::tenancy::acquire(tenancy_);
    if (seq < 0) return {INVALID_HANDLE, NO_LEASE};
    BranchHandle handle = allocate_slot();
    if (handle == INVALID_HANDLE) {
      // Seq was never used — bookkeeping-only return, no KV calls
      kv::tenancy::release(tenancy_, seq);
      return {INVALID_HANDLE, NO_LEASE};
    }
    // Stamp seq_id on slot so release() can evict properly
    BranchState* st = get(handle);
    st->seq_id = seq;
    return {handle, seq};
  }

  /**
   * @brief Release a branch slot + evict its KV lease
   *
   * Removes parent→child edge, evicts the seq_id (stripping KV tags),
   * frees CPU resources, and returns the slot to the freelist.
   *
   * @param handle Branch handle to release (INVALID_HANDLE is a safe no-op)
   */
  void release(BranchHandle handle) {
    if (handle == INVALID_HANDLE) return;
    BranchState* st = get(handle);
    if (!st) return;
    // Eager edge cleanup: remove from parent's children
    if (st->parent != INVALID_HANDLE) {
      BranchState* p = get(st->parent);
      if (p) {
        auto& c = p->children;
        c.erase(std::remove(c.begin(), c.end(), handle), c.end());
      }
    }
    // Subtract unique cells owned by this branch (above fork_head).
    // Position-delta alone undercounts embedding-row prefills (cells grow by
    // n_tokens while position advances by n_pos) — add the branch's own
    // slack so the pressure gauge recovers exactly what was decoded.
    {
      const llama_pos base = std::max(st->fork_head, st->floor);
      uint32_t unique = st->img_slack_own;
      if (st->position > base) {
        unique += static_cast<uint32_t>(st->position - base);
      }
      unique = st->evicted_own >= unique ? 0 : unique - st->evicted_own;
      if (unique > 0) {
        cells_used_ = (unique <= cells_used_) ? cells_used_ - unique : 0;
      }
    }
    // Evict lease (KV strip + bookkeeping)
    if (st->seq_id != NO_LEASE)
      kv::tenancy::evict(tenancy_, st->seq_id);
    free_branch_resources(*st);
    reset_slot(*st);
    freelist_.push_back(handle_index(handle));

    // All branches released → KV cache empty, reset pressure counter
    if (freelist_.size() == slots_.size() - 1) {
      cells_used_ = 0;
    }
  }

  // ===== TENANCY LIFECYCLE =====

  /**
   * @brief Initialize KV tenancy after context creation
   * @param ctx Llama context (must outlive BranchStore or call drain() first)
   */
  void init_tenancy(llama_context* ctx) {
    tenancy_ = kv::tenancy::init(ctx, llama_n_seq_max(ctx));
    cells_used_ = 0;
  }

  /**
   * @brief Explicit teardown — evict all leases while context is alive
   *
   * Must be called before llama_free(ctx). Idempotent.
   * Terminal — BranchStore is not reusable after drain(). freelist_ is not
   * repopulated; call init_tenancy() on a fresh store if you need a new cycle.
   * After drain(), allocate() returns {INVALID_HANDLE, NO_LEASE}.
   */
  void drain() {
    if (tenancy_.ctx == nullptr) return;  // idempotent
    kv::tenancy::evict_all(tenancy_);
    for (size_t i = 1; i < slots_.size(); ++i) {
      if (slots_[i].in_use) {
        free_branch_resources(slots_[i]);
        reset_slot(slots_[i]);
      }
    }
    tenancy_.ctx = nullptr;  // marks as drained
    cells_used_ = 0;
  }

  /**
   * @brief Keep only the winner — nuclear KV + CPU cleanup
   *
   * Calls seq_keep(winner_seq) for a single KV pass, then releases
   * all other slots (CPU only — KV already stripped by seq_keep).
   *
   * @param winner Handle to the branch to retain (must be valid + leased)
   * @throws std::runtime_error if winner is invalid or has no lease
   */
  void retainOnly(BranchHandle winner) {
    BranchState* w = get(winner);
    if (!w) throw std::runtime_error("retainOnly: invalid winner handle");
    if (w->seq_id == NO_LEASE) throw std::runtime_error("retainOnly: winner has no lease");
    kv::tenancy::retain(tenancy_, w->seq_id);  // nuclear KV pass
    // Collect losers first — don't mutate while iterating
    std::vector<BranchHandle> losers;
    for (size_t i = 1; i < slots_.size(); ++i) {
      if (!slots_[i].in_use) continue;
      BranchHandle h = make_handle(static_cast<uint16_t>(i), slots_[i].generation);
      if (h == winner) continue;
      losers.push_back(h);
    }
    for (auto h : losers)
      release_slot_only(h);  // CPU only, KV already stripped
    w->parent = INVALID_HANDLE;
    w->fork_head = 0;
    w->children.clear();
    // The winner absorbs the whole prefix (fork_head = 0), so its "own"
    // slack becomes the inherited total, and the pressure counter is the
    // prefix's real cell count: position-delta + embedding-row slack.
    w->img_slack_own = w->img_slack_total;
    w->evicted_own = w->evicted_total;
    const llama_pos live_base = w->floor;
    const uint32_t live_positions = w->position > live_base
        ? static_cast<uint32_t>(w->position - live_base) : 0;
    const uint32_t owned = live_positions + w->img_slack_total;
    cells_used_ = w->evicted_total >= owned ? 0 : owned - w->evicted_total;
    ++w->revision;
  }

  /**
   * @brief Fast-forward `parent` to `child`: the child's state becomes the parent's
   *
   * git's `merge --ff-only`. With fork() and prune() it gives any branch a
   * checkpoint it can keep or discard while the rest of the tree runs on: fork,
   * work on the fork, then fast-forward the parent to it or prune it.
   *
   * The parent keeps its identity (handle, parent, children, fork_head, n_batch,
   * steer_fn) and takes everything that follows the child's token trajectory:
   * its sequence and KV, position, image slack, logits snapshot, sampler chain
   * and parameters, grammar and grammar order, last sample, metrics and logit
   * bias. A grammar holds its rules and its parser position in one sampler, and
   * the chain holds its parameters with the penalty window and PRNG, so they
   * move whole: configuration set on the child after the fork comes with it.
   * The child's steer_fn is dropped with the child.
   *
   * No cells move. The parent's former sequence is evicted whole, which is
   * safe on recurrent layers; siblings still sharing its cells keep them. The
   * parent's former sampler, grammar and metrics are freed with the child's
   * slot, and cells_used is unchanged: the child's cells were counted when they
   * were decoded, and the parent's are all shared with the child.
   *
   * No native work may be in flight on the context while it runs, on these
   * branches or any other: evicting the parent's former sequence is a KV
   * operation on the shared context (external synchronization, as for every
   * BranchStore operation).
   *
   * @throws std::runtime_error, changing nothing, unless the child was forked
   *         from this parent, the parent has neither decoded nor changed since,
   *         the child has no children and is not poisoned, and both hold a lease
   */
  void fast_forward(BranchHandle parent, BranchHandle child) {
    BranchState* a = get(parent);
    if (!a) throw std::runtime_error("fast_forward: invalid parent handle");
    BranchState* p = get(child);
    if (!p) throw std::runtime_error("fast_forward: invalid child handle");
    if (p->parent != parent) {
      throw std::runtime_error("fast_forward: the child was not forked from this parent");
    }
    if (a->seq_id == NO_LEASE || p->seq_id == NO_LEASE) {
      throw std::runtime_error("fast_forward: a branch has no lease");
    }
    if (!p->children.empty()) {
      throw std::runtime_error("fast_forward: the child has children of its own");
    }
    if (p->poisoned) {
      throw std::runtime_error("fast_forward: the child is poisoned by a failed decode; prune it");
    }
    if (p->fork_head != a->position) {
      throw std::runtime_error("fast_forward: the parent has decoded since the fork");
    }
    if (p->fork_revision != a->revision) {
      throw std::runtime_error("fast_forward: the parent has changed since the fork");
    }

    std::swap(a->seq_id, p->seq_id);
    std::swap(a->logits_snapshot, p->logits_snapshot);
    std::swap(a->has_logits, p->has_logits);
    std::swap(a->sampler_chain, p->sampler_chain);
    std::swap(a->cached_params, p->cached_params);
    std::swap(a->grammar, p->grammar);
    std::swap(a->grammar_sample_first, p->grammar_sample_first);
    std::swap(a->last_token, p->last_token);
    std::swap(a->last_candidates, p->last_candidates);
    std::swap(a->metrics, p->metrics);
    std::swap(a->logit_bias, p->logit_bias);
    std::swap(a->ledger, p->ledger);
    a->position = p->position;
    a->img_slack_own += p->img_slack_own;
    a->img_slack_total = p->img_slack_total;
    a->evicted_own += p->evicted_own;
    a->evicted_total = p->evicted_total;
    ++a->revision;

    // The child's range is the parent's now, so its release subtracts nothing;
    // it evicts the sequence and frees the resources the parent held before.
    p->position = p->fork_head;
    p->img_slack_own = 0;
    p->evicted_own = 0;
    release(child);
  }

  /**
   * @brief Evict a live interior range from this branch's KV cache.
   *
   * Removes only cells this branch owns above max(fork_head, floor), never a
   * tail cell and never a range shared with a live child. The exact cost is
   * computed from the branch's immutable ledger, so media rows cost their
   * real cell count and already-evicted ranges cost zero. Refusals are
   * checked in order and change nothing.
   */
  void evict(BranchHandle handle, llama_pos p0, llama_pos p1) {
    BranchState* st = get(handle);
    if (!st) throw std::runtime_error("evict: invalid branch handle");
    if (p0 < 0 || p1 <= p0) {
      throw std::runtime_error("evict: requires p0 >= 0 and p1 > p0");
    }
    if (st->poisoned) {
      throw std::runtime_error("evict: branch is poisoned by a failed decode; prune it");
    }
    if (decode::reading_of(st->ctx).whole()) {
      throw std::runtime_error("evict: whole-stream context has no ledger");
    }
    if (p0 < std::max(st->fork_head, st->floor)) {
      throw std::runtime_error("evict: range starts below the branch's owned prefix");
    }
    for (BranchHandle ch : st->children) {
      const BranchState* child = get(ch);
      if (child && child->fork_head > p0) {
        throw std::runtime_error("evict: a live child shares cells in the range");
      }
    }
    if (st->seq_id == kv::NO_LEASE) {
      throw std::runtime_error("evict: branch has no lease");
    }
    if (p1 > kv::pos_max(st->ctx, st->seq_id)) {
      throw std::runtime_error("evict: range reaches the tail of the sequence");
    }

    const uint32_t cost = ledger_live_cells(*st, p0, p1);
    std::shared_ptr<const LedgerNode> node;
    try {
      auto fresh = std::make_shared<LedgerNode>();
      fresh->record = LedgerRecord{LedgerRecord::Kind::Evicted, p0, p1, {}};
      fresh->next = st->ledger;
      node = std::move(fresh);
    } catch (...) {
      st->poison();
      throw;
    }
    if (!kv::remove_range(st->ctx, st->seq_id, p0, p1)) {
      throw std::runtime_error("evict: kv::remove_range failed");
    }
    cells_used_ = cost <= cells_used_ ? cells_used_ - cost : 0;
    st->evicted_own += cost;
    st->evicted_total += cost;
    st->ledger = std::move(node);
    ++st->revision;
  }

  /// Synchronous read: the branch's current revision (0 for an invalid handle).
  uint64_t revision(BranchHandle h) const {
    const BranchState* st = get(h);
    return st ? st->revision : 0;
  }

  /// Synchronous read: ledger records oldest to newest (empty for invalid handle).
  std::vector<LedgerRecord> ledger(BranchHandle h) const {
    std::vector<LedgerRecord> out;
    const BranchState* st = get(h);
    if (!st) return out;
    for (const LedgerNode* n = st->ledger.get(); n; n = n->next.get()) {
      out.push_back(n->record);
    }
    std::reverse(out.begin(), out.end());
    return out;
  }

  // ===== TOPOLOGY QUERIES =====

  /**
   * @brief Number of vacant seq_ids available for acquisition
   * @return Count of seq_ids in the tenancy vacant pool
   */
  size_t available() const { return kv::tenancy::available(tenancy_); }

  /**
   * @brief KV cache pressure snapshot — O(1), no tree walking
   *
   * cells_used tracks unique KV cells per branch. Incremented on
   * decode_each/decode_scatter, decremented on release (position - fork_head),
   * reset on drain/retainOnly/init_tenancy.
   */
  KvPressure kv_pressure() const {
    if (!tenancy_.ctx) return {0, 0, 0};
    uint32_t n_ctx = static_cast<uint32_t>(llama_n_ctx(tenancy_.ctx));
    uint32_t remaining = (n_ctx > cells_used_) ? n_ctx - cells_used_ : 0;
    return { n_ctx, cells_used_, remaining };
  }

  /** Increment cells_used counter (for standalone prefill/step outside BranchStore methods) */
  void add_cells_used(uint32_t n) { cells_used_ += n; }

  /**
   * @brief Get a branch's parent handle
   * @param h Branch handle
   * @return Parent handle, or INVALID_HANDLE if root or handle is invalid
   */
  BranchHandle parent(BranchHandle h) const {
    const BranchState* st = get(h);
    return st ? st->parent : INVALID_HANDLE;
  }

  /**
   * @brief Get a branch's fork head (parent position at fork time)
   * @param h Branch handle
   * @return Fork head position (0 for root branches or invalid handles)
   */
  llama_pos fork_head(BranchHandle h) const {
    const BranchState* st = get(h);
    return st ? st->fork_head : 0;
  }

  /**
   * @brief Get a branch's child handles
   * @param h Branch handle
   * @return Reference to child handle vector (empty if leaf or invalid)
   */
  const std::vector<BranchHandle>& children(BranchHandle h) const {
    static const std::vector<BranchHandle> empty;
    const BranchState* st = get(h);
    return st ? st->children : empty;
  }

  /**
   * @brief Test whether a branch is a leaf (no children)
   * @param h Branch handle
   * @return true if branch has no children or handle is invalid
   */
  bool isLeaf(BranchHandle h) const {
    const BranchState* st = get(h);
    return st ? st->children.empty() : true;
  }

  /**
   * @brief Test whether a branch holds a KV lease
   * @param h Branch handle
   * @return true if seq_id != NO_LEASE, false if inactive or handle is invalid
   */
  bool isActive(BranchHandle h) const {
    const BranchState* st = get(h);
    return st ? (st->seq_id != NO_LEASE) : false;
  }

  /**
   * @brief Look up branch state by handle
   *
   * Validates the handle's index, generation, and in-use flag.
   * Slot 0 always returns nullptr (reserved for INVALID_HANDLE).
   *
   * @param handle Branch handle to look up
   * @return Pointer to BranchState, or nullptr if handle is invalid/stale
   */
  BranchState* get(BranchHandle handle) {
    if (handle == INVALID_HANDLE) return nullptr;

    uint16_t index = handle_index(handle);
    uint16_t gen = handle_generation(handle);

    // Slot 0 is reserved and never valid for external use
    if (index == 0) return nullptr;

    if (index >= slots_.size()) return nullptr;

    BranchState& slot = slots_[index];
    if (!slot.in_use || slot.generation != gen) {
      return nullptr;
    }

    return &slot;
  }

  /// @copydoc get(BranchHandle)
  const BranchState* get(BranchHandle handle) const {
    return const_cast<BranchStore*>(this)->get(handle);
  }

  // ===== SAMPLER CHAIN REGISTRY =====

  /**
   * @brief Create a sampler chain and register it
   * @param params Sampling parameters (any SamplingParamsLike type)
   * @return Handle to the new sampler chain (never 0)
   */
  template <SamplingParamsLike P>
  SamplerChainHandle create_sampler(const P& params, int32_t n_vocab) {
    SamplerChainHandle h = next_sampler_handle_++;
    SamplerChainEntry entry;
    entry.chain = sampler::create_chain(params, n_vocab);
    float temperature = ::lloyal::detail::as_value(params.temperature, 0.8f);
    entry.has_dist = (temperature > 0.0f);
    sampler_chains_.emplace(h, std::move(entry));
    return h;
  }

  /**
   * @brief Clone a sampler chain (for fork)
   * @param h Source sampler chain handle
   * @return New handle with cloned chain, or 0 if source is invalid
   */
  SamplerChainHandle clone_sampler(SamplerChainHandle h) {
    if (h == 0) return 0;
    auto it = sampler_chains_.find(h);
    if (it == sampler_chains_.end()) return 0;
    SamplerChainHandle nh = next_sampler_handle_++;
    SamplerChainEntry entry;
    entry.chain = sampler::clone_chain(it->second.chain);
    entry.has_dist = it->second.has_dist;
    sampler_chains_.emplace(nh, std::move(entry));
    return nh;
  }

  /**
   * @brief Free a sampler chain
   * @param h Handle to free (0 is a safe no-op)
   */
  void free_sampler(SamplerChainHandle h) {
    if (h != 0) sampler_chains_.erase(h);
  }

  /**
   * @brief Dereference a sampler chain handle (non-owning)
   * @param h Sampler chain handle
   * @return Pointer to the chain, or nullptr if invalid
   */
  llama_sampler* get_sampler_chain(SamplerChainHandle h) const {
    if (h == 0) return nullptr;
    auto it = sampler_chains_.find(h);
    return it != sampler_chains_.end() ? it->second.chain : nullptr;
  }

  /**
   * @brief Check if a sampler chain ends with dist (stochastic) or greedy
   * @param h Sampler chain handle
   * @return true if chain has dist sampler, false if greedy or invalid
   */
  bool sampler_has_dist(SamplerChainHandle h) const {
    if (h == 0) return false;
    auto it = sampler_chains_.find(h);
    return it != sampler_chains_.end() ? it->second.has_dist : false;
  }

  // ===== GRAMMAR REGISTRY =====

  /**
   * @brief Create a grammar sampler and register it
   * @param model Llama model (for vocab)
   * @param grammar_str GBNF grammar string
   * @param root Root rule name (default "root")
   * @return Handle to the new grammar (never 0)
   */
  GrammarHandle create_grammar(const llama_model* model,
                               const char* grammar_str,
                               const char* root = "root") {
    GrammarHandle h = next_grammar_handle_++;
    GrammarEntry entry;
    entry.sampler = grammar::init_sampler(model, grammar_str, root);
    grammars_.emplace(h, std::move(entry));
    return h;
  }

  /**
   * @brief Create a lazy grammar (unconstrained until trigger fires)
   * @param model Llama model (for vocab)
   * @param grammar_str GBNF grammar string
   * @param trigger_patterns Regex patterns that activate the grammar
   * @param trigger_tokens Token IDs that activate the grammar
   * @param root Root rule name (default "root")
   * @return Handle to the new grammar, or 0 on failure
   */
  GrammarHandle create_grammar_lazy(
      const llama_model* model,
      const char* grammar_str,
      const std::vector<std::string>& trigger_patterns,
      const std::vector<llama_token>& trigger_tokens,
      const char* root = "root") {
    GrammarHandle h = next_grammar_handle_++;
    GrammarEntry entry;
    entry.sampler = grammar::init_lazy_sampler(
        model, grammar_str, trigger_patterns, trigger_tokens, root);
    if (!entry.sampler) return 0;
    grammars_.emplace(h, std::move(entry));
    return h;
  }

  /**
   * @brief Clone a grammar (for fork)
   * @param h Source grammar handle
   * @return New handle with cloned grammar, or 0 if source is invalid
   */
  GrammarHandle clone_grammar(GrammarHandle h) {
    if (h == 0) return 0;
    auto it = grammars_.find(h);
    if (it == grammars_.end()) return 0;
    GrammarHandle nh = next_grammar_handle_++;
    GrammarEntry entry;
    entry.sampler = grammar::clone_sampler(it->second.sampler);
    grammars_.emplace(nh, std::move(entry));
    return nh;
  }

  /**
   * @brief Free a grammar
   * @param h Handle to free (0 is a safe no-op)
   */
  void free_grammar(GrammarHandle h) {
    if (h != 0) grammars_.erase(h);
  }

  /**
   * @brief Dereference a grammar handle (non-owning)
   * @param h Grammar handle
   * @return Pointer to the grammar sampler, or nullptr if invalid
   */
  llama_sampler* get_grammar_sampler(GrammarHandle h) const {
    if (h == 0) return nullptr;
    auto it = grammars_.find(h);
    return it != grammars_.end() ? it->second.sampler : nullptr;
  }

  // ===== METRICS REGISTRY =====

  /**
   * @brief Create a metrics tracker and register it
   * @return Handle to the new tracker (never 0)
   */
  MetricsHandle create_metrics() {
    MetricsHandle h = next_metrics_handle_++;
    metrics_registry_[h] = metrics::BranchMetricsState{};
    return h;
  }

  /**
   * @brief Clone a metrics tracker (for fork)
   * @param h Source metrics handle
   * @return New handle with cloned state, or 0 if source is invalid
   */
  MetricsHandle clone_metrics(MetricsHandle h) {
    if (h == 0) return 0;
    auto it = metrics_registry_.find(h);
    if (it == metrics_registry_.end()) return 0;
    MetricsHandle nh = next_metrics_handle_++;
    metrics_registry_[nh] = it->second;
    return nh;
  }

  /**
   * @brief Free a metrics tracker
   * @param h Handle to free (0 is a safe no-op)
   */
  void free_metrics(MetricsHandle h) {
    if (h != 0) metrics_registry_.erase(h);
  }

  /**
   * @brief Add model-level surprisal to a metrics tracker
   * @param h Metrics handle
   * @param surprisal Surprisal in nats
   */
  void add_model_surprisal(MetricsHandle h, float surprisal) {
    if (h == 0) return;
    auto it = metrics_registry_.find(h);
    if (it == metrics_registry_.end()) return;
    if (!std::isfinite(surprisal)) return;
    it->second.model.nll_sum_nats += std::max(0.0f, surprisal);
    it->second.model.count++;
  }

  /**
   * @brief Add sampling-level surprisal to a metrics tracker
   * @param h Metrics handle
   * @param surprisal Surprisal in nats
   */
  void add_sampling_surprisal(MetricsHandle h, float surprisal) {
    if (h == 0) return;
    auto it = metrics_registry_.find(h);
    if (it == metrics_registry_.end()) return;
    if (!std::isfinite(surprisal)) return;
    it->second.sampling.nll_sum_nats += std::max(0.0f, surprisal);
    it->second.sampling.count++;
  }

  /**
   * @brief Get model-level perplexity from a metrics tracker
   * @param h Metrics handle
   * @return exp(average surprisal), INFINITY if no samples or invalid
   */
  float get_model_ppl(MetricsHandle h) const {
    if (h == 0) return std::numeric_limits<float>::infinity();
    auto it = metrics_registry_.find(h);
    if (it == metrics_registry_.end() || it->second.model.count == 0)
      return std::numeric_limits<float>::infinity();
    return std::exp(it->second.model.nll_sum_nats /
                    static_cast<float>(it->second.model.count));
  }

  /**
   * @brief Get sampling-level perplexity from a metrics tracker
   * @param h Metrics handle
   * @return exp(average surprisal), INFINITY if no samples or invalid
   */
  float get_sampling_ppl(MetricsHandle h) const {
    if (h == 0) return std::numeric_limits<float>::infinity();
    auto it = metrics_registry_.find(h);
    if (it == metrics_registry_.end() || it->second.sampling.count == 0)
      return std::numeric_limits<float>::infinity();
    return std::exp(it->second.sampling.nll_sum_nats /
                    static_cast<float>(it->second.sampling.count));
  }

  // ===== BATCHED DECODE =====

  /**
   * @brief Decode one token per branch in a single GPU dispatch
   *
   * Packs N tokens (one per branch) into a single llama_batch and calls
   * decode::each(), amortizing GPU dispatch overhead across all branches.
   * After decode, captures logits from the batch into each branch's
   * logits_snapshot and advances each branch's position by 1.
   *
   * @note Batch index mapping: item[i] in the batch corresponds to
   *       `llama_get_logits_ith(ctx, i)`. This is a 1:1 mapping because
   *       decode::each places exactly one token per batch slot.
   *
   * @note Uses an internal scratch buffer. Since BranchStore requires external
   *       synchronization (caller's mutex), no concurrent access is possible.
   *
   * @param items    Span of {handle, token} pairs (all handles must be valid)
   * @throws std::runtime_error if any handle is invalid, contexts don't match,
   *         or decode fails
   *
   * @see decode::each() for the underlying single-batch primitive
   * @see decode_scatter() for variable token counts per branch
   */
  void decode_each(std::span<const DecodeEachItem> items) {
    if (items.empty()) return;

    const int32_t n = static_cast<int32_t>(items.size());

    // Validate handles and collect states
    std::vector<BranchState*> states(n);
    for (int32_t i = 0; i < n; ++i) {
      states[i] = get(items[i].handle);
      if (!states[i]) {
        throw std::runtime_error("BranchStore::decode_each - invalid handle at index " + std::to_string(i));
      }
      if (i > 0 && states[i]->ctx != states[0]->ctx) {
        throw std::runtime_error("BranchStore::decode_each - all branches must share the same context");
      }
    }

    {
      std::vector<BranchHandle> handles(n);
      for (int32_t i = 0; i < n; ++i) handles[i] = items[i].handle;
      require_distinct_handles(handles, "BranchStore::decode_each");
    }

    // Build EachItem array from branch states
    std::vector<decode::EachItem> decode_items(n);
    for (int32_t i = 0; i < n; ++i) {
      decode_items[i].token = items[i].token;
      decode_items[i].pos = states[i]->position;
      decode_items[i].seq_id = states[i]->seq_id;
      decode_items[i].output_logits = true;
    }

    // Single GPU dispatch
    if (const int32_t rc = decode::each(states[0]->ctx, decode_items.data(), n, scratch_); rc != 0) {
      if (!decode::leaves_branch_intact(rc, /*partial*/ false)) {
        for (auto* st : states) st->poison();
      }
      throw decode::DecodeError(rc, /*partial*/ false, "BranchStore::decode_each - llama_decode failed");
    }

    // Capture logits and update positions
    for (int32_t i = 0; i < n; ++i) {
      states[i]->capture_logits(i);
      states[i]->position += 1;
      ++states[i]->revision;
    }
    cells_used_ += static_cast<uint32_t>(items.size());
  }

  /**
   * @brief Decode variable token counts per branch with auto-chunking
   *
   * Two-pass algorithm:
   *
   * **Pass 1 — Build chunks:** Greedily bin-packs items into chunks up to
   * `llama_n_batch(ctx)` tokens. Oversized items (tokens.size() > n_batch)
   * get their own chunk and are dispatched via decode::many(). Zero-length
   * items are silently skipped.
   *
   * **Pass 2 — Dispatch:** Iterates chunks, dispatching normal chunks via
   * decode::scatter() and oversized chunks via decode::many(). Captures
   * logits into per-branch snapshots and advances positions.
   *
   * @note Uses an internal scratch buffer. Since BranchStore requires external
   *       synchronization (caller's mutex), no concurrent access is possible.
   *
   * The books move as each chunk lands, so a failure on a later chunk leaves
   * the landed branches consistent (position and cells agree) and the rest
   * untouched; the error's `partial` says which case the caller is in.
   *
   * @param items    Span of {handle, tokens} pairs (all handles must be valid)
   * @throws std::runtime_error if any handle is invalid or contexts don't match
   * @throws decode::DecodeError if a chunk fails — `partial` set when an
   *         earlier chunk landed
   *
   * @see decode::scatter() for the underlying single-batch primitive
   * @see decode::many() for the oversized-item fallback
   * @see decode_each() for the simpler one-token-per-branch variant
   */
  void decode_scatter(std::span<const DecodeScatterItem> items) {
    if (items.empty()) return;

    const int32_t n = static_cast<int32_t>(items.size());

    // Validate handles and collect states
    std::vector<BranchState*> states(n);
    for (int32_t i = 0; i < n; ++i) {
      states[i] = get(items[i].handle);
      if (!states[i]) {
        throw std::runtime_error("BranchStore::decode_scatter - invalid handle at index " + std::to_string(i));
      }
      if (i > 0 && states[i]->ctx != states[0]->ctx) {
        throw std::runtime_error("BranchStore::decode_scatter - all branches must share the same context");
      }
    }
    {
      // Only spans that DECODE can collide: an empty item is skipped by
      // bin_pack and occupies no cells, so it is INVALID_HANDLE to the rule.
      std::vector<BranchHandle> material(n);
      for (int32_t i = 0; i < n; ++i) {
        material[i] = items[i].tokens.empty() ? INVALID_HANDLE : items[i].handle;
      }
      require_distinct_handles(material, "BranchStore::decode_scatter");
    }

    llama_context* ctx = states[0]->ctx;
    const int32_t batch_limit = static_cast<int32_t>(llama_n_batch(ctx));

    // Build flat token spans — bin_pack skips empties internally
    std::vector<std::span<const llama_token>> spans(n);
    for (int32_t i = 0; i < n; ++i) {
      spans[i] = items[i].tokens;
    }

    auto chunks = decode::bin_pack(spans.data(), n, batch_limit);

    int32_t landed = 0;  // chunks whose llama_decode returned 0
    for (const auto& chunk : chunks) {
      if (chunk.oversized) {
        int32_t idx = chunk.indices[0];
        int32_t tc = static_cast<int32_t>(items[idx].tokens.size());

        int32_t committed = 0;
        if (const int32_t rc = decode::many(ctx, items[idx].tokens.data(), tc,
                                            states[idx]->position, batch_limit,
                                            states[idx]->seq_id, &committed); rc != 0) {
          if (!decode::leaves_branch_intact(rc, committed > 0)) states[idx]->poison();
          throw decode::DecodeError(rc, landed > 0 || committed > 0,
              "BranchStore::decode_scatter - decode::many failed for oversized item " + std::to_string(idx));
        }

        land_tokens(*states[idx], tc, -1);
        ++landed;
        continue;
      }

      // Normal chunk — build ScatterItems and dispatch
      std::vector<decode::ScatterItem> scatter_items(chunk.indices.size());
      for (size_t k = 0; k < chunk.indices.size(); ++k) {
        int32_t idx = chunk.indices[k];
        scatter_items[k].tokens = items[idx].tokens;
        scatter_items[k].start_pos = states[idx]->position;
        scatter_items[k].seq_id = states[idx]->seq_id;
        scatter_items[k].output_logits = true;
      }

      if (const int32_t rc = decode::scatter(ctx, scatter_items.data(),
                                             static_cast<int32_t>(scatter_items.size()),
                                             scratch_); rc != 0) {
        // Each branch in the failing chunk lost only this call: intact iff it restored.
        if (!decode::leaves_branch_intact(rc, /*partial*/ false)) {
          for (const int32_t idx : chunk.indices) states[idx]->poison();
        }
        throw decode::DecodeError(rc, landed > 0, "BranchStore::decode_scatter - decode::scatter failed");
      }

      // Capture logits and move the books for each item in the chunk
      int32_t cursor = 0;
      for (size_t k = 0; k < scatter_items.size(); ++k) {
        int32_t idx = chunk.indices[k];
        int32_t item_n = static_cast<int32_t>(scatter_items[k].tokens.size());

        land_tokens(*states[idx], item_n, cursor + item_n - 1);
        cursor += item_n;
      }
      ++landed;
    }
  }

  /**
   * @brief Decode embedding rows into ONE branch's KV (multimodal ingress)
   *
   * The branch-level wrapper over decode::embd(): dispatches the rows into
   * the branch's sequence and does the bookkeeping the token paths do for
   * tokens — with the one multimodal difference: cells grow by `n_tokens`
   * (every row is a KV cell) while position advances by `n_pos` (max(nx,ny)
   * under M-RoPE; == n_tokens for plain-position models). The gap is
   * tracked as embedding-row slack so release()/retainOnly() recover the
   * true cell count.
   *
   * Rows are an interior prefix: no logits are captured unless
   * `want_logits` (the rows-terminal prefill), in which case the final
   * row's logits land in logits_snapshot like a token prefill's would.
   *
   * Always its own dispatch: a legacy llama_batch carries rows or tokens,
   * not both. A multimodal prefill goes through decode_segments, which places
   * text and rows in order through the rail, with the same books.
   *
   * @param handle          Branch to decode into (must be valid + leased)
   * @param rows            Embedding rows, n_tokens x n_embd_inp floats
   * @param n_tokens        Number of rows (cells added)
   * @param n_embd_inp      Row width — llama_model_n_embd_inp(model)
   * @param n_pos           Position advance (max(nx,ny) under M-RoPE)
   * @param pos             Section-major positions, n_tokens * n_pos_per_embd
   * @param n_pos_per_embd  1 (plain) or 4 (M-RoPE)
   * @param non_causal      Bracket the decode in non-causal attention
   * @param want_logits     Capture the final row's logits (rows-terminal)
   * @throws std::runtime_error if the handle is invalid or decode fails
   *
   * ## Handling a failed prefill
   *
   * This is NOT atomic. Rows chunk by n_batch — an image larger than the
   * batch is the normal case, not an edge — so a failure on a later chunk
   * leaves earlier ones committed while the counters here never move.
   *
   * There is no rollback to reach for. Rewinding the committed rows means a
   * partial-range seq_rm, which cannot restore a recurrent carrier (see
   * kv::remove_range's warning). Attempting it rolls attention back, leaves
   * the carrier folded, and looks like it worked — worse than not trying.
   *
   * In order of preference:
   *
   * 1. PREVENT. Exhausting the KV is the likeliest cause and the only one
   *    knowable in advance. A source reports its cost before anything
   *    decodes — see decode::SegmentSource::cells() — so admit or refuse the
   *    prefill against your own budget instead of discovering it midway.
   * 2. CONTAIN. If it throws anyway the branch is poisoned: prune it. Its OWN
   *    accounting is still consistent for that prune, because neither
   *    position nor cells_used_ advanced — release() subtracts exactly what
   *    the branch legitimately owned, and whole-sequence eviction reclaims
   *    the orphaned rows. Siblings are untouched.
   * 3. RECOVER. Replay the content onto a fresh branch. A branch stores its
   *    position and never what was decoded into it, so the content comes from
   *    you — the same reason replay is the portable correction at all: it
   *    re-runs the folds rather than trying to undo them.
   *
   * @see kv::remove_range() for why rewinding is not an option
   * @see decode::embd() for the underlying primitive
   * @see decode_scatter() for the token rail
   */
  void decode_embd(BranchHandle handle,
                    const float* rows, int32_t n_tokens, int32_t n_embd_inp,
                    llama_pos n_pos,
                    const llama_pos* pos, int32_t n_pos_per_embd,
                    bool non_causal, bool want_logits) {
    BranchState* state = get(handle);
    if (!state) {
      throw std::runtime_error("BranchStore::decode_embd - invalid handle");
    }
    if (n_pos <= 0 || n_pos > n_tokens) {
      throw std::runtime_error("BranchStore::decode_embd - invalid n_pos");
    }

    decode::EmbdItem item;
    item.rows           = rows;
    item.n_rows         = n_tokens;
    item.n_embd_inp     = n_embd_inp;
    item.pos            = pos;
    item.n_pos_per_embd = n_pos_per_embd;
    item.seq_id         = state->seq_id;
    item.non_causal     = non_causal;
    item.output_logits  = want_logits;

    // NOT atomic, and deliberately not made so. decode::embd chunks by
    // n_batch, so a failure on a later chunk leaves EARLIER chunks committed
    // while the counters below never move. Rolling those rows back is not
    // available: seq_rm can only rewind a recurrent carrier where the model
    // keeps per-token snapshots, and Gated DeltaNet reports rs_seq = 0, so a
    // rollback there silently restores attention and not the carrier.
    //
    // The branch is therefore poisoned on failure — prune it and replay onto
    // a fresh one, which is the portable correction regardless of layer type.
    // The error's `partial` says whether any chunk landed (see DecodeError).
    // Its own accounting stays CONSISTENT for that prune: neither position
    // nor cells_used_ moved, so release() subtracts what the branch legitimately
    // owned and whole-sequence eviction reclaims the orphaned rows.
    //
    // Admission is the better place to spend effort: SegmentSource::cells()
    // reports this prefill's cost before anything decodes, so a caller can
    // refuse rather than half-commit.
    int32_t committed = 0;
    if (const int32_t rc = decode::embd(state->ctx, item, state->n_batch, scratch_, &committed); rc != 0) {
      if (!decode::leaves_branch_intact(rc, committed > 0)) state->poison();
      throw decode::DecodeError(rc, committed > 0,
          "BranchStore::decode_embd - llama_decode failed; this branch is "
          "poisoned, prune it and replay onto a fresh one");
    }

    land_rows(*state, n_tokens, n_pos, want_logits, pos,
              !decode::reading_of(state->ctx).whole());
  }

  /**
   * @brief Prefill a heterogeneous segment sequence into ONE branch
   *
   * The branch's side of `decode::segments`, the rail that places the stream:
   * it starts at the branch's position, lands in the branch's sequence, chunks
   * rows by the branch's n_batch, and moves the books (position, cells, slack,
   * logits) as each segment lands, through the same helpers the token and
   * embedding rails use. Positions come from the branch's own state and never
   * leave it.
   *
   * Only the FINAL segment's logits survive: every `llama_decode` resets the
   * output buffer, so an interior segment's snapshot is immediately dead.
   * Every TEXT segment computes logits and is captured, the interior captures
   * simply overwritten. EMBD segments request output explicitly, so only a
   * trailing one does. Either way the branch ends holding the last segment's.
   *
   * Segments are requested and dispatched strictly in order — see
   * SegmentSource's in-order contract; a source may reuse its row buffer
   * between `at()` calls. Every segment must be material: an empty one is
   * rejected, because terminality is positional and a trailing empty segment
   * would leave the real last one without logits.
   *
   * @warning NOT atomic. Once the first segment is dispatched the branch has
   * been mutated, so a later throw — from the source or from a decode — leaves
   * it partially advanced. The branch is poisoned at that point: prune it and
   * rebuild rather than continuing from it. A DecodeError from any segment
   * after the first carries `partial = true` for that reason, whichever of
   * its calls failed — the prefill is one operation to the caller.
   *
   * @param handle Branch to prefill (must be valid + leased)
   * @param source Yields the segments; owns production, not placement
   * @param on_progress Told, as each segment of an input lands, how much of
   *        that input is in the KV and of how much (SegmentProgress). The
   *        prompt's own text reports nothing. Never called after a failure.
   * @return Cells added and position advance (they differ under M-RoPE)
   * @throws std::runtime_error if the handle is invalid or a decode fails
   *
   * @see decode::segments() for the rail
   */
  DecodeSegmentsResult decode_segments(BranchHandle handle, decode::SegmentSource& source,
                                       const std::function<void(const decode::SegmentProgress&)>& on_progress = {}) {
    BranchState* state = get(handle);
    if (!state) {
      throw std::runtime_error("BranchStore::decode_segments - invalid handle");
    }

    const llama_pos start_pos = state->position;
    const bool whole_stream = decode::reading_of(state->ctx).whole();
    DecodeSegmentsResult result;

    std::vector<size_t> landed_by_input;
    const auto report = [&](const decode::LandedSegment& seg) {
      const int32_t input = source.input_of(seg.index);
      if (!on_progress || input < 0) return;
      if (landed_by_input.size() <= static_cast<size_t>(input)) landed_by_input.resize(input + 1, 0);
      landed_by_input[input] += static_cast<size_t>(seg.cells);
      on_progress(decode::SegmentProgress{input, landed_by_input[input], source.total_of(input)});
    };

    try {
      decode::segments(state->ctx, state->seq_id, start_pos, source, state->n_batch,
                       scratch_, segment_pos_, [&](const decode::LandedSegment& seg) {
        if (seg.kind == decode::Segment::Kind::Text) {
          land_tokens(*state, seg.cells, -1);
        } else {
          const llama_pos p0 = state->position;
          land_rows(*state, seg.cells, seg.n_pos, seg.has_logits,
                    whole_stream ? nullptr : segment_pos_.data(), !whole_stream);
          if (!whole_stream) {
            result.media.push_back({source.input_of(seg.index), p0, state->position});
          }
        }
        result.cells += seg.cells;
        report(seg);
      });
    } catch (const decode::DecodeError& e) {
      // One operation to the caller. The rail marks its own failures partial
      // when an earlier segment landed or a chunk of this one did; a decode
      // error from the source or from on_progress cannot know what landed. The
      // branch's position does: every segment is material, so a moved position
      // is proof the prefill is part-way through.
      const bool moved = state->position != start_pos;
      if (moved || !decode::leaves_branch_intact(e.rc, e.partial)) state->poison();
      if (e.partial || !moved) throw;
      throw e.as_partial();
    } catch (...) {
      // The source threw after a segment landed: the branch is part-way through.
      if (state->position != start_pos) state->poison();
      throw;
    }

    result.advance = state->position - start_pos;
    return result;
  }

  /**
   * @brief Merge experts' logits_snapshot into dst's logits_snapshot
   *
   * Accumulates additively (in log-probability space):
   *   dst.logits_snapshot[t] += alpha * sum_i(experts[i].logits_snapshot[t])
   *
   * Mutates `dst` in place. After this call, `sample`/`produce` on `dst`
   * draws from the combined distribution via `dst`'s existing sampler chain.
   *
   * Backend-agnostic: operates purely on cached logits buffers, no KV ops,
   * no GPU dispatch. Works identically for transformer and recurrent backends.
   *
   * Inspired by DExperts-style contrastive decoding (Liu et al., 2021 —
   * https://arxiv.org/abs/2105.03023). Here the experts are different KV
   * states of the SAME model rather than separate models: their live
   * logits_snapshot at each step reflects their own KV history, shaping
   * `dst`'s next-token choice. A negative alpha makes an anti-expert.
   *
   * @param dst_handle    Destination branch (must have captured logits)
   * @param expert_handles Span of expert branches (all must have captured logits)
   * @param alpha         Expert weight (additive in log space)
   * @throws std::runtime_error if any handle invalid, logits not captured,
   *         or n_vocab mismatch across branches; a refusal changes nothing
   */
  void merge_logits(
      BranchHandle dst_handle,
      std::span<const BranchHandle> expert_handles,
      float alpha) {
    BranchState* dst = get(dst_handle);
    if (!dst) {
      throw std::runtime_error("BranchStore::merge_logits - invalid dst handle");
    }
    if (!dst->has_logits) {
      throw std::runtime_error("BranchStore::merge_logits - dst has no captured logits");
    }
    if (dst->n_vocab <= 0) {
      throw std::runtime_error("BranchStore::merge_logits - dst n_vocab invalid");
    }

    const int32_t n_vocab = dst->n_vocab;

    // Every expert is checked before dst is written, so a refusal changes nothing.
    std::vector<const float*> sources;
    sources.reserve(expert_handles.size());
    for (size_t i = 0; i < expert_handles.size(); ++i) {
      BranchState* src = get(expert_handles[i]);
      if (!src) {
        throw std::runtime_error(
            "BranchStore::merge_logits - invalid expert handle at index " +
            std::to_string(i));
      }
      if (!src->has_logits) {
        throw std::runtime_error(
            "BranchStore::merge_logits - expert has no captured logits at index " +
            std::to_string(i));
      }
      if (src->n_vocab != n_vocab) {
        throw std::runtime_error(
            "BranchStore::merge_logits - n_vocab mismatch at index " +
            std::to_string(i));
      }
      sources.push_back(src->logits_snapshot.data());
    }
    if (sources.empty()) return;  // nothing merged, nothing changed

    float* dst_logits = dst->logits_snapshot.data();
    for (const float* src_logits : sources) {
      for (int32_t t = 0; t < n_vocab; ++t) {
        dst_logits[t] += alpha * src_logits[t];
      }
    }
    ++dst->revision;
  }

private:
  /// Exact live cells in [p0, p1) according to this branch's immutable ledger.
  uint32_t ledger_live_cells(const BranchState& st, llama_pos p0, llama_pos p1) const {
    if (p1 <= p0) return 0;
    std::vector<const LedgerRecord*> media;
    std::vector<std::pair<llama_pos, llama_pos>> evicted;
    for (const LedgerNode* n = st.ledger.get(); n; n = n->next.get()) {
      if (n->record.kind == LedgerRecord::Kind::Media) {
        media.push_back(&n->record);
      } else if (n->record.p1 > n->record.p0) {
        evicted.emplace_back(n->record.p0, n->record.p1);
      }
    }
    std::sort(evicted.begin(), evicted.end());
    std::vector<std::pair<llama_pos, llama_pos>> merged;
    for (const auto& [a, b] : evicted) {
      if (!merged.empty() && a <= merged.back().second) {
        merged.back().second = std::max(merged.back().second, b);
      } else {
        merged.emplace_back(a, b);
      }
    }
    const auto cost_without_evictions = [&](llama_pos a, llama_pos b) -> uint64_t {
      const llama_pos lo = std::max(a, st.floor);
      const llama_pos hi = b;
      if (hi <= lo) return 0;
      uint64_t cost = static_cast<uint64_t>(hi - lo);
      for (const LedgerRecord* rec : media) {
        const llama_pos s = std::max(lo, rec->p0);
        const llama_pos e = std::min(hi, rec->p1);
        if (e <= s || rec->runs.empty()) continue;
        cost -= static_cast<uint64_t>(e - s);
        for (const LedgerRun& run : rec->runs) {
          if (run.position >= s && run.position < e) cost += run.cells;
        }
      }
      return cost;
    };
    uint64_t total = cost_without_evictions(p0, p1);
    for (const auto& [a, b] : merged) {
      const llama_pos s = std::max(a, p0);
      const llama_pos e = std::min(b, p1);
      if (e <= s) continue;
      const uint64_t removed = cost_without_evictions(s, e);
      total = removed >= total ? 0 : total - removed;
    }
    return static_cast<uint32_t>(total);
  }

  /// @brief Move a branch's books for tokens that landed: position, revision and
  /// cells, then the logits at `logits_index` in that dispatch (-1 for its last).
  void land_tokens(BranchState& state, int32_t n_tokens, int32_t logits_index) {
    state.capture_logits(logits_index);
    state.position += n_tokens;
    ++state.revision;
    cells_used_ += static_cast<uint32_t>(n_tokens);
  }

  /// @brief Move a branch's books for embedding rows that landed: cells by
  /// `n_rows`, position by `n_pos`, the gap kept as image slack, and a media
  /// record appended to the ledger. `temporal_positions` points at the first
  /// (temporal) section of a section-major position buffer; `record_media`
  /// is false on whole-stream contexts, which never own a ledger.
  void land_rows(BranchState& state, int32_t n_rows, llama_pos n_pos, bool with_logits,
                 const llama_pos* temporal_positions = nullptr, bool record_media = true) {
    const llama_pos p0 = state.position;
    state.position += n_pos;
    cells_used_ += static_cast<uint32_t>(n_rows);
    const uint32_t slack = static_cast<uint32_t>(n_rows - n_pos);
    state.img_slack_own += slack;
    state.img_slack_total += slack;
    ++state.revision;

    if (record_media) {
      try {
        LedgerRecord record;
        record.kind = LedgerRecord::Kind::Media;
        record.p0 = p0;
        record.p1 = p0 + n_pos;
        bool plain_span = false;
        if (temporal_positions && n_rows == n_pos) {
          plain_span = true;
          for (int32_t i = 0; i < n_rows; ++i) {
            if (temporal_positions[i] != p0 + i) {
              plain_span = false;
              break;
            }
          }
        } else if (!temporal_positions && n_rows == n_pos) {
          plain_span = true;
        }
        if (!plain_span) {
          if (temporal_positions) {
            std::vector<llama_pos> positions(temporal_positions,
                                             temporal_positions + n_rows);
            std::sort(positions.begin(), positions.end());
            for (llama_pos t : positions) {
              if (!record.runs.empty() && record.runs.back().position == t) {
                ++record.runs.back().cells;
              } else {
                record.runs.push_back(LedgerRun{t, 1});
              }
            }
          } else {
            record.runs.push_back(LedgerRun{p0, static_cast<uint32_t>(n_rows)});
          }
        }
        auto node = std::make_shared<LedgerNode>();
        node->record = std::move(record);
        node->next = std::move(state.ledger);
        state.ledger = std::move(node);
      } catch (...) {
        state.poison();
        throw;
      }
    }

    if (with_logits) {
      state.capture_logits(-1);
    } else {
      // The position advanced but no logits were computed for it. Leaving the
      // previous snapshot in place would let sample() read logits belonging to
      // an EARLIER position — wrong, and silently so. The token rails always
      // recapture, so rows are the one place that can strand them.
      state.has_logits = false;
    }
  }

  /// @brief Free owned resources (sampler, grammar, boundary tracker, metrics)
  void free_branch_resources(BranchState& slot) {
    if (slot.sampler_chain != 0) {
      free_sampler(slot.sampler_chain);
      slot.sampler_chain = 0;
    }
    if (slot.grammar != 0) {
      free_grammar(slot.grammar);
      slot.grammar = 0;
    }
    if (slot.boundary_tracker) {
      delete slot.boundary_tracker;
      slot.boundary_tracker = nullptr;
    }
    if (slot.metrics != 0) {
      free_metrics(slot.metrics);
      slot.metrics = 0;
    }
  }

  /// Reset slot to default state. Increments generation for ABA prevention.
  void reset_slot(BranchState& slot) {
    slot.in_use = false;
    slot.generation = static_cast<uint16_t>(slot.generation + 1);  // Prevent ABA
    slot.ctx = nullptr;
    slot.model = nullptr;
    slot.seq_id = NO_LEASE;
    slot.position = 0;
    slot.fork_head = 0;
    slot.revision = 0;
    slot.fork_revision = 0;
    slot.poisoned = false;
    slot.img_slack_own = 0;
    slot.img_slack_total = 0;
    slot.floor = 0;
    slot.evicted_own = 0;
    slot.evicted_total = 0;
    drop_ledger(slot.ledger);
    slot.sampler_chain = 0;
    slot.grammar = 0;
    slot.grammar_sample_first = false;
    slot.metrics = 0;
    slot.cached_params = CachedSamplingParams{};
    slot.last_token = -1;
    slot.last_candidates.clear();
    slot.logits_snapshot.clear();
    slot.has_logits = false;
    slot.logit_bias.clear();
    slot.steer_fn = nullptr;
    slot.candidates_buffer.clear();
    slot.n_batch = DEFAULT_N_BATCH;
    slot.n_vocab = 0;
    slot.parent = INVALID_HANDLE;
    slot.children.clear();
  }

  /// Allocate a slot from the freelist (no tenancy). Auto-grows by doubling.
  BranchHandle allocate_slot() {
    if (freelist_.empty()) {
      size_t old_size = slots_.size();
      size_t new_size = old_size * 2;
      if (new_size > INDEX_MASK) {
        new_size = INDEX_MASK + 1;
      }
      if (old_size >= new_size) {
        LLOYAL_LOG_DEBUG("[branch::allocate_slot] Store full, cannot allocate");
        return INVALID_HANDLE;
      }
      slots_.resize(new_size);
      for (size_t i = new_size; i-- > old_size; ) {
        freelist_.push_back(static_cast<uint16_t>(i));
      }
    }
    uint16_t index = freelist_.back();
    freelist_.pop_back();
    BranchState& slot = slots_[index];
    slot.in_use = true;
    return make_handle(index, slot.generation);
  }

  /// Release slot (CPU resources only, no KV calls). Used by retainOnly()
  /// after seq_keep has already stripped all KV tags.
  void release_slot_only(BranchHandle handle) {
    if (handle == INVALID_HANDLE) return;
    BranchState* st = get(handle);
    if (!st) return;
    // Eager edge cleanup
    if (st->parent != INVALID_HANDLE) {
      BranchState* p = get(st->parent);
      if (p) {
        auto& c = p->children;
        c.erase(std::remove(c.begin(), c.end(), handle), c.end());
      }
    }
    free_branch_resources(*st);
    reset_slot(*st);
    freelist_.push_back(handle_index(handle));
  }

  /// Slot array. Uses std::deque (not std::vector) for pointer stability —
  /// get() returns BranchState* that remain valid across allocate()/grow().
  std::deque<BranchState> slots_;
  std::vector<uint16_t> freelist_;  ///< Available slot indices (LIFO — locality heuristic)

  /// KV lease manager. Initialized by init_tenancy(), drained by drain().
  /// seq_id ownership invariant: a seq_id leased by allocate() is held by
  /// exactly one live BranchState at a time, and returns to the pool when that
  /// state is released. fast_forward() moves the child's seq_id to the parent.
  kv::tenancy::State tenancy_;

  /// KV cells consumed. Incremented by decode_each/decode_scatter/add_cells_used,
  /// decremented on release (unique cells = position - fork_head), reset to 0 by
  /// drain/init_tenancy/last-branch-release, set to position by retainOnly.
  uint32_t cells_used_ = 0;

  /// Reusable scratch buffers for batched decode. Safe without locking because
  /// BranchStore requires external synchronization (caller's mutex).
  decode::Scratch scratch_;

  /// Section-major position buffer for decode_segments' EMBD dispatches.
  /// Reused across segments; sized per segment (n_rows * n_pos_per_embd).
  std::vector<llama_pos> segment_pos_;

  // ===== Handle registries (instance-scoped, not global static) =====

  std::unordered_map<SamplerChainHandle, SamplerChainEntry> sampler_chains_;
  SamplerChainHandle next_sampler_handle_ = 1;

  std::unordered_map<GrammarHandle, GrammarEntry> grammars_;
  GrammarHandle next_grammar_handle_ = 1;

  std::unordered_map<MetricsHandle, metrics::BranchMetricsState> metrics_registry_;
  MetricsHandle next_metrics_handle_ = 1;
};


// ===== BRANCH API =====

/**
 * @brief Create a new branch with sampler chain, optional grammar, and metrics
 *
 * Allocates a slot + KV lease from the store, initializes the sampler chain
 * from @p params, optionally attaches a GBNF grammar and boundary tracker,
 * and pre-allocates logits/candidates buffers sized to the model's vocabulary.
 *
 * @tparam P Any type satisfying the SamplingParamsLike concept
 * @param ctx Llama context (not owned, must outlive branch)
 * @param model Llama model (not owned, used for vocab size and sampler init)
 * @param s Branch store to allocate from
 * @param start_pos Starting decode position (typically prompt length after prefill);
 *        cells below it are not booked (the branch floor is start_pos)
 * @param params Sampling parameters (temperature, top_k, top_p, penalties, etc.)
 * @param n_batch Batch size for decode operations (default 512)
 * @param grammar_str GBNF grammar string, or nullptr for unconstrained generation
 * @param boundary_tracker Boundary detector (ownership transferred), or nullptr
 * @return Valid BranchHandle, or INVALID_HANDLE on failure
 *
 * @see prune() to free with KV cleanup, pruneSubtree() for CASCADE
 */
template <SamplingParamsLike P>
inline BranchHandle create(
    llama_context* ctx,
    const llama_model* model,
    BranchStore& s,
    llama_pos start_pos,
    const P& params,
    int n_batch = DEFAULT_N_BATCH,
    const char* grammar_str = nullptr,
    boundaries::BoundaryTracker* boundary_tracker = nullptr) {
  if (!ctx || !model) {
    LLOYAL_LOG_DEBUG("[branch::create] NULL ctx or model");
    return INVALID_HANDLE;
  }

  // The invariant every logits capture stands on is established here, at
  // birth: a live branch has somewhere to put its logits. Decided BEFORE
  // anything is allocated, so a refusal owns nothing — no slot, no lease,
  // and no range for release() to subtract from the store's books.
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const int n_vocab = llama_vocab_n_tokens(vocab);
  if (n_vocab <= 0) {
    throw std::runtime_error("branch::create - model has no vocab (n_vocab=" +
                             std::to_string(n_vocab) + "); nothing to sample");
  }

  auto [handle, seq_id] = s.allocate();
  if (handle == INVALID_HANDLE) {
    return INVALID_HANDLE;
  }

  BranchState* state = s.get(handle);
  if (!state) {
    s.release(handle);
    return INVALID_HANDLE;
  }

  state->ctx = ctx;
  state->model = model;
  // seq_id already stamped by allocate()
  state->position = start_pos;
  state->floor = start_pos;
  state->n_batch = n_batch;

  state->n_vocab = n_vocab;
  state->logits_snapshot.resize(state->n_vocab);
  state->has_logits = false;
  state->candidates_buffer.resize(state->n_vocab);

  // The chain is built from the resolved record, so the cache says exactly
  // what the chain draws with — a seedless branch's clock seed included.
  state->cached_params = snapshot_params(params, clock_seed());
  state->sampler_chain = s.create_sampler(state->cached_params, n_vocab);

  if (grammar_str && grammar_str[0] != '\0') {
    state->grammar = s.create_grammar(model, grammar_str);
  }

  state->boundary_tracker = boundary_tracker;
  state->metrics = s.create_metrics();

  LLOYAL_LOG_DEBUG("[branch::create] Created branch handle=%u seq=%d pos=%d",
                   handle, seq_id, start_pos);

  return handle;
}


/**
 * @brief Options controlling what state fork() clones from source to child.
 *
 * Default `{}` preserves fork's full "sample same distribution" contract.
 * Set `clone_logits=false` for prefill-overwrite consumers (rerank leaves,
 * embedding probes) that fork → prefill → read → prune and never sample the
 * parent's distribution.
 */
struct ForkOpts {
  /// If true (default), copy src->logits_snapshot to child (~n_vocab*4 bytes,
  /// ~600KB for 150k-vocab models). If false, leave child has_logits=false
  /// until subsequent prefill()/step(); calling sample() on the child before
  /// that returns -1 (the kernel's no-logits sentinel; the SDK Branch.sample()
  /// converts this to BranchSampleError).
  bool clone_logits = true;
};

/**
 * @brief Fork a branch into a new independent sequence
 *
 * Allocates a slot + KV lease, deep copies source state under the new seq_id.
 * Records parent→child topology edge.
 *
 * Cloned state:
 * - KV cache (via kv::seq_cp)
 * - Sampler chain (penalties, PRNG, filters)
 * - Grammar (parser state)
 * - Boundary tracker
 * - Metrics (model + sampling perplexity)
 * - Logits snapshot and logit bias (logits skipped if opts.clone_logits=false)
 *
 * NOT cloned:
 * - steer_fn (may capture references — call set_steer() on the child if needed)
 *
 * @param source Handle of the branch to fork from
 * @param s Branch store
 * @param opts  Fine-grained control over what to clone (see ForkOpts)
 * @return Handle to the new child branch, or INVALID_HANDLE on failure
 */
inline BranchHandle fork(BranchHandle source, BranchStore& s, ForkOpts opts = {}) {
  BranchState* src = s.get(source);
  if (!src) {
    LLOYAL_LOG_DEBUG("[branch::fork] Invalid source handle");
    return INVALID_HANDLE;
  }

  auto [new_handle, new_seq_id] = s.allocate();
  if (new_handle == INVALID_HANDLE) {
    return INVALID_HANDLE;
  }

  BranchState* dst = s.get(new_handle);
  if (!dst) {
    s.release(new_handle);
    return INVALID_HANDLE;
  }

  // Copy basic state
  dst->ctx = src->ctx;
  dst->model = src->model;
  dst->seq_id = new_seq_id;
  dst->position = src->position;
  dst->fork_head = src->position;
  dst->floor = src->floor;
  dst->fork_revision = src->revision;
  dst->poisoned = src->poisoned;
  // Inherit the prefix's embedding-row slack and evictions; the child owns none yet.
  dst->img_slack_total = src->img_slack_total;
  dst->img_slack_own = 0;
  dst->evicted_total = src->evicted_total;
  dst->evicted_own = 0;
  dst->ledger = src->ledger;
  dst->n_batch = src->n_batch;
  dst->n_vocab = src->n_vocab;

#ifndef NDEBUG
  assert(kv::pos_max(src->ctx, new_seq_id) < 0 && "tenancy: acquired seq must be clean");
  assert(dst->parent == INVALID_HANDLE && dst->children.empty() && "fresh slot must have no topology");
#endif

  // Fork KV cache
  kv::seq_cp(src->ctx, src->seq_id, new_seq_id);

  // Record topology
  dst->parent = source;
  src->children.push_back(new_handle);

  // Clone sampler chain
  if (src->sampler_chain != 0) {
    dst->sampler_chain = s.clone_sampler(src->sampler_chain);
  }
  dst->cached_params = src->cached_params;

  if (src->grammar != 0) {
    dst->grammar = s.clone_grammar(src->grammar);
  }
  dst->grammar_sample_first = src->grammar_sample_first;

  if (src->boundary_tracker) {
    dst->boundary_tracker = src->boundary_tracker->clone().release();
  }

  if (src->metrics != 0) {
    dst->metrics = s.clone_metrics(src->metrics);
  }

  dst->last_token = src->last_token;
  dst->last_candidates = src->last_candidates;

  // Logits snapshot: default preserves fork's "sample same distribution" contract.
  // opts.clone_logits=false skips the ~600KB memcpy from src for prefill-overwrite
  // consumers (rerank leaves, embedding probes). Buffer is still kept sized to
  // n_vocab so subsequent decode_scatter/prefill can write into it.
  if (opts.clone_logits) {
    dst->logits_snapshot = src->logits_snapshot;
    dst->has_logits = src->has_logits;
  } else {
    if (static_cast<int32_t>(dst->logits_snapshot.size()) != dst->n_vocab) {
      dst->logits_snapshot.resize(dst->n_vocab);
    }
    dst->has_logits = false;
  }
  dst->logit_bias = src->logit_bias;

  dst->candidates_buffer.resize(dst->n_vocab);

  LLOYAL_LOG_DEBUG("[branch::fork] Forked handle=%u -> handle=%u seq=%d->%d",
                   source, new_handle, src->seq_id, new_seq_id);

  return new_handle;
}

/**
 * @brief Set static logit bias for specific tokens
 *
 * Adds additive bias to token logits before sampling. Use -INFINITY to ban tokens.
 * Replaces any existing biases. Logit bias is CLONED when forking.
 *
 * Applied in sample() order: Grammar → Logit Bias → Steer → Sampler Chain
 *
 * @param handle Branch to modify
 * @param biases Array of llama_logit_bias structs {token, bias}
 * @param n_biases Number of biases in the array
 * @param s Branch store
 * @throws std::runtime_error if handle is invalid
 *
 * @example
 * @code
 *   llama_logit_bias biases[] = {{42, -INFINITY}, {100, 2.5f}};
 *   branch::set_logit_bias(handle, biases, 2);  // Ban token 42, boost token 100
 * @endcode
 */
inline void set_logit_bias(
    BranchHandle handle,
    const llama_logit_bias* biases,
    size_t n_biases,
    BranchStore& s) {


  BranchState* state = s.get(handle);
  if (!state) {
    throw std::runtime_error("set_logit_bias: invalid branch handle");
  }

  // Replace existing biases with new set
  state->logit_bias.assign(biases, biases + n_biases);
  ++state->revision;

  LLOYAL_LOG_DEBUG("[branch::set_logit_bias] Set %zu biases on handle=%u",
                   n_biases, handle);
}

/**
 * @brief Clear all logit biases from a branch
 *
 * @param handle Branch to modify
 * @param s Branch store
 * @throws std::runtime_error if handle is invalid
 */
inline void clear_logit_bias(
    BranchHandle handle,
    BranchStore& s) {


  BranchState* state = s.get(handle);
  if (!state) {
    throw std::runtime_error("clear_logit_bias: invalid branch handle");
  }

  state->logit_bias.clear();
  ++state->revision;

  LLOYAL_LOG_DEBUG("[branch::clear_logit_bias] Cleared biases on handle=%u", handle);
}

/**
 * @brief Set dynamic steer callback for runtime logit modification
 *
 * The callback receives a llama_token_data_array and can modify logits directly.
 * Steer is NOT cloned when forking — must be re-set on the child if needed.
 *
 * Applied in sample() order: Grammar → Logit Bias → Steer → Sampler Chain
 *
 * @param handle Branch to modify
 * @param steer_fn Callback: void(llama_token_data_array&)
 * @param s Branch store
 * @throws std::runtime_error if handle is invalid
 *
 * @warning Callback may capture references — ensure their lifetime exceeds branch usage.
 *
 * @example Action deduplication in tree search
 * @code
 *   branch::set_steer(child, [&explored](llama_token_data_array& cur_p) {
 *     for (size_t i = 0; i < cur_p.size; ++i) {
 *       if (explored.count(cur_p.data[i].id)) {
 *         cur_p.data[i].logit = -INFINITY;
 *       }
 *     }
 *   });
 * @endcode
 */
inline void set_steer(
    BranchHandle handle,
    std::function<void(llama_token_data_array&)> steer_fn,
    BranchStore& s) {


  BranchState* state = s.get(handle);
  if (!state) {
    throw std::runtime_error("set_steer: invalid branch handle");
  }

  state->steer_fn = std::move(steer_fn);

  LLOYAL_LOG_DEBUG("[branch::set_steer] Set steer callback on handle=%u", handle);
}

/**
 * @brief Clear the steer callback from a branch
 *
 * @param handle Branch to modify
 * @param s Branch store
 * @throws std::runtime_error if handle is invalid
 */
inline void clear_steer(
    BranchHandle handle,
    BranchStore& s) {


  BranchState* state = s.get(handle);
  if (!state) {
    throw std::runtime_error("clear_steer: invalid branch handle");
  }

  state->steer_fn = nullptr;

  LLOYAL_LOG_DEBUG("[branch::clear_steer] Cleared steer callback on handle=%u", handle);
}

/**
 * @brief Replace a branch's sampler chain with new parameters
 *
 * Memoized: if the new params match the cached snapshot, this is a no-op.
 * Otherwise frees the old chain and creates a new one. An absent seed keeps
 * the seed the chain has — a call that names only a temperature compares
 * equal when nothing else changed, and a rebuild draws on the same seed, so
 * a seeded branch stays the branch it was seeded as.
 *
 * Primary use case: Entropy-based Dynamic Temperature (EDT), where temperature
 * changes per-token based on model uncertainty.
 *
 * @tparam P Any type satisfying the SamplingParamsLike concept
 * @param handle Branch to modify
 * @param params New sampling parameters; an absent seed keeps the chain's
 * @param s Branch store
 * @throws std::runtime_error if handle is invalid
 */
template <SamplingParamsLike P>
inline void set_sampler_params(BranchHandle handle, const P& params, BranchStore& s) {
  BranchState* state = s.get(handle);
  if (!state) {
    throw std::runtime_error("set_sampler_params: invalid branch handle");
  }

  CachedSamplingParams new_params = snapshot_params(params, state->cached_params.seed);
  if (new_params == state->cached_params && state->sampler_chain != 0) {
    return;  // Memoized — no rebuild needed
  }

  // Free old chain
  if (state->sampler_chain != 0) {
    s.free_sampler(state->sampler_chain);
  }

  // Create new chain, from the resolved record so the chain draws with the seed the cache says.
  state->sampler_chain = s.create_sampler(new_params, state->n_vocab);
  state->cached_params = new_params;
  ++state->revision;

  LLOYAL_LOG_DEBUG("[branch::set_sampler_params] Rebuilt chain on handle=%u temp=%.3f",
                   handle, new_params.temperature);
}

/**
 * @brief Replace a branch's grammar constraint
 *
 * Frees the old grammar (if any) and attaches a new one. Pass nullptr or
 * empty string to remove grammar constraints entirely.
 *
 * @param handle Branch to modify
 * @param model Llama model (for vocab)
 * @param grammar_str GBNF grammar string, or nullptr to remove
 * @param s Branch store
 * @throws std::runtime_error if handle is invalid
 */
inline void set_grammar(
    BranchHandle handle,
    const llama_model* model,
    const char* grammar_str,
    BranchStore& s) {
  BranchState* state = s.get(handle);
  if (!state) {
    throw std::runtime_error("set_grammar: invalid branch handle");
  }

  // Free old grammar
  if (state->grammar != 0) {
    s.free_grammar(state->grammar);
    state->grammar = 0;
  }
  state->grammar_sample_first = false;

  // Create new grammar if provided
  if (grammar_str && grammar_str[0] != '\0') {
    state->grammar = s.create_grammar(model, grammar_str);
  }
  ++state->revision;

  LLOYAL_LOG_DEBUG("[branch::set_grammar] %s grammar on handle=%u",
                   state->grammar != 0 ? "Set" : "Cleared", handle);
}

/**
 * @brief Set lazy grammar on a branch (unconstrained until trigger fires)
 *
 * Replaces any existing grammar. The lazy grammar accepts all tokens until
 * a trigger pattern or token fires, then constrains subsequent generation.
 *
 * @param handle Branch handle
 * @param model Llama model (for vocab)
 * @param grammar_str GBNF grammar string
 * @param trigger_patterns Regex patterns that activate the grammar
 * @param trigger_tokens Token IDs that activate the grammar
 * @param s Branch store
 * @throws std::runtime_error if handle is invalid
 */
inline void set_grammar_lazy(
    BranchHandle handle,
    const llama_model* model,
    const char* grammar_str,
    const std::vector<std::string>& trigger_patterns,
    const std::vector<llama_token>& trigger_tokens,
    BranchStore& s) {
  BranchState* state = s.get(handle);
  if (!state) {
    throw std::runtime_error("set_grammar_lazy: invalid branch handle");
  }

  if (state->grammar != 0) {
    s.free_grammar(state->grammar);
    state->grammar = 0;
  }
  state->grammar_sample_first = false;

  if (grammar_str && grammar_str[0] != '\0') {
    state->grammar = s.create_grammar_lazy(
        model, grammar_str, trigger_patterns, trigger_tokens);
  }
  ++state->revision;

  LLOYAL_LOG_DEBUG("[branch::set_grammar_lazy] %s grammar on handle=%u",
                   state->grammar != 0 ? "Set" : "Cleared", handle);
}

/**
 * @brief Choose how sample() consults the attached grammar
 *
 * Mask-first (the default) tests every vocabulary entry against the grammar before the sampler chain
 * runs, which is exact under top-k/top-p/min-p but costs a walk over the whole vocabulary per token.
 * Sample-first runs the chain on the raw candidates, asks the grammar about the one chosen token, and
 * only when it is refused falls back to the mask-first order for that token. Inside a free-text span of
 * a grammar the pick is almost always legal, so the mask is almost never built. The order is reset to
 * mask-first whenever a grammar is attached, so it has to be chosen after set_grammar()/set_grammar_lazy().
 *
 * @param handle Branch to configure
 * @param sample_first true for sample-then-check, false for mask-first
 * @param s Branch store
 */
inline void set_grammar_order(BranchHandle handle, bool sample_first, BranchStore& s) {
  BranchState* state = s.get(handle);
  if (!state) {
    throw std::runtime_error("set_grammar_order: invalid branch handle");
  }
  if (state->grammar_sample_first != sample_first) {
    state->grammar_sample_first = sample_first;
    ++state->revision;
  }
}

/**
 * @brief Prune a leaf branch (RESTRICT — throws if children exist)
 *
 * Evicts the KV lease and frees all resources via BranchStore::release().
 * If the branch has children, throws — use pruneSubtree() for CASCADE.
 *
 * @param handle Branch to prune (INVALID_HANDLE is a safe no-op)
 * @param s Branch store
 * @throws std::runtime_error if branch has children
 */
inline void prune(BranchHandle handle, BranchStore& s) {
  BranchState* state = s.get(handle);
  if (!state) return;
  if (!state->children.empty())
    throw std::runtime_error("prune: RESTRICT — branch has children. Use pruneSubtree() for CASCADE.");
  s.release(handle);
}

/**
 * @brief Prune a branch and all descendants (CASCADE — iterative post-order)
 *
 * Traverses the subtree rooted at h, collecting all descendants, then prunes
 * leaves-first so RESTRICT on prune() always passes.
 *
 * @param h Root of subtree to prune
 * @param s Branch store
 */
inline void pruneSubtree(BranchHandle h, BranchStore& s) {
  std::vector<BranchHandle> stack{h}, post_order;
  while (!stack.empty()) {
    BranchHandle cur = stack.back(); stack.pop_back();
    post_order.push_back(cur);
    BranchState* st = s.get(cur);
    if (st) for (auto child : st->children) stack.push_back(child);
  }
  for (auto it = post_order.rbegin(); it != post_order.rend(); ++it)
    prune(*it, s);
}

/**
 * @brief Reseed a branch's sampling PRNG, the way forks are made to diverge
 *
 * Only a stochastic chain (one ending in dist) has a PRNG; reseeding a greedy
 * chain would change nothing, so it is left alone. The cached params record
 * the new seed, so set_sampler_params() compares against the chain as it is.
 *
 * @param handle Branch to reseed
 * @param seed   New seed
 * @param s      Branch store
 * @throws std::runtime_error if handle is invalid
 */
inline void reseed_sampler(BranchHandle handle, uint32_t seed, BranchStore& s) {
  BranchState* state = s.get(handle);
  if (!state) {
    throw std::runtime_error("reseed_sampler: invalid branch handle");
  }
  if (!s.sampler_has_dist(state->sampler_chain)) return;
  sampler::reseed_chain(s.get_sampler_chain(state->sampler_chain), seed);
  state->cached_params.seed = seed;
  ++state->revision;
}

/**
 * @brief Fast-forward `parent` to `child`; see BranchStore::fast_forward()
 */
inline void fast_forward(BranchHandle parent, BranchHandle child, BranchStore& s) {
  s.fast_forward(parent, child);
}

/**
 * @brief Whether a failed decode left this branch's KV ahead of its books
 * @return true if poisoned (prune it and replay); false if intact or invalid
 */
inline bool is_poisoned(BranchHandle handle, BranchStore& s) {
  const BranchState* state = s.get(handle);
  return state && state->poisoned;
}

/**
 * @brief Force-copy the shared llama.cpp logits buffer into this branch's private snapshot.
 *
 * Copies the logits from the llama_context into the branch's internal buffer
 * without performing a decode.
 *
 * @warning The shared buffer contains logits from the LAST llama_decode() call.
 *          If another branch (or batched decode) ran since this branch's last decode,
 *          the snapshot will contain wrong logits. Only call this immediately after a
 *          single-branch decode for this handle. Prefer prefill()/step() which capture
 *          atomically.
 *
 * @param handle Branch to capture logits for
 * @param s Branch store
 * @throws std::runtime_error if handle is invalid, vocab size is zero,
 *         or no logits are available (no prior decode with logits enabled)
 *
 * @note Sets has_logits = true, enabling sample() and get_logits().
 */
inline void force_snapshot_logits(BranchHandle handle, BranchStore& s) {


  BranchState* state = s.get(handle);
  if (!state) {
    throw std::runtime_error("force_snapshot_logits: invalid branch handle");
  }

  state->capture_logits(-1);
  ++state->revision;
}

/**
 * @brief Decode multiple tokens and capture logits atomically (prompt prefill)
 *
 * Feeds tokens through the model in n_batch-sized chunks, advances the branch
 * position, and snapshots logits. After this call, sample() and get_logits()
 * are available.
 *
 * @param handle Branch to decode into
 * @param tokens Array of token IDs
 * @param n_tokens Number of tokens in the array
 * @param s Branch store
 * @throws std::runtime_error if handle is invalid, decode fails,
 *         or logits capture fails
 *
 * @note For single-token decode, prefer step() (zero heap allocation).
 */
inline void prefill(
    BranchHandle handle,
    const llama_token* tokens,
    size_t n_tokens,
    BranchStore& s) {


  BranchState* state = s.get(handle);
  if (!state) {
    throw std::runtime_error("prefill: invalid branch handle");
  }

  // Pass raw pointer directly - no vector copy needed
  int32_t committed = 0;
  if (const int32_t rc = decode::many(state->ctx, tokens, static_cast<int32_t>(n_tokens),
                                      state->position, state->n_batch, state->seq_id,
                                      &committed); rc != 0) {
    if (!decode::leaves_branch_intact(rc, committed > 0)) state->poison();
    throw decode::DecodeError(rc, committed > 0, "prefill: llama_decode failed");
  }

  state->position += static_cast<llama_pos>(n_tokens);
  s.add_cells_used(static_cast<uint32_t>(n_tokens));
  state->capture_logits(-1);
  ++state->revision;
}

/**
 * @brief Decode a single token and capture logits (generation step)
 *
 * Uses decode::one() which maintains a thread_local batch — heap-allocated
 * once per thread, reused across calls. No per-call allocation.
 *
 * @param handle Branch to decode into
 * @param token Token ID to decode
 * @param s Branch store
 * @throws std::runtime_error if handle is invalid, decode fails,
 *         or logits capture fails
 */
inline void step(
    BranchHandle handle,
    llama_token token,
    BranchStore& s) {


  BranchState* state = s.get(handle);
  if (!state) {
    throw std::runtime_error("step: invalid branch handle");
  }

  if (const int32_t rc = decode::one(state->ctx, token, state->position, state->seq_id, true); rc != 0) {
    if (!decode::leaves_branch_intact(rc, /*partial*/ false)) state->poison();
    throw decode::DecodeError(rc, /*partial*/ false, "step: llama_decode failed");
  }
  state->position += 1;
  s.add_cells_used(1);
  state->capture_logits(-1);
  ++state->revision;
}

/**
 * @brief Get the branch's captured logits snapshot
 *
 * Returns a pointer to the internal logits buffer (n_vocab floats).
 * Only valid after force_snapshot_logits(), prefill(), or step().
 *
 * @param handle Branch to read logits from
 * @param s Branch store
 * @return Pointer to n_vocab floats, or nullptr if no logits captured
 */
inline const float* get_logits(BranchHandle handle, BranchStore& s) {


  const BranchState* state = s.get(handle);
  // Must check has_logits, not just empty() - buffer is pre-allocated in create()
  if (!state || !state->has_logits) {
    return nullptr;
  }

  return state->logits_snapshot.data();
}

/**
 * @brief Overwrite a branch's logits_snapshot with caller-provided values
 *
 * Copies `data.size()` floats into `state->logits_snapshot`. The branch's KV
 * state is unchanged — only the cached next-token distribution is replaced.
 * After this call, `sample()` / `produce()` on this branch reads the supplied
 * values (then runs the branch's sampler chain on top: grammar, logit_bias,
 * steer, temperature, etc.).
 *
 * Companion to `get_logits()`: read out, compute, write back. Use cases include
 * distributions computed in JS/TS, save/restore patterns across decision
 * points, and custom merge rules that aren't covered by `BranchStore::merge_logits`.
 *
 * @param handle Branch to write to
 * @param data   Span of n_vocab floats (must match branch's vocab size)
 * @param s      Branch store
 * @throws std::runtime_error if handle invalid or data length mismatches n_vocab
 */
inline void set_logits(BranchHandle handle, std::span<const float> data, BranchStore& s) {
  BranchState* state = s.get(handle);
  if (!state) {
    throw std::runtime_error("set_logits: invalid handle");
  }
  if (state->n_vocab <= 0) {
    throw std::runtime_error("set_logits: invalid vocab size");
  }
  if (static_cast<int32_t>(data.size()) != state->n_vocab) {
    throw std::runtime_error(
        "set_logits: data length (" + std::to_string(data.size()) +
        ") does not match branch n_vocab (" + std::to_string(state->n_vocab) + ")");
  }

  std::memcpy(state->logits_snapshot.data(), data.data(),
              state->n_vocab * sizeof(float));
  state->has_logits = true;
  ++state->revision;
}

/**
 * @brief Read selected logit values from a branch's snapshot
 *
 * Reads logit values at the given vocab indices from `state->logits_snapshot`
 * into the provided output buffer. Use when only a few logit values are needed
 * (rerank yes/no probe, entailment scoring, semantic-entropy reads) instead of
 * copying n_vocab floats out via `get_logits()`.
 *
 * Reads from `state->logits_snapshot` (per-branch persistent snapshot) — NOT
 * from `logits::get(ctx, ...)` (which uses flattened cursor indexing and whose
 * pointer's lifetime ends at the next decode). Handle-addressed, decode-order
 * -immune, concurrency-safe by virtue of being branch-local.
 *
 * @param handle  Branch to read from
 * @param indices Vocab indices to read (Int32Array from JS through N-API)
 * @param out     Output span; same length as indices
 * @param s       Branch store
 * @throws std::runtime_error if handle invalid, no logits captured, sizes
 *                            mismatch, or any index is out of [0, n_vocab)
 */
inline void get_logits_at(BranchHandle handle,
                          std::span<const int32_t> indices,
                          std::span<float> out,
                          BranchStore& s) {
  if (indices.size() != out.size()) {
    throw std::runtime_error("get_logits_at: indices/out size mismatch");
  }
  const BranchState* state = s.get(handle);
  if (!state) {
    throw std::runtime_error("get_logits_at: invalid handle");
  }
  if (!state->has_logits) {
    throw std::runtime_error("get_logits_at: no captured logits for handle");
  }
  const int32_t n_vocab = state->n_vocab;
  const float* logits = state->logits_snapshot.data();
  for (size_t i = 0; i < indices.size(); ++i) {
    const int32_t idx = indices[i];
    // Bounds check: indices arrive from JS Int32Array via N-API — must validate
    // against n_vocab to prevent native OOB reads driven by JS-controlled offsets.
    if (idx < 0 || idx >= n_vocab) {
      throw std::runtime_error("get_logits_at: index out of range");
    }
    out[i] = logits[idx];
  }
}

/**
 * @brief Sample a token from the branch's captured logits
 *
 * Applies modifiers in order: Grammar → Logit Bias → Steer → Sampler Chain,
 * then selects a token. With grammar_sample_first the grammar moves to the end as a check of the one
 * chosen token, and the full order runs only when that check refuses it. Also records filtered
 * candidates for metrics.
 *
 * Requires prior force_snapshot_logits(), prefill(), or step().
 *
 * @param handle Branch to sample from
 * @param s Branch store
 * @return Sampled token ID, or -1 if no logits captured or sampling fails
 *
 * @note Call accept_token() after sampling to advance grammar and penalty state.
 */
inline llama_token sample(BranchHandle handle, BranchStore& s) {


  BranchState* state = s.get(handle);
  llama_sampler* chain = state ? s.get_sampler_chain(state->sampler_chain) : nullptr;
  if (!state || !chain) {
    return -1;
  }

  // Must have logits captured before sampling
  if (!state->has_logits) {
    LLOYAL_LOG_DEBUG("[branch::sample] No logits captured - call prefill()/step() first");
    return -1;
  }

  llama_sampler* gram = s.get_grammar_sampler(state->grammar);

  // The candidate array is rebuilt from the branch's own logits snapshot for every pass, so a pass that
  // decided nothing (a refused pick) costs one more fill, never another decode.
  auto fill = [&]() -> llama_token_data_array {
    for (int i = 0; i < state->n_vocab; i++) {
      state->candidates_buffer[i] = llama_token_data{
          static_cast<llama_token>(i),
          state->logits_snapshot[i],
          0.0f};
    }
    return llama_token_data_array{
        state->candidates_buffer.data(),
        static_cast<size_t>(state->n_vocab),
        -1,
        false};
  };

  // One pass of the modifiers after the (optional) grammar mask: Logit Bias → Steer → Sampler Chain.
  auto shape = [&](llama_token_data_array& cur_p, bool mask_with_grammar) -> llama_token {
    if (mask_with_grammar && gram) {
      grammar::apply(gram, &cur_p);
    }

    // Logit bias — O(n_biases) via direct index (candidates are in token-ID order; grammar::apply
    // preserves order)
    if (!state->logit_bias.empty()) {
      for (const auto& bias : state->logit_bias) {
        if (bias.token >= 0 && bias.token < state->n_vocab) {
          cur_p.data[bias.token].logit += bias.bias;
        }
      }
    }

    if (state->steer_fn) {
      try {
        state->steer_fn(cur_p);
      } catch (const std::exception& e) {
        LLOYAL_LOG_DEBUG("[branch::sample] Steer exception: %s", e.what());
        // Continue sampling without steer on exception
      }
    }

    sampler::apply(chain, &cur_p);
    return cur_p.selected == -1 ? -1 : cur_p.data[cur_p.selected].id;
  };

  // Does the grammar admit this one token? One-element apply: the grammar decodes one piece instead of
  // the whole vocabulary, and apply() reads the parser state without advancing it.
  auto admits = [&](llama_token token) -> bool {
    llama_token_data single{token, 0.0f, 0.0f};
    llama_token_data_array one{&single, 1, -1, false};
    grammar::apply(gram, &one);
    return one.data[0].logit != -INFINITY;
  };

  llama_token_data_array cur_p = fill();
  const bool sample_first = gram && state->grammar_sample_first;
  llama_token token = shape(cur_p, /*mask_with_grammar=*/!sample_first);

  if (sample_first && token != -1 && !admits(token)) {
    // Refused: take the exact order for this token.
    cur_p = fill();
    token = shape(cur_p, /*mask_with_grammar=*/true);
  }
  ++state->revision;  // the chain ran: its PRNG may have advanced

  if (token == -1) {
    return -1;
  }

  // Capture filtered candidates for sampling metrics: the distribution the token was actually drawn from.
  state->last_token = token;
  state->last_candidates.clear();
  state->last_candidates.reserve(cur_p.size);

  for (size_t i = 0; i < cur_p.size; i++) {
    state->last_candidates.push_back(cur_p.data[i]);
  }

  return token;
}

/**
 * @brief Accept a sampled token, advancing grammar and sampler state
 *
 * Updates:
 * - Grammar parser state (if grammar is attached)
 * - Sampler chain penalty tracking (repetition/frequency penalties)
 * - Model-level perplexity (from raw logits, if available)
 * - Sampling-level perplexity (from filtered candidate distribution)
 *
 * @param handle Branch that produced the token
 * @param token Token ID returned by sample()
 * @param s Branch store
 *
 * @note Safe to call with invalid handle (silent no-op).
 */
inline void accept_token(
    BranchHandle handle,
    llama_token token,
    BranchStore& s) {


  BranchState* state = s.get(handle);
  if (!state) return;
  ++state->revision;

  // Accept in grammar (via anti-corruption layer)
  llama_sampler* gram = s.get_grammar_sampler(state->grammar);
  if (gram) {
    grammar::accept(gram, token);
  }

  // Accept in sampler chain for penalty tracking (via anti-corruption layer)
  llama_sampler* chain = s.get_sampler_chain(state->sampler_chain);
  if (chain) {
    sampler::accept(chain, token);
  }

  // Update model-level perplexity (from raw logits)
  // Guard on has_logits to avoid computing surprisal from zero-filled buffer
  if (state->metrics != 0 && state->has_logits) {
    float ms = metrics::model_surprisal(
        state->logits_snapshot.data(), state->n_vocab, token);
    s.add_model_surprisal(state->metrics, ms);
  }

  // Update sampling-level perplexity (from filtered candidates)
  if (state->metrics != 0 && !state->last_candidates.empty() &&
      token == state->last_token) {
    // Extract filtered logits and IDs from candidates
    std::vector<float> candidate_logits;
    std::vector<int32_t> candidate_ids;
    candidate_logits.reserve(state->last_candidates.size());
    candidate_ids.reserve(state->last_candidates.size());

    for (const auto& cand : state->last_candidates) {
      candidate_logits.push_back(cand.logit);
      candidate_ids.push_back(cand.id);
    }

    // Compute sampling-level surprisal
    float ss = metrics::sampling_surprisal(
        candidate_logits.data(),
        candidate_ids.data(),
        static_cast<int>(candidate_logits.size()),
        token
    );
    s.add_sampling_surprisal(state->metrics, ss);
  }
}

/**
 * @brief Apply grammar constraints to an external logits buffer
 *
 * Sets logits of grammar-illegal tokens to -INFINITY in the provided buffer.
 * Uses the branch's internal candidates_buffer as scratch space when vocab
 * sizes match; allocates a temporary buffer otherwise.
 *
 * @param handle Branch with grammar to apply
 * @param logits Logits buffer to modify in place (n_vocab floats)
 * @param n_vocab Number of entries in the logits buffer
 * @param s Branch store
 *
 * @note No-op if handle is invalid or branch has no grammar attached.
 */
inline void apply_grammar(
    BranchHandle handle,
    float* logits,
    int n_vocab,
    BranchStore& s) {


  BranchState* state = s.get(handle);
  llama_sampler* gram = state ? s.get_grammar_sampler(state->grammar) : nullptr;
  if (!state || !gram) return;

  // Use pre-allocated candidates buffer if size matches, otherwise allocate
  std::vector<llama_token_data>* candidates_ptr;
  std::vector<llama_token_data> temp_buffer;

  if (n_vocab == state->n_vocab && !state->candidates_buffer.empty()) {
    candidates_ptr = &state->candidates_buffer;
  } else {
    temp_buffer.resize(n_vocab);
    candidates_ptr = &temp_buffer;
  }

  auto& candidates = *candidates_ptr;
  for (int i = 0; i < n_vocab; i++) {
    candidates[i] = llama_token_data{
        static_cast<llama_token>(i), logits[i], 0.0f};
  }

  llama_token_data_array cur_p = {
      candidates.data(),
      static_cast<size_t>(n_vocab),
      -1,
      false};

  grammar::apply(gram, &cur_p);

  // Copy masked logits back
  for (int i = 0; i < n_vocab; i++) {
    logits[i] = candidates[i].logit;
  }
}

/**
 * @brief Get grammar-legal tokens with renormalized probabilities
 *
 * Returns (token, probability) pairs for tokens that pass grammar constraints.
 * Probabilities are softmax-normalized over the legal set only (sum to 1.0).
 *
 * Essential for policy priors in tree search: priors must only cover legal moves.
 *
 * @param handle Branch with captured logits and optional grammar
 * @param s Branch store
 * @return Vector of (token_id, probability) pairs, empty if no logits or no legal tokens
 *
 * @note If no grammar is attached, all tokens with finite logits are included.
 */
inline std::vector<std::pair<llama_token, float>> get_legal_priors(
    BranchHandle handle,
    BranchStore& s) {


  BranchState* state = s.get(handle);
  if (!state || !state->has_logits) {
    return {};
  }

  // Reuse pre-allocated candidates buffer
  for (int i = 0; i < state->n_vocab; i++) {
    state->candidates_buffer[i] = llama_token_data{
        static_cast<llama_token>(i),
        state->logits_snapshot[i],
        0.0f};
  }

  llama_token_data_array cur_p = {
      state->candidates_buffer.data(),
      static_cast<size_t>(state->n_vocab),
      -1,
      false};

  // Apply grammar to mask illegal tokens
  llama_sampler* gram = s.get_grammar_sampler(state->grammar);
  if (gram) {
    grammar::apply(gram, &cur_p);
  }

  // Collect legal candidates (logit is finite after grammar masking)
  // Grammar masking sets illegal tokens to -INFINITY
  std::vector<std::pair<llama_token, float>> legal_priors;
  float max_logit = -std::numeric_limits<float>::infinity();

  for (size_t i = 0; i < cur_p.size; i++) {
    if (std::isfinite(cur_p.data[i].logit)) {  // Not masked
      legal_priors.emplace_back(cur_p.data[i].id, cur_p.data[i].logit);
      if (cur_p.data[i].logit > max_logit) {
        max_logit = cur_p.data[i].logit;
      }
    }
  }

  if (legal_priors.empty()) {
    return {};
  }

  // Compute softmax over legal moves only (numerically stable)
  float sum_exp = 0.0f;
  for (auto& [token, logit] : legal_priors) {
    float exp_val = std::exp(logit - max_logit);
    logit = exp_val;  // Temporarily store exp value
    sum_exp += exp_val;
  }

  // Normalize to probabilities
  for (auto& [token, prob] : legal_priors) {
    prob /= sum_exp;
  }

  return legal_priors;
}

/**
 * @brief Compute log-sum-exp over grammar-legal logits
 *
 * Returns log(sum(exp(logit_i))) over tokens that pass grammar constraints.
 * Use for efficient per-token prior computation:
 *   P(token) = exp(logit[token] - logsumexp)
 *
 * Numerically stable (max-subtraction trick).
 *
 * @param handle Branch with captured logits and optional grammar
 * @param s Branch store
 * @return Log-sum-exp value, or -INFINITY if no legal tokens or invalid state
 *
 * @see get_token_prior_assume_legal() for O(1) per-token prior using this value
 */
inline float get_legal_logsumexp(BranchHandle handle, BranchStore& s) {


  BranchState* state = s.get(handle);
  if (!state || !state->has_logits) {
    return -std::numeric_limits<float>::infinity();
  }

  // Reuse pre-allocated candidates buffer
  for (int i = 0; i < state->n_vocab; i++) {
    state->candidates_buffer[i] = llama_token_data{
        static_cast<llama_token>(i),
        state->logits_snapshot[i],
        0.0f};
  }

  llama_token_data_array cur_p = {
      state->candidates_buffer.data(),
      static_cast<size_t>(state->n_vocab),
      -1,
      false};

  // Apply grammar to mask illegal tokens
  llama_sampler* gram = s.get_grammar_sampler(state->grammar);
  if (gram) {
    grammar::apply(gram, &cur_p);
  }

  // Numerically stable logsumexp over legal tokens (finite logits only)
  float max_logit = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < cur_p.size; i++) {
    if (std::isfinite(cur_p.data[i].logit) && cur_p.data[i].logit > max_logit) {
      max_logit = cur_p.data[i].logit;
    }
  }

  if (!std::isfinite(max_logit)) {
    return -std::numeric_limits<float>::infinity();  // No legal tokens
  }

  float sum_exp = 0.0f;
  for (size_t i = 0; i < cur_p.size; i++) {
    if (std::isfinite(cur_p.data[i].logit)) {
      sum_exp += std::exp(cur_p.data[i].logit - max_logit);
    }
  }

  return max_logit + std::log(sum_exp);
}

/**
 * @brief Check if a token is legal under grammar constraints
 *
 * Uses a 1-element candidate array for O(grammar_complexity) check
 * instead of the O(n_vocab) full scan used by get_legal_priors().
 *
 * @param handle Branch with optional grammar
 * @param token Token ID to check
 * @param s Branch store
 * @return true if token is legal (or no grammar attached), false if illegal
 */
inline bool is_token_legal(
    BranchHandle handle,
    llama_token token,
    BranchStore& s) {


  BranchState* state = s.get(handle);
  if (!state || token < 0 || token >= state->n_vocab) {
    return false;
  }

  // No grammar = all tokens legal
  llama_sampler* gram = s.get_grammar_sampler(state->grammar);
  if (!gram) {
    return true;
  }

  // Build 1-element candidate array (stack allocated, no heap)
  llama_token_data single_candidate = {
      token,
      state->has_logits ? state->logits_snapshot[token] : 0.0f,
      0.0f
  };

  llama_token_data_array cur_p = {
      &single_candidate,
      1,
      -1,
      false
  };

  // Apply grammar - will set logit to -INFINITY if illegal
  grammar::apply(gram, &cur_p);

  return std::isfinite(single_candidate.logit);
}

/**
 * @brief Compute prior probability for a token known to be grammar-legal
 *
 * O(1) operation — use in search inner loops where sample() already enforced grammar.
 * Does NOT validate grammar legality; caller must ensure token is legal.
 *
 * @param handle Branch with captured logits
 * @param token Token ID (must be legal under grammar)
 * @param logsumexp Pre-computed value from get_legal_logsumexp()
 * @param s Branch store
 * @return Probability in [0, 1], or 0 if state is invalid
 *
 * @see get_token_prior() for a safe version that checks grammar legality
 */
inline float get_token_prior_assume_legal(
    BranchHandle handle,
    llama_token token,
    float logsumexp,
    BranchStore& s) {


  BranchState* state = s.get(handle);
  if (!state || !state->has_logits || token < 0 || token >= state->n_vocab) {
    return 0.0f;
  }

  float logit = state->logits_snapshot[token];
  return std::exp(logit - logsumexp);
}

/**
 * @brief Compute prior probability for a token, checking grammar legality first
 *
 * O(grammar_complexity) — uses is_token_legal() before computing the prior.
 * Safe for ad-hoc callers who don't know whether the token is grammar-legal.
 *
 * @param handle Branch with captured logits and optional grammar
 * @param token Token ID to compute prior for
 * @param logsumexp Pre-computed value from get_legal_logsumexp()
 * @param s Branch store
 * @return Probability in [0, 1], or 0 if token is illegal
 *
 * @note For search inner loops, prefer get_token_prior_assume_legal() since
 *       sample() already enforces grammar constraints.
 */
inline float get_token_prior(
    BranchHandle handle,
    llama_token token,
    float logsumexp,
    BranchStore& s) {
  if (!is_token_legal(handle, token, s)) {
    return 0.0f;
  }
  return get_token_prior_assume_legal(handle, token, logsumexp, s);
}

// ===== STATE ACCESSORS =====


/**
 * @brief Get the branch's current decode position
 * @param handle Branch handle
 * @param s Branch store
 * @return Token position, or -1 if handle is invalid
 */
inline llama_pos get_position(BranchHandle handle, BranchStore& s) {

  const BranchState* state = s.get(handle);
  return state ? state->position : -1;
}

/**
 * @brief Get the highest KV position currently occupied by a branch's sequence (-1 when inactive)
 * @param handle Branch handle
 * @param s Branch store
 * @return Highest occupied position, or -1
 */
inline llama_pos get_max_position(BranchHandle handle, BranchStore& s) {
  const BranchState* state = s.get(handle);
  if (!state || state->seq_id == NO_LEASE) return -1;
  return kv::pos_max(state->ctx, state->seq_id);
}

/**
 * @brief Get the branch's fork head (parent position at fork time)
 * @param handle Branch handle
 * @param s Branch store
 * @return Fork head position (0 for root branches or invalid handles)
 */
inline llama_pos get_fork_head(BranchHandle handle, BranchStore& s) {
  const BranchState* state = s.get(handle);
  return state ? state->fork_head : 0;
}

/**
 * @brief Get model-level perplexity (from raw logits)
 *
 * Returns perplexity computed from the full logit distribution before any
 * sampler filtering. For the distribution actually sampled from, use
 * get_sampling_perplexity().
 *
 * @param handle Branch handle
 * @param s Branch store
 * @return Model perplexity, or INFINITY if no tokens accepted
 */
inline float get_perplexity(BranchHandle handle, BranchStore& s) {

  const BranchState* state = s.get(handle);
  if (!state || state->metrics == 0) {
    return std::numeric_limits<float>::infinity();
  }
  return s.get_model_ppl(state->metrics);
}

/**
 * @brief Get sampling-level perplexity (from filtered distribution)
 *
 * Returns perplexity from the distribution actually sampled from
 * (after top-k/p/temp/penalties). Useful for policy priors and
 * monitoring sampler chain impact.
 *
 * @param handle Branch handle
 * @param s Branch store
 * @return Sampling-level perplexity, or INFINITY if no tokens accepted
 */
inline float get_sampling_perplexity(BranchHandle handle, BranchStore& s) {

  const BranchState* state = s.get(handle);
  if (!state || state->metrics == 0) {
    return std::numeric_limits<float>::infinity();
  }
  return s.get_sampling_ppl(state->metrics);
}

/**
 * @brief Get the last sampled token's prior from the filtered distribution
 *
 * Returns P(token) from the post-filter sampling distribution.
 * This is the correct prior for UCT-family algorithms since it matches what was actually sampled.
 *
 * @param handle Branch handle
 * @param s Branch store
 * @return Probability of last sampled token in [0, 1], or 0 if unavailable
 */
inline float get_last_sampling_prior(BranchHandle handle, BranchStore& s) {

  const BranchState* state = s.get(handle);

  if (!state || state->last_candidates.empty() || state->last_token < 0) {
    return 0.0f;
  }

  // Extract candidates
  std::vector<float> candidate_logits;
  std::vector<int32_t> candidate_ids;
  candidate_logits.reserve(state->last_candidates.size());
  candidate_ids.reserve(state->last_candidates.size());

  for (const auto& cand : state->last_candidates) {
    candidate_logits.push_back(cand.logit);
    candidate_ids.push_back(cand.id);
  }

  // Compute surprisal from filtered distribution
  float surprisal = metrics::sampling_surprisal(
      candidate_logits.data(),
      candidate_ids.data(),
      static_cast<int>(candidate_logits.size()),
      state->last_token
  );

  // Convert to probability: P = exp(-surprisal)
  return std::exp(-surprisal);
}

/**
 * @brief Get the branch's vocabulary size
 * @param handle Branch handle
 * @param s Branch store
 * @return Vocabulary size, or 0 if handle is invalid
 */
inline int get_n_vocab(BranchHandle handle, BranchStore& s) {

  const BranchState* state = s.get(handle);
  return state ? state->n_vocab : 0;
}


// ===== RAII WRAPPER =====

/**
 * @brief RAII wrapper around BranchHandle for automatic resource management
 *
 * Move-only value type. Destructor calls pruneSubtree() (CASCADE).
 * Use prune() for RESTRICT (leaf-only) cleanup.
 *
 * @example Basic usage
 * @code
 *   store.init_tenancy(ctx);
 *   Branch root = Branch::create(ctx, model, store, pos, params);
 *   Branch child = root.fork();
 *
 *   child.step(token);
 *   auto next = child.sample();
 *   child.accept(next);
 * @endcode
 */
class Branch {
public:
  Branch() : store_(nullptr), handle_(INVALID_HANDLE) {}

  Branch(BranchStore* store, BranchHandle handle)
      : store_(store), handle_(handle) {}

  /// Destructor — CASCADE prunes entire subtree
  ~Branch() {
    if (handle_ != INVALID_HANDLE && store_) {
      branch::pruneSubtree(handle_, *store_);
    }
  }

  Branch(Branch&& other) noexcept
      : store_(other.store_), handle_(other.handle_) {
    other.handle_ = INVALID_HANDLE;
  }

  Branch& operator=(Branch&& other) noexcept {
    if (this != &other) {
      if (handle_ != INVALID_HANDLE && store_) {
        branch::pruneSubtree(handle_, *store_);
      }
      store_ = other.store_;
      handle_ = other.handle_;
      other.handle_ = INVALID_HANDLE;
    }
    return *this;
  }

  Branch(const Branch&) = delete;
  Branch& operator=(const Branch&) = delete;

  /// Factory: allocates slot + lease from store
  template <SamplingParamsLike P>
  static Branch create(
      llama_context* ctx,
      const llama_model* model,
      BranchStore& store,
      llama_pos start_pos,
      const P& params,
      int n_batch = DEFAULT_N_BATCH,
      const char* grammar_str = nullptr,
      boundaries::BoundaryTracker* boundary_tracker = nullptr) {
    BranchHandle h = branch::create(ctx, model, store, start_pos, params, n_batch, grammar_str, boundary_tracker);
    return Branch(&store, h);
  }

  /// Fork: allocates slot + lease, records topology edge
  Branch fork() {
    BranchHandle h = branch::fork(handle_, *store_);
    return Branch(store_, h);
  }

  /// RESTRICT prune (throws if children exist)
  void prune() {
    branch::prune(handle_, *store_);
    handle_ = INVALID_HANDLE;
  }

  /// CASCADE prune — removes entire subtree
  void pruneSubtree() {
    branch::pruneSubtree(handle_, *store_);
    handle_ = INVALID_HANDLE;
  }

  /// @brief Force-copy shared logits buffer into this branch's snapshot
  /// @copydetails branch::force_snapshot_logits()
  void force_snapshot_logits() {
    branch::force_snapshot_logits(handle_, *store_);
  }

  /// @brief Decode multiple tokens and capture logits atomically (prompt injection)
  /// @param tokens Array of token IDs
  /// @param n Number of tokens
  void prefill(const llama_token* tokens, size_t n) {
    branch::prefill(handle_, tokens, n, *store_);
  }

  /// @brief Decode one token and capture logits (generation step)
  /// @param token Token ID to decode
  void step(llama_token token) {
    branch::step(handle_, token, *store_);
  }

  /// @brief Get the branch's captured logits snapshot
  /// @return Pointer to n_vocab floats, or nullptr if no logits captured
  const float* logits() const {
    return branch::get_logits(handle_, *store_);
  }

  /// @brief Sample a token from captured logits
  /// @return Sampled token ID, or -1 if no logits captured
  /// @see accept() to advance state after sampling
  llama_token sample() {
    return branch::sample(handle_, *store_);
  }

  /// @brief Accept a token — advance grammar, penalty window, and metrics
  /// @param token Token to accept (from sample())
  void accept(llama_token token) {
    branch::accept_token(handle_, token, *store_);
  }

  /// @brief Check if a token is end-of-generation for this branch's model
  bool is_eog(llama_token token) const {
    const BranchState* st = store_ ? store_->get(handle_) : nullptr;
    return st && st->model ? tokenizer::is_eog(st->model, token) : false;
  }

  /// @brief Replace sampler chain with new parameters (memoized)
  /// @see branch::set_sampler_params()
  template <SamplingParamsLike P>
  void setSamplerParams(const P& params) {
    branch::set_sampler_params(handle_, params, *store_);
  }

  /// @brief Replace grammar constraint (nullptr/empty to remove)
  /// @see branch::set_grammar()
  void setGrammar(const char* grammar_str) {
    const BranchState* st = store_ ? store_->get(handle_) : nullptr;
    branch::set_grammar(handle_, st ? st->model : nullptr, grammar_str, *store_);
  }

  // ===== ACCESSORS =====

  /// @brief Current decode position (token count)
  llama_pos position() const { return branch::get_position(handle_, *store_); }
  /// @brief Parent's position at fork time (0 for root branches)
  llama_pos forkHead() const { return branch::get_fork_head(handle_, *store_); }
  /// @brief Model-level perplexity (from raw logits, pre-filter)
  float perplexity() const { return branch::get_perplexity(handle_, *store_); }
  /// @brief Vocabulary size
  int n_vocab() const { return branch::get_n_vocab(handle_, *store_); }
  /// @brief True if this Branch holds a valid handle
  bool valid() const { return handle_ != INVALID_HANDLE; }
  /// @brief Underlying opaque handle (for interop with free functions)
  BranchHandle handle() const { return handle_; }

  // ===== TOPOLOGY =====

  /// @brief Parent branch handle, or INVALID_HANDLE if root
  BranchHandle parentHandle() const { return store_ ? store_->parent(handle_) : INVALID_HANDLE; }
  /// @brief Child branch handles (empty if leaf)
  const std::vector<BranchHandle>& childHandles() const {
    static const std::vector<BranchHandle> empty;
    return store_ ? store_->children(handle_) : empty;
  }
  /// @brief True if this branch has no children
  bool isLeaf() const { return store_ ? store_->isLeaf(handle_) : true; }
  /// @brief True if this branch holds a KV lease
  bool isActive() const { return store_ ? store_->isActive(handle_) : false; }

private:
  BranchStore* store_;
  BranchHandle handle_;
};

}  // namespace lloyal::branch
