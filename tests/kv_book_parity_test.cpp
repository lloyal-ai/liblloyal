/**
 * KV book parity: the pressure books a BranchStore keeps must equal the live
 * ranges its branches own, across every token/embedding/fork/fast-forward/
 * retain/prune path, and refusals must move nothing.
 *
 * These are baseline safety-net tests for the native eviction work: they pin
 * today's accounting before branch.hpp changes, and the same invariants carry
 * forward when eviction adds its own counter and ledger.
 */
#include <algorithm>
#include <cstdint>
#include <doctest/doctest.h>
#include <lloyal/branch.hpp>
#include <span>
#include <stdexcept>
#include <vector>

using namespace lloyal::branch;

namespace {

struct TestParams {
  float temperature = 0.8f;
  int32_t top_k = 40;
  float top_p = 0.95f;
  float min_p = 0.05f;
  float typical_p = 1.0f;
  float penalty_repeat = 1.0f;
  float penalty_freq = 0.0f;
  float penalty_present = 0.0f;
  int32_t penalty_last_n = 64;
  uint32_t seed = 42;
};

struct Fixture {
  BranchStore store{16};
  llama_context *ctx = reinterpret_cast<llama_context *>(0x1000);
  llama_model *model = reinterpret_cast<llama_model *>(0x2000);

  Fixture() {
    resetStubConfig();
    llamaStubConfig().vocab_size_value = 8;
    llamaStubConfig().logits.assign(8, 0.0f);
    store.init_tenancy(ctx);
  }

  BranchHandle create(llama_pos start = 0, int n_batch = 512) {
    BranchHandle h =
        lloyal::branch::create(ctx, model, store, start, TestParams{}, n_batch);
    REQUIRE(h != INVALID_HANDLE);
    return h;
  }

  void tokens(BranchHandle h, int n) {
    std::vector<llama_token> toks(static_cast<size_t>(n), 1);
    DecodeScatterItem item{h, std::span<const llama_token>(toks)};
    store.decode_scatter(std::span<const DecodeScatterItem>(&item, 1));
  }

  void step_one(BranchHandle h) {
    DecodeEachItem item{h, 1};
    store.decode_each(std::span<const DecodeEachItem>(&item, 1));
  }

  void rows(BranchHandle h, int n_rows, int n_pos) {
    const int nppe = 1, n_embd = 2;
    std::vector<float> data(static_cast<size_t>(n_rows) * n_embd, 0.25f);
    std::vector<llama_pos> pos(static_cast<size_t>(n_rows) * nppe, 0);
    store.decode_embd(h, data.data(), n_rows, n_embd, n_pos, pos.data(), nppe,
                      false, false);
  }
};

/** The cells a branch owns: its range above fork_head plus its own embedding
 * slack. */
uint32_t owned(const BranchState &st) {
  return static_cast<uint32_t>(
             std::max<llama_pos>(0, st.position - st.fork_head)) +
         st.img_slack_own;
}

/** Books equal the sum of live branch ownership, and pressure is the context
 * minus that sum. */
void check_books(Fixture &f, std::initializer_list<BranchHandle> live) {
  uint32_t expected = 0;
  for (BranchHandle h : live) {
    BranchState *st = f.store.get(h);
    if (!st)
      continue;
    CHECK(st->position >= st->fork_head);
    CHECK(st->img_slack_own <= st->img_slack_total);
    expected += owned(*st);
  }
  const auto p = f.store.kv_pressure();
  CHECK(p.cells_used == expected);
  CHECK(p.remaining == (p.n_ctx > expected ? p.n_ctx - expected : 0));
}

void clear_kv_flags() {
  auto &c = llamaStubConfig();
  c.seq_rm_called = c.seq_cp_called = c.seq_keep_called = false;
  c.seq_rm_call_count = c.seq_cp_call_count = c.seq_keep_call_count = 0;
}

struct StateSnapshot {
  llama_pos position, fork_head;
  uint64_t revision, fork_revision;
  uint32_t slack_own, slack_total;
  bool poisoned;
  llama_seq_id seq;
};

StateSnapshot snapshot(const BranchState &st) {
  return {st.position,      st.fork_head,       st.revision, st.fork_revision,
          st.img_slack_own, st.img_slack_total, st.poisoned, st.seq_id};
}

void check_same(const StateSnapshot &a, const StateSnapshot &b) {
  CHECK(a.position == b.position);
  CHECK(a.fork_head == b.fork_head);
  CHECK(a.revision == b.revision);
  CHECK(a.fork_revision == b.fork_revision);
  CHECK(a.slack_own == b.slack_own);
  CHECK(a.slack_total == b.slack_total);
  CHECK(a.poisoned == b.poisoned);
  CHECK(a.seq == b.seq);
}

void check_same(const BranchState &st, const StateSnapshot &b) {
  check_same(snapshot(st), b);
}

} // namespace

TEST_CASE("kv book parity: live ranges sum to cells_used across decode, fork "
          "and prune") {
  Fixture f;
  BranchHandle root = f.create();
  f.tokens(root, 5);
  check_books(f, {root});
  CHECK(f.store.kv_pressure().cells_used == 5);

  BranchHandle child = fork(root, f.store);
  REQUIRE(child != INVALID_HANDLE);
  check_books(f, {root, child});
  CHECK(f.store.get(child)->fork_head == 5);
  CHECK(f.store.get(child)->img_slack_own == 0);
  CHECK(f.store.get(child)->img_slack_total == 0);
  CHECK(f.store.kv_pressure().cells_used == 5);

  f.tokens(child, 3);
  check_books(f, {root, child});
  CHECK(f.store.kv_pressure().cells_used == 8);

  BranchHandle grandchild = fork(child, f.store);
  REQUIRE(grandchild != INVALID_HANDLE);
  f.tokens(grandchild, 2);
  check_books(f, {root, child, grandchild});
  CHECK(f.store.kv_pressure().cells_used == 10);

  prune(grandchild, f.store);
  check_books(f, {root, child});
  CHECK(f.store.kv_pressure().cells_used == 8);

  prune(child, f.store);
  check_books(f, {root});
  CHECK(f.store.kv_pressure().cells_used == 5);

  prune(root, f.store);
  CHECK(f.store.kv_pressure().cells_used == 0);
}

TEST_CASE("kv book parity: fast_forward conserves cells and moves embedding "
          "slack exactly") {
  Fixture f;
  BranchHandle root = f.create();
  f.rows(root, 16, 4); // 16 cells, 4 positions, 12 slack
  check_books(f, {root});
  CHECK(f.store.get(root)->position == 4);
  CHECK(f.store.get(root)->img_slack_own == 12);
  CHECK(f.store.kv_pressure().cells_used == 16);

  BranchHandle sibling = fork(root, f.store);
  REQUIRE(sibling != INVALID_HANDLE);
  BranchHandle child = fork(root, f.store);
  REQUIRE(child != INVALID_HANDLE);

  f.rows(child, 8, 2); // +6 slack, position 6
  f.tokens(child, 2);  // position 8
  check_books(f, {root, sibling, child});
  CHECK(f.store.kv_pressure().cells_used == 26);

  const uint32_t cells_before = f.store.kv_pressure().cells_used;
  const StateSnapshot root_before = snapshot(*f.store.get(root));
  const StateSnapshot sibling_before = snapshot(*f.store.get(sibling));

  fast_forward(root, child, f.store);

  CHECK(f.store.get(child) == nullptr);
  const BranchState *merged = f.store.get(root);
  REQUIRE(merged != nullptr);
  CHECK(merged->position == 8);
  CHECK(merged->fork_head == root_before.fork_head);
  CHECK(merged->img_slack_own == root_before.slack_own + 6);
  CHECK(merged->img_slack_total == root_before.slack_total + 6);
  CHECK(merged->revision == root_before.revision + 1);
  CHECK(f.store.kv_pressure().cells_used == cells_before);
  check_books(f, {root, sibling});
  check_same(*f.store.get(sibling), sibling_before);

  // The sibling owns no cells above its fork head; pruning it charges nothing.
  prune(sibling, f.store);
  CHECK(f.store.kv_pressure().cells_used == cells_before);
  check_books(f, {root});

  prune(root, f.store);
  CHECK(f.store.kv_pressure().cells_used == 0);
}

TEST_CASE("kv book parity: retainOnly promotes inherited slack into the "
          "winner's own range") {
  Fixture f;
  BranchHandle root = f.create();
  f.rows(root, 10, 2); // 10 cells, 2 positions, 8 slack
  BranchHandle child = fork(root, f.store);
  REQUIRE(child != INVALID_HANDLE);
  f.rows(child, 6, 2); // +4 slack, position 4
  BranchHandle grandchild = fork(child, f.store);
  REQUIRE(grandchild != INVALID_HANDLE);
  f.tokens(grandchild, 3); // position 7

  const uint32_t total = f.store.kv_pressure().cells_used;
  CHECK(total == 19);
  check_books(f, {root, child, grandchild});

  f.store.retainOnly(child);

  CHECK(f.store.get(root) == nullptr);
  CHECK(f.store.get(grandchild) == nullptr);
  const BranchState *winner = f.store.get(child);
  REQUIRE(winner != nullptr);
  CHECK(winner->fork_head == 0);
  CHECK(winner->position == 4);
  CHECK(winner->img_slack_own == 12);
  CHECK(winner->img_slack_total == 12);
  CHECK(f.store.kv_pressure().cells_used == 16);
  check_books(f, {child});

  prune(child, f.store);
  CHECK(f.store.kv_pressure().cells_used == 0);
}

TEST_CASE("kv book parity: refused fast_forward changes no books and makes no "
          "KV calls") {
  Fixture f;
  BranchHandle root = f.create();
  f.tokens(root, 4);
  BranchHandle child = fork(root, f.store);
  REQUIRE(child != INVALID_HANDLE);
  f.tokens(child, 2);
  BranchHandle sibling = fork(root, f.store);
  REQUIRE(sibling != INVALID_HANDLE);

  const StateSnapshot root_before = snapshot(*f.store.get(root));
  const StateSnapshot child_before = snapshot(*f.store.get(child));
  const StateSnapshot sibling_before = snapshot(*f.store.get(sibling));
  const uint32_t cells_before = f.store.kv_pressure().cells_used;

  clear_kv_flags();
  // Child has a child of its own: refused before any swap or KV operation.
  BranchHandle grandchild = fork(child, f.store);
  REQUIRE(grandchild != INVALID_HANDLE);
  clear_kv_flags();
  CHECK_THROWS_AS(fast_forward(root, child, f.store), std::runtime_error);
  check_same(*f.store.get(root), root_before);
  check_same(*f.store.get(child), child_before);
  check_same(*f.store.get(sibling), sibling_before);
  CHECK(f.store.kv_pressure().cells_used == cells_before);
  CHECK(llamaStubConfig().seq_rm_call_count == 0);
  CHECK(llamaStubConfig().seq_cp_call_count == 0);
  CHECK(llamaStubConfig().seq_keep_call_count == 0);
  prune(grandchild, f.store);

  // Parent decoded after the fork: refused, books untouched, no KV calls.
  f.tokens(root, 1);
  const StateSnapshot root_after_decode = snapshot(*f.store.get(root));
  clear_kv_flags();
  CHECK_THROWS_AS(fast_forward(root, child, f.store), std::runtime_error);
  check_same(*f.store.get(root), root_after_decode);
  check_same(*f.store.get(child), child_before);
  check_same(*f.store.get(sibling), sibling_before);
  CHECK(llamaStubConfig().seq_rm_call_count == 0);
  CHECK(llamaStubConfig().seq_cp_call_count == 0);
  CHECK(llamaStubConfig().seq_keep_call_count == 0);

  prune(child, f.store);
  prune(sibling, f.store);
  prune(root, f.store);
  CHECK(f.store.kv_pressure().cells_used == 0);
}

TEST_CASE("kv book parity: a failed decode poisons the branch, keeps its "
          "books, and spares its sibling") {
  Fixture f;
  BranchHandle root = f.create();
  f.tokens(root, 4);
  BranchHandle child = fork(root, f.store);
  REQUIRE(child != INVALID_HANDLE);
  f.tokens(child, 2);
  BranchHandle sibling = fork(root, f.store);
  REQUIRE(sibling != INVALID_HANDLE);

  const StateSnapshot root_before = snapshot(*f.store.get(root));
  const StateSnapshot sibling_before = snapshot(*f.store.get(sibling));
  const uint32_t cells_before = f.store.kv_pressure().cells_used;

  // A decode error that is not the intact-restored rc=1/-1 poisons the branch.
  llamaStubConfig().decode_result = -2;
  CHECK_THROWS_AS(f.step_one(child), lloyal::decode::DecodeError);
  llamaStubConfig().decode_result = 0;

  CHECK(f.store.get(child)->poisoned);
  CHECK(f.store.get(child)->position == 6);
  CHECK(f.store.get(child)->img_slack_own == 0);
  CHECK(f.store.kv_pressure().cells_used == cells_before);
  check_same(*f.store.get(root), root_before);
  check_same(*f.store.get(sibling), sibling_before);
  check_books(f, {root, child, sibling});

  // Pruning the poisoned branch subtracts its own two cells, leaving the shared
  // prefix and sibling.
  prune(child, f.store);
  CHECK(f.store.kv_pressure().cells_used == 4);
  check_books(f, {root, sibling});

  prune(sibling, f.store);
  prune(root, f.store);
  CHECK(f.store.kv_pressure().cells_used == 0);
}

TEST_CASE("kv book parity: text-only lifecycle makes the baseline native call "
          "sequence") {
  Fixture f;
  auto &cfg = llamaStubConfig();
  cfg.n_batch = 4;
  BranchHandle root = f.create(0, /*n_batch*/ 4);
  REQUIRE(root != INVALID_HANDLE);
  CHECK(cfg.decode_call_count == 0);
  CHECK(cfg.seq_rm_call_count == 0);
  CHECK(cfg.seq_cp_call_count == 0);
  CHECK(cfg.seq_keep_call_count == 0);

  // Five tokens with n_batch 4: two decode calls, no KV sequence
  // copies/removals.
  f.tokens(root, 5);
  CHECK(cfg.decode_call_count == 2);
  CHECK(cfg.seq_rm_call_count == 0);
  CHECK(cfg.seq_cp_call_count == 0);
  CHECK(cfg.seq_keep_call_count == 0);
  CHECK(f.store.kv_pressure().cells_used == 5);

  BranchHandle child = fork(root, f.store);
  REQUIRE(child != INVALID_HANDLE);
  CHECK(cfg.seq_cp_call_count == 1);
  CHECK(cfg.seq_cp_src == f.store.get(root)->seq_id);
  CHECK(cfg.seq_cp_dst == f.store.get(child)->seq_id);
  CHECK(cfg.seq_cp_p0 == 0);
  CHECK(cfg.seq_cp_p1 == -1);
  CHECK(cfg.decode_call_count == 2);
  CHECK(cfg.seq_rm_call_count == 0);

  f.step_one(child);
  CHECK(cfg.decode_call_count == 3);
  CHECK(f.store.kv_pressure().cells_used == 6);

  clear_kv_flags();
  cfg.decode_call_count = 0;
  fast_forward(root, child, f.store);
  CHECK(cfg.seq_rm_call_count == 1);
  CHECK(cfg.seq_rm_p0 == 0);
  CHECK(cfg.seq_rm_p1 == -1);
  CHECK(cfg.seq_cp_call_count == 0);
  CHECK(cfg.seq_keep_call_count == 0);
  CHECK(cfg.decode_call_count == 0);
  CHECK(f.store.kv_pressure().cells_used == 6);

  clear_kv_flags();
  cfg.decode_call_count = 0;
  prune(root, f.store);
  CHECK(cfg.seq_rm_call_count == 1);
  CHECK(cfg.seq_cp_call_count == 0);
  CHECK(cfg.seq_keep_call_count == 0);
  CHECK(f.store.kv_pressure().cells_used == 0);

  // retainOnly uses one seq_keep pass and does not issue seq_rm for the losers.
  BranchHandle a = f.create();
  f.tokens(a, 2);
  BranchHandle b = fork(a, f.store);
  REQUIRE(b != INVALID_HANDLE);
  clear_kv_flags();
  f.store.retainOnly(b);
  CHECK(cfg.seq_keep_call_count == 1);
  CHECK(cfg.seq_rm_call_count == 0);
  CHECK(cfg.seq_cp_call_count == 0);
  CHECK(f.store.kv_pressure().cells_used == 2);
  prune(b, f.store);
  CHECK(f.store.kv_pressure().cells_used == 0);
}
