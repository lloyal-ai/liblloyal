/**
 * KV book parity: the pressure books a BranchStore keeps must equal the live
 * ranges its branches own, across every token/embedding/fork/fast-forward/
 * retain/prune path, and refusals must move nothing.
 *
 * These are baseline safety-net tests for the native eviction work: they pin
 * today's accounting before branch.hpp changes, and the same invariants carry
 * forward when eviction adds its own counter and ledger.
 */
#include <doctest/doctest.h>
#include <lloyal/branch.hpp>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <vector>

#include "kv_book_parity_support.hpp"
#include "test_support.hpp"

using namespace lloyal::branch;
using lloyal::test::check_books;

namespace {

BranchHandle make_branch(TestStore &ts, llama_pos start = 0,
                         int n_batch = 512) {
  llamaStubConfig().logits.assign(8, 0.0f);
  BranchHandle h = lloyal::branch::create(ts.ctx, ts.model, ts.store, start,
                                          TestSamplingParams{}, n_batch);
  REQUIRE(h != INVALID_HANDLE);
  return h;
}

void tokens(TestStore &ts, BranchHandle h, int n) {
  std::vector<llama_token> toks(static_cast<size_t>(n), 1);
  DecodeScatterItem item{h, std::span<const llama_token>(toks)};
  ts.store.decode_scatter(std::span<const DecodeScatterItem>(&item, 1));
}

BranchHandle make_keeper(TestStore &ts) {
  BranchHandle keeper = make_branch(ts);
  tokens(ts, keeper, 1);
  return keeper;
}

void step_one(TestStore &ts, BranchHandle h) {
  DecodeEachItem item{h, 1};
  ts.store.decode_each(std::span<const DecodeEachItem>(&item, 1));
}

void rows(TestStore &ts, BranchHandle h, int n_rows, int n_pos) {
  const int nppe = 1, n_embd = 2;
  std::vector<float> data(static_cast<size_t>(n_rows) * n_embd, 0.25f);
  std::vector<llama_pos> pos(static_cast<size_t>(n_rows) * nppe, 0);
  ts.store.decode_embd(h, data.data(), n_rows, n_embd, n_pos, pos.data(), nppe,
                       false, false);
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
  TestStore ts;
  BranchHandle root = make_branch(ts);
  tokens(ts, root, 5);
  check_books(ts.store, {root});
  CHECK(ts.store.kv_pressure().cells_used == 5);

  BranchHandle child = fork(root, ts.store);
  REQUIRE(child != INVALID_HANDLE);
  check_books(ts.store, {root, child});
  CHECK(ts.store.get(child)->fork_head == 5);
  CHECK(ts.store.get(child)->img_slack_own == 0);
  CHECK(ts.store.get(child)->img_slack_total == 0);
  CHECK(ts.store.kv_pressure().cells_used == 5);

  tokens(ts, child, 3);
  check_books(ts.store, {root, child});
  CHECK(ts.store.kv_pressure().cells_used == 8);

  BranchHandle grandchild = fork(child, ts.store);
  REQUIRE(grandchild != INVALID_HANDLE);
  tokens(ts, grandchild, 2);
  check_books(ts.store, {root, child, grandchild});
  CHECK(ts.store.kv_pressure().cells_used == 10);

  prune(grandchild, ts.store);
  check_books(ts.store, {root, child});
  CHECK(ts.store.kv_pressure().cells_used == 8);

  prune(child, ts.store);
  check_books(ts.store, {root});
  CHECK(ts.store.kv_pressure().cells_used == 5);

  prune(root, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 0);
}

TEST_CASE("kv book parity: fast_forward conserves cells and moves embedding "
          "slack exactly") {
  TestStore ts;
  BranchHandle root = make_branch(ts);
  rows(ts, root, 16, 4); // 16 cells, 4 positions, 12 slack
  check_books(ts.store, {root});
  CHECK(ts.store.get(root)->position == 4);
  CHECK(ts.store.get(root)->img_slack_own == 12);
  CHECK(ts.store.kv_pressure().cells_used == 16);

  BranchHandle sibling = fork(root, ts.store);
  REQUIRE(sibling != INVALID_HANDLE);
  BranchHandle child = fork(root, ts.store);
  REQUIRE(child != INVALID_HANDLE);

  rows(ts, child, 8, 2); // +6 slack, position 6
  tokens(ts, child, 2);  // position 8
  check_books(ts.store, {root, sibling, child});
  CHECK(ts.store.kv_pressure().cells_used == 26);

  const uint32_t cells_before = ts.store.kv_pressure().cells_used;
  const StateSnapshot root_before = snapshot(*ts.store.get(root));
  const StateSnapshot sibling_before = snapshot(*ts.store.get(sibling));

  fast_forward(root, child, ts.store);

  CHECK(ts.store.get(child) == nullptr);
  const BranchState *merged = ts.store.get(root);
  REQUIRE(merged != nullptr);
  CHECK(merged->position == 8);
  CHECK(merged->fork_head == root_before.fork_head);
  CHECK(merged->img_slack_own == root_before.slack_own + 6);
  CHECK(merged->img_slack_total == root_before.slack_total + 6);
  CHECK(merged->revision == root_before.revision + 1);
  CHECK(ts.store.kv_pressure().cells_used == cells_before);
  check_books(ts.store, {root, sibling});
  check_same(*ts.store.get(sibling), sibling_before);

  // The sibling owns no cells above its fork head; pruning it charges nothing.
  prune(sibling, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == cells_before);
  check_books(ts.store, {root});

  // A live keeper prevents the last-branch auto-reset from masking
  // release(root).
  BranchHandle keeper = make_keeper(ts);
  check_books(ts.store, {root, keeper});
  CHECK(ts.store.kv_pressure().cells_used == cells_before + 1);
  prune(root, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 1);
  check_books(ts.store, {keeper});
  prune(keeper, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 0);
}

TEST_CASE("kv book parity: retainOnly promotes inherited slack into the "
          "winner's own range") {
  TestStore ts;
  BranchHandle root = make_branch(ts);
  rows(ts, root, 10, 2); // 10 cells, 2 positions, 8 slack
  BranchHandle child = fork(root, ts.store);
  REQUIRE(child != INVALID_HANDLE);
  rows(ts, child, 6, 2); // +4 slack, position 4
  BranchHandle grandchild = fork(child, ts.store);
  REQUIRE(grandchild != INVALID_HANDLE);
  tokens(ts, grandchild, 3); // position 7

  const uint32_t total = ts.store.kv_pressure().cells_used;
  CHECK(total == 19);
  check_books(ts.store, {root, child, grandchild});

  ts.store.retainOnly(child);

  CHECK(ts.store.get(root) == nullptr);
  CHECK(ts.store.get(grandchild) == nullptr);
  const BranchState *winner = ts.store.get(child);
  REQUIRE(winner != nullptr);
  CHECK(winner->fork_head == 0);
  CHECK(winner->position == 4);
  CHECK(winner->img_slack_own == 12);
  CHECK(winner->img_slack_total == 12);
  CHECK(ts.store.kv_pressure().cells_used == 16);
  check_books(ts.store, {child});

  // Keep another branch alive so pruning the winner tests its slack
  // subtraction.
  BranchHandle keeper = make_keeper(ts);
  check_books(ts.store, {child, keeper});
  CHECK(ts.store.kv_pressure().cells_used == 17);
  prune(child, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 1);
  check_books(ts.store, {keeper});
  prune(keeper, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 0);
}

TEST_CASE("kv book parity: refused fast_forward changes no books and makes no "
          "KV calls") {
  TestStore ts;
  BranchHandle root = make_branch(ts);
  tokens(ts, root, 4);
  BranchHandle child = fork(root, ts.store);
  REQUIRE(child != INVALID_HANDLE);
  tokens(ts, child, 2);
  BranchHandle sibling = fork(root, ts.store);
  REQUIRE(sibling != INVALID_HANDLE);

  const StateSnapshot root_before = snapshot(*ts.store.get(root));
  const StateSnapshot child_before = snapshot(*ts.store.get(child));
  const StateSnapshot sibling_before = snapshot(*ts.store.get(sibling));
  const uint32_t cells_before = ts.store.kv_pressure().cells_used;

  clear_kv_flags();
  // Child has a child of its own: refused before any swap or KV operation.
  BranchHandle grandchild = fork(child, ts.store);
  REQUIRE(grandchild != INVALID_HANDLE);
  clear_kv_flags();
  CHECK_THROWS_AS(fast_forward(root, child, ts.store), std::runtime_error);
  check_same(*ts.store.get(root), root_before);
  check_same(*ts.store.get(child), child_before);
  check_same(*ts.store.get(sibling), sibling_before);
  CHECK(ts.store.kv_pressure().cells_used == cells_before);
  CHECK(llamaStubConfig().seq_rm_call_count == 0);
  CHECK(llamaStubConfig().seq_cp_call_count == 0);
  CHECK(llamaStubConfig().seq_keep_call_count == 0);
  prune(grandchild, ts.store);

  // Parent decoded after the fork: refused, books untouched, no KV calls.
  tokens(ts, root, 1);
  const StateSnapshot root_after_decode = snapshot(*ts.store.get(root));
  clear_kv_flags();
  CHECK_THROWS_AS(fast_forward(root, child, ts.store), std::runtime_error);
  check_same(*ts.store.get(root), root_after_decode);
  check_same(*ts.store.get(child), child_before);
  check_same(*ts.store.get(sibling), sibling_before);
  CHECK(llamaStubConfig().seq_rm_call_count == 0);
  CHECK(llamaStubConfig().seq_cp_call_count == 0);
  CHECK(llamaStubConfig().seq_keep_call_count == 0);

  prune(child, ts.store);
  prune(sibling, ts.store);
  prune(root, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 0);
}

TEST_CASE("kv book parity: a failed decode poisons the branch, keeps its "
          "books, and spares its sibling") {
  TestStore ts;
  BranchHandle root = make_branch(ts);
  tokens(ts, root, 4);
  BranchHandle child = fork(root, ts.store);
  REQUIRE(child != INVALID_HANDLE);
  tokens(ts, child, 2);
  BranchHandle sibling = fork(root, ts.store);
  REQUIRE(sibling != INVALID_HANDLE);

  const StateSnapshot root_before = snapshot(*ts.store.get(root));
  const StateSnapshot sibling_before = snapshot(*ts.store.get(sibling));
  const uint32_t cells_before = ts.store.kv_pressure().cells_used;

  // A decode error that is not the intact-restored rc=1/-1 poisons the branch.
  llamaStubConfig().decode_result = -2;
  CHECK_THROWS_AS(step_one(ts, child), lloyal::decode::DecodeError);
  llamaStubConfig().decode_result = 0;

  CHECK(ts.store.get(child)->poisoned);
  CHECK(ts.store.get(child)->position == 6);
  CHECK(ts.store.get(child)->img_slack_own == 0);
  CHECK(ts.store.kv_pressure().cells_used == cells_before);
  check_same(*ts.store.get(root), root_before);
  check_same(*ts.store.get(sibling), sibling_before);
  check_books(ts.store, {root, child, sibling});

  // Pruning the poisoned branch subtracts its own two cells, leaving the shared
  // prefix and sibling.
  prune(child, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 4);
  check_books(ts.store, {root, sibling});

  prune(sibling, ts.store);
  prune(root, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 0);
}

TEST_CASE("kv book parity: text-only lifecycle makes the baseline native call "
          "sequence") {
  TestStore ts;
  auto &cfg = llamaStubConfig();
  cfg.n_batch = 4;
  BranchHandle root = make_branch(ts, 0, /*n_batch*/ 4);
  REQUIRE(root != INVALID_HANDLE);
  CHECK(cfg.decode_call_count == 0);
  CHECK(cfg.seq_rm_call_count == 0);
  CHECK(cfg.seq_cp_call_count == 0);
  CHECK(cfg.seq_keep_call_count == 0);

  // Five tokens with n_batch 4: two decode calls, no KV sequence
  // copies/removals.
  tokens(ts, root, 5);
  CHECK(cfg.decode_call_count == 2);
  CHECK(cfg.seq_rm_call_count == 0);
  CHECK(cfg.seq_cp_call_count == 0);
  CHECK(cfg.seq_keep_call_count == 0);
  CHECK(ts.store.kv_pressure().cells_used == 5);

  BranchHandle child = fork(root, ts.store);
  REQUIRE(child != INVALID_HANDLE);
  CHECK(cfg.seq_cp_call_count == 1);
  CHECK(cfg.seq_cp_src == ts.store.get(root)->seq_id);
  CHECK(cfg.seq_cp_dst == ts.store.get(child)->seq_id);
  CHECK(cfg.seq_cp_p0 == 0);
  CHECK(cfg.seq_cp_p1 == -1);
  CHECK(cfg.decode_call_count == 2);
  CHECK(cfg.seq_rm_call_count == 0);

  step_one(ts, child);
  CHECK(cfg.decode_call_count == 3);
  CHECK(ts.store.kv_pressure().cells_used == 6);

  clear_kv_flags();
  cfg.decode_call_count = 0;
  fast_forward(root, child, ts.store);
  CHECK(cfg.seq_rm_call_count == 1);
  CHECK(cfg.seq_rm_p0 == 0);
  CHECK(cfg.seq_rm_p1 == -1);
  CHECK(cfg.seq_cp_call_count == 0);
  CHECK(cfg.seq_keep_call_count == 0);
  CHECK(cfg.decode_call_count == 0);
  CHECK(ts.store.kv_pressure().cells_used == 6);

  clear_kv_flags();
  cfg.decode_call_count = 0;
  prune(root, ts.store);
  CHECK(cfg.seq_rm_call_count == 1);
  CHECK(cfg.seq_cp_call_count == 0);
  CHECK(cfg.seq_keep_call_count == 0);
  CHECK(ts.store.kv_pressure().cells_used == 0);

  // retainOnly uses one seq_keep pass and does not issue seq_rm for the losers.
  BranchHandle a = make_branch(ts);
  tokens(ts, a, 2);
  BranchHandle b = fork(a, ts.store);
  REQUIRE(b != INVALID_HANDLE);
  clear_kv_flags();
  ts.store.retainOnly(b);
  CHECK(cfg.seq_keep_call_count == 1);
  CHECK(cfg.seq_rm_call_count == 0);
  CHECK(cfg.seq_cp_call_count == 0);
  CHECK(ts.store.kv_pressure().cells_used == 2);
  prune(b, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 0);
}

TEST_CASE("kv book parity: prefill, step and pruneSubtree move and release the "
          "books") {
  TestStore ts;
  BranchHandle root = make_branch(ts, 0, /*n_batch*/ 4);
  const llama_token prompt[] = {1, 2, 3, 4, 5};
  prefill(root, prompt, 5, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 5);
  step(root, 1, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 6);
  check_books(ts.store, {root});

  BranchHandle child = fork(root, ts.store);
  REQUIRE(child != INVALID_HANDLE);
  step(child, 1, ts.store);
  BranchHandle grandchild = fork(child, ts.store);
  REQUIRE(grandchild != INVALID_HANDLE);
  rows(ts, grandchild, 8, 2); // +8 cells, +2 positions, 6 slack

  // Keep an unrelated branch alive so the last-branch auto-reset cannot mask
  // pruneSubtree's release arithmetic, including the grandchild's slack.
  BranchHandle keeper = make_keeper(ts);
  check_books(ts.store, {root, child, grandchild, keeper});
  CHECK(ts.store.kv_pressure().cells_used == 6 + 1 + 8 + 1);
  CHECK(ts.store.get(grandchild)->img_slack_own == 6);

  pruneSubtree(root, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 1);
  check_books(ts.store, {keeper});
  prune(keeper, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 0);
}

TEST_CASE(
    "kv book parity: decode_segments books mixed tokens and embedding slack") {
  TestStore ts;
  BranchHandle root = make_branch(ts);
  llama_token lead[] = {1, 2, 3};
  std::vector<float> row_data(8 * 2, 0.5f);
  llama_token tail[] = {4, 5};
  TestSource source;
  source.segs.resize(3);
  source.segs[0].kind = lloyal::decode::Segment::Kind::Text;
  source.segs[0].tokens = lead;
  source.segs[1] = embd_seg(row_data.data(), 8, 2, 2, 1);
  source.segs[2].kind = lloyal::decode::Segment::Kind::Text;
  source.segs[2].tokens = tail;

  const auto result = ts.store.decode_segments(root, source);
  CHECK(result.cells == 13);
  CHECK(result.advance == 7);
  BranchState *st = ts.store.get(root);
  REQUIRE(st != nullptr);
  CHECK(st->position == 7);
  CHECK(st->img_slack_own == 6);
  CHECK(st->img_slack_total == 6);
  CHECK(ts.store.kv_pressure().cells_used == 13);
  check_books(ts.store, {root});

  BranchHandle child = fork(root, ts.store);
  REQUIRE(child != INVALID_HANDLE);
  CHECK(ts.store.get(child)->img_slack_own == 0);
  CHECK(ts.store.get(child)->img_slack_total == 6);
  check_books(ts.store, {root, child});

  ts.store.retainOnly(child);
  CHECK(ts.store.kv_pressure().cells_used == 13);
  check_books(ts.store, {child});

  // Keep another branch alive so pruning the winner tests its slack
  // subtraction.
  BranchHandle keeper = make_keeper(ts);
  check_books(ts.store, {child, keeper});
  CHECK(ts.store.kv_pressure().cells_used == 14);
  prune(child, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 1);
  check_books(ts.store, {keeper});
  prune(keeper, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 0);
}

TEST_CASE("kv book parity: partial decode_segments poisons slack, refuses "
          "fast_forward, and reuses the slot clean") {
  TestStore ts;
  BranchHandle root = make_branch(ts);
  tokens(ts, root, 4);
  BranchHandle child = fork(root, ts.store);
  BranchHandle sibling = fork(root, ts.store);
  REQUIRE(child != INVALID_HANDLE);
  REQUIRE(sibling != INVALID_HANDLE);
  const StateSnapshot root_before = snapshot(*ts.store.get(root));
  const StateSnapshot sibling_before = snapshot(*ts.store.get(sibling));
  const uint32_t cells_before = ts.store.kv_pressure().cells_used;

  std::vector<float> row_data(8 * 2, 0.5f);
  llama_token tail[] = {1, 2};
  TestSource source;
  source.segs.resize(2);
  source.segs[0] = embd_seg(row_data.data(), 8, 2, 2, 1);
  source.segs[1].kind = lloyal::decode::Segment::Kind::Text;
  source.segs[1].tokens = tail;

  // Segment 0 (rows) lands; segment 1 (text) is the second decode call and
  // fails.
  llamaStubConfig().decode_fail_on_call =
      llamaStubConfig().decode_call_count + 2;
  llamaStubConfig().decode_fail_rc = 1;
  bool threw = false;
  try {
    ts.store.decode_segments(child, source);
  } catch (const lloyal::decode::DecodeError &e) {
    threw = true;
    CHECK(e.rc == 1);
    CHECK(e.partial);
  }
  llamaStubConfig().decode_fail_on_call = 0;
  REQUIRE(threw);

  BranchState *poisoned = ts.store.get(child);
  REQUIRE(poisoned != nullptr);
  CHECK(poisoned->poisoned);
  CHECK(poisoned->position == 6); // fork_head 4 + n_pos 2
  CHECK(poisoned->img_slack_own == 6);
  CHECK(poisoned->img_slack_total == 6);
  CHECK(ts.store.kv_pressure().cells_used == cells_before + 8);
  check_books(ts.store, {root, child, sibling});
  check_same(*ts.store.get(root), root_before);
  check_same(*ts.store.get(sibling), sibling_before);

  // fast_forward refuses the poisoned child before touching books or KV.
  const StateSnapshot child_before = snapshot(*poisoned);
  const uint32_t cells_after_failure = ts.store.kv_pressure().cells_used;
  clear_kv_flags();
  CHECK_THROWS_AS(fast_forward(root, child, ts.store), std::runtime_error);
  check_same(*ts.store.get(root), root_before);
  check_same(*ts.store.get(child), child_before);
  check_same(*ts.store.get(sibling), sibling_before);
  CHECK(ts.store.kv_pressure().cells_used == cells_after_failure);
  CHECK(llamaStubConfig().seq_rm_call_count == 0);
  CHECK(llamaStubConfig().seq_cp_call_count == 0);
  CHECK(llamaStubConfig().seq_keep_call_count == 0);
  check_books(ts.store, {root, child, sibling});

  // Pruning the poisoned child reclaims its own range and slack while root and
  // sibling stay live.
  const uint16_t poisoned_slot = handle_index(child);
  prune(child, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 4);
  check_books(ts.store, {root, sibling});
  check_same(*ts.store.get(root), root_before);
  check_same(*ts.store.get(sibling), sibling_before);

  // The freed slot comes back clean: no inherited slack or poison.
  BranchHandle reused = make_branch(ts);
  BranchState *fresh = ts.store.get(reused);
  REQUIRE(fresh != nullptr);
  CHECK(handle_index(reused) == poisoned_slot);
  CHECK(reused != child);
  CHECK_FALSE(fresh->poisoned);
  CHECK(fresh->img_slack_own == 0);
  CHECK(fresh->img_slack_total == 0);
  check_books(ts.store, {root, sibling, reused});

  prune(reused, ts.store);
  prune(sibling, ts.store);
  prune(root, ts.store);
  CHECK(ts.store.kv_pressure().cells_used == 0);
}
