#pragma once

#include <doctest/doctest.h>
#include <lloyal/branch.hpp>

#include <algorithm>
#include <cstdint>
#include <initializer_list>

// One owner for the book-parity oracle: a branch owns its range above
// fork_head plus its own embedding slack, and the store's cells_used is the
// sum over every live branch.
namespace lloyal::test {

inline uint32_t owned_cells(const branch::BranchState &st) {
  const llama_pos base = std::max(st.fork_head, st.floor);
  const llama_pos delta = st.position > base ? st.position - base : 0;
  const uint32_t live = static_cast<uint32_t>(delta) + st.img_slack_own;
  return st.evicted_own >= live ? 0 : live - st.evicted_own;
}

inline void check_books(branch::BranchStore &store,
                        std::initializer_list<branch::BranchHandle> live) {
  uint32_t expected = 0;
  for (branch::BranchHandle h : live) {
    branch::BranchState *st = store.get(h);
    REQUIRE(st != nullptr);
    CHECK(st->position >= st->fork_head);
    CHECK(st->floor <= st->position);
    CHECK(st->img_slack_own <= st->img_slack_total);
    CHECK(st->evicted_own <= st->evicted_total);
    expected += owned_cells(*st);
  }
  const auto p = store.kv_pressure();
  CHECK(p.cells_used == expected);
  CHECK(p.remaining == (p.n_ctx > expected ? p.n_ctx - expected : 0));
}

} // namespace lloyal::test
