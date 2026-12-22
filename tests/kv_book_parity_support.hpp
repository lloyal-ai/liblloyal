#pragma once

#include <doctest/doctest.h>
#include <lloyal/branch.hpp>

#include <cstdint>
#include <initializer_list>

// One owner for the book-parity oracle: a branch owns its range above
// fork_head plus its own embedding slack, and the store's cells_used is the
// sum over every live branch.
namespace lloyal::test {

inline uint32_t owned_cells(const branch::BranchState &st) {
  const llama_pos delta =
      st.position > st.fork_head ? st.position - st.fork_head : 0;
  return static_cast<uint32_t>(delta) + st.img_slack_own;
}

inline void check_books(branch::BranchStore &store,
                        std::initializer_list<branch::BranchHandle> live) {
  uint32_t expected = 0;
  for (branch::BranchHandle h : live) {
    branch::BranchState *st = store.get(h);
    if (!st)
      continue;
    CHECK(st->position >= st->fork_head);
    CHECK(st->img_slack_own <= st->img_slack_total);
    expected += owned_cells(*st);
  }
  const auto p = store.kv_pressure();
  CHECK(p.cells_used == expected);
  CHECK(p.remaining == (p.n_ctx > expected ? p.n_ctx - expected : 0));
}

} // namespace lloyal::test
