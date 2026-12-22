/**
 * KV book parity with real llama.cpp: books equal live branch ranges, forks
 * and prunes isolate siblings, and filling the cache to refusal agrees with
 * kv_pressure().remaining.
 */
#include "../kv_book_parity_support.hpp"
#include "media_fixtures.hpp"
#include "test_config.hpp"
#include <cstdint>
#include <cstdlib>
#include <doctest/doctest.h>
#include <llama/llama.h>
#include <lloyal/branch.hpp>
#include <lloyal/mtmd.hpp>
#include <lloyal/tokenizer.hpp>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <vector>

using namespace lloyal;
using namespace lloyal::branch;
using lloyal::test::check_books;

static const char *MODEL_PATH = std::getenv("LLAMA_TEST_MODEL");
static const char *MMPROJ_PATH = std::getenv("LLAMA_MMPROJ_MODEL");

#define REQUIRE_MODEL()                                                        \
  if (!MODEL_PATH || !*MODEL_PATH) {                                           \
    MESSAGE("[ SKIP ] LLAMA_TEST_MODEL not set");                              \
    return;                                                                    \
  }

#define REQUIRE_VL()                                                           \
  if (!MODEL_PATH || !*MODEL_PATH || !MMPROJ_PATH || !*MMPROJ_PATH) {          \
    MESSAGE("[ SKIP ] LLAMA_TEST_MODEL / LLAMA_MMPROJ_MODEL not set");         \
    return;                                                                    \
  }

TEST_CASE("fast forward: kv book parity fill-to-refusal agrees with "
          "kv_pressure") {
  REQUIRE_MODEL();
  TestConfig::LlamaBackendGuard guard;
  auto model = TestConfig::acquire_test_model();
  REQUIRE(model);
  const auto *vocab = llama_model_get_vocab(model.get());

  llama_context_params cparams = llama_context_default_params();
  cparams.n_ctx = 512;
  cparams.n_batch = 64;
  cparams.n_ubatch = 64;
  cparams.n_seq_max = 4;
  cparams.kv_unified = true;
  llama_context *ctx = llama_init_from_model(model.get(), cparams);
  REQUIRE(ctx);

  BranchStore store(8);
  store.init_tenancy(ctx);
  TestConfig::GreedyParams params;
  BranchHandle root = create(ctx, model.get(), store, 0, params, 64);
  REQUIRE(root != INVALID_HANDLE);

  auto tokens =
      tokenizer::tokenize(vocab, "The capital of France is", true, false);
  REQUIRE(!tokens.empty());
  DecodeScatterItem seed{root, std::span<const llama_token>(tokens)};
  store.decode_scatter(std::span<const DecodeScatterItem>(&seed, 1));
  const uint32_t prefix = static_cast<uint32_t>(tokens.size());
  CHECK(store.kv_pressure().cells_used == prefix);

  // Run a real fork/fast-forward/prune lifecycle before filling: books must
  // still describe the live cache after branches have come and gone.
  auto suffix = tokenizer::tokenize(vocab, " Paris.", false, false);
  REQUIRE(!suffix.empty());
  BranchHandle a = fork(root, store);
  BranchHandle b = fork(root, store);
  REQUIRE(a != INVALID_HANDLE);
  REQUIRE(b != INVALID_HANDLE);
  const llama_seq_id root_seq = store.get(root)->seq_id;
  const llama_seq_id b_seq = store.get(b)->seq_id;
  DecodeScatterItem extend[2] = {{a, std::span<const llama_token>(suffix)},
                                 {b, std::span<const llama_token>(suffix)}};
  store.decode_scatter(std::span<const DecodeScatterItem>(extend, 2));
  CHECK(store.kv_pressure().cells_used ==
        prefix + 2 * static_cast<uint32_t>(suffix.size()));
  check_books(store, {root, a, b});

  fast_forward(root, a, store);
  CHECK(store.get(a) == nullptr);
  CHECK(kv::pos_max(ctx, root_seq) == -1);
  CHECK(store.kv_pressure().cells_used ==
        prefix + 2 * static_cast<uint32_t>(suffix.size()));
  check_books(store, {root, b});

  prune(b, store);
  CHECK(kv::pos_max(ctx, b_seq) == -1);
  const uint32_t after_lifecycle =
      prefix + static_cast<uint32_t>(suffix.size());
  CHECK(store.kv_pressure().cells_used == after_lifecycle);
  check_books(store, {root});
  CHECK(store.get(root)->position == static_cast<llama_pos>(after_lifecycle));
  CHECK(kv::pos_max(ctx, store.get(root)->seq_id) ==
        store.get(root)->position - 1);

  const uint32_t n_ctx = llama_n_ctx(ctx);
  const llama_token fill = tokens.back();
  uint32_t accepted = after_lifecycle;
  bool refused = false;
  int refused_rc = 0;

  auto decode_n = [&](uint32_t n) -> bool {
    std::vector<llama_token> batch(static_cast<size_t>(n), fill);
    DecodeScatterItem item{root, std::span<const llama_token>(batch)};
    try {
      store.decode_scatter(std::span<const DecodeScatterItem>(&item, 1));
      accepted += n;
      return true;
    } catch (const decode::DecodeError &e) {
      refused = true;
      refused_rc = e.rc;
      return false;
    }
  };

  while (!refused && accepted + 16 <= n_ctx) {
    if (!decode_n(16))
      break;
  }
  while (!refused && accepted <= n_ctx) {
    if (!decode_n(1))
      break;
  }
  REQUIRE(refused);

  BranchState *st = store.get(root);
  REQUIRE(st != nullptr);
  CHECK(st->position == static_cast<llama_pos>(accepted));
  CHECK(store.kv_pressure().cells_used == accepted);
  CHECK(store.kv_pressure().remaining == n_ctx - accepted);
  CHECK(kv::pos_max(ctx, st->seq_id) == st->position - 1);
  CHECK(refused_rc == 1);
  CHECK_FALSE(st->poisoned);
  CHECK(accepted == n_ctx);
  CHECK(store.kv_pressure().remaining == 0);
  MESSAGE("filled " << accepted << " of " << n_ctx
                    << " booked cells before refusal");
  check_books(store, {root});

  // Refusal moved nothing, and the booked range releases exactly.
  const llama_seq_id seq = st->seq_id;
  prune(root, store);
  CHECK(store.kv_pressure().cells_used == 0);
  CHECK(kv::pos_max(ctx, seq) == -1);

  store.drain();
  llama_free(ctx);
}

TEST_CASE("branch integration: kv book parity fork, child work and prune keep "
          "sibling books isolated") {
  REQUIRE_MODEL();
  TestConfig::LlamaBackendGuard guard;
  auto model = TestConfig::acquire_test_model();
  REQUIRE(model);
  const auto *vocab = llama_model_get_vocab(model.get());

  llama_context_params cparams = llama_context_default_params();
  cparams.n_ctx = 2048;
  cparams.n_batch = 128;
  cparams.n_ubatch = 128;
  cparams.n_seq_max = 8;
  cparams.kv_unified = true;
  llama_context *ctx = llama_init_from_model(model.get(), cparams);
  REQUIRE(ctx);

  BranchStore store(8);
  store.init_tenancy(ctx);
  TestConfig::GreedyParams params;
  BranchHandle root = create(ctx, model.get(), store, 0, params, 128);
  REQUIRE(root != INVALID_HANDLE);

  auto prompt =
      tokenizer::tokenize(vocab, "The capital of France is", true, false);
  DecodeScatterItem prefill{root, std::span<const llama_token>(prompt)};
  store.decode_scatter(std::span<const DecodeScatterItem>(&prefill, 1));
  const uint32_t prefix = static_cast<uint32_t>(prompt.size());
  CHECK(store.kv_pressure().cells_used == prefix);
  check_books(store, {root});

  BranchHandle child = fork(root, store);
  BranchHandle sibling = fork(root, store);
  REQUIRE(child != INVALID_HANDLE);
  REQUIRE(sibling != INVALID_HANDLE);
  check_books(store, {root, child, sibling});

  const auto snapshot = [&](BranchHandle h) {
    BranchState *s = store.get(h);
    REQUIRE(s != nullptr);
    return std::tuple{
        s->position,      s->fork_head,     s->revision,
        s->fork_revision, s->img_slack_own, s->img_slack_total,
        s->poisoned,      s->seq_id,        kv::pos_max(ctx, s->seq_id)};
  };
  const auto root_before = snapshot(root);
  const auto sibling_before = snapshot(sibling);

  auto suffix = tokenizer::tokenize(vocab, " Paris. The capital of Germany is",
                                    false, false);
  DecodeScatterItem extend{child, std::span<const llama_token>(suffix)};
  store.decode_scatter(std::span<const DecodeScatterItem>(&extend, 1));

  CHECK(store.kv_pressure().cells_used == prefix + suffix.size());
  check_books(store, {root, child, sibling});
  CHECK(snapshot(root) == root_before);
  CHECK(snapshot(sibling) == sibling_before);
  CHECK(store.get(child)->fork_head == static_cast<llama_pos>(prefix));
  CHECK(store.get(child)->position ==
        static_cast<llama_pos>(prefix + suffix.size()));

  prune(child, store);
  CHECK(store.kv_pressure().cells_used == prefix);
  check_books(store, {root, sibling});
  CHECK(snapshot(root) == root_before);
  CHECK(snapshot(sibling) == sibling_before);

  prune(sibling, store);
  CHECK(store.kv_pressure().cells_used == prefix);
  check_books(store, {root});
  CHECK(snapshot(root) == root_before);

  prune(root, store);
  CHECK(store.kv_pressure().cells_used == 0);
  store.drain();
  llama_free(ctx);
}

TEST_CASE("multimodal: a fast-forwarded kv book parity turn keeps inherited "
          "slack") {
  REQUIRE_VL();
  TestConfig::LlamaBackendGuard guard;
  auto model = TestConfig::acquire_test_model();
  REQUIRE(model);
  mtmd_context *mtmd = TestConfig::acquire_mtmd(model.get());
  REQUIRE(mtmd);
  auto image = TestConfig::read_fixture("cat.jpg");
  REQUIRE(!image.empty());

  llama_context_params cparams = llama_context_default_params();
  cparams.n_ctx = 4096;
  cparams.n_batch = 512;
  cparams.n_ubatch = 512;
  cparams.n_seq_max = 4;
  cparams.kv_unified = true;
  llama_context *ctx = llama_init_from_model(model.get(), cparams);
  REQUIRE(ctx);

  BranchStore store(8);
  store.init_tenancy(ctx);
  TestConfig::GreedyParams params;
  BranchHandle root = create(ctx, model.get(), store, 0, params, 512);
  REQUIRE(root != INVALID_HANDLE);

  const std::string prompt = std::string("Look: ") + mtmd_default_marker();
  std::vector<std::vector<uint8_t>> images{image};
  MtmdSource source(mtmd, prompt, images, std::span<const llama_token>(),
                    llama_model_n_embd_inp(model.get()));
  const auto r = store.decode_segments(root, source);
  CHECK(static_cast<int64_t>(source.cells()) == r.cells);
  BranchState *rs = store.get(root);
  REQUIRE(rs != nullptr);
  const uint32_t slack = static_cast<uint32_t>(r.cells - r.advance);
  const llama_pos image_pos = rs->position;
  CHECK(image_pos == r.advance);
  CHECK(rs->img_slack_own == slack);
  CHECK(rs->img_slack_total == slack);
  CHECK(store.kv_pressure().cells_used == static_cast<uint32_t>(r.cells));
  check_books(store, {root});

  BranchHandle sibling = fork(root, store);
  BranchHandle child = fork(root, store);
  REQUIRE(sibling != INVALID_HANDLE);
  REQUIRE(child != INVALID_HANDLE);
  CHECK(store.get(child)->fork_head == image_pos);
  CHECK(store.get(child)->img_slack_own == 0);
  CHECK(store.get(child)->img_slack_total == slack);
  check_books(store, {root, sibling, child});

  // Extend the child with text; then merge it back into the root.
  const auto *vocab = llama_model_get_vocab(model.get());
  auto suffix = tokenizer::tokenize(vocab, " It is a cat.", false, false);
  DecodeScatterItem extend{child, std::span<const llama_token>(suffix)};
  store.decode_scatter(std::span<const DecodeScatterItem>(&extend, 1));
  const uint32_t cells_before = store.kv_pressure().cells_used;
  CHECK(cells_before == static_cast<uint32_t>(r.cells + suffix.size()));
  check_books(store, {root, sibling, child});

  fast_forward(root, child, store);
  CHECK(store.get(child) == nullptr);
  BranchState *merged = store.get(root);
  REQUIRE(merged != nullptr);
  CHECK(merged->position == image_pos + static_cast<llama_pos>(suffix.size()));
  CHECK(merged->img_slack_own == slack);
  CHECK(merged->img_slack_total == slack);
  CHECK(store.kv_pressure().cells_used == cells_before);
  check_books(store, {root, sibling});
  CHECK(store.get(sibling)->fork_head == image_pos);
  CHECK(store.get(sibling)->img_slack_own == 0);

  // retainOnly(sibling) genuinely promotes inherited slack (own 0 -> slack)
  // and resets its fork_head (image_pos -> 0).
  store.retainOnly(sibling);
  CHECK(store.get(root) == nullptr);
  BranchState *kept = store.get(sibling);
  REQUIRE(kept != nullptr);
  CHECK(kept->fork_head == 0);
  CHECK(kept->position == image_pos);
  CHECK(kept->img_slack_own == slack);
  CHECK(kept->img_slack_total == slack);
  CHECK(store.kv_pressure().cells_used ==
        static_cast<uint32_t>(image_pos) + slack);
  check_books(store, {sibling});

  // Keep another branch alive so pruning the slack-owning branch is not masked
  // by the last-branch auto-reset.
  BranchHandle keeper =
      create(ctx, model.get(), store, 0, TestConfig::GreedyParams{}, 512);
  REQUIRE(keeper != INVALID_HANDLE);
  auto keeper_tok = tokenizer::tokenize(vocab, " x", false, false);
  REQUIRE(!keeper_tok.empty());
  step(keeper, keeper_tok[0], store);
  check_books(store, {sibling, keeper});
  CHECK(store.kv_pressure().cells_used ==
        static_cast<uint32_t>(image_pos) + slack + 1);

  prune(sibling, store);
  CHECK(store.kv_pressure().cells_used == 1);
  check_books(store, {keeper});
  prune(keeper, store);
  CHECK(store.kv_pressure().cells_used == 0);
  store.drain();
  llama_free(ctx);
}
