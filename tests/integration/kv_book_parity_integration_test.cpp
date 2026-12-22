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

TEST_CASE(
    "kv book parity: filling the cache to refusal agrees with kv_pressure") {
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

  const uint32_t n_ctx = llama_n_ctx(ctx);
  const llama_token fill = tokens.back();
  uint32_t accepted = static_cast<uint32_t>(tokens.size());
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
  while (!refused) {
    if (!decode_n(1))
      break;
  }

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

TEST_CASE(
    "kv book parity: fork, child work and prune keep sibling books isolated") {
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

TEST_CASE("multimodal: kv book parity across image slack, fork, fast-forward "
          "and retainOnly") {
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

  // retainOnly keeps the merged root and promotes its inherited slack to own.
  store.retainOnly(root);
  CHECK(store.get(sibling) == nullptr);
  BranchState *kept = store.get(root);
  REQUIRE(kept != nullptr);
  CHECK(kept->fork_head == 0);
  CHECK(kept->img_slack_own == slack);
  CHECK(kept->img_slack_total == slack);
  CHECK(store.kv_pressure().cells_used ==
        static_cast<uint32_t>(kept->position) + slack);
  check_books(store, {root});

  prune(root, store);
  CHECK(store.kv_pressure().cells_used == 0);
  store.drain();
  llama_free(ctx);
}
