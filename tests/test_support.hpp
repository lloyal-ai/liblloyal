#pragma once

#include <lloyal/branch.hpp>
#include <lloyal/decode.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

// Minimal SamplingParams for testing (matches SamplingParamsLike concept)
struct TestSamplingParams {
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

// Helper: create a tenancy-initialized store with fake ctx/model
struct TestStore {
  lloyal::branch::BranchStore store;
  llama_context *ctx;
  llama_model *model;

  TestStore(size_t capacity = 8)
      : store(capacity), ctx(reinterpret_cast<llama_context *>(0x1000)),
        model(reinterpret_cast<llama_model *>(0x2000)) {
    // The stub is process-global: every case starts from a known state, so
    // no case depends on what an earlier one left behind.
    resetStubConfig();
    // A live branch has a vocab (create refuses a model without one), so the
    // fixture's model has a small one; a case about the refusal sets it to 0.
    llamaStubConfig().vocab_size_value = 8;
    store.init_tenancy(ctx);
  }
};

/// A source under test control, recording whether positions() was reached.
struct TestSource : lloyal::decode::SegmentSource {
  std::vector<lloyal::decode::Segment> segs;
  bool positions_called = false;

  size_t size() override { return segs.size(); }
  /// The contract's sum: tokens for TEXT, rows for EMBD. Kept honest so a
  /// geometry the store rejects is still priced the way a real source would.
  size_t cells() const override {
    size_t n = 0;
    for (const auto &s : segs) {
      n += s.kind == lloyal::decode::Segment::Kind::Text
               ? s.tokens.size()
               : static_cast<size_t>(s.n_rows);
    }
    return n;
  }
  lloyal::decode::Segment at(size_t i) override { return segs[i]; }
  /// Plain positions, base onward, in every section: what a model without
  /// M-RoPE gives its rows.
  void positions(size_t i, llama_pos base, llama_pos *out) override {
    positions_called = true;
    const auto &seg = segs[i];
    for (int32_t k = 0; k < seg.n_rows * seg.n_pos_per_embd; ++k) {
      out[k] = base + k % seg.n_rows;
    }
  }
};

inline lloyal::decode::Segment embd_seg(const float *rows, int32_t n_rows,
                                        int32_t n_embd_inp, llama_pos n_pos,
                                        int32_t nppe) {
  lloyal::decode::Segment s;
  s.kind = lloyal::decode::Segment::Kind::Embd;
  s.rows = rows;
  s.n_rows = n_rows;
  s.n_embd_inp = n_embd_inp;
  s.n_pos = n_pos;
  s.n_pos_per_embd = nppe;
  return s;
}
