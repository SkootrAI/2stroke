// The device half of PrefillRig (test_attn_prefill_rig.h): runs a step with attn_prefill() and records what it did, in the
// format of the emulation. Everything goes through the one pinned buffer of the decode rig.
  backend::Buffer d_prow, d_pqkv, d_pout, d_pf32, d_pq, d_pws;

  // Grows only: buffers are not freed while the process works.
  void need(backend::Buffer& b, size_t bytes) {
    if (!b.valid() || b.size() < bytes) b = alloc(bytes);
  }
  void write_from(const backend::Buffer& src, size_t bytes) {
    for (size_t i = 0; i < bytes; i += Machine::kPinned) {
      const size_t k = std::min(bytes - i, static_cast<size_t>(Machine::kPinned));
      write(get(src, i, k), k);
    }
  }

  // Uploads a step and gives the arguments of its launch; the outputs only the tests read are on when there is a record.
  AttnPrefillArgs prepare(const std::vector<PRow>& rows, const std::vector<std::vector<uint16_t>>& qkv, int kv_len, int layer) {
    const size_t B = rows.size(), T = qkv.size();
    const size_t tcap = file ? std::max<size_t>(T, static_cast<size_t>(blocks_per_seq * kKvBlockTokens)) : T;  // the benchmark: no more than needed
    need(d_prow, (static_cast<size_t>(max_rows) * 4 + 1 + 2 * tcap) * 4);
    need(d_pqkv, tcap * ld() * 2);
    need(d_pout, tcap * out_ld() * 2);
    if (file) need(d_pf32, tcap * qdim() * 4);
    if (file) need(d_pq, tcap * qdim() * 2);
    need(d_pws, attn_prefill_workspace_bytes(shape, opt, static_cast<int>(tcap), file ? std::max(kv_len, blocks_per_seq * kKvBlockTokens) : kv_len));
    // row_seq, row_npast, row_ntok [B]; row_tok0 [B + 1]; tok_row, tok_pos [T]
    std::vector<int32_t> h(4 * B + 1 + 2 * T, 0);
    int32_t *hseq = h.data(), *hpast = hseq + B, *hn = hpast + B, *h0 = hn + B, *hrow = h0 + B + 1, *hpos = hrow + T;
    size_t t = 0;
    for (size_t b = 0; b < B; ++b) {
      const bool live = rows[b].seq >= 0;
      hseq[b] = rows[b].seq;
      hpast[b] = rows[b].npast;
      hn[b] = live ? rows[b].ntok : 0;
      h0[b] = static_cast<int32_t>(t);
      for (int i = 0; live && i < rows[b].ntok; ++i, ++t) {
        hrow[t] = static_cast<int32_t>(b);
        hpos[t] = rows[b].npast + i;
      }
    }
    h0[B] = static_cast<int32_t>(t);
    if (t != T) std::exit(6);
    std::vector<int32_t> seq(hseq, hseq + B);
    for (int32_t& q : seq)
      if (q >= seqs) q = -1;
    RIG_OK(attn_check_rows(static_cast<int>(B), static_cast<int>(T), seqs, seq.data(), h0, hn));
    put(d_prow, 0, h.data(), h.size() * 4);
    for (size_t i = 0; i < T; ++i) put(d_pqkv, i * ld() * 2, qkv[i].data(), qkv[i].size() * 2);
    AttnPrefillArgs a;
    a.step.rows = static_cast<int>(B);
    a.step.tokens = static_cast<int>(T);
    a.step.decode = false;
    a.step.kv_len = kv_len;
    const int32_t* r = d_prow.as<int32_t>();
    a.step.row_seq = r;
    a.step.row_npast = r + B;
    a.step.row_ntok = r + 2 * B;
    a.step.row_tok0 = r + 3 * B;
    a.step.tok_row = r + 4 * B + 1;
    a.step.tok_pos = r + 4 * B + 1 + T;
    a.seqs = {d_cap.as<int32_t>(), d_err.as<uint32_t>(), seqs};
    a.kv = {d_pool.data(), d_table.as<int32_t>(), num_blocks, seqs, layers, blocks_per_seq, kKvBlockTokens, block_bytes, kKvFp16, shape.kv_heads,
            shape.head_dim};
    a.layer = layer;
    a.qkv = d_pqkv.as<uint16_t>();
    a.qkv_ld = static_cast<int>(ld());
    if (use_gains) {
      a.q_gain = d_gain.as<uint16_t>();
      a.k_gain = d_gain.as<uint16_t>() + shape.head_dim;
    }
    a.rope = d_turns.as<uint64_t>();
    a.workspace = d_pws.data();
    a.out = d_pout.as<uint16_t>();
    a.out_ld = static_cast<int>(out_ld());
    if (file) a.out_f32 = d_pf32.as<float>();
    if (file) a.q_codes = d_pq.as<uint16_t>();
    return a;
  }

  PStep run_prefill(const std::vector<PRow>& rows, const std::vector<std::vector<uint16_t>>& qkv, int kv_len, int layer = 0,
                    bool keep = false) {
    const size_t T = qkv.size();
    AttnPrefillArgs a = prepare(rows, qkv, kv_len, layer);
    RIG_OK(dev().fill_bytes_async(d_pout, 0, 0x5a, T * out_ld() * 2, st()));
    RIG_OK(dev().fill_bytes_async(d_pq, 0, 0x5a, T * qdim() * 2, st()));
    RIG_OK(st().synchronize());
    {
      std::vector<float> s(std::min<size_t>(T * qdim(), Machine::kPinned / 4), kF32Sentinel);
      for (size_t i = 0; i < T * qdim(); i += s.size()) put(d_pf32, i * 4, s.data(), std::min(s.size(), T * qdim() - i) * 4);
    }
    heartbeat("launch");
#if defined(TS_ATTN_RIG_KV)
    if (kv_format != kKvFp16) {
      a.kv.codec = kv_format;
      AttnKvArgs kv;
      if (d_pair.valid()) kv.pair_scales = d_pair.as<float>();
      AttnOptions o = opt;
      o.build = kv_copy ? AttnBuild::kCopy : AttnBuild::kRuntime;
      if (kv_copy) a.q_codes = nullptr, a.out_f32 = nullptr;
      RIG_OK(attn_prefill_kv(st(), shape, o, a, kv));
    } else
#endif
      RIG_OK(prefill_build(build, st(), shape, opt, a));
    RIG_OK(pool_diff(st(), d_pool.as<uint16_t>(), d_shadow.as<uint16_t>(), block_bytes / 2, num_blocks, d_table.as<int32_t>(),
                     d_table2.as<int32_t>(), static_cast<int>(table.size()), d_mask.as<uint32_t>()));
    RIG_OK(st().synchronize());
    heartbeat("done");
    write_from(d_pout, T * out_ld() * 2);
    write_from(d_pf32, T * qdim() * 4);
    write_from(d_pq, T * qdim() * 2);
    write(get(d_err, 0, error.size() * 4), error.size() * 4);
    const uint32_t* mask = static_cast<const uint32_t*>(get(d_mask, 0, static_cast<size_t>(num_blocks) * 4));
    std::vector<int32_t> changed;
    for (int b = 0; b < num_blocks; ++b)
      if (mask[b] & 1u) changed.push_back(b);
    const int32_t head[2] = {static_cast<int32_t>(changed.size()), (mask[0] & 0x80000000u) ? 0 : 1};
    write(head, 8);
    for (int32_t b : changed) {
      write(&b, 4);
      write(get(d_pool, static_cast<size_t>(b) * block_bytes, block_bytes), block_bytes);
      backend::Buffer &to = keep ? d_shadow : d_pool, &from = keep ? d_pool : d_shadow;
      RIG_OK(dev().copy_device_async(to, static_cast<size_t>(b) * block_bytes, from, static_cast<size_t>(b) * block_bytes, block_bytes, st()));
    }
    RIG_OK(st().synchronize());
    return PStep{};
  }
