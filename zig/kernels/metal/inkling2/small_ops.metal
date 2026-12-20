#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

// Inkling 2 Small (H=4608, E=384, 8 blocks/taps) Metal glue and runtime ops; FP32 serial reductions.
constant float INK2_SMALL_EPS = 1e-6f;
constant float INK2_SMALL_AR_SCALE = 0x1.e2b7dep-7f; // binary32(1 / sqrt(4608))
constant uint INK2_SMALL_H = 4608u;
constant uint INK2_SMALL_EXPERTS = 384u;
constant uint INK2_SMALL_BLOCKS = 8u;
constant uint INK2_SMALL_TAPS = 8u;

inline float ink2s_sigmoid(float x) {
  const float e = precise::exp(-fabs(x));
  return x < 0.0f ? precise::divide(e, 1.0f + e) : precise::divide(1.0f, 1.0f + e);
}

inline float ink2s_cap(float x, float c) {
  return c * precise::tanh(precise::divide(x, c));
}

inline float ink2s_value(const device bfloat* blocks, const device float* partial,
                         uint source, uint sources, uint d) {
  return source + 1u == sources ? partial[d] : float(blocks[size_t(source) * INK2_SMALL_H + d]);
}

// Two BF16 pairs of w and x multiplied and added to sum in column order.
inline float ink2s_pair(float sum, uint w, uint x) {
  sum += as_type<float>(w << 16u) * as_type<float>(x << 16u);
  return sum + as_type<float>(w & 0xffff0000u) * as_type<float>(x & 0xffff0000u);
}

// Serial FP32 dot over k columns (multiple of 32, 16-byte aligned) using batched 16-byte loads.
inline float ink2s_chain(const device bfloat* w, const device bfloat* x, uint k) {
  float sum = 0.0f;
  for (uint d = 0u; d < k; d += 32u) {
    uint4 a[4], b[4];
    for (uint i = 0u; i < 4u; ++i) {
      a[i] = *(const device uint4*)(w + d + 8u * i);
      b[i] = *(const device uint4*)(x + d + 8u * i);
    }
    for (uint i = 0u; i < 4u; ++i) {
      sum = ink2s_pair(sum, a[i].x, b[i].x);
      sum = ink2s_pair(sum, a[i].y, b[i].y);
      sum = ink2s_pair(sum, a[i].z, b[i].z);
      sum = ink2s_pair(sum, a[i].w, b[i].w);
    }
  }
  return sum;
}

struct InkSmallEmbedArgs { uint rows; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_embed_norm(
    const device uint* ids [[buffer(0)]], const device bfloat* table [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant InkSmallEmbedArgs& a [[buffer(4)]], uint t [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const device bfloat* x = table + size_t(ids[row]) * INK2_SMALL_H;
  float part = 0.0f;
  for (uint d = t; d < INK2_SMALL_H; d += 256u) { const float v = float(x[d]); part += v * v; }
  threadgroup float red[8], inverse;
  const float reduced = simd_sum(part);
  if (lane == 0u) red[t / 32u] = reduced;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float total = 0.0f;
    for (uint j = 0u; j < 8u; ++j) total += red[j];
    inverse = precise::rsqrt(precise::divide(total, float(INK2_SMALL_H)) + INK2_SMALL_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = t; d < INK2_SMALL_H; d += 256u)
    out[size_t(row) * INK2_SMALL_H + d] = bfloat(float(weight[d]) * (float(x[d]) * inverse));
}

struct InkSmallARArgs { uint sources, queries, rows, blocks_stride, partial_stride, out_stride; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_ar(
    const device bfloat* blocks_base [[buffer(0)]], const device float* partial_base [[buffer(1)]],
    const device float* queries [[buffer(2)]], device float* out_base [[buffer(3)]],
    constant InkSmallARArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint q = at.x, row = at.y;
  if (q >= a.queries || row >= a.rows || a.sources == 0u || a.sources > 9u) return;
  const device bfloat* blocks = blocks_base + size_t(row) * a.blocks_stride;
  const device float* partial = partial_base + size_t(row) * a.partial_stride;
  device float* out = out_base + size_t(row) * a.out_stride;
  threadgroup float red[2 * 9 * 8], means[9], weights[9];
  for (uint s = 0u; s < a.sources; ++s) {
    float ss = 0.0f;
    for (uint d = t; d < INK2_SMALL_H; d += 256u) {
      const float x = ink2s_value(blocks, partial, s, a.sources, d);
      ss += x * x;
    }
    const float reduced = simd_sum(ss);
    if (lane == 0u) red[s * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) for (uint s = 0u; s < a.sources; ++s) {
    float ss = 0.0f;
    for (uint j = 0u; j < 8u; ++j) ss += red[s * 8u + j];
    means[s] = precise::rsqrt(precise::divide(ss, float(INK2_SMALL_H)) + INK2_SMALL_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* dots = red + 72;
  for (uint s = 0u; s < a.sources; ++s) {
    float dot = 0.0f;
    for (uint d = t; d < INK2_SMALL_H; d += 256u) {
      const float z = ink2s_value(blocks, partial, s, a.sources, d) * means[s];
      dot += queries[size_t(q) * INK2_SMALL_H + d] * z;
    }
    const float reduced = simd_sum(dot);
    if (lane == 0u) dots[s * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float peak = -INFINITY;
    for (uint s = 0u; s < a.sources; ++s) {
      float dot = 0.0f;
      for (uint j = 0u; j < 8u; ++j) dot += dots[s * 8u + j];
      weights[s] = dot * INK2_SMALL_AR_SCALE;
      peak = max(peak, weights[s]);
    }
    float den = 0.0f;
    for (uint s = 0u; s < a.sources; ++s) { weights[s] = precise::exp(weights[s] - peak); den += weights[s]; }
    for (uint s = 0u; s < a.sources; ++s) weights[s] = precise::divide(weights[s], den);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = t; d < INK2_SMALL_H; d += 256u) {
    float acc = 0.0f;
    for (uint s = 0u; s < a.sources; ++s)
      acc += weights[s] * (ink2s_value(blocks, partial, s, a.sources, d) * means[s]);
    out[size_t(q) * INK2_SMALL_H + d] = acc;
  }
}

struct InkSmallConvArgs { uint rows, channels; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_conv_dynamic(
    const device bfloat* taps [[buffer(0)]], const device bfloat* input [[buffer(1)]],
    const device bfloat* static_w [[buffer(2)]], const device bfloat* projection [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant InkSmallConvArgs& a [[buffer(5)]],
    uint t [[thread_position_in_threadgroup]], uint r [[threadgroup_position_in_grid]]) {
  if (r >= a.rows) return;
  threadgroup float projected[32];
  if (t < 32u) {
    projected[t] = float(bfloat(ink2s_chain(projection + size_t(t) * INK2_SMALL_H,
                                            input + size_t(r) * INK2_SMALL_H, INK2_SMALL_H)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c = t; c < a.channels; c += 256u) {
    float sum = float(taps[size_t(r + 3u) * a.channels + c]);
    for (uint lag = 0u; lag < 4u; ++lag) {
      const float w = float(static_w[lag * a.channels + c]) + projected[4u * (c / 128u) + lag];
      sum += w * float(taps[size_t(r + 3u - lag) * a.channels + c]);
    }
    out[size_t(r) * a.channels + c] = bfloat(precise::divide(sum, 3.0f));
  }
}

struct InkSmallRouteArgs { uint rows; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_router(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device float* bias [[buffer(2)]], device uint* ids [[buffer(3)]],
    device float* weights [[buffer(4)]], constant InkSmallRouteArgs& a [[buffer(5)]],
    uint t [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
  if (row >= a.rows) return;
  threadgroup float scores[INK2_SMALL_EXPERTS], key[INK2_SMALL_EXPERTS], chosen[8];
  threadgroup uint picked[8], selected[INK2_SMALL_EXPERTS], any_nan;
  for (uint e = t; e < INK2_SMALL_EXPERTS; e += 256u) {
    scores[e] = ink2s_sigmoid(ink2s_chain(weight + size_t(e) * INK2_SMALL_H,
                                          x + size_t(row) * INK2_SMALL_H, INK2_SMALL_H));
    key[e] = scores[e] + bias[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Ranks 0 to 7 by (key descending, index ascending) match the serial scan; any NaN key runs the scan.
  bool saw_nan = false;
  for (uint e = t; e < INK2_SMALL_EXPERTS; e += 256u) {
    uint rank = 0u;
    for (uint f = 0u; f < INK2_SMALL_EXPERTS; ++f) {
      saw_nan = saw_nan || isnan(key[f]);
      rank += (key[f] > key[e] || (key[f] == key[e] && f < e)) ? 1u : 0u;
    }
    selected[e] = rank < 8u ? 1u : 0u;
  }
  if (t == 0u) any_nan = saw_nan ? 1u : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (any_nan != 0u) {
    if (t == 0u) {
      bool used[INK2_SMALL_EXPERTS] = {};
      for (uint j = 0u; j < 8u; ++j) {
        uint best = INK2_SMALL_EXPERTS;
        for (uint e = 0u; e < INK2_SMALL_EXPERTS; ++e) if (!used[e]) {
          if (best == INK2_SMALL_EXPERTS || key[e] > key[best]) best = e;
        }
        used[best] = true; picked[j] = best; chosen[j] = scores[best];
      }
      for (uint j = 1u; j < 8u; ++j) {
        uint id = picked[j]; float score = chosen[j]; uint k = j;
        while (k > 0u && picked[k - 1u] > id) { picked[k] = picked[k - 1u]; chosen[k] = chosen[k - 1u]; --k; }
        picked[k] = id; chosen[k] = score;
      }
    }
  } else {
    for (uint e = t; e < INK2_SMALL_EXPERTS; e += 256u) if (selected[e] != 0u) {
      uint at = 0u;
      for (uint f = 0u; f < e; ++f) at += selected[f];
      picked[at] = e; chosen[at] = scores[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 8u) {
    float den = 1e-20f;
    for (uint j = 0u; j < 8u; ++j) den += chosen[j];
    ids[row * 8u + t] = picked[t];
    weights[row * 8u + t] = precise::divide(chosen[t], den) * 8.0f;
  }
}

struct InkSmallLogitArgs { uint rows, vocab; };
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_small_logits(
    const device bfloat* h [[buffer(0)]], const device bfloat* unembed [[buffer(1)]],
    device float* out [[buffer(2)]], constant InkSmallLogitArgs& a [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  const uint v = at.x, r = at.y;
  if (v >= a.vocab || r >= a.rows) return;
  const float dot = ink2s_chain(unembed + size_t(v) * INK2_SMALL_H,
                                h + size_t(r) * INK2_SMALL_H, INK2_SMALL_H);
  out[size_t(r) * a.vocab + v] = ink2s_cap(float(bfloat(dot)), 30.0f);
}

struct InkSmallRuntimeArgs { uint count, boundary; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_attention_partial(
    const device bfloat* p [[buffer(0)]], const device bfloat* x [[buffer(1)]],
    device bfloat* blocks [[buffer(2)]], device float* t [[buffer(3)]],
    constant InkSmallRuntimeArgs& a [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i >= a.count) return;
  const uint row = i / INK2_SMALL_H, d = i % INK2_SMALL_H;
  t[i] = a.boundary ? float(x[i]) : float(p[i]) + float(x[i]);
  if (a.boundary) blocks[size_t(row) * INK2_SMALL_BLOCKS * INK2_SMALL_H + (a.boundary - 1u) * INK2_SMALL_H + d] = p[i];
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_capture_tap(
    const device bfloat* x [[buffer(0)]], device bfloat* y [[buffer(1)]],
    constant InkSmallRuntimeArgs& a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= a.count) return;
  const uint row = i / INK2_SMALL_H, d = i % INK2_SMALL_H;
  y[size_t(row) * INK2_SMALL_TAPS * INK2_SMALL_H + a.boundary * INK2_SMALL_H + d] = x[i];
}

// Coalesced multi-row logits: serial k=0..4607 summation matching ink2s_chain bit for bit.
template <uint SG, uint RPSG>
inline void ink2s_logits_coalesced(
    const device bfloat* h, const device bfloat* unembed, device float* out,
    uint rows, uint vocab, uint tid, uint sg, uint lane, uint2 tg,
    threadgroup uint (&sh_w)[32][33], threadgroup float2 (&sh_h)[SG * RPSG][32]) {
  constexpr uint TILE_R = SG * RPSG;
  const uint v0 = tg.x * 32u;
  if (v0 >= vocab) return;
  const uint r_start = tg.y * TILE_R;
  const uint r_end = min(r_start + TILE_R, rows);
  if (r_start >= r_end) return;
  const uint sub = tid >> 3u, col4 = (tid & 7u) << 2u, v = v0 + lane;
  constexpr uint ROW_STEP = (SG * 4u) < 32u ? (SG * 4u) : 32u;
  float acc[RPSG];
  for (uint rr = 0u; rr < RPSG; ++rr) acc[rr] = 0.0f;
  const uint row_base = r_start + sg * RPSG;
  const bool sg_active = row_base < r_end;
  for (uint k_step = 0u; k_step < 72u; ++k_step) {
    const uint d_bf = k_step * 64u;
    for (uint b = 0u; b < 32u; b += ROW_STEP) {
      const uint vr = b + sub;
      if (vr < 32u) {
        const uint4 wv = (v0 + vr < vocab)
            ? *(const device uint4*)(unembed + size_t(v0 + vr) * INK2_SMALL_H + d_bf + (col4 << 1u))
            : uint4(0u);
        sh_w[vr][col4 + 0u] = wv.x;
        sh_w[vr][col4 + 1u] = wv.y;
        sh_w[vr][col4 + 2u] = wv.z;
        sh_w[vr][col4 + 3u] = wv.w;
      }
    }
    for (uint rr = 0u; rr < RPSG; ++rr) {
      const uint r = sg * RPSG + rr;
      const uint hx = (r_start + r < r_end)
          ? *(const device uint*)(h + size_t(r_start + r) * INK2_SMALL_H + d_bf + (lane << 1u))
          : 0u;
      sh_h[r][lane] = float2(as_type<float>(hx << 16u), as_type<float>(hx & 0xffff0000u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {
      for (uint j = 0u; j < 32u; ++j) {
        const uint w = sh_w[lane][j];
        const float w0 = as_type<float>(w << 16u);
        const float w1 = as_type<float>(w & 0xffff0000u);
        for (uint rr = 0u; rr < RPSG; ++rr) {
          const float2 hv = sh_h[sg * RPSG + rr][j];
          acc[rr] = (acc[rr] + w0 * hv.x) + w1 * hv.y;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (v < vocab && sg_active) {
    for (uint rr = 0u; rr < RPSG; ++rr) {
      const uint row = row_base + rr;
      if (row < r_end) {
        const float rounded = float(bfloat(acc[rr]));
        out[size_t(row) * vocab + v] = ink2s_cap(rounded, 30.0f);
      }
    }
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_small_coalesced_logits_r1(
    const device bfloat* h [[buffer(0)]], const device bfloat* unembed [[buffer(1)]],
    device float* out [[buffer(2)]], constant InkSmallLogitArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup uint sh_w[32][33];
  threadgroup float2 sh_h[1][32];
  ink2s_logits_coalesced<1, 1>(h, unembed, out, a.rows, a.vocab, tid, sg, lane, tg, sh_w, sh_h);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_small_coalesced_logits_r4(
    const device bfloat* h [[buffer(0)]], const device bfloat* unembed [[buffer(1)]],
    device float* out [[buffer(2)]], constant InkSmallLogitArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup uint sh_w[32][33];
  threadgroup float2 sh_h[4][32];
  ink2s_logits_coalesced<4, 1>(h, unembed, out, a.rows, a.vocab, tid, sg, lane, tg, sh_w, sh_h);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_coalesced_logits_r8(
    const device bfloat* h [[buffer(0)]], const device bfloat* unembed [[buffer(1)]],
    device float* out [[buffer(2)]], constant InkSmallLogitArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup uint sh_w[32][33];
  threadgroup float2 sh_h[8][32];
  ink2s_logits_coalesced<8, 1>(h, unembed, out, a.rows, a.vocab, tid, sg, lane, tg, sh_w, sh_h);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_coalesced_logits_r16(
    const device bfloat* h [[buffer(0)]], const device bfloat* unembed [[buffer(1)]],
    device float* out [[buffer(2)]], constant InkSmallLogitArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup uint sh_w[32][33];
  threadgroup float2 sh_h[16][32];
  ink2s_logits_coalesced<8, 2>(h, unembed, out, a.rows, a.vocab, tid, sg, lane, tg, sh_w, sh_h);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_coalesced_logits_r32(
    const device bfloat* h [[buffer(0)]], const device bfloat* unembed [[buffer(1)]],
    device float* out [[buffer(2)]], constant InkSmallLogitArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup uint sh_w[32][33];
  threadgroup float2 sh_h[32][32];
  ink2s_logits_coalesced<8, 4>(h, unembed, out, a.rows, a.vocab, tid, sg, lane, tg, sh_w, sh_h);
}

// Coalesced multi-row router dot-product + sigmoid matching ink2s_chain bit for bit.
template <uint SG, uint RPSG>
inline void ink2s_route_scores_coalesced(
    const device bfloat* x, const device bfloat* weight, device float* scores_out,
    uint rows, uint tid, uint sg, uint lane, uint2 tg,
    threadgroup uint (&sh_w)[32][33], threadgroup float2 (&sh_x)[SG * RPSG][32]) {
  constexpr uint TILE_R = SG * RPSG;
  const uint e0 = tg.x * 32u;
  if (e0 >= INK2_SMALL_EXPERTS) return;
  const uint r_start = tg.y * TILE_R;
  const uint r_end = min(r_start + TILE_R, rows);
  if (r_start >= r_end) return;
  const uint sub = tid >> 3u, col4 = (tid & 7u) << 2u, e = e0 + lane;
  constexpr uint ROW_STEP = (SG * 4u) < 32u ? (SG * 4u) : 32u;
  float acc[RPSG];
  for (uint rr = 0u; rr < RPSG; ++rr) acc[rr] = 0.0f;
  const uint row_base = r_start + sg * RPSG;
  const bool sg_active = row_base < r_end;
  for (uint k_step = 0u; k_step < 72u; ++k_step) {
    const uint d_bf = k_step * 64u;
    for (uint b = 0u; b < 32u; b += ROW_STEP) {
      const uint er = b + sub;
      if (er < 32u) {
        const uint4 wv = *(const device uint4*)(weight + size_t(e0 + er) * INK2_SMALL_H + d_bf + (col4 << 1u));
        sh_w[er][col4 + 0u] = wv.x;
        sh_w[er][col4 + 1u] = wv.y;
        sh_w[er][col4 + 2u] = wv.z;
        sh_w[er][col4 + 3u] = wv.w;
      }
    }
    for (uint rr = 0u; rr < RPSG; ++rr) {
      const uint r = sg * RPSG + rr;
      const uint xv = (r_start + r < r_end)
          ? *(const device uint*)(x + size_t(r_start + r) * INK2_SMALL_H + d_bf + (lane << 1u))
          : 0u;
      sh_x[r][lane] = float2(as_type<float>(xv << 16u), as_type<float>(xv & 0xffff0000u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {
      for (uint j = 0u; j < 32u; ++j) {
        const uint w = sh_w[lane][j];
        const float w0 = as_type<float>(w << 16u);
        const float w1 = as_type<float>(w & 0xffff0000u);
        for (uint rr = 0u; rr < RPSG; ++rr) {
          const float2 hv = sh_x[sg * RPSG + rr][j];
          acc[rr] = (acc[rr] + w0 * hv.x) + w1 * hv.y;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (e < INK2_SMALL_EXPERTS && sg_active) {
    for (uint rr = 0u; rr < RPSG; ++rr) {
      const uint row = row_base + rr;
      if (row < r_end) scores_out[size_t(row) * INK2_SMALL_EXPERTS + e] = ink2s_sigmoid(acc[rr]);
    }
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_small_route_scores_r1(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    device float* scores [[buffer(2)]], constant InkSmallRouteArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup uint sh_w[32][33];
  threadgroup float2 sh_x[1][32];
  ink2s_route_scores_coalesced<1, 1>(x, weight, scores, a.rows, tid, sg, lane, tg, sh_w, sh_x);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_small_route_scores_r4(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    device float* scores [[buffer(2)]], constant InkSmallRouteArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup uint sh_w[32][33];
  threadgroup float2 sh_x[4][32];
  ink2s_route_scores_coalesced<4, 1>(x, weight, scores, a.rows, tid, sg, lane, tg, sh_w, sh_x);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_route_scores_r16(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    device float* scores [[buffer(2)]], constant InkSmallRouteArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup uint sh_w[32][33];
  threadgroup float2 sh_x[16][32];
  ink2s_route_scores_coalesced<8, 2>(x, weight, scores, a.rows, tid, sg, lane, tg, sh_w, sh_x);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_route_scores_r32(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    device float* scores [[buffer(2)]], constant InkSmallRouteArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup uint sh_w[32][33];
  threadgroup float2 sh_x[32][32];
  ink2s_route_scores_coalesced<8, 4>(x, weight, scores, a.rows, tid, sg, lane, tg, sh_w, sh_x);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_route_select(
    const device float* scores_in [[buffer(0)]], const device float* bias [[buffer(1)]],
    device uint* ids [[buffer(2)]], device float* weights [[buffer(3)]],
    constant InkSmallRouteArgs& a [[buffer(4)]],
    uint t [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
  if (row >= a.rows) return;
  threadgroup float sc_buf[INK2_SMALL_EXPERTS], k_buf[INK2_SMALL_EXPERTS], chosen[8];
  threadgroup uint picked[8], sel[INK2_SMALL_EXPERTS], nan_flag;
  const device float* row_sc = scores_in + size_t(row) * INK2_SMALL_EXPERTS;
  for (uint e = t; e < INK2_SMALL_EXPERTS; e += 256u) {
    const float sc = row_sc[e];
    sc_buf[e] = sc;
    k_buf[e] = bias[e] + sc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bool found_nan = false;
  for (uint e = t; e < INK2_SMALL_EXPERTS; e += 256u) {
    uint rank = 0u;
    for (uint f = 0u; f < INK2_SMALL_EXPERTS; ++f) {
      found_nan = found_nan || isnan(k_buf[f]);
      rank += (k_buf[f] > k_buf[e] || (k_buf[f] == k_buf[e] && f < e)) ? 1u : 0u;
    }
    sel[e] = rank < 8u ? 1u : 0u;
  }
  if (t == 0u) nan_flag = found_nan ? 1u : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (nan_flag != 0u) {
    if (t == 0u) {
      bool used[INK2_SMALL_EXPERTS] = {};
      for (uint j = 0u; j < 8u; ++j) {
        uint best = INK2_SMALL_EXPERTS;
        for (uint e = 0u; e < INK2_SMALL_EXPERTS; ++e) if (!used[e]) {
          if (best == INK2_SMALL_EXPERTS || k_buf[e] > k_buf[best]) best = e;
        }
        used[best] = true;
        picked[j] = best;
        chosen[j] = sc_buf[best];
      }
      for (uint j = 1u; j < 8u; ++j) {
        uint id = picked[j];
        float score = chosen[j];
        uint k = j;
        while (k > 0u && picked[k - 1u] > id) {
          picked[k] = picked[k - 1u];
          chosen[k] = chosen[k - 1u];
          --k;
        }
        picked[k] = id;
        chosen[k] = score;
      }
    }
  } else {
    for (uint e = t; e < INK2_SMALL_EXPERTS; e += 256u) if (sel[e] != 0u) {
      uint at = 0u;
      for (uint f = 0u; f < e; ++f) at += sel[f];
      picked[at] = e;
      chosen[at] = sc_buf[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 8u) {
    float den = 1e-20f;
    for (uint j = 0u; j < 8u; ++j) den += chosen[j];
    ids[row * 8u + t] = picked[t];
    weights[row * 8u + t] = precise::divide(chosen[t], den) * 8.0f;
  }
}

// Coalesced 8-row/TG dynamic short convolution matching ink2s_chain bit for bit.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_conv_dynamic_coalesced(
    const device bfloat* taps [[buffer(0)]], const device bfloat* input [[buffer(1)]],
    const device bfloat* static_w [[buffer(2)]], const device bfloat* projection [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant InkSmallConvArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tg [[threadgroup_position_in_grid]]) {
  const uint r_base = tg * 8u;
  if (r_base >= a.rows) return;
  const uint r = r_base + sg;
  const bool sg_active = r < a.rows;
  const uint pr = tid >> 3u, col4 = (tid & 7u) << 2u;

  threadgroup uint sh_w[32][33];
  threadgroup float2 sh_x[8][32];
  threadgroup float sh_proj[8][32];

  float acc = 0.0f;
  for (uint k_step = 0u; k_step < 72u; ++k_step) {
    const uint d_bf = k_step * 64u;
    const uint4 wv = *(const device uint4*)(projection + size_t(pr) * INK2_SMALL_H + d_bf + (col4 << 1u));
    sh_w[pr][col4 + 0u] = wv.x;
    sh_w[pr][col4 + 1u] = wv.y;
    sh_w[pr][col4 + 2u] = wv.z;
    sh_w[pr][col4 + 3u] = wv.w;
    const uint xv = sg_active ? *(const device uint*)(input + size_t(r) * INK2_SMALL_H + d_bf + (lane << 1u)) : 0u;
    sh_x[sg][lane] = float2(as_type<float>(xv << 16u), as_type<float>(xv & 0xffff0000u));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {
      for (uint j = 0u; j < 32u; ++j) {
        const uint w = sh_w[lane][j];
        const float w0 = as_type<float>(w << 16u);
        const float w1 = as_type<float>(w & 0xffff0000u);
        const float2 hv = sh_x[sg][j];
        acc = (acc + w0 * hv.x) + w1 * hv.y;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg_active) sh_proj[sg][lane] = float(bfloat(acc));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg_active) {
    for (uint c = lane; c < a.channels; c += 32u) {
      float sum = float(taps[size_t(r + 3u) * a.channels + c]);
      for (uint lag = 0u; lag < 4u; ++lag) {
        const uint sw_idx = c + lag * a.channels;
        const float w = float(static_w[sw_idx]) + sh_proj[sg][4u * (c / 128u) + lag];
        sum += w * float(taps[size_t(r + 3u - lag) * a.channels + c]);
      }
      out[size_t(r) * a.channels + c] = bfloat(precise::divide(sum, 3.0f));
    }
  }
}
