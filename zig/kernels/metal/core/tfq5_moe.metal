// TensorFold TFQ5 (1.5..5.0 bpw Gaussian Trellis) fused Metal MoE kernels with per-projection mixed rates.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#ifdef TF_ENABLE_NAX
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

#define TF5_UNROLL _Pragma("clang loop unroll(full)")

namespace tfq5_nax {
template <typename T> using frag = vec<T, 8>;
#ifdef TF_ENABLE_NAX
inline short2 frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}
template <typename T, typename P>
inline void frag_get(thread frag<T>& f, P p, int ld, int r, int c, short2 home) {
  const P q = p + (r + home.y) * ld + (c + home.x);
  TF5_UNROLL for (short e = 0; e < 8; ++e) f[e] = T(q[(e >> 2) * 8 * ld + (e & 3)]);
}
template <typename T, typename P>
inline void frag_get_t(thread frag<T>& f, P p, int ld, int r, int c, short2 home) {
  frag_get(f, p, ld, r, c, home);
}
template <typename O, typename P>
inline void frag_put_tg(thread const frag<float>& f, P p, int ld, int r, int c, short2 home) {
  P q = p + (r + home.y) * ld + (c + home.x);
  TF5_UNROLL for (short e = 0; e < 8; ++e) q[(e >> 2) * 8 * ld + (e & 3)] = O(f[e]);
}
template <typename C, typename A, typename B>
inline void mma_16x32_nt(thread frag<C>& lo, thread frag<C>& hi, thread const frag<A>& a,
                         thread const frag<B>& b0, thread const frag<B>& b1) {
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<A, B, C>();
  auto right = op.template get_right_input_cooperative_tensor<A, B, C>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, C>();
  TF5_UNROLL for (short e = 0; e < 8; ++e) {
    left[e] = a[e];
    right[e] = b0[e];
    right[8 + e] = b1[e];
    acc[e] = lo[e];
    acc[8 + e] = hi[e];
  }
  op.run(left, right, acc);
  TF5_UNROLL for (short e = 0; e < 8; ++e) {
    lo[e] = acc[e];
    hi[e] = acc[8 + e];
  }
}
#else
#define TF5_COL(e) (((e) & 1) + 8 * (((e) >> 1) & 1))
inline short2 frag_home(ushort l) {
  return short2(short(((l & 8) >> 1) | ((l & 1) << 1)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}
template <typename T, typename P>
inline void frag_get(thread frag<T>& f, P p, int ld, int r, int c, short2 home) {
  const P q = p + (r + home.y) * ld + (c + home.x);
  TF5_UNROLL for (short e = 0; e < 8; ++e) f[e] = T(q[(e >> 2) * 8 * ld + TF5_COL(e)]);
}
template <typename T, typename P>
inline void frag_get_t(thread frag<T>& f, P p, int ld, int r, int c, short2 home) {
  TF5_UNROLL for (short e = 0; e < 8; ++e) {
    f[e] = T(p[(r + home.x + TF5_COL(e)) * ld + c + home.y + (e >> 2) * 8]);
  }
}
template <typename O, typename P>
inline void frag_put_tg(thread const frag<float>& f, P p, int ld, int r, int c, short2 home) {
  P q = p + (r + home.y) * ld + (c + home.x);
  TF5_UNROLL for (short e = 0; e < 8; ++e) q[(e >> 2) * 8 * ld + TF5_COL(e)] = O(f[e]);
}
template <typename C, typename A, typename B>
inline void mma_16x32_nt(thread frag<C>& lo, thread frag<C>& hi, thread const frag<A>& a,
                         thread const frag<B>& b0, thread const frag<B>& b1) {
  simdgroup_matrix<A, 8, 8> a00, a01, a10, a11;
  simdgroup_matrix<B, 8, 8> b00, b01, b10, b11, c00, c01, c10, c11;
  simdgroup_matrix<C, 8, 8> d00, d01, d10, d11, e00, e01, e10, e11;
  a00.thread_elements()[0] = a[0]; a00.thread_elements()[1] = a[1];
  a01.thread_elements()[0] = a[2]; a01.thread_elements()[1] = a[3];
  a10.thread_elements()[0] = a[4]; a10.thread_elements()[1] = a[5];
  a11.thread_elements()[0] = a[6]; a11.thread_elements()[1] = a[7];
  b00.thread_elements()[0] = b0[0]; b00.thread_elements()[1] = b0[1];
  b01.thread_elements()[0] = b0[2]; b01.thread_elements()[1] = b0[3];
  b10.thread_elements()[0] = b0[4]; b10.thread_elements()[1] = b0[5];
  b11.thread_elements()[0] = b0[6]; b11.thread_elements()[1] = b0[7];
  c00.thread_elements()[0] = b1[0]; c00.thread_elements()[1] = b1[1];
  c01.thread_elements()[0] = b1[2]; c01.thread_elements()[1] = b1[3];
  c10.thread_elements()[0] = b1[4]; c10.thread_elements()[1] = b1[5];
  c11.thread_elements()[0] = b1[6]; c11.thread_elements()[1] = b1[7];
  d00.thread_elements()[0] = lo[0]; d00.thread_elements()[1] = lo[1];
  d01.thread_elements()[0] = lo[2]; d01.thread_elements()[1] = lo[3];
  d10.thread_elements()[0] = lo[4]; d10.thread_elements()[1] = lo[5];
  d11.thread_elements()[0] = lo[6]; d11.thread_elements()[1] = lo[7];
  e00.thread_elements()[0] = hi[0]; e00.thread_elements()[1] = hi[1];
  e01.thread_elements()[0] = hi[2]; e01.thread_elements()[1] = hi[3];
  e10.thread_elements()[0] = hi[4]; e10.thread_elements()[1] = hi[5];
  e11.thread_elements()[0] = hi[6]; e11.thread_elements()[1] = hi[7];
  simdgroup_multiply_accumulate(d00, a00, b00, d00);
  simdgroup_multiply_accumulate(d01, a00, b01, d01);
  simdgroup_multiply_accumulate(d10, a10, b00, d10);
  simdgroup_multiply_accumulate(d11, a10, b01, d11);
  simdgroup_multiply_accumulate(e00, a00, c00, e00);
  simdgroup_multiply_accumulate(e01, a00, c01, e01);
  simdgroup_multiply_accumulate(e10, a10, c00, e10);
  simdgroup_multiply_accumulate(e11, a10, c01, e11);
  simdgroup_multiply_accumulate(d00, a01, b10, d00);
  simdgroup_multiply_accumulate(d01, a01, b11, d01);
  simdgroup_multiply_accumulate(d10, a11, b10, d10);
  simdgroup_multiply_accumulate(d11, a11, b11, d11);
  simdgroup_multiply_accumulate(e00, a01, c10, e00);
  simdgroup_multiply_accumulate(e01, a01, c11, e01);
  simdgroup_multiply_accumulate(e10, a11, c10, e10);
  simdgroup_multiply_accumulate(e11, a11, c11, e11);
  lo[0] = d00.thread_elements()[0]; lo[1] = d00.thread_elements()[1];
  lo[2] = d01.thread_elements()[0]; lo[3] = d01.thread_elements()[1];
  lo[4] = d10.thread_elements()[0]; lo[5] = d10.thread_elements()[1];
  lo[6] = d11.thread_elements()[0]; lo[7] = d11.thread_elements()[1];
  hi[0] = e00.thread_elements()[0]; hi[1] = e00.thread_elements()[1];
  hi[2] = e01.thread_elements()[0]; hi[3] = e01.thread_elements()[1];
  hi[4] = e10.thread_elements()[0]; hi[5] = e10.thread_elements()[1];
  hi[6] = e11.thread_elements()[0]; hi[7] = e11.thread_elements()[1];
}
#undef TF5_COL
#endif
} // namespace tfq5_nax

struct TfTfq5ExpertMeta {
  ulong gate_word_off, up_word_off, down_word_off;
  uint gate_sc_off, up_sc_off, down_sc_off;
  uint gate_su_off, gate_sv_off, up_su_off, up_sv_off, down_su_off, down_sv_off;
  uint gate_rate_x2, up_rate_x2, down_rate_x2, flags;
  uint pad0;
};

struct TfTfq5MoeParams {
  uint rows, dims, inter, experts;
  uint top_k, pick_stride, out_slot_stride, act_mode;
  float param0, param1;
  uint x_stride, flags;
};

inline void tfq5m_fwht128_simd4(thread float4& v, uint lane) {
  TF5_UNROLL
  for (ushort d = 1; d <= 16; d <<= 1) {
    const float ox = simd_shuffle_xor(v.x, d);
    const float oy = simd_shuffle_xor(v.y, d);
    const float oz = simd_shuffle_xor(v.z, d);
    const float ow = simd_shuffle_xor(v.w, d);
    const bool lo = (lane & d) == 0u;
    v.x = lo ? (v.x + ox) : (ox - v.x);
    v.y = lo ? (v.y + oy) : (oy - v.y);
    v.z = lo ? (v.z + oz) : (oz - v.z);
    v.w = lo ? (v.w + ow) : (ow - v.w);
  }
  const float a0 = v.x + v.y, b0 = v.x - v.y;
  const float a1 = v.z + v.w, b1 = v.z - v.w;
  constexpr float inv = 0.08838834764831845f;
  v = float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
}

inline float4 tfq5m_load4(const device uchar* x, ulong off, uint is_f32) {
  if (is_f32) return *reinterpret_cast<const device float4*>(reinterpret_cast<const device float*>(x) + off);
  const device bfloat* p = reinterpret_cast<const device bfloat*>(x) + off;
  return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}

inline float4 tfq5m_mul_su(float4 v, const device half* su_sv, uint base_off, uint col, bool enabled) {
  if (!enabled) return v;
  const half4 h = *reinterpret_cast<const device half4*>(su_sv + base_off + col);
  return v * float4(h);
}

inline void tfq5m_store4(device uchar* y, ulong off, float4 v, uint is_f32) {
  if (is_f32) {
    *reinterpret_cast<device float4*>(reinterpret_cast<device float*>(y) + off) = v;
    return;
  }
  device bfloat* p = reinterpret_cast<device bfloat*>(y) + off;
  p[0] = bfloat(v.x);
  p[1] = bfloat(v.y);
  p[2] = bfloat(v.z);
  p[3] = bfloat(v.w);
}

template <uint RATE_X2>
inline uint tfq5m_vw(const device uint* tw, uint idx) {
  constexpr uint nwords = 4u * RATE_X2;
  if (idx == 0u) return 0x5A5Au;
  return (idx <= nwords) ? tw[idx - 1u] : 0u;
}

template <uint RATE_X2>
inline void tfq5m_block_accum(
    const device uint* blk_w, float fsc, constant half* lut2048,
    const threadgroup float* s_xrot, uint sg, uint lane,
    thread float& acc_lo, thread float& acc_hi) {
  constexpr uint tw = 4u * RATE_X2;
  constexpr uint k_even = RATE_X2 >> 1;
  constexpr uint k_odd = (RATE_X2 + 1u) >> 1;
  const uint t = lane & 3u;
  const uint b0 = 16u + 4u * lane * RATE_X2 + k_even;
  const uint widx = b0 >> 5;
  const uint off = b0 & 31u;

  float blo = 0.0f, bhi = 0.0f;
  TF5_UNROLL
  for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
    const device uint* tw_ptr = blk_w + (8u * tc8 + sg) * tw;
    const uint t0 = tfq5m_vw<RATE_X2>(tw_ptr, widx);
    const uint t1 = tfq5m_vw<RATE_X2>(tw_ptr, widx + 1u);
    const uint t2 = tfq5m_vw<RATE_X2>(tw_ptr, widx + 2u);
    const ulong hi = (ulong(t0) << 32) | ulong(t1);
    const ulong bits = off ? ((hi << off) | (ulong(t2) >> (32u - off))) : hi;
    half w[8];
    TF5_UNROLL
    for (uint pair = 0u; pair < 4u; ++pair) {
      const uint s_e = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
      const uint s_o = uint((bits >> (48u - pair * RATE_X2 - k_odd)) & 0xFFFFul);
      w[2u * pair] = lut2048[(s_e * 0x61C88647u) >> 21];
      w[2u * pair + 1u] = lut2048[(s_o * 0x61C88647u) >> 21];
    }
    const threadgroup float* xp = s_xrot + tc8 * 16u + 2u * t;
    const float2 x01 = *reinterpret_cast<const threadgroup float2*>(xp);
    const float2 x89 = *reinterpret_cast<const threadgroup float2*>(xp + 8u);
    blo = fma(float(w[3]), x89.y, fma(float(w[2]), x89.x, fma(float(w[1]), x01.y, fma(float(w[0]), x01.x, blo))));
    bhi = fma(float(w[7]), x89.y, fma(float(w[6]), x89.x, fma(float(w[5]), x01.y, fma(float(w[4]), x01.x, bhi))));
  }
  acc_lo = fma(blo, fsc, acc_lo);
  acc_hi = fma(bhi, fsc, acc_hi);
}

inline void tfq5m_block_dispatch(
    uint rate_x2, const device uint* row_w, uint bc, float fsc, constant half* lut2048,
    const threadgroup float* s_xrot, uint sg, uint lane,
    thread float& acc_lo, thread float& acc_hi) {
  const device uint* blk_w = row_w + ulong(bc) * (256ul * rate_x2);
  switch (rate_x2) {
    case 3u:  tfq5m_block_accum<3>(blk_w,  fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    case 4u:  tfq5m_block_accum<4>(blk_w,  fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    case 5u:  tfq5m_block_accum<5>(blk_w,  fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    case 6u:  tfq5m_block_accum<6>(blk_w,  fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    case 7u:  tfq5m_block_accum<7>(blk_w,  fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    case 8u:  tfq5m_block_accum<8>(blk_w,  fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    case 9u:  tfq5m_block_accum<9>(blk_w,  fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    case 10u: tfq5m_block_accum<10>(blk_w, fsc, lut2048, s_xrot, sg, lane, acc_lo, acc_hi); break;
    default: break;
  }
}

inline float tfq5m_activate(float g, float u, uint mode, float p0, float p1) {
  if (mode == 2u) {
    const float raw = float(bfloat(g));
    const float up = float(bfloat(u));
    const float gc = p0 * metal::precise::tanh(metal::precise::divide(raw, p0));
    const float uc = p1 * metal::precise::tanh(metal::precise::divide(up, p1));
    const float sig = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-raw));
    return (gc * sig) * uc;
  }
  float gv = g, uv = u;
  if (mode == 0u && p0 > 0.0f) {
    gv = min(gv, p0);
    uv = clamp(uv, -p0, p0);
  }
  return metal::precise::divide(gv, 1.0f + metal::precise::exp(-gv)) * uv;
}

// Fused MoE gate+up (independent gate_rate_x2, up_rate_x2) -> inv-FWHT -> sv -> SwiGLU -> act_out.
kernel void tf_tfq5_moe_gu_swiglu(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device half* su_sv [[buffer(2)]], const device TfTfq5ExpertMeta* metas [[buffer(3)]],
    constant half* lut2048 [[buffer(4)]], const device uchar* X [[buffer(5)]],
    const device int* picks [[buffer(6)]], device uchar* act_out [[buffer(7)]],
    constant TfTfq5MoeParams& p [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint br = tg.x, slot_flat = tg.y;
  const uint row = slot_flat / p.top_k, s = slot_flat - row * p.top_k;
  const int eid = picks[ulong(row) * p.pick_stride + s];
  if (eid < 0 || uint(eid) >= p.experts) return;

  const TfTfq5ExpertMeta em = metas[eid];
  const uint nbc = p.dims >> 7;
  const uint in_f32 = p.flags & 1u, act_f32 = (p.flags >> 2) & 1u;
  const bool g_has_su = (em.flags & 1u) != 0u, g_has_sv = (em.flags & 2u) != 0u;
  const bool u_has_su = (em.flags & 4u) != 0u, u_has_sv = (em.flags & 8u) != 0u;
  const bool same_su = (!g_has_su && !u_has_su) || (g_has_su && u_has_su && em.gate_su_off == em.up_su_off);

  threadgroup float s_xg[128], s_xu[128], s_yg[128], s_yu[128];
  const device uint* g_row_w = words + em.gate_word_off + ulong(br) * nbc * (256ul * em.gate_rate_x2);
  const device uint* u_row_w = words + em.up_word_off + ulong(br) * nbc * (256ul * em.up_rate_x2);
  const device half* g_row_sc = scales + em.gate_sc_off + ulong(br) * nbc;
  const device half* u_row_sc = scales + em.up_sc_off + ulong(br) * nbc;

  float glo = 0.0f, ghi = 0.0f, ulo = 0.0f, uhi = 0.0f;
  for (uint bc = 0u; bc < nbc; ++bc) {
    if (sg == 0u) {
      const uint col = bc * 128u + lane * 4u;
      float4 vx = tfq5m_load4(X, ulong(row) * p.x_stride + col, in_f32);
      vx = tfq5m_mul_su(vx, su_sv, em.gate_su_off, col, g_has_su);
      tfq5m_fwht128_simd4(vx, lane);
      *reinterpret_cast<threadgroup float4*>(s_xg + lane * 4u) = vx;
    } else if (!same_su && sg == 1u) {
      const uint col = bc * 128u + lane * 4u;
      float4 vx = tfq5m_load4(X, ulong(row) * p.x_stride + col, in_f32);
      vx = tfq5m_mul_su(vx, su_sv, em.up_su_off, col, u_has_su);
      tfq5m_fwht128_simd4(vx, lane);
      *reinterpret_cast<threadgroup float4*>(s_xu + lane * 4u) = vx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfq5m_block_dispatch(em.gate_rate_x2, g_row_w, bc, float(g_row_sc[bc]), lut2048, s_xg, sg, lane, glo, ghi);
    const threadgroup float* xu_ptr = same_su ? s_xg : s_xu;
    tfq5m_block_dispatch(em.up_rate_x2, u_row_w, bc, float(u_row_sc[bc]), lut2048, xu_ptr, sg, lane, ulo, uhi);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  glo += simd_shuffle_xor(glo, ushort(1)); glo += simd_shuffle_xor(glo, ushort(2));
  ghi += simd_shuffle_xor(ghi, ushort(1)); ghi += simd_shuffle_xor(ghi, ushort(2));
  ulo += simd_shuffle_xor(ulo, ushort(1)); ulo += simd_shuffle_xor(ulo, ushort(2));
  uhi += simd_shuffle_xor(uhi, ushort(1)); uhi += simd_shuffle_xor(uhi, ushort(2));

  const uint g = lane >> 2, t = lane & 3u;
  if (t == 0u) {
    s_yg[sg * 16u + g] = glo; s_yg[sg * 16u + g + 8u] = ghi;
    s_yu[sg * 16u + g] = ulo; s_yu[sg * 16u + g + 8u] = uhi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float4 vg = *reinterpret_cast<const threadgroup float4*>(s_yg + lane * 4u);
    float4 vu = *reinterpret_cast<const threadgroup float4*>(s_yu + lane * 4u);
    tfq5m_fwht128_simd4(vg, lane);
    tfq5m_fwht128_simd4(vu, lane);
    const uint col = br * 128u + lane * 4u;
    vg = tfq5m_mul_su(vg, su_sv, em.gate_sv_off, col, g_has_sv);
    vu = tfq5m_mul_su(vu, su_sv, em.up_sv_off, col, u_has_sv);
    float4 va = float4(
        tfq5m_activate(vg.x, vu.x, p.act_mode, p.param0, p.param1),
        tfq5m_activate(vg.y, vu.y, p.act_mode, p.param0, p.param1),
        tfq5m_activate(vg.z, vu.z, p.act_mode, p.param0, p.param1),
        tfq5m_activate(vg.w, vu.w, p.act_mode, p.param0, p.param1));
    tfq5m_store4(act_out, ulong(slot_flat) * p.inter + col, va, act_f32);
  }
}

// Fused MoE down (independent down_rate_x2) -> inv-FWHT -> sv -> ey[row, slot, dims].
kernel void tf_tfq5_moe_down(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device half* su_sv [[buffer(2)]], const device TfTfq5ExpertMeta* metas [[buffer(3)]],
    constant half* lut2048 [[buffer(4)]], const device uchar* act_in [[buffer(5)]],
    const device int* picks [[buffer(6)]], device uchar* ey [[buffer(7)]],
    constant TfTfq5MoeParams& p [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint br = tg.x, slot_flat = tg.y;
  const uint row = slot_flat / p.top_k, s = slot_flat - row * p.top_k;
  const int eid = picks[ulong(row) * p.pick_stride + s];
  if (eid < 0 || uint(eid) >= p.experts) {
    if (sg == 0u) {
      const uint out_f32 = (p.flags >> 1) & 1u;
      const uint col = br * 128u + lane * 4u;
      tfq5m_store4(ey, (ulong(row) * p.out_slot_stride + s) * p.dims + col, float4(0.0f), out_f32);
    }
    return;
  }

  const TfTfq5ExpertMeta em = metas[eid];
  const uint nbc = p.inter >> 7;
  const uint out_f32 = (p.flags >> 1) & 1u, act_f32 = (p.flags >> 2) & 1u;
  const bool d_has_su = (em.flags & 16u) != 0u, d_has_sv = (em.flags & 32u) != 0u;

  threadgroup float s_xrot[128], s_yrot[128];
  const device uint* d_row_w = words + em.down_word_off + ulong(br) * nbc * (256ul * em.down_rate_x2);
  const device half* d_row_sc = scales + em.down_sc_off + ulong(br) * nbc;

  float acc_lo = 0.0f, acc_hi = 0.0f;
  for (uint bc = 0u; bc < nbc; ++bc) {
    if (sg == 0u) {
      const uint col = bc * 128u + lane * 4u;
      float4 vx = tfq5m_load4(act_in, ulong(slot_flat) * p.inter + col, act_f32);
      vx = tfq5m_mul_su(vx, su_sv, em.down_su_off, col, d_has_su);
      tfq5m_fwht128_simd4(vx, lane);
      *reinterpret_cast<threadgroup float4*>(s_xrot + lane * 4u) = vx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tfq5m_block_dispatch(em.down_rate_x2, d_row_w, bc, float(d_row_sc[bc]), lut2048, s_xrot, sg, lane, acc_lo, acc_hi);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  acc_lo += simd_shuffle_xor(acc_lo, ushort(1)); acc_lo += simd_shuffle_xor(acc_lo, ushort(2));
  acc_hi += simd_shuffle_xor(acc_hi, ushort(1)); acc_hi += simd_shuffle_xor(acc_hi, ushort(2));

  const uint g = lane >> 2, t = lane & 3u;
  if (t == 0u) {
    s_yrot[sg * 16u + g] = acc_lo;
    s_yrot[sg * 16u + g + 8u] = acc_hi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float4 vy = *reinterpret_cast<const threadgroup float4*>(s_yrot + lane * 4u);
    tfq5m_fwht128_simd4(vy, lane);
    const uint col = br * 128u + lane * 4u;
    vy = tfq5m_mul_su(vy, su_sv, em.down_sv_off, col, d_has_sv);
    tfq5m_store4(ey, (ulong(row) * p.out_slot_stride + s) * p.dims + col, vy, out_f32);
  }
}

// Remaps global routed expert ids into [0, count) for EP-in-TP ranks, setting non-owned ids to -1.
kernel void tf_tfq5_moe_own_picks(
    const device int* picks_in [[buffer(0)]], device int* picks_out [[buffer(1)]],
    constant uint4& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= p.x) return;
  const int id = picks_in[i];
  picks_out[i] = (id >= int(p.y) && id < int(p.y + p.z)) ? (id - int(p.y)) : -1;
}

struct TfTfq5GroupItem {
  int eid;
  uint first;
  uint nb;
  uint pad;
};

// Buckets (row, slot) picks by expert id into tiles of up to grp_cap tokens and writes indirect dispatch grids.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_tfq5_moe_group_picks(
    const device int* picks [[buffer(0)]],
    device TfTfq5GroupItem* items [[buffer(1)]],
    device uint* members [[buffer(2)]],
    device uint* ind_args [[buffer(3)]],
    device uchar* ey [[buffer(4)]],
    constant TfTfq5MoeParams& p [[buffer(5)]],
    constant uint& grp_cap [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint MAX_E = 512u;
  threadgroup atomic_uint s_cnt[MAX_E];
  threadgroup atomic_uint s_cur[MAX_E];
  threadgroup uint s_off[MAX_E];
  threadgroup uint s_igrp[MAX_E];

  for (uint e = tid; e < MAX_E; e += 256u) atomic_store_explicit(&s_cnt[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_slots = p.rows * p.top_k;
  const uint out_f32 = (p.flags >> 1) & 1u;
  for (uint sf = tid; sf < total_slots; sf += 256u) {
    const uint row = sf / p.top_k, s = sf - row * p.top_k;
    const int eid = picks[ulong(row) * p.pick_stride + s];
    if (eid >= 0 && uint(eid) < p.experts && uint(eid) < MAX_E) {
      atomic_fetch_add_explicit(&s_cnt[uint(eid)], 1u, memory_order_relaxed);
    } else {
      const ulong base = (ulong(row) * p.out_slot_stride + s) * p.dims;
      for (uint col = 0u; col < p.dims; col += 4u) tfq5m_store4(ey, base + col, float4(0.0f), out_f32);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint m_off = 0u, i_off = 0u;
    const uint ne = min(p.experts, MAX_E);
    for (uint e = 0u; e < ne; ++e) {
      const uint c = atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
      s_off[e] = m_off;
      s_igrp[e] = i_off;
      atomic_store_explicit(&s_cur[e], 0u, memory_order_relaxed);
      m_off += c;
      i_off += (c + grp_cap - 1u) / grp_cap;
    }
    const uint gu_y = max(i_off, 1u);
    ind_args[0] = 2u * (p.inter >> 7);
    ind_args[1] = gu_y;
    ind_args[2] = 1u;
    ind_args[3] = p.dims >> 7;
    ind_args[4] = gu_y;
    ind_args[5] = 1u;
    ind_args[6] = i_off;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint sf = tid; sf < total_slots; sf += 256u) {
    const uint row = sf / p.top_k, s = sf - row * p.top_k;
    const int eid = picks[ulong(row) * p.pick_stride + s];
    if (eid >= 0 && uint(eid) < p.experts && uint(eid) < MAX_E) {
      const uint ue = uint(eid);
      const uint pos = atomic_fetch_add_explicit(&s_cur[ue], 1u, memory_order_relaxed);
      members[s_off[ue] + pos] = sf;
    }
  }
  const uint ne = min(p.experts, MAX_E);
  for (uint e = tid; e < ne; e += 256u) {
    const uint c = atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
    if (c == 0u) continue;
    const uint base_m = s_off[e], base_i = s_igrp[e];
    const uint ng = (c + grp_cap - 1u) / grp_cap;
    for (uint g = 0u; g < ng; ++g) {
      items[base_i + g] = TfTfq5GroupItem{int(e), base_m + g * grp_cap, min(grp_cap, c - g * grp_cap), 0u};
    }
  }
}

// Pre-rotates input X per (slot, gate/up) once with su * FWHT-128 and quad-packs [2t, 2t+1, 2t+8, 2t+9].
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_tfq5_moe_prep_gu(
    const device uchar* X [[buffer(0)]],
    const device half* su_sv [[buffer(1)]],
    const device TfTfq5ExpertMeta* metas [[buffer(2)]],
    const device int* picks [[buffer(3)]],
    device float4* x_rot [[buffer(4)]],
    constant TfTfq5MoeParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint bc = tg.x, slot_flat = tg.y;
  const uint row = slot_flat / p.top_k, s = slot_flat - row * p.top_k;
  const int eid = picks[ulong(row) * p.pick_stride + s];
  if (eid < 0 || uint(eid) >= p.experts) return;

  const TfTfq5ExpertMeta em = metas[eid];
  const uint nbc = p.dims >> 7;
  const uint in_f32 = p.flags & 1u;
  const bool g_has_su = (em.flags & 1u) != 0u, u_has_su = (em.flags & 4u) != 0u;
  const bool same_su = (!g_has_su && !u_has_su) || (g_has_su && u_has_su && em.gate_su_off == em.up_su_off);

  const uint col = bc * 128u + lane * 4u;
  const float4 vx = tfq5m_load4(X, ulong(row) * p.x_stride + col, in_f32);
  float4 vg = tfq5m_mul_su(vx, su_sv, em.gate_su_off, col, g_has_su);
  tfq5m_fwht128_simd4(vg, lane);
  const float4 partner = float4(simd_shuffle_xor(vg.x, ushort(2)), simd_shuffle_xor(vg.y, ushort(2)),
                                simd_shuffle_xor(vg.z, ushort(2)), simd_shuffle_xor(vg.w, ushort(2)));
  const uint tc8 = lane >> 2, sub = lane & 3u, t_out = (sub & 1u) * 2u + (sub >> 1);
  const float4 qg = (sub < 2u) ? float4(vg.x, vg.y, partner.x, partner.y) : float4(partner.z, partner.w, vg.z, vg.w);

  const ulong g_base = ((ulong(slot_flat) * 2ul + 0ul) * nbc + bc) * 32ul;
  const ulong u_base = ((ulong(slot_flat) * 2ul + 1ul) * nbc + bc) * 32ul;
  x_rot[g_base + tc8 * 4u + t_out] = qg;
  if (same_su) {
    x_rot[u_base + tc8 * 4u + t_out] = qg;
  } else {
    float4 vu = tfq5m_mul_su(vx, su_sv, em.up_su_off, col, u_has_su);
    tfq5m_fwht128_simd4(vu, lane);
    const float4 pu = float4(simd_shuffle_xor(vu.x, ushort(2)), simd_shuffle_xor(vu.y, ushort(2)),
                             simd_shuffle_xor(vu.z, ushort(2)), simd_shuffle_xor(vu.w, ushort(2)));
    const float4 qu = (sub < 2u) ? float4(vu.x, vu.y, pu.x, pu.y) : float4(pu.z, pu.w, vu.z, vu.w);
    x_rot[u_base + tc8 * 4u + t_out] = qu;
  }
}

// Fuses gate/up inv-FWHT-128 + sv + SwiGLU activation + BF16 rounding with down_su * FWHT-128 pre-rotation.
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_tfq5_moe_finish_gu_rot(
    const device half* su_sv [[buffer(0)]], const device TfTfq5ExpertMeta* metas [[buffer(1)]],
    const device int* picks [[buffer(2)]], const device float* sums [[buffer(3)]],
    device uchar* act_out [[buffer(4)]], device float4* act_rot [[buffer(5)]],
    constant TfTfq5MoeParams& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint br = tg.x, slot_flat = tg.y;
  const uint row = slot_flat / p.top_k, s = slot_flat - row * p.top_k;
  const int eid = picks[ulong(row) * p.pick_stride + s];
  if (eid < 0 || uint(eid) >= p.experts) return;

  const TfTfq5ExpertMeta em = metas[eid];
  const uint col = br * 128u + lane * 4u;
  const uint act_f32 = (p.flags >> 2) & 1u;
  float4 vg = *reinterpret_cast<const device float4*>(sums + (ulong(slot_flat) * 2ul + 0ul) * p.inter + col);
  float4 vu = *reinterpret_cast<const device float4*>(sums + (ulong(slot_flat) * 2ul + 1ul) * p.inter + col);
  tfq5m_fwht128_simd4(vg, lane);
  tfq5m_fwht128_simd4(vu, lane);
  vg = tfq5m_mul_su(vg, su_sv, em.gate_sv_off, col, (em.flags & 2u) != 0u);
  vu = tfq5m_mul_su(vu, su_sv, em.up_sv_off, col, (em.flags & 8u) != 0u);
  float4 va = float4(
      tfq5m_activate(vg.x, vu.x, p.act_mode, p.param0, p.param1),
      tfq5m_activate(vg.y, vu.y, p.act_mode, p.param0, p.param1),
      tfq5m_activate(vg.z, vu.z, p.act_mode, p.param0, p.param1),
      tfq5m_activate(vg.w, vu.w, p.act_mode, p.param0, p.param1));
  if (!act_f32) va = float4(float(bfloat(va.x)), float(bfloat(va.y)), float(bfloat(va.z)), float(bfloat(va.w)));
  if ((p.flags & 8u) != 0u) tfq5m_store4(act_out, ulong(slot_flat) * p.inter + col, va, act_f32);

  float4 vd = tfq5m_mul_su(va, su_sv, em.down_su_off, col, (em.flags & 16u) != 0u);
  tfq5m_fwht128_simd4(vd, lane);
  const float4 pd = float4(simd_shuffle_xor(vd.x, ushort(2)), simd_shuffle_xor(vd.y, ushort(2)),
                           simd_shuffle_xor(vd.z, ushort(2)), simd_shuffle_xor(vd.w, ushort(2)));
  const uint tc8 = lane >> 2, sub = lane & 3u, t_out = (sub & 1u) * 2u + (sub >> 1);
  const float4 qd = (sub < 2u) ? float4(vd.x, vd.y, pd.x, pd.y) : float4(pd.z, pd.w, vd.z, vd.w);
  const uint nbc = p.inter >> 7;
  act_rot[(ulong(slot_flat) * nbc + br) * 32ul + tc8 * 4u + t_out] = qd;
}

template <uint RATE_X2>
inline uint3 tfq5f_load_words(const device uint* tw, uint lane) {
  constexpr uint k_even = RATE_X2 >> 1;
  const uint widx = (16u + 4u * lane * RATE_X2 + k_even) >> 5;
  return uint3(tfq5m_vw<RATE_X2>(tw, widx), tfq5m_vw<RATE_X2>(tw, widx + 1u), tfq5m_vw<RATE_X2>(tw, widx + 2u));
}

template <uint RATE_X2>
inline void tfq5f_unpack_lut(uint3 t, uint lane, const threadgroup half* lut, thread half (&w)[8]) {
  constexpr uint k_even = RATE_X2 >> 1;
  constexpr uint k_odd = (RATE_X2 + 1u) >> 1;
  const uint off = (16u + 4u * lane * RATE_X2 + k_even) & 31u;
  const ulong hi = (ulong(t.x) << 32) | ulong(t.y);
  const ulong bits = off ? ((hi << off) | (ulong(t.z) >> (32u - off))) : hi;
  TF5_UNROLL
  for (uint pair = 0u; pair < 4u; ++pair) {
    const uint s_e = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
    const uint s_o = uint((bits >> (48u - pair * RATE_X2 - k_odd)) & 0xFFFFul);
    w[2u * pair] = lut[(s_e * 0x61C88647u) >> 21];
    w[2u * pair + 1u] = lut[(s_o * 0x61C88647u) >> 21];
  }
}

template <uint RATE_X2>
inline void tfq5f_nb1_loop(
    const device uint* row_w, const device half* row_sc, uint nbc,
    const device float4* xp0, const threadgroup half* s_lut, uint sg, uint lane,
    thread float& acc_lo, thread float& acc_hi) {
  constexpr uint tw = 4u * RATE_X2, bw = 64u * tw;
  const uint t = lane & 3u;
  for (uint bc = 0u; bc < nbc; ++bc) {
    const device uint* blk_w = row_w + ulong(bc) * bw;
    const float fsc = float(row_sc[bc]);
    float blo = 0.0f, bhi = 0.0f;
    uint3 next_w = tfq5f_load_words<RATE_X2>(blk_w + sg * tw, lane);
    TF5_UNROLL
    for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
      const uint3 cur_w = next_w;
      if (tc8 < 7u) next_w = tfq5f_load_words<RATE_X2>(blk_w + (8u * (tc8 + 1u) + sg) * tw, lane);
      half w[8];
      tfq5f_unpack_lut<RATE_X2>(cur_w, lane, s_lut, w);
      const float4 xv = xp0[bc * 32u + tc8 * 4u + t];
      blo = fma(float(w[3]), xv.w, fma(float(w[2]), xv.z, fma(float(w[1]), xv.y, fma(float(w[0]), xv.x, blo))));
      bhi = fma(float(w[7]), xv.w, fma(float(w[6]), xv.z, fma(float(w[5]), xv.y, fma(float(w[4]), xv.x, bhi))));
    }
    acc_lo = fma(blo, fsc, acc_lo);
    acc_hi = fma(bhi, fsc, acc_hi);
  }
}

// High-occupancy barrier-free single-row decode gate/up projection with threadgroup-staged LUT.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_tfq5_moe_gu_nb1(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device TfTfq5ExpertMeta* metas [[buffer(2)]], const device half* lut_f16 [[buffer(3)]],
    const device float4* x_rot [[buffer(4)]], const device int* picks [[buffer(5)]],
    device float* sums [[buffer(6)]], constant TfTfq5MoeParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint br = tg.x >> 1, up = tg.x & 1u, slot_flat = tg.y;
  const uint row = slot_flat / p.top_k, s = slot_flat - row * p.top_k;
  const int eid = picks[ulong(row) * p.pick_stride + s];
  if (eid < 0 || uint(eid) >= p.experts) return;

  threadgroup half s_lut[2048];
  threadgroup float s_out[128];
  reinterpret_cast<threadgroup uint4*>(s_lut)[tid] = reinterpret_cast<const device uint4*>(lut_f16)[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const TfTfq5ExpertMeta em = metas[eid];
  const uint nbc = p.dims >> 7;
  const uint rate = up ? em.up_rate_x2 : em.gate_rate_x2;
  const device uint* row_w = words + (up ? em.up_word_off : em.gate_word_off) + ulong(br) * nbc * (256ul * rate);
  const device half* row_sc = scales + (up ? em.up_sc_off : em.gate_sc_off) + ulong(br) * nbc;
  const device float4* xp0 = x_rot + (ulong(slot_flat) * 2ul + up) * nbc * 32ul;

  float acc_lo = 0.0f, acc_hi = 0.0f;
  switch (rate) {
    case 3u:  tfq5f_nb1_loop<3>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    case 4u:  tfq5f_nb1_loop<4>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    case 5u:  tfq5f_nb1_loop<5>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    case 6u:  tfq5f_nb1_loop<6>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    case 7u:  tfq5f_nb1_loop<7>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    case 8u:  tfq5f_nb1_loop<8>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    case 9u:  tfq5f_nb1_loop<9>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    case 10u: tfq5f_nb1_loop<10>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    default: break;
  }
  acc_lo += simd_shuffle_xor(acc_lo, ushort(1));
  acc_lo += simd_shuffle_xor(acc_lo, ushort(2));
  acc_hi += simd_shuffle_xor(acc_hi, ushort(1));
  acc_hi += simd_shuffle_xor(acc_hi, ushort(2));
  const uint g = lane >> 2, t = lane & 3u;
  if (t == 0u) {
    s_out[sg * 16u + g] = acc_lo;
    s_out[sg * 16u + g + 8u] = acc_hi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint c = lane * 4u;
    *reinterpret_cast<device float4*>(sums + (ulong(slot_flat) * 2ul + up) * p.inter + br * 128u + c) =
        *reinterpret_cast<const threadgroup float4*>(s_out + c);
  }
}

// High-occupancy barrier-free single-row decode down projection + inv-FWHT-128 + sv.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_tfq5_moe_down_nb1(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device half* su_sv [[buffer(2)]], const device TfTfq5ExpertMeta* metas [[buffer(3)]],
    const device half* lut_f16 [[buffer(4)]], const device float4* act_rot [[buffer(5)]],
    const device int* picks [[buffer(6)]], device uchar* ey [[buffer(7)]],
    constant TfTfq5MoeParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint br = tg.x, slot_flat = tg.y;
  const uint row = slot_flat / p.top_k, s = slot_flat - row * p.top_k;
  const int eid = picks[ulong(row) * p.pick_stride + s];
  if (eid < 0 || uint(eid) >= p.experts) {
    if (sg == 0u) {
      const uint col = br * 128u + lane * 4u;
      tfq5m_store4(ey, (ulong(row) * p.out_slot_stride + s) * p.dims + col, float4(0.0f), (p.flags >> 1) & 1u);
    }
    return;
  }

  threadgroup half s_lut[2048];
  threadgroup float s_out[128];
  reinterpret_cast<threadgroup uint4*>(s_lut)[tid] = reinterpret_cast<const device uint4*>(lut_f16)[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const TfTfq5ExpertMeta em = metas[eid];
  const uint nbc = p.inter >> 7, rate = em.down_rate_x2;
  const device uint* row_w = words + em.down_word_off + ulong(br) * nbc * (256ul * rate);
  const device half* row_sc = scales + em.down_sc_off + ulong(br) * nbc;
  const device float4* xp0 = act_rot + ulong(slot_flat) * nbc * 32ul;

  float acc_lo = 0.0f, acc_hi = 0.0f;
  switch (rate) {
    case 3u:  tfq5f_nb1_loop<3>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    case 4u:  tfq5f_nb1_loop<4>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    case 5u:  tfq5f_nb1_loop<5>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    case 6u:  tfq5f_nb1_loop<6>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    case 7u:  tfq5f_nb1_loop<7>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    case 8u:  tfq5f_nb1_loop<8>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    case 9u:  tfq5f_nb1_loop<9>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    case 10u: tfq5f_nb1_loop<10>(row_w, row_sc, nbc, xp0, s_lut, sg, lane, acc_lo, acc_hi); break;
    default: break;
  }
  acc_lo += simd_shuffle_xor(acc_lo, ushort(1));
  acc_lo += simd_shuffle_xor(acc_lo, ushort(2));
  acc_hi += simd_shuffle_xor(acc_hi, ushort(1));
  acc_hi += simd_shuffle_xor(acc_hi, ushort(2));
  const uint g = lane >> 2, t = lane & 3u;
  if (t == 0u) {
    s_out[sg * 16u + g] = acc_lo;
    s_out[sg * 16u + g + 8u] = acc_hi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float4 vy = *reinterpret_cast<const threadgroup float4*>(s_out + lane * 4u);
    tfq5m_fwht128_simd4(vy, lane);
    const uint col = br * 128u + lane * 4u;
    vy = tfq5m_mul_su(vy, su_sv, em.down_sv_off, col, (em.flags & 32u) != 0u);
    tfq5m_store4(ey, (ulong(row) * p.out_slot_stride + s) * p.dims + col, vy, (p.flags >> 1) & 1u);
  }
}

template <uint RATE_X2, uint NB_MAX>
inline void tfq5f_nb_unrolled(
    const device uint* row_w, const device half* row_sc, uint nbc,
    const device float4* x_rot, uint proj_stride_bc, const threadgroup uint* s_slot, uint nb,
    const threadgroup half* s_lut, threadgroup float4* s_x, uint sg, uint lane,
    thread float* out_lo, thread float* out_hi) {
  constexpr uint tw = 4u * RATE_X2, bw = 64u * tw;
  const uint t = lane & 3u;
  float acc_lo[NB_MAX], acc_hi[NB_MAX];
  TF5_UNROLL
  for (uint r = 0u; r < NB_MAX; ++r) {
    acc_lo[r] = 0.0f;
    acc_hi[r] = 0.0f;
  }

  for (uint bc = 0u; bc < nbc; ++bc) {
    for (uint r = sg; r < NB_MAX; r += 8u) {
      s_x[r * 32u + lane] = (r < nb) ? x_rot[ulong(s_slot[r]) * proj_stride_bc + bc * 32u + lane] : float4(0.0f);
    }
    const device uint* blk_w = row_w + ulong(bc) * bw;
    const float fsc = float(row_sc[bc]);
    uint3 cur_w = tfq5f_load_words<RATE_X2>(blk_w + sg * tw, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float blo[NB_MAX], bhi[NB_MAX];
    TF5_UNROLL
    for (uint r = 0u; r < NB_MAX; ++r) {
      blo[r] = 0.0f;
      bhi[r] = 0.0f;
    }

    for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
      const uint3 next_w = (tc8 < 7u) ? tfq5f_load_words<RATE_X2>(blk_w + (8u * (tc8 + 1u) + sg) * tw, lane) : uint3(0u);
      half w[8];
      tfq5f_unpack_lut<RATE_X2>(cur_w, lane, s_lut, w);
      cur_w = next_w;
      const float w0 = float(w[0]), w1 = float(w[1]), w2 = float(w[2]), w3 = float(w[3]);
      const float w4 = float(w[4]), w5 = float(w[5]), w6 = float(w[6]), w7 = float(w[7]);
      const uint x_col = tc8 * 4u + t;
      TF5_UNROLL
      for (uint r = 0u; r < NB_MAX; ++r) {
        const float4 xv = s_x[r * 32u + x_col];
        blo[r] = fma(w3, xv.w, fma(w2, xv.z, fma(w1, xv.y, fma(w0, xv.x, blo[r]))));
        bhi[r] = fma(w7, xv.w, fma(w6, xv.z, fma(w5, xv.y, fma(w4, xv.x, bhi[r]))));
      }
    }
    TF5_UNROLL
    for (uint r = 0u; r < NB_MAX; ++r) {
      acc_lo[r] = fma(blo[r], fsc, acc_lo[r]);
      acc_hi[r] = fma(bhi[r], fsc, acc_hi[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  TF5_UNROLL
  for (uint r = 0u; r < NB_MAX; ++r) {
    acc_lo[r] += simd_shuffle_xor(acc_lo[r], ushort(1));
    acc_lo[r] += simd_shuffle_xor(acc_lo[r], ushort(2));
    acc_hi[r] += simd_shuffle_xor(acc_hi[r], ushort(1));
    acc_hi[r] += simd_shuffle_xor(acc_hi[r], ushort(2));
    out_lo[r] = acc_lo[r];
    out_hi[r] = acc_hi[r];
  }
}

template <uint RATE_X2, uint NB_DIRECT>
inline void tfq5f_nb_direct(
    const device uint* row_w, const device half* row_sc, uint nbc,
    const device float4* x_rot, uint proj_stride_bc, const threadgroup uint* s_slot, uint nb,
    const threadgroup half* s_lut, uint sg, uint lane,
    thread float* out_lo, thread float* out_hi) {
  constexpr uint tw = 4u * RATE_X2, bw = 64u * tw;
  const uint t = lane & 3u;
  const device float4* xp[NB_DIRECT];
  float acc_lo[NB_DIRECT], acc_hi[NB_DIRECT];
  TF5_UNROLL
  for (uint r = 0u; r < NB_DIRECT; ++r) {
    xp[r] = (r < nb) ? (x_rot + ulong(s_slot[r]) * proj_stride_bc) : nullptr;
    acc_lo[r] = 0.0f;
    acc_hi[r] = 0.0f;
  }
  for (uint bc = 0u; bc < nbc; ++bc) {
    const device uint* blk_w = row_w + ulong(bc) * bw;
    const float fsc = float(row_sc[bc]);
    float blo[NB_DIRECT], bhi[NB_DIRECT];
    TF5_UNROLL
    for (uint r = 0u; r < NB_DIRECT; ++r) {
      blo[r] = 0.0f;
      bhi[r] = 0.0f;
    }
    uint3 next_w = tfq5f_load_words<RATE_X2>(blk_w + sg * tw, lane);
    for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
      const uint3 cur_w = next_w;
      if (tc8 < 7u) next_w = tfq5f_load_words<RATE_X2>(blk_w + (8u * (tc8 + 1u) + sg) * tw, lane);
      half w[8];
      tfq5f_unpack_lut<RATE_X2>(cur_w, lane, s_lut, w);
      const float w0 = float(w[0]), w1 = float(w[1]), w2 = float(w[2]), w3 = float(w[3]);
      const float w4 = float(w[4]), w5 = float(w[5]), w6 = float(w[6]), w7 = float(w[7]);
      const uint x_off = bc * 32u + tc8 * 4u + t;
      TF5_UNROLL
      for (uint r = 0u; r < NB_DIRECT; ++r) {
        const float4 xv = (xp[r] != nullptr) ? xp[r][x_off] : float4(0.0f);
        blo[r] = fma(w3, xv.w, fma(w2, xv.z, fma(w1, xv.y, fma(w0, xv.x, blo[r]))));
        bhi[r] = fma(w7, xv.w, fma(w6, xv.z, fma(w5, xv.y, fma(w4, xv.x, bhi[r]))));
      }
    }
    TF5_UNROLL
    for (uint r = 0u; r < NB_DIRECT; ++r) {
      acc_lo[r] = fma(blo[r], fsc, acc_lo[r]);
      acc_hi[r] = fma(bhi[r], fsc, acc_hi[r]);
    }
  }
  TF5_UNROLL
  for (uint r = 0u; r < NB_DIRECT; ++r) {
    acc_lo[r] += simd_shuffle_xor(acc_lo[r], ushort(1));
    acc_lo[r] += simd_shuffle_xor(acc_lo[r], ushort(2));
    acc_hi[r] += simd_shuffle_xor(acc_hi[r], ushort(1));
    acc_hi[r] += simd_shuffle_xor(acc_hi[r], ushort(2));
    out_lo[r] = acc_lo[r];
    out_hi[r] = acc_hi[r];
  }
}

template <uint RATE_X2>
inline void tfq5f_nb8_adapt(
    const device uint* row_w, const device half* row_sc, uint nbc,
    const device float4* x_rot, uint proj_stride_bc, const threadgroup uint* s_slot, uint nb,
    const threadgroup half* s_lut, threadgroup float4* s_x, uint sg, uint lane,
    thread float (&out_lo)[8], thread float (&out_hi)[8]) {
  if (nb == 1u) {
    tfq5f_nb_direct<RATE_X2, 1>(row_w, row_sc, nbc, x_rot, proj_stride_bc, s_slot, nb, s_lut, sg, lane, out_lo, out_hi);
  } else if (nb == 2u) {
    tfq5f_nb_direct<RATE_X2, 2>(row_w, row_sc, nbc, x_rot, proj_stride_bc, s_slot, nb, s_lut, sg, lane, out_lo, out_hi);
  } else if (nb <= 4u) {
    tfq5f_nb_direct<RATE_X2, 4>(row_w, row_sc, nbc, x_rot, proj_stride_bc, s_slot, nb, s_lut, sg, lane, out_lo, out_hi);
  } else {
    tfq5f_nb_unrolled<RATE_X2, 8>(row_w, row_sc, nbc, x_rot, proj_stride_bc, s_slot, nb, s_lut, s_x, sg, lane, out_lo, out_hi);
  }
}

template <uint RATE_X2>
inline void tfq5f_nb16_adapt(
    const device uint* row_w, const device half* row_sc, uint nbc,
    const device float4* x_rot, uint proj_stride_bc, const threadgroup uint* s_slot, uint nb,
    const threadgroup half* s_lut, threadgroup float4* s_x, uint sg, uint lane,
    thread float (&out_lo)[16], thread float (&out_hi)[16]) {
  if (nb <= 4u) {
    tfq5f_nb_unrolled<RATE_X2, 4>(row_w, row_sc, nbc, x_rot, proj_stride_bc, s_slot, nb, s_lut, s_x, sg, lane, out_lo, out_hi);
  } else if (nb <= 8u) {
    tfq5f_nb_unrolled<RATE_X2, 8>(row_w, row_sc, nbc, x_rot, proj_stride_bc, s_slot, nb, s_lut, s_x, sg, lane, out_lo, out_hi);
  } else {
    tfq5f_nb_unrolled<RATE_X2, 16>(row_w, row_sc, nbc, x_rot, proj_stride_bc, s_slot, nb, s_lut, s_x, sg, lane, out_lo, out_hi);
  }
}

// Expert-grouped NB<=8 exact FP32 gate/up projection for speculative verify and small batches.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_tfq5_moe_gu_nb8(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device TfTfq5ExpertMeta* metas [[buffer(2)]], const device half* lut_f16 [[buffer(3)]],
    const device float4* x_rot [[buffer(4)]], const device TfTfq5GroupItem* items [[buffer(5)]],
    const device uint* members [[buffer(6)]], const device uint* ind_args [[buffer(7)]],
    device float* sums [[buffer(8)]], constant TfTfq5MoeParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint it = tg.y;
  if (it >= ind_args[6]) return;
  const TfTfq5GroupItem item = items[it];
  if (item.eid < 0 || item.nb == 0u) return;

  threadgroup half s_lut[2048];
  threadgroup float4 s_x[8 * 32];
  threadgroup uint s_slot[8];
  reinterpret_cast<threadgroup uint4*>(s_lut)[tid] = reinterpret_cast<const device uint4*>(lut_f16)[tid];
  if (tid < item.nb) s_slot[tid] = members[item.first + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint br = tg.x >> 1, up = tg.x & 1u;
  const TfTfq5ExpertMeta em = metas[item.eid];
  const uint nbc = p.dims >> 7, rate = up ? em.up_rate_x2 : em.gate_rate_x2;
  const device uint* row_w = words + (up ? em.up_word_off : em.gate_word_off) + ulong(br) * nbc * (256ul * rate);
  const device half* row_sc = scales + (up ? em.up_sc_off : em.gate_sc_off) + ulong(br) * nbc;
  const device float4* x_rot_proj = x_rot + ulong(up) * nbc * 32ul;
  const uint proj_stride_bc = 2u * nbc * 32u;

  float acc_lo[8] = {}, acc_hi[8] = {};
  switch (rate) {
    case 3u:  tfq5f_nb8_adapt<3>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 4u:  tfq5f_nb8_adapt<4>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 5u:  tfq5f_nb8_adapt<5>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 6u:  tfq5f_nb8_adapt<6>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 7u:  tfq5f_nb8_adapt<7>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 8u:  tfq5f_nb8_adapt<8>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 9u:  tfq5f_nb8_adapt<9>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 10u: tfq5f_nb8_adapt<10>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    default: break;
  }

  threadgroup float* s_out = reinterpret_cast<threadgroup float*>(s_x);
  const uint g = lane >> 2, t = lane & 3u;
  if (t == 0u) {
    TF5_UNROLL
    for (uint r = 0u; r < 8u; ++r) {
      if (r < item.nb) {
        s_out[r * 128u + sg * 16u + g] = acc_lo[r];
        s_out[r * 128u + sg * 16u + g + 8u] = acc_hi[r];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < item.nb) {
    const uint c = lane * 4u;
    *reinterpret_cast<device float4*>(sums + (ulong(s_slot[sg]) * 2ul + up) * p.inter + br * 128u + c) =
        *reinterpret_cast<const threadgroup float4*>(s_out + sg * 128u + c);
  }
}

// Expert-grouped NB<=8 exact FP32 down projection + inv-FWHT-128 + sv.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_tfq5_moe_down_nb8(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device half* su_sv [[buffer(2)]], const device TfTfq5ExpertMeta* metas [[buffer(3)]],
    const device half* lut_f16 [[buffer(4)]], const device float4* act_rot [[buffer(5)]],
    const device TfTfq5GroupItem* items [[buffer(6)]], const device uint* members [[buffer(7)]],
    const device uint* ind_args [[buffer(8)]], device uchar* ey [[buffer(9)]],
    constant TfTfq5MoeParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint it = tg.y;
  if (it >= ind_args[6]) return;
  const TfTfq5GroupItem item = items[it];
  if (item.eid < 0 || item.nb == 0u) return;

  threadgroup half s_lut[2048];
  threadgroup float4 s_x[8 * 32];
  threadgroup uint s_slot[8], s_out_idx[8];
  reinterpret_cast<threadgroup uint4*>(s_lut)[tid] = reinterpret_cast<const device uint4*>(lut_f16)[tid];
  if (tid < item.nb) {
    const uint sf = members[item.first + tid];
    const uint row = sf / p.top_k, s = sf - row * p.top_k;
    s_slot[tid] = sf;
    s_out_idx[tid] = row * p.out_slot_stride + s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint br = tg.x;
  const TfTfq5ExpertMeta em = metas[item.eid];
  const uint nbc = p.inter >> 7, rate = em.down_rate_x2;
  const device uint* row_w = words + em.down_word_off + ulong(br) * nbc * (256ul * rate);
  const device half* row_sc = scales + em.down_sc_off + ulong(br) * nbc;
  const uint proj_stride_bc = nbc * 32u;

  float acc_lo[8] = {}, acc_hi[8] = {};
  switch (rate) {
    case 3u:  tfq5f_nb8_adapt<3>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 4u:  tfq5f_nb8_adapt<4>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 5u:  tfq5f_nb8_adapt<5>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 6u:  tfq5f_nb8_adapt<6>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 7u:  tfq5f_nb8_adapt<7>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 8u:  tfq5f_nb8_adapt<8>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 9u:  tfq5f_nb8_adapt<9>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 10u: tfq5f_nb8_adapt<10>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    default: break;
  }

  threadgroup float* s_out = reinterpret_cast<threadgroup float*>(s_x);
  const uint g = lane >> 2, t = lane & 3u;
  if (t == 0u) {
    TF5_UNROLL
    for (uint r = 0u; r < 8u; ++r) {
      if (r < item.nb) {
        s_out[r * 128u + sg * 16u + g] = acc_lo[r];
        s_out[r * 128u + sg * 16u + g + 8u] = acc_hi[r];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < item.nb) {
    float4 vy = *reinterpret_cast<const threadgroup float4*>(s_out + sg * 128u + lane * 4u);
    tfq5m_fwht128_simd4(vy, lane);
    const uint col = br * 128u + lane * 4u;
    vy = tfq5m_mul_su(vy, su_sv, em.down_sv_off, col, (em.flags & 32u) != 0u);
    tfq5m_store4(ey, ulong(s_out_idx[sg]) * p.dims + col, vy, (p.flags >> 1) & 1u);
  }
}

// Expert-grouped NB<=16 exact FP32 gate/up projection for prompt prefill chunks.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_tfq5_moe_gu_nb16(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device TfTfq5ExpertMeta* metas [[buffer(2)]], const device half* lut_f16 [[buffer(3)]],
    const device float4* x_rot [[buffer(4)]], const device TfTfq5GroupItem* items [[buffer(5)]],
    const device uint* members [[buffer(6)]], const device uint* ind_args [[buffer(7)]],
    device float* sums [[buffer(8)]], constant TfTfq5MoeParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint it = tg.y;
  if (it >= ind_args[6]) return;
  const TfTfq5GroupItem item = items[it];
  if (item.eid < 0 || item.nb == 0u) return;

  threadgroup half s_lut[2048];
  threadgroup float4 s_x[16 * 32];
  threadgroup uint s_slot[16];
  reinterpret_cast<threadgroup uint4*>(s_lut)[tid] = reinterpret_cast<const device uint4*>(lut_f16)[tid];
  if (tid < item.nb) s_slot[tid] = members[item.first + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint br = tg.x >> 1, up = tg.x & 1u;
  const TfTfq5ExpertMeta em = metas[item.eid];
  const uint nbc = p.dims >> 7, rate = up ? em.up_rate_x2 : em.gate_rate_x2;
  const device uint* row_w = words + (up ? em.up_word_off : em.gate_word_off) + ulong(br) * nbc * (256ul * rate);
  const device half* row_sc = scales + (up ? em.up_sc_off : em.gate_sc_off) + ulong(br) * nbc;
  const device float4* x_rot_proj = x_rot + ulong(up) * nbc * 32ul;
  const uint proj_stride_bc = 2u * nbc * 32u;

  float acc_lo[16] = {}, acc_hi[16] = {};
  switch (rate) {
    case 3u:  tfq5f_nb16_adapt<3>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 4u:  tfq5f_nb16_adapt<4>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 5u:  tfq5f_nb16_adapt<5>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 6u:  tfq5f_nb16_adapt<6>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 7u:  tfq5f_nb16_adapt<7>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 8u:  tfq5f_nb16_adapt<8>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 9u:  tfq5f_nb16_adapt<9>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 10u: tfq5f_nb16_adapt<10>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    default: break;
  }

  threadgroup float* s_out = reinterpret_cast<threadgroup float*>(s_x);
  const uint g = lane >> 2, t = lane & 3u;
  if (t == 0u) {
    TF5_UNROLL
    for (uint r = 0u; r < 16u; ++r) {
      if (r < item.nb) {
        s_out[r * 128u + sg * 16u + g] = acc_lo[r];
        s_out[r * 128u + sg * 16u + g + 8u] = acc_hi[r];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < item.nb; r += 8u) {
    const uint c = lane * 4u;
    *reinterpret_cast<device float4*>(sums + (ulong(s_slot[r]) * 2ul + up) * p.inter + br * 128u + c) =
        *reinterpret_cast<const threadgroup float4*>(s_out + r * 128u + c);
  }
}

// Expert-grouped NB<=16 exact FP32 down projection + inv-FWHT-128 + sv for prompt prefill chunks.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_tfq5_moe_down_nb16(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device half* su_sv [[buffer(2)]], const device TfTfq5ExpertMeta* metas [[buffer(3)]],
    const device half* lut_f16 [[buffer(4)]], const device float4* act_rot [[buffer(5)]],
    const device TfTfq5GroupItem* items [[buffer(6)]], const device uint* members [[buffer(7)]],
    const device uint* ind_args [[buffer(8)]], device uchar* ey [[buffer(9)]],
    constant TfTfq5MoeParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint it = tg.y;
  if (it >= ind_args[6]) return;
  const TfTfq5GroupItem item = items[it];
  if (item.eid < 0 || item.nb == 0u) return;

  threadgroup half s_lut[2048];
  threadgroup float4 s_x[16 * 32];
  threadgroup uint s_slot[16], s_out_idx[16];
  reinterpret_cast<threadgroup uint4*>(s_lut)[tid] = reinterpret_cast<const device uint4*>(lut_f16)[tid];
  if (tid < item.nb) {
    const uint sf = members[item.first + tid];
    const uint row = sf / p.top_k, s = sf - row * p.top_k;
    s_slot[tid] = sf;
    s_out_idx[tid] = row * p.out_slot_stride + s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint br = tg.x;
  const TfTfq5ExpertMeta em = metas[item.eid];
  const uint nbc = p.inter >> 7, rate = em.down_rate_x2;
  const device uint* row_w = words + em.down_word_off + ulong(br) * nbc * (256ul * rate);
  const device half* row_sc = scales + em.down_sc_off + ulong(br) * nbc;
  const uint proj_stride_bc = nbc * 32u;

  float acc_lo[16] = {}, acc_hi[16] = {};
  switch (rate) {
    case 3u:  tfq5f_nb16_adapt<3>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 4u:  tfq5f_nb16_adapt<4>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 5u:  tfq5f_nb16_adapt<5>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 6u:  tfq5f_nb16_adapt<6>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 7u:  tfq5f_nb16_adapt<7>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 8u:  tfq5f_nb16_adapt<8>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 9u:  tfq5f_nb16_adapt<9>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    case 10u: tfq5f_nb16_adapt<10>(row_w, row_sc, nbc, act_rot, proj_stride_bc, s_slot, item.nb, s_lut, s_x, sg, lane, acc_lo, acc_hi); break;
    default: break;
  }

  threadgroup float* s_out = reinterpret_cast<threadgroup float*>(s_x);
  const uint g = lane >> 2, t = lane & 3u;
  if (t == 0u) {
    TF5_UNROLL
    for (uint r = 0u; r < 16u; ++r) {
      if (r < item.nb) {
        s_out[r * 128u + sg * 16u + g] = acc_lo[r];
        s_out[r * 128u + sg * 16u + g + 8u] = acc_hi[r];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < item.nb; r += 8u) {
    float4 vy = *reinterpret_cast<const threadgroup float4*>(s_out + r * 128u + lane * 4u);
    tfq5m_fwht128_simd4(vy, lane);
    const uint col = br * 128u + lane * 4u;
    vy = tfq5m_mul_su(vy, su_sv, em.down_sv_off, col, (em.flags & 32u) != 0u);
    tfq5m_store4(ey, ulong(s_out_idx[r]) * p.dims + col, vy, (p.flags >> 1) & 1u);
  }
}

struct Tfq5Mma32Smem {
  half s_lut[2048];
#ifndef TF_ENABLE_NAX
  half sw[128][20];
#endif
  union {
    half x[32][128];
    float out[16][128];
  } u;
};

template <uint RATE_X2>
inline void tfq5f_mma32_run(
    const device uint* row_w, const device half* row_sc, uint nbc,
    const device float4* x_rot, uint proj_stride_bc, const device uint* members_grp, uint nb,
    threadgroup Tfq5Mma32Smem& sm, uint sg, uint lane,
    thread tfq5_nax::frag<float>& acc_lo, thread tfq5_nax::frag<float>& acc_hi) {
  constexpr uint tw = 4u * RATE_X2, bw = 256u * RATE_X2;
  const uint m_sg = sg >> 2, r_sg = sg & 3u;
  const bool m_active = (m_sg * 16u) < nb;
  const short2 home = tfq5_nax::frag_home(ushort(lane));
  acc_lo = tfq5_nax::frag<float>(0.0f);
  acc_hi = tfq5_nax::frag<float>(0.0f);

#ifdef TF_ENABLE_NAX
  const uint perm_lane = (uint(home.y) << 2) | (uint(home.x) >> 2);
  const uint sub0 = 2u * r_sg, sub1 = sub0 + 1u;
  const uint x_row0 = m_sg * 16u + uint(home.y);
  const uint x_col_home = uint(home.x);

  for (uint bc = 0u; bc < nbc; ++bc) {
    for (uint r = sg; r < 32u; r += 8u) {
      const uint sl = (r < nb) ? members_grp[r] : 0u;
      const float4 xv = (r < nb) ? x_rot[ulong(sl) * proj_stride_bc + bc * 32u + lane] : float4(0.0f);
      *reinterpret_cast<threadgroup half4*>(&sm.u.x[r][lane * 4u]) = half4(xv);
    }
    const device uint* blk_w = row_w + ulong(bc) * bw;
    const float fsc = float(row_sc[bc]);
    uint3 nw0 = m_active ? tfq5f_load_words<RATE_X2>(blk_w + sub0 * tw, perm_lane) : uint3(0u);
    uint3 nw1 = m_active ? tfq5f_load_words<RATE_X2>(blk_w + sub1 * tw, perm_lane) : uint3(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m_active) {
      tfq5_nax::frag<float> blk_lo = tfq5_nax::frag<float>(0.0f);
      tfq5_nax::frag<float> blk_hi = tfq5_nax::frag<float>(0.0f);
      TF5_UNROLL
      for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
        const uint3 cw0 = nw0, cw1 = nw1;
        if (tc8 < 7u) {
          const uint next_off = 8u * (tc8 + 1u);
          nw0 = tfq5f_load_words<RATE_X2>(blk_w + (next_off + sub0) * tw, perm_lane);
          nw1 = tfq5f_load_words<RATE_X2>(blk_w + (next_off + sub1) * tw, perm_lane);
        }
        half w0[8], w1[8];
        tfq5f_unpack_lut<RATE_X2>(cw0, perm_lane, sm.s_lut, w0);
        tfq5f_unpack_lut<RATE_X2>(cw1, perm_lane, sm.s_lut, w1);
        const tfq5_nax::frag<half> b0(w0[0], w0[1], w0[2], w0[3], w0[4], w0[5], w0[6], w0[7]);
        const tfq5_nax::frag<half> b1(w1[0], w1[1], w1[2], w1[3], w1[4], w1[5], w1[6], w1[7]);
        const threadgroup half* xp = &sm.u.x[x_row0][tc8 * 16u + x_col_home];
        const tfq5_nax::frag<half> a_frag(*(const threadgroup half4*)xp, *(const threadgroup half4*)(xp + 8u * 128u));
        tfq5_nax::mma_16x32_nt(blk_lo, blk_hi, a_frag, b0, b1);
      }
      TF5_UNROLL
      for (short e = 0; e < 8; ++e) {
        acc_lo[e] = fma(blk_lo[e], fsc, acc_lo[e]);
        acc_hi[e] = fma(blk_hi[e], fsc, acc_hi[e]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#else
  const uint g = lane >> 2, t = lane & 3u;
  for (uint bc = 0u; bc < nbc; ++bc) {
    for (uint r = sg; r < 32u; r += 8u) {
      const uint sl = (r < nb) ? members_grp[r] : 0u;
      const float4 xv = (r < nb) ? x_rot[ulong(sl) * proj_stride_bc + bc * 32u + lane] : float4(0.0f);
      *reinterpret_cast<threadgroup half4*>(&sm.u.x[r][lane * 4u]) = half4(xv);
    }
    const device uint* blk_w = row_w + ulong(bc) * bw;
    const float fsc = float(row_sc[bc]);
    tfq5_nax::frag<float> blk_lo = tfq5_nax::frag<float>(0.0f);
    tfq5_nax::frag<float> blk_hi = tfq5_nax::frag<float>(0.0f);
    for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
      const uint3 cw = tfq5f_load_words<RATE_X2>(blk_w + (8u * tc8 + sg) * tw, lane);
      half w[8];
      tfq5f_unpack_lut<RATE_X2>(cw, lane, sm.s_lut, w);
      *reinterpret_cast<threadgroup half4*>(&sm.sw[sg * 16u + g][t * 4u]) = half4(w[0], w[1], w[2], w[3]);
      *reinterpret_cast<threadgroup half4*>(&sm.sw[sg * 16u + g + 8u][t * 4u]) = half4(w[4], w[5], w[6], w[7]);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (m_active) {
        tfq5_nax::frag<half> b0, b1, a_frag;
        tfq5_nax::frag_get_t(b0, &sm.sw[0][0], 20, int(r_sg * 32u), 0, home);
        tfq5_nax::frag_get_t(b1, &sm.sw[0][0], 20, int(r_sg * 32u + 16u), 0, home);
        tfq5_nax::frag_get(a_frag, &sm.u.x[0][0], 128, int(m_sg * 16u), int(tc8 * 16u), home);
        tfq5_nax::mma_16x32_nt(blk_lo, blk_hi, a_frag, b0, b1);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m_active) {
      TF5_UNROLL
      for (short e = 0; e < 8; ++e) {
        acc_lo[e] = fma(blk_lo[e], fsc, acc_lo[e]);
        acc_hi[e] = fma(blk_hi[e], fsc, acc_hi[e]);
      }
    }
  }
#endif
}

// Metal 4 NAX (12.00 KiB 2-TG/core direct-register FP16->FP32) / simdgroup_matrix NB<=32 gate/up projection.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_tfq5_moe_gu_mma32(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device TfTfq5ExpertMeta* metas [[buffer(2)]], const device half* lut_f16 [[buffer(3)]],
    const device float4* x_rot [[buffer(4)]], const device TfTfq5GroupItem* items [[buffer(5)]],
    const device uint* members [[buffer(6)]], const device uint* ind_args [[buffer(7)]],
    device float* sums [[buffer(8)]], constant TfTfq5MoeParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint it = tg.y;
  if (it >= ind_args[6]) return;
  const TfTfq5GroupItem item = items[it];
  if (item.eid < 0 || item.nb == 0u) return;

  threadgroup Tfq5Mma32Smem sm;
  reinterpret_cast<threadgroup uint4*>(sm.s_lut)[tid] = reinterpret_cast<const device uint4*>(lut_f16)[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint br = tg.x >> 1, up = tg.x & 1u;
  const TfTfq5ExpertMeta em = metas[item.eid];
  const uint nbc = p.dims >> 7, rate = up ? em.up_rate_x2 : em.gate_rate_x2;
  const device uint* row_w = words + (up ? em.up_word_off : em.gate_word_off) + ulong(br) * nbc * (256ul * rate);
  const device half* row_sc = scales + (up ? em.up_sc_off : em.gate_sc_off) + ulong(br) * nbc;
  const device float4* x_rot_proj = x_rot + ulong(up) * nbc * 32ul;
  const uint proj_stride_bc = 2u * nbc * 32u;
  const device uint* members_grp = members + item.first;

  tfq5_nax::frag<float> acc_lo, acc_hi;
  switch (rate) {
    case 3u:  tfq5f_mma32_run<3>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    case 4u:  tfq5f_mma32_run<4>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    case 5u:  tfq5f_mma32_run<5>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    case 6u:  tfq5f_mma32_run<6>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    case 7u:  tfq5f_mma32_run<7>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    case 8u:  tfq5f_mma32_run<8>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    case 9u:  tfq5f_mma32_run<9>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    case 10u: tfq5f_mma32_run<10>(row_w, row_sc, nbc, x_rot_proj, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    default:  acc_lo = tfq5_nax::frag<float>(0.0f); acc_hi = tfq5_nax::frag<float>(0.0f); break;
  }

  const uint m_sg = sg >> 2, r_sg = sg & 3u;
  const short2 home = tfq5_nax::frag_home(ushort(lane));
  const uint c = lane * 4u;
  if (m_sg == 0u) {
    tfq5_nax::frag_put_tg<float>(acc_lo, &sm.u.out[0][0], 128, 0, int(r_sg * 32u), home);
    tfq5_nax::frag_put_tg<float>(acc_hi, &sm.u.out[0][0], 128, 0, int(r_sg * 32u + 16u), home);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n0 = min(item.nb, 16u);
  for (uint r = sg; r < n0; r += 8u) {
    const uint sl = members_grp[r];
    *reinterpret_cast<device float4*>(sums + (ulong(sl) * 2ul + up) * p.inter + br * 128u + c) =
        *reinterpret_cast<const threadgroup float4*>(&sm.u.out[r][c]);
  }
  if (item.nb > 16u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (m_sg == 1u) {
      tfq5_nax::frag_put_tg<float>(acc_lo, &sm.u.out[0][0], 128, 0, int(r_sg * 32u), home);
      tfq5_nax::frag_put_tg<float>(acc_hi, &sm.u.out[0][0], 128, 0, int(r_sg * 32u + 16u), home);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 16u + sg; r < item.nb; r += 8u) {
      const uint sl = members_grp[r];
      *reinterpret_cast<device float4*>(sums + (ulong(sl) * 2ul + up) * p.inter + br * 128u + c) =
          *reinterpret_cast<const threadgroup float4*>(&sm.u.out[r - 16u][c]);
    }
  }
}

// Metal 4 NAX (12.00 KiB 2-TG/core direct-register FP16->FP32) / simdgroup_matrix NB<=32 down projection + inv-FWHT-128 + sv.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_tfq5_moe_down_mma32(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device half* su_sv [[buffer(2)]], const device TfTfq5ExpertMeta* metas [[buffer(3)]],
    const device half* lut_f16 [[buffer(4)]], const device float4* act_rot [[buffer(5)]],
    const device TfTfq5GroupItem* items [[buffer(6)]], const device uint* members [[buffer(7)]],
    const device uint* ind_args [[buffer(8)]], device uchar* ey [[buffer(9)]],
    constant TfTfq5MoeParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint it = tg.y;
  if (it >= ind_args[6]) return;
  const TfTfq5GroupItem item = items[it];
  if (item.eid < 0 || item.nb == 0u) return;

  threadgroup Tfq5Mma32Smem sm;
  reinterpret_cast<threadgroup uint4*>(sm.s_lut)[tid] = reinterpret_cast<const device uint4*>(lut_f16)[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint br = tg.x;
  const TfTfq5ExpertMeta em = metas[item.eid];
  const uint nbc = p.inter >> 7, rate = em.down_rate_x2;
  const device uint* row_w = words + em.down_word_off + ulong(br) * nbc * (256ul * rate);
  const device half* row_sc = scales + em.down_sc_off + ulong(br) * nbc;
  const uint proj_stride_bc = nbc * 32u;
  const device uint* members_grp = members + item.first;

  tfq5_nax::frag<float> acc_lo, acc_hi;
  switch (rate) {
    case 3u:  tfq5f_mma32_run<3>(row_w, row_sc, nbc, act_rot, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    case 4u:  tfq5f_mma32_run<4>(row_w, row_sc, nbc, act_rot, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    case 5u:  tfq5f_mma32_run<5>(row_w, row_sc, nbc, act_rot, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    case 6u:  tfq5f_mma32_run<6>(row_w, row_sc, nbc, act_rot, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    case 7u:  tfq5f_mma32_run<7>(row_w, row_sc, nbc, act_rot, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    case 8u:  tfq5f_mma32_run<8>(row_w, row_sc, nbc, act_rot, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    case 9u:  tfq5f_mma32_run<9>(row_w, row_sc, nbc, act_rot, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    case 10u: tfq5f_mma32_run<10>(row_w, row_sc, nbc, act_rot, proj_stride_bc, members_grp, item.nb, sm, sg, lane, acc_lo, acc_hi); break;
    default:  acc_lo = tfq5_nax::frag<float>(0.0f); acc_hi = tfq5_nax::frag<float>(0.0f); break;
  }

  const uint m_sg = sg >> 2, r_sg = sg & 3u;
  const short2 home = tfq5_nax::frag_home(ushort(lane));
  const uint col = br * 128u + lane * 4u;
  const bool has_sv = (em.flags & 32u) != 0u;
  const uint out_f32 = (p.flags >> 1) & 1u;
  if (m_sg == 0u) {
    tfq5_nax::frag_put_tg<float>(acc_lo, &sm.u.out[0][0], 128, 0, int(r_sg * 32u), home);
    tfq5_nax::frag_put_tg<float>(acc_hi, &sm.u.out[0][0], 128, 0, int(r_sg * 32u + 16u), home);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n0 = min(item.nb, 16u);
  for (uint r = sg; r < n0; r += 8u) {
    const uint sf = members_grp[r];
    const uint row = sf / p.top_k, s = sf - row * p.top_k;
    const uint out_idx = row * p.out_slot_stride + s;
    float4 vy = *reinterpret_cast<const threadgroup float4*>(&sm.u.out[r][lane * 4u]);
    tfq5m_fwht128_simd4(vy, lane);
    vy = tfq5m_mul_su(vy, su_sv, em.down_sv_off, col, has_sv);
    tfq5m_store4(ey, ulong(out_idx) * p.dims + col, vy, out_f32);
  }
  if (item.nb > 16u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (m_sg == 1u) {
      tfq5_nax::frag_put_tg<float>(acc_lo, &sm.u.out[0][0], 128, 0, int(r_sg * 32u), home);
      tfq5_nax::frag_put_tg<float>(acc_hi, &sm.u.out[0][0], 128, 0, int(r_sg * 32u + 16u), home);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 16u + sg; r < item.nb; r += 8u) {
      const uint sf = members_grp[r];
      const uint row = sf / p.top_k, s = sf - row * p.top_k;
      const uint out_idx = row * p.out_slot_stride + s;
      float4 vy = *reinterpret_cast<const threadgroup float4*>(&sm.u.out[r - 16u][lane * 4u]);
      tfq5m_fwht128_simd4(vy, lane);
      vy = tfq5m_mul_su(vy, su_sv, em.down_sv_off, col, has_sv);
      tfq5m_store4(ey, ulong(out_idx) * p.dims + col, vy, out_f32);
    }
  }
}
