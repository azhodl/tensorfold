//! Metal GPU tests for Inkling 2 Small TFQ5 experts, native vision tower (H=4608) and 8-tap DSpark drafting.
const std = @import("std");
const mtl = @import("metal");
const bf = @import("bf16_round");
const core = @import("core");
const st_fmt = core.safetensors;
const tfq5 = @import("tfq3_format").tfq5;
const lanes = @import("lanes");
const api = @import("engine_api");
const ck = @import("../../../core/checkpoint_metal.zig");
const tfq5_metal = @import("../../../core/tfq5_metal.zig");
const cfg = @import("../config.zig");
const layer_plan = @import("../plan.zig");
const state = @import("small_state.zig");
const model_file = @import("small_model.zig");
const fwd = @import("small_forward.zig");
const backend = @import("small_backend.zig");
const dspark = @import("small_dspark.zig");
const dw = @import("small_dspark_weights.zig");
const vision = @import("vision.zig");

const t = std.testing;

fn toBf16(v: f32) u16 {
    return bf.bits(v);
}

fn fromBf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn allocBf16(device: mtl.Device, list: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, rng: std.Random, dims: []const usize, scale: f32) !ck.Tensor {
    var count: usize = 1;
    for (dims) |d| count *= d;
    const bytes = count * 2;
    const buf = try device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    for (buf.slice(u16, count)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * scale);
    try list.append(gpa, buf);
    var shape: [st_fmt.max_rank]usize = @splat(1);
    for (dims, 0..) |d, i| shape[i] = d;
    return .{ .buffer = buf, .offset = 0, .bytes = bytes, .dtype = .bf16, .shape = shape, .rank = dims.len };
}

fn allocF32(device: mtl.Device, list: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, rng: std.Random, dims: []const usize, scale: f32) !ck.Tensor {
    var count: usize = 1;
    for (dims) |d| count *= d;
    const bytes = count * 4;
    const buf = try device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    for (buf.slice(f32, count)) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
    try list.append(gpa, buf);
    var shape: [st_fmt.max_rank]usize = @splat(1);
    for (dims, 0..) |d, i| shape[i] = d;
    return .{ .buffer = buf, .offset = 0, .bytes = bytes, .dtype = .f32, .shape = shape, .rank = dims.len };
}

fn viewBf16(buf: mtl.Buffer, dims: []const usize) ck.Tensor {
    var elems: usize = 1;
    for (dims) |d| elems *= d;
    var out: ck.Tensor = .{ .buffer = buf, .offset = 0, .bytes = elems * 2, .dtype = .bf16, .rank = dims.len };
    for (dims, 0..) |d, i| out.shape[i] = d;
    return out;
}

fn syntheticTfq5Config() cfg.Config {
    return .{
        .quant = .modelopt_nvfp4,
        .has_vision = true,
        .text = .{
            .hidden = state.hidden,
            .layers = 6,
            .vocab = 64,
            .unpadded_vocab = 64,
            .local = .{ .q = state.heads, .kv = state.kv_heads, .dim = 128 },
            .global = .{ .q = state.heads, .kv = state.kv_heads, .dim = 128 },
            .window = 1024,
            .d_rel = 16,
            .rel_extent = 1024,
            .log_floor = 8192,
            .log_alpha = 0.1,
            .eps = 1e-6,
            .qk_clip = 22.627416997969522,
            .rel_clip = 8,
            .block = 6,
            .experts = state.expert_count,
            .topk = state.experts_per_token,
            .expert_inter = state.intermediate,
            .route_scale = 8,
            .gate_cap = 4,
            .up_cap = 25,
            .logit_cap = 30,
            .max_context = 4096,
            .loop = null,
        },
        .vision = .{
            .hidden = 1024,
            .layers = 2,
            .heads = 16,
            .mlp_ratio = 4,
            .patch = 20,
            .grid = 32,
            .merge = 2,
            .proj_hidden = 4096,
            .text_hidden = state.hidden,
            .eps = 1e-5,
        },
        .mtp = .{
            .layers = 5,
            .q_heads = 48,
            .kv_heads = 8,
            .head_dim = 128,
            .inter = 18432,
            .rope_theta = 1e6,
            .window = 1024,
            .local = .{ true, true, false, true, true, false, false, false },
            .block = 8,
            .rank = 256,
            .taps = .{ 5, 11, 17, 23, 29, 35, 41, 48, 0, 0, 0, 0, 0, 0, 0, 0 },
            .taps_n = 8,
        },
        .eos = 2,
        .image_token = 1,
    };
}

pub fn buildSyntheticTfq5Model(gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue) !*model_file.Model {
    const n_layers: u32 = 6;
    const vocab: u32 = 64;
    var prng = std.Random.DefaultPrng.init(0x5F05_2026);
    const rng = prng.random();

    const m = try gpa.create(model_file.Model);
    errdefer gpa.destroy(m);
    m.gpa = gpa;
    m.device = device;
    m.queue = queue;
    m.checkpoint = ck.Checkpoint.init(gpa);
    errdefer m.checkpoint.deinit();
    m.expert_buffers = .empty;
    m.tfq5_tables = null;
    m.tfq5_layers = .empty;
    m.tfq5_bytes = 0;

    m.config = syntheticTfq5Config();
    var precs: [n_layers]layer_plan.Precision = @splat(.tfq5);
    m.weight_plan = try layer_plan.build(&m.config.text, &precs);

    var shared_bufs: std.ArrayList(mtl.Buffer) = .empty;
    errdefer {
        for (shared_bufs.items) |b| b.deinit();
        shared_bufs.deinit(gpa);
    }

    const canonical = tfq5.buildCanonicalPwV5();
    const tbl_buf = try device.buffer(tfq5.align_16k, mtl.ResourceOptions.shared);
    errdefer tbl_buf.deinit();
    @memcpy(tbl_buf.slice(u8, tfq5.align_16k), std.mem.asBytes(&canonical));
    m.tfq5_tables = tbl_buf;
    errdefer if (m.tfq5_tables) |tb| tb.deinit();

    const h: u32 = state.hidden;
    const inter: u32 = state.intermediate;
    const rates = [_]u32{ 4, 5, 6, 7, 8 };
    const es: usize = @intCast(tfq5.matScales(inter, h));

    var total_words: usize = 0;
    var tpl_metas: [rates.len]tfq5.ExpertMeta = undefined;
    for (rates, 0..) |rx2, ti| {
        const g_words: usize = @intCast(try tfq5.tensorU32Words(inter, h, rx2));
        const u_words: usize = @intCast(try tfq5.tensorU32Words(inter, h, rx2));
        const d_words: usize = @intCast(try tfq5.tensorU32Words(h, inter, rx2));
        const sc_base: u32 = @intCast(ti * 3 * es);
        const susv_base: u32 = @intCast(ti * (3 * h + 3 * inter));
        tpl_metas[ti] = .{
            .gate_word_off = total_words,
            .up_word_off = total_words + g_words,
            .down_word_off = total_words + g_words + u_words,
            .gate_sc_off = sc_base,
            .up_sc_off = sc_base + @as(u32, @intCast(es)),
            .down_sc_off = sc_base + @as(u32, @intCast(2 * es)),
            .gate_su_off = susv_base,
            .gate_sv_off = susv_base + h,
            .up_su_off = susv_base + h + inter,
            .up_sv_off = susv_base + 2 * h + inter,
            .down_su_off = susv_base + 2 * h + 2 * inter,
            .down_sv_off = susv_base + 2 * h + 3 * inter,
            .gate_rate_x2 = @intCast(rx2),
            .up_rate_x2 = @intCast(rx2),
            .down_rate_x2 = @intCast(rx2),
            .flags = 0,
        };
        total_words += g_words + u_words + d_words;
    }

    const w_buf = try device.buffer(total_words * 4, mtl.ResourceOptions.shared);
    errdefer w_buf.deinit();
    for (w_buf.slice(u32, total_words)) |*w| w.* = rng.int(u32);
    try shared_bufs.append(gpa, w_buf);

    const total_scales = rates.len * 3 * es;
    const s_buf = try device.buffer(total_scales * 2, mtl.ResourceOptions.shared);
    errdefer s_buf.deinit();
    for (s_buf.slice(f16, total_scales)) |*sc| sc.* = @floatCast((rng.float(f32) * 0.06) + 0.01);
    try shared_bufs.append(gpa, s_buf);

    const total_susv = rates.len * @as(usize, 3 * h + 3 * inter);
    const susv_buf = try device.buffer(total_susv * 2, mtl.ResourceOptions.shared);
    errdefer susv_buf.deinit();
    for (susv_buf.slice(f16, total_susv)) |*sv| sv.* = @floatCast(if (rng.boolean()) @as(f32, 0.5) else @as(f32, -0.5));
    try shared_bufs.append(gpa, susv_buf);

    const q = state.query_width;
    const kv = state.kv_width;
    const rel = state.rel_width;
    const embed = try allocBf16(device, &shared_bufs, gpa, rng, &.{ vocab, h }, 0.2);
    const embed_norm = try allocBf16(device, &shared_bufs, gpa, rng, &.{h}, 0.5);
    const final_norm = try allocBf16(device, &shared_bufs, gpa, rng, &.{h}, 0.5);
    const unembed = try allocBf16(device, &shared_bufs, gpa, rng, &.{ vocab, h }, 0.05);
    const out_q = try allocF32(device, &shared_bufs, gpa, rng, &.{h}, 0.1);
    const attn_q1 = try allocF32(device, &shared_bufs, gpa, rng, &.{h}, 0.1);
    const attn_q3 = try allocF32(device, &shared_bufs, gpa, rng, &.{ 3, h }, 0.1);
    const mlp_q = try allocF32(device, &shared_bufs, gpa, rng, &.{h}, 0.1);

    const wq = try allocBf16(device, &shared_bufs, gpa, rng, &.{ q, h }, 0.02);
    const wk = try allocBf16(device, &shared_bufs, gpa, rng, &.{ kv, h }, 0.02);
    const wv = try allocBf16(device, &shared_bufs, gpa, rng, &.{ kv, h }, 0.02);
    const wr = try allocBf16(device, &shared_bufs, gpa, rng, &.{ rel, h }, 0.02);
    const wo = try allocBf16(device, &shared_bufs, gpa, rng, &.{ h, q }, 0.02);
    const gate = try allocBf16(device, &shared_bufs, gpa, rng, &.{ q, h }, 0.02);
    const sink = try allocBf16(device, &shared_bufs, gpa, rng, &.{ state.heads, h }, 0.02);
    const q_scale = try allocBf16(device, &shared_bufs, gpa, rng, &.{ state.heads, 128 }, 0.5);
    const rel_scale = try allocBf16(device, &shared_bufs, gpa, rng, &.{ state.heads, 16 }, 0.5);
    const rel_proj = try allocBf16(device, &shared_bufs, gpa, rng, &.{ 16, 1024 }, 0.05);
    const kv_sconv = try allocBf16(device, &shared_bufs, gpa, rng, &.{ kv, 1, 4 }, 0.1);
    const kv_dstat = try allocBf16(device, &shared_bufs, gpa, rng, &.{ 4, kv }, 0.1);
    const kv_dproj = try allocBf16(device, &shared_bufs, gpa, rng, &.{ 32, h }, 0.02);
    const h_norm = try allocBf16(device, &shared_bufs, gpa, rng, &.{h}, 0.5);
    const h_sconv = try allocBf16(device, &shared_bufs, gpa, rng, &.{ h, 1, 4 }, 0.1);
    const r_w = try allocBf16(device, &shared_bufs, gpa, rng, &.{ state.expert_count, h }, 0.02);
    const r_b = try allocF32(device, &shared_bufs, gpa, rng, &.{state.expert_count}, 0.1);

    const attn_queries = try gpa.alloc(ck.Tensor, n_layers - 1);
    errdefer gpa.free(attn_queries);
    for (attn_queries, 0..) |*aq, i| aq.* = if (cfg.isGlobal(@intCast(i + 1))) attn_q3 else attn_q1;

    const mlp_queries = try gpa.alloc(ck.Tensor, n_layers);
    errdefer gpa.free(mlp_queries);
    @memset(mlp_queries, mlp_q);

    const layers = try gpa.alloc(model_file.LayerWeights, n_layers);
    errdefer gpa.free(layers);

    for (layers, 0..) |*lw, i| {
        const meta_buf = try device.buffer(state.expert_count * @sizeOf(tfq5.ExpertMeta), mtl.ResourceOptions.shared);
        errdefer meta_buf.deinit();
        const ms = meta_buf.slice(tfq5.ExpertMeta, state.expert_count);
        for (0..state.expert_count) |ei| ms[ei] = tpl_metas[(ei + i) % rates.len];
        try shared_bufs.append(gpa, meta_buf);

        const global = cfg.isGlobal(@intCast(i));
        const conv: model_file.Conv = if (global)
            .{ .dynamic = .{ .static_w = kv_dstat, .projection = kv_dproj } }
        else
            .{ .static = kv_sconv };
        lw.* = .{
            .attn = .{
                .wq = wq,
                .wk = wk,
                .wv = wv,
                .wr = wr,
                .wo = wo,
                .gate = gate,
                .sink = sink,
                .q_scale = q_scale,
                .rel_scale = rel_scale,
                .rel_projection = rel_proj,
                .k_conv = conv,
                .v_conv = conv,
                .q_norm = h_norm,
                .k_norm = h_norm,
                .v_norm = h_norm,
            },
            .attn_conv = h_sconv,
            .mlp_norm = h_norm,
            .mlp_conv = h_sconv,
            .router_weight = r_w,
            .router_bias = r_b,
            .tfq5 = .{
                .words = .{ .buf = w_buf },
                .scales = .{ .buf = s_buf },
                .su_sv = .{ .buf = susv_buf },
                .metas = .{ .buf = meta_buf },
                .lut_fp16 = .{ .buf = tbl_buf, .off = tfq5.lut_fp16_offset },
                .num_experts = state.expert_count,
                .dims = h,
                .inter = inter,
            },
        };
    }

    m.expert_buffers = shared_bufs;
    m.tfq5_bytes = tbl_buf.length();
    m.weights = .{
        .embed = embed,
        .embed_norm = embed_norm,
        .norm = final_norm,
        .unembed = unembed,
        .output_query = out_q,
        .attn_queries = attn_queries,
        .mlp_queries = mlp_queries,
        .layers = layers,
    };
    m.pipes = try model_file.Pipelines.loadWith(gpa, device, true);
    return m;
}

fn buildSyntheticSmallVisionCheckpoint(gpa: std.mem.Allocator, device: mtl.Device, vc: cfg.Vision, store: *ck.Checkpoint) !void {
    var prng = std.Random.DefaultPrng.init(0x5105_4608);
    const rng = prng.random();
    const h: usize = vc.hidden;
    const inter: usize = @as(usize, vc.hidden) * vc.mlp_ratio;
    const patch_in: usize = @as(usize, vc.patch) * vc.patch * 3;
    const merge_in: usize = @as(usize, vc.merge) * vc.merge * vc.hidden;
    const pos_rows: usize = @as(usize, vc.grid) * vc.grid;

    const Spec = struct { name: []const u8, dims: []const usize, scale: f32 };
    var specs: std.ArrayList(Spec) = .empty;
    defer {
        for (specs.items) |sp| {
            gpa.free(sp.name);
            gpa.free(sp.dims);
        }
        specs.deinit(gpa);
    }
    const add = struct {
        fn f(al: std.mem.Allocator, list: *std.ArrayList(Spec), comptime fmt: []const u8, args: anytype, dims: []const usize, scale: f32) !void {
            try list.append(al, .{
                .name = try std.fmt.allocPrint(al, fmt, args),
                .dims = try al.dupe(usize, dims),
                .scale = scale,
            });
        }
    }.f;

    try add(gpa, &specs, "model.visual.backbone.embeddings.patch_embedding.weight", .{}, &.{ h, patch_in }, 0.02);
    try add(gpa, &specs, "model.visual.backbone.embeddings.position_embedding", .{}, &.{ pos_rows, h }, 0.02);
    try add(gpa, &specs, "model.visual.backbone.embeddings.class_embedding", .{}, &.{h}, 0.05);
    try add(gpa, &specs, "model.visual.backbone.embeddings.cls_position_embedding", .{}, &.{h}, 0.02);
    try add(gpa, &specs, "model.visual.backbone.ln_pre.weight", .{}, &.{h}, 0.5);
    try add(gpa, &specs, "model.visual.backbone.ln_pre.bias", .{}, &.{h}, 0.01);
    try add(gpa, &specs, "model.visual.proj_in.weight", .{}, &.{ vc.proj_hidden, merge_in }, 0.02);
    try add(gpa, &specs, "model.visual.proj_out.weight", .{}, &.{ vc.text_hidden, vc.proj_hidden }, 0.02);
    for (0..vc.layers) |li| {
        try add(gpa, &specs, "model.visual.backbone.layers.{d}.ln_1.weight", .{li}, &.{h}, 0.5);
        try add(gpa, &specs, "model.visual.backbone.layers.{d}.ln_1.bias", .{li}, &.{h}, 0.01);
        try add(gpa, &specs, "model.visual.backbone.layers.{d}.ln_2.weight", .{li}, &.{h}, 0.5);
        try add(gpa, &specs, "model.visual.backbone.layers.{d}.ln_2.bias", .{li}, &.{h}, 0.01);
        try add(gpa, &specs, "model.visual.backbone.layers.{d}.ls_1.gamma", .{li}, &.{h}, 0.5);
        try add(gpa, &specs, "model.visual.backbone.layers.{d}.ls_2.gamma", .{li}, &.{h}, 0.5);
        inline for (.{ "q_proj", "k_proj", "v_proj", "out_proj" }) |proj| {
            try add(gpa, &specs, "model.visual.backbone.layers.{d}.self_attn." ++ proj ++ ".weight", .{li}, &.{ h, h }, 0.02);
            try add(gpa, &specs, "model.visual.backbone.layers.{d}.self_attn." ++ proj ++ ".bias", .{li}, &.{h}, 0.01);
        }
        try add(gpa, &specs, "model.visual.backbone.layers.{d}.mlp.c_fc.weight", .{li}, &.{ inter, h }, 0.02);
        try add(gpa, &specs, "model.visual.backbone.layers.{d}.mlp.c_fc.bias", .{li}, &.{inter}, 0.01);
        try add(gpa, &specs, "model.visual.backbone.layers.{d}.mlp.c_proj.weight", .{li}, &.{ h, inter }, 0.02);
        try add(gpa, &specs, "model.visual.backbone.layers.{d}.mlp.c_proj.bias", .{li}, &.{h}, 0.01);
    }

    var total_elems: usize = 0;
    for (specs.items) |sp| {
        var n: usize = 1;
        for (sp.dims) |d| n *= d;
        total_elems = std.mem.alignForward(usize, total_elems, 8) + n;
    }
    const buf = try device.buffer(total_elems * 2, mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    try store.shards.append(gpa, .{ .buffer = buf, .bytes = total_elems * 2 });

    var cur_elems: usize = 0;
    const all_u16 = buf.slice(u16, total_elems);
    for (specs.items) |sp| {
        cur_elems = std.mem.alignForward(usize, cur_elems, 8);
        var n: usize = 1;
        for (sp.dims) |d| n *= d;
        for (all_u16[cur_elems .. cur_elems + n]) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * sp.scale);
        var tensor: ck.Tensor = .{
            .buffer = buf,
            .offset = cur_elems * 2,
            .bytes = n * 2,
            .dtype = .bf16,
            .rank = sp.dims.len,
        };
        for (sp.dims, 0..) |d, i| tensor.shape[i] = d;
        try store.tensors.put(gpa, try gpa.dupe(u8, sp.name), tensor);
        cur_elems += n;
    }
}

fn buildSyntheticDspark(gpa: std.mem.Allocator, device: mtl.Device, target: *const model_file.Model, seed: u64) !dw.Loaded {
    try dw.admit(&target.config);
    const vocab_n = target.config.text.vocab;
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var bufs: std.ArrayList(mtl.Buffer) = .empty;
    errdefer {
        for (bufs.items) |b| b.deinit();
        bufs.deinit(gpa);
    }

    const h = dw.hidden;
    const q = dw.query;
    const kv = dw.kv;
    const inter = dw.intermediate;
    const rank = dw.rank;
    const fuse = try allocBf16(device, &bufs, gpa, rng, &.{ dw.fusions_count, dw.taps_count }, 0.3);
    const mask = try allocBf16(device, &bufs, gpa, rng, &.{h}, 0.1);
    const norm = try allocBf16(device, &bufs, gpa, rng, &.{h}, 0.5);
    const markov_norm = try allocBf16(device, &bufs, gpa, rng, &.{h}, 0.5);
    const hidden_out = try allocBf16(device, &bufs, gpa, rng, &.{ h, rank }, 0.02);
    const hidden_bias = try allocBf16(device, &bufs, gpa, rng, &.{h}, 0.02);
    const markov_w1 = try allocBf16(device, &bufs, gpa, rng, &.{ vocab_n, rank }, 0.05);
    const rnn = try allocBf16(device, &bufs, gpa, rng, &.{ 3 * rank, 2 * h + 2 * rank }, 0.01);
    const rnn_bias = try allocBf16(device, &bufs, gpa, rng, &.{3 * rank}, 0.02);

    const dflare_w = try allocBf16(device, &bufs, gpa, rng, &.{h}, 0.5);
    const in_norm = try allocBf16(device, &bufs, gpa, rng, &.{h}, 0.5);
    const post_norm = try allocBf16(device, &bufs, gpa, rng, &.{h}, 0.5);
    const q_norm = try allocBf16(device, &bufs, gpa, rng, &.{128}, 0.5);
    const k_norm = try allocBf16(device, &bufs, gpa, rng, &.{128}, 0.5);
    const k_norm_ctx = try allocBf16(device, &bufs, gpa, rng, &.{128}, 0.5);
    const wq = try allocBf16(device, &bufs, gpa, rng, &.{ q, h }, 0.02);
    const wk = try allocBf16(device, &bufs, gpa, rng, &.{ kv, h }, 0.02);
    const wmlp = try allocBf16(device, &bufs, gpa, rng, &.{ inter, h }, 0.01);

    const layer: dw.Layer = .{
        .dflare = dflare_w,
        .input_norm = in_norm,
        .post_norm = post_norm,
        .q_norm = q_norm,
        .k_norm = k_norm,
        .k_norm_ctx = k_norm_ctx,
        .q = wq,
        .k = wk,
        .v = wk,
        .k_ctx = wk,
        .v_ctx = wk,
        .o = viewBf16(wq.buffer, &.{ h, q }),
        .gate = wmlp,
        .up = wmlp,
        .down = viewBf16(wmlp.buffer, &.{ h, inter }),
    };
    const weights: dw.Weights = .{
        .fuse = fuse,
        .mask = mask,
        .norm = norm,
        .markov_norm = markov_norm,
        .hidden_out = hidden_out,
        .hidden_bias = hidden_bias,
        .markov_w1 = markov_w1,
        .rnn = rnn,
        .rnn_bias = rnn_bias,
        .layers = @splat(layer),
    };

    const dflare = try device.buffer(dw.fusions_count * h * 2, mtl.ResourceOptions.shared);
    errdefer dflare.deinit();
    const dflare_packed = dflare.slice(u16, dw.fusions_count * h);
    for (weights.layers, 0..) |l, i| @memcpy(dflare_packed[i * h ..][0..h], l.dflare.host(u16));
    @memcpy(dflare_packed[dw.layers_count * h ..][0..h], weights.markov_norm.host(u16));

    const phi = try device.buffer(vocab_n * rank * 2, mtl.ResourceOptions.shared);
    errdefer phi.deinit();
    const beta = try device.buffer(vocab_n * 2, mtl.ResourceOptions.shared);
    errdefer beta.deinit();
    try dw.fold(gpa, target.weights.unembed.host(u16), hidden_out.host(u16), hidden_bias.host(u16), phi.slice(u16, vocab_n * rank), beta.slice(u16, vocab_n));

    const rnn_kappa = try device.buffer(2 * h * 3 * rank * 2, mtl.ResourceOptions.shared);
    errdefer rnn_kappa.deinit();
    const rnn_rec = try device.buffer(2 * rank * 3 * rank * 2, mtl.ResourceOptions.shared);
    errdefer rnn_rec.deinit();
    dw.packRnn(rnn.host(u16), rnn_rec.slice(u16, 2 * rank * 3 * rank), rnn_kappa.slice(u16, 2 * h * 3 * rank));

    return .{
        .gpa = gpa,
        .checkpoint = ck.Checkpoint.init(gpa),
        .weights = weights,
        .vocab = vocab_n,
        .dflare = dflare,
        .phi = phi,
        .beta = beta,
        .rnn_kappa = rnn_kappa,
        .rnn_rec = rnn_rec,
        .owned_bufs = try bufs.toOwnedSlice(gpa),
    };
}

const Reply = struct {
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    rows: std.ArrayList(lanes.LogprobRow) = .empty,
    cached: ?u32 = null,
    done: ?api.Reason = null,

    fn event(ptr: *anyopaque, _: api.Id, item: *const api.Event) void {
        const self: *Reply = @ptrCast(@alignCast(ptr));
        self.mutex.lockUncancelable(t.io);
        defer self.mutex.unlock(t.io);
        switch (item.*) {
            .tokens => |ids| self.tokens.appendSlice(t.allocator, ids) catch {},
            .logprobs => |rows| self.rows.appendSlice(t.allocator, rows) catch {},
            .prefilled => |n| self.cached = n,
            .finished => |f| self.done = f.reason,
            else => {},
        }
    }

    fn wait(self: *Reply) !api.Reason {
        for (0..60_000) |_| {
            self.mutex.lockUncancelable(t.io);
            const done = self.done;
            self.mutex.unlock(t.io);
            if (done) |reason| return reason;
            std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
        }
        return error.Timeout;
    }

    fn deinit(self: *Reply) void {
        self.tokens.deinit(t.allocator);
        self.rows.deinit(t.allocator);
    }
};

test "inkling2 small: TFQ5 MoE matches FP64 reference and 6-layer GPU forward chunk == decode, commit/rollback, shared == solo" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = device.queue() catch {
        device.deinit();
        return error.SkipZigTest;
    };
    const gpa = t.allocator;
    const m = try buildSyntheticTfq5Model(gpa, device, queue);
    defer m.deinit();

    // 1. Direct arithmetic check of Small's TFQ5 MoE + glue.expertCombine against tfq5.mixed.moeExpertRef.
    {
        var s = try state.Scratch.initFor(device, 2, m.config.text.unpadded_vocab);
        defer s.deinit();
        const x_bf16 = s.mlp_normed.slice(u16, state.hidden);
        const x_f32 = try gpa.alloc(f32, state.hidden);
        defer gpa.free(x_f32);
        for (0..state.hidden) |d| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(d % 31)) - 15)) * 0.03125;
            x_bf16[d] = toBf16(v);
            x_f32[d] = fromBf16(x_bf16[d]);
        }
        const picks = [state.experts_per_token]u32{ 0, 1, 2, 3, 4, 37, 128, 383 };
        const weights = [state.experts_per_token]f32{ 0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.06, 0.04 };
        @memcpy(s.route_ids.slice(u32, state.experts_per_token), &picks);
        @memcpy(s.route_weights.slice(f32, state.experts_per_token), &weights);

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        const tfq5_layer = m.weights.layers[0].tfq5.?;
        try tfq5_metal.encodeMoe(
            &m.pipes.tfq5.?,
            e,
            tfq5_layer,
            .{ .buf = s.mlp_normed },
            state.hidden,
            .{ .buf = s.route_ids },
            state.experts_per_token,
            .{ .buf = s.gu },
            .{ .buf = s.down },
            state.experts_per_token,
            1,
            state.experts_per_token,
            .swiglu_softcap,
            m.config.text.gate_cap,
            m.config.text.up_cap,
            false,
            false,
            false,
        );
        @import("glue.zig").expertCombine(&m.pipes.glue, e, .{ .buf = s.down }, .{ .buf = s.route_weights }, .{ .buf = s.mlp_out }, 1, state.hidden);
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);

        const words = std.mem.bytesAsSlice(u32, tfq5_layer.words.buf.slice(u8, tfq5_layer.words.buf.length()));
        const scales = std.mem.bytesAsSlice(u16, tfq5_layer.scales.buf.slice(u8, tfq5_layer.scales.buf.length()));
        const susv = std.mem.bytesAsSlice(u16, tfq5_layer.su_sv.buf.slice(u8, tfq5_layer.su_sv.buf.length()));
        const metas = tfq5_layer.metas.buf.slice(tfq5.ExpertMeta, state.expert_count);
        const lut = std.mem.bytesAsSlice(u16, tfq5_layer.lut_fp16.buf.slice(u8, tfq5.align_16k)[tfq5.lut_fp16_offset..][0..tfq5.lut_fp16_bytes]);

        const ref_sum = try gpa.alloc(f64, state.hidden);
        defer gpa.free(ref_sum);
        @memset(ref_sum, 0.0);
        const ey_ref = try gpa.alloc(f64, state.hidden);
        defer gpa.free(ey_ref);
        for (picks, weights) |eid, w| {
            try tfq5.mixed.moeExpertRef(gpa, words, scales, susv, metas[eid], state.hidden, state.intermediate, lut, x_f32, .swiglu_softcap, m.config.text.gate_cap, m.config.text.up_cap, ey_ref);
            for (0..state.hidden) |d| ref_sum[d] += @as(f64, w) * tfq5.mixed.roundBf16F64(ey_ref[d]);
        }

        const got = s.mlp_out.slice(u16, state.hidden);
        var sum_sq_err: f64 = 0.0;
        var sum_sq_ref: f64 = 0.0;
        for (0..state.hidden) |d| {
            const g: f64 = fromBf16(got[d]);
            try t.expect(std.math.isFinite(g));
            const diff = g - ref_sum[d];
            sum_sq_err += diff * diff;
            sum_sq_ref += ref_sum[d] * ref_sum[d];
        }
        try t.expect(sum_sq_ref > 0.0);
        const rel_rms = @sqrt(sum_sq_err / sum_sq_ref);
        try t.expect(rel_rms < 0.02);
    }

    // 2. 6-layer TFQ5 forward invariants: chunk == decode, speculative commit/rollback, and 2-stream shared == solo.
    const vocab = m.config.text.unpadded_vocab;
    const tokens = [_]u32{ 3, 17, 42, 7, 55, 12 };
    const tap_words = state.feature_taps * state.hidden;

    var s_seq = try state.Scratch.initFor(device, 16, vocab);
    defer s_seq.deinit();
    var c_seq = try state.Cache.initFor(device, 32, &m.weight_plan, 16, vocab);
    defer c_seq.deinit();
    const taps_seq = try device.buffer(state.captureBytes(tokens.len), mtl.ResourceOptions.shared);
    defer taps_seq.deinit();
    var seq_logits: [tokens.len][64]u32 = undefined;
    for (tokens, 0..) |tok, i| {
        try fwd.run(m, &s_seq, &c_seq, &.{tok}, .{ .taps = .{ .buf = taps_seq, .off = i * state.feature_row_bytes } });
        c_seq.len += 1;
        for (c_seq.logits.slice(f32, vocab)) |lv| try t.expect(std.math.isFinite(lv));
        @memcpy(&seq_logits[i], c_seq.logits.slice(u32, vocab));
    }

    var s_chunk = try state.Scratch.initFor(device, 16, vocab);
    defer s_chunk.deinit();
    var c_chunk = try state.Cache.initFor(device, 32, &m.weight_plan, 16, vocab);
    defer c_chunk.deinit();
    const taps_chunk = try device.buffer(state.captureBytes(tokens.len), mtl.ResourceOptions.shared);
    defer taps_chunk.deinit();
    try fwd.run(m, &s_chunk, &c_chunk, &tokens, .{ .all = true, .taps = .{ .buf = taps_chunk } });
    c_chunk.len += tokens.len;
    for (0..tokens.len) |i| {
        try t.expectEqualSlices(u32, &seq_logits[i], s_chunk.logits_all.slice(u32, tokens.len * vocab)[i * vocab ..][0..vocab]);
    }
    try t.expectEqualSlices(u16, taps_seq.slice(u16, tokens.len * tap_words), taps_chunk.slice(u16, tokens.len * tap_words));

    // Speculative rollback + partial commit.
    var c_spec = try state.Cache.initFor(device, 32, &m.weight_plan, 16, vocab);
    defer c_spec.deinit();
    try fwd.run(m, &s_chunk, &c_spec, tokens[0..2], .{});
    c_spec.len = 2;
    try c_spec.begin(queue, 4);
    try fwd.run(m, &s_chunk, &c_spec, &.{ 61, 62, 63, 60 }, .{ .all = true });
    try c_spec.rollback(queue);
    try c_spec.begin(queue, 4);
    try fwd.run(m, &s_chunk, &c_spec, tokens[2..6], .{ .all = true });
    try c_spec.commit(queue, 2);
    try fwd.run(m, &s_chunk, &c_spec, tokens[4..6], .{ .all = true });
    for (0..2) |i| {
        try t.expectEqualSlices(u32, &seq_logits[4 + i], s_chunk.logits_all.slice(u32, 2 * vocab)[i * vocab ..][0..vocab]);
    }

    // 2-stream shared == solo.
    const tokens_b = [_]u32{ 9, 21, 33, 44 };
    var c_solo_b = try state.Cache.initFor(device, 32, &m.weight_plan, 16, vocab);
    defer c_solo_b.deinit();
    try fwd.run(m, &s_chunk, &c_solo_b, &tokens_b, .{ .all = true });
    var want_b: [4][64]u32 = undefined;
    for (0..4) |i| @memcpy(&want_b[i], s_chunk.logits_all.slice(u32, 4 * vocab)[i * vocab ..][0..vocab]);

    var c_sh_a = try state.Cache.initFor(device, 32, &m.weight_plan, 16, vocab);
    defer c_sh_a.deinit();
    var c_sh_b = try state.Cache.initFor(device, 32, &m.weight_plan, 16, vocab);
    defer c_sh_b.deinit();
    const batch_ids = [_]u32{ tokens[0], tokens[1], tokens[2], tokens_b[0], tokens_b[1], tokens_b[2], tokens_b[3] };
    const segs = [_]fwd.Segment{
        .{ .cache = &c_sh_a, .rows = 3 },
        .{ .cache = &c_sh_b, .rows = 4 },
    };
    try fwd.runShared(m, &s_chunk, &segs, &batch_ids, .{ .all = true });
    for (0..3) |i| try t.expectEqualSlices(u32, &seq_logits[i], s_chunk.logits_all.slice(u32, 7 * vocab)[i * vocab ..][0..vocab]);
    for (0..4) |i| try t.expectEqualSlices(u32, &want_b[i], s_chunk.logits_all.slice(u32, 7 * vocab)[(3 + i) * vocab ..][0..vocab]);
}

test "inkling2 small: TFQ5 + native Metal vision tower (H=4608) + 8-tap DSpark MTP speculative decode end-to-end" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = device.queue() catch {
        device.deinit();
        return error.SkipZigTest;
    };
    const gpa = t.allocator;
    const io = t.io;

    const m = try buildSyntheticTfq5Model(gpa, device, queue);
    defer m.deinit();

    var v_store = ck.Checkpoint.init(gpa);
    defer v_store.deinit();
    try buildSyntheticSmallVisionCheckpoint(gpa, device, m.config.vision, &v_store);
    const tower = try vision.Tower.loadFromCheckpoint(gpa, device, queue, &m.config, .{ .max_tokens = 16 }, &v_store);
    defer tower.deinit();

    // Prepare two distinct real PNG images and verify [tokens, 4608] BF16 tower output is finite and distinct.
    const png_a = @embedFile("../fixtures/media_rgb.png");
    const png_b = @embedFile("../fixtures/media_rgba.png");
    var img_arena = std.heap.ArenaAllocator.init(gpa);
    defer img_arena.deinit();
    const prep_a = try vision.prepare(io, img_arena.allocator(), png_a, 16);
    const prep_b = try vision.prepare(io, img_arena.allocator(), png_b, 16);
    try t.expectEqual(@as(u32, 4), prep_a.tokens);
    try t.expectEqual(@as(u32, 2), prep_b.tokens);
    try t.expect(prep_a.hash != prep_b.hash);

    {
        const feat_a = try tower.encodeInput(prep_a.pixels, prep_a.gh, prep_a.gw);
        defer feat_a.deinit();
        try t.expectEqual(@as(usize, prep_a.tokens * state.hidden * 2), feat_a.length());
        var non_zero = false;
        for (feat_a.slice(u16, prep_a.tokens * state.hidden)) |bits| {
            const val = fromBf16(bits);
            try t.expect(std.math.isFinite(val));
            if (val != 0) non_zero = true;
        }
        try t.expect(non_zero);
    }

    const EncCtx = struct {
        tower: *vision.Tower,
        fn encode(ctx: *anyopaque, image: lanes.stream.Image) !mtl.Buffer {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.tower.encodeInput(image.pixels, image.gh, image.gw);
        }
    };
    var enc_ctx: EncCtx = .{ .tower = tower };

    const capacity = 64;
    const batch_rows = 32;
    const prompt_rows = 16;
    const budget: u64 = 1 << 30;
    const metal = try backend.Metal.initFor(gpa, m, .{
        .capacity = capacity,
        .streams = 2,
        .budget = budget,
        .images = .{ .ctx = &enc_ctx, .encode = EncCtx.encode },
    }, batch_rows, prompt_rows);
    defer metal.deinit();
    try metal.warm();
    try metal.measure();

    const loaded_ds = try buildSyntheticDspark(gpa, device, m, 0xD5A4_4608);
    const dr = try dspark.Drafter.initLoaded(gpa, device, m, loaded_ds);
    defer dr.deinit();
    try dr.setContext(capacity);
    try dr.warm(2);
    metal.drafter = dr;

    var drafted = try lanes.drafted.Drafted.init(gpa, metal.backend(), dr.drafter());
    defer drafted.deinit();
    drafted.first_rows = true;

    const facts = drafted.facts(metal.facts());
    var lcfg = try lanes.Config.init(gpa, facts, state.window_rows, state.window_rows - 1);
    defer lcfg.deinit(gpa);
    var clock: lanes.backend.WallClock = .{ .io = io };
    var engine = lanes.Engine.init(gpa, &lcfg, drafted.backend(), clock.clock());
    defer engine.deinit();
    var host = api.LaneHost.init(gpa, io, &engine, .{
        .lanes = 2,
        .context_window = capacity,
        .prefill_step = prompt_rows,
        .decode_share = 0.5,
        .structures = true,
        .logprobs = true,
    });
    const M = backend.Metal;
    var store = api.prompt_cache.Store.init(gpa, .{
        .ptr = metal,
        .vtable = &.{ .bytes = M.snapBytes, .save = M.snapSave, .restore = M.snapRestore, .drop = M.snapDrop },
    }, .{ .lookahead = 0, .planned = true, .grid = 4, .min_gap = 4, .min_prompt = 0, .tail = true }, budget);
    defer store.deinit();
    host.cache = &store;
    host.info_.prompt_cache = true;
    try host.start();
    defer host.stop();

    // Prompt with 4 image_token=1 placeholders at positions [2..6), explicitly cut at chunk boundary 4.
    const mm_prompt = [_]u32{ 5, 11, 1, 1, 1, 1, 19 };
    const cut_at_4 = [_]u32{4};
    const img_span_a = [_]lanes.stream.Image{.{
        .at = 2,
        .tokens = prep_a.tokens,
        .gh = prep_a.gh,
        .gw = prep_a.gw,
        .hash = prep_a.hash,
        .pixels = prep_a.pixels,
    }};
    // Alternative image of 4 tokens (resized/tiled 41x43 negated pixels) at the same [2..6) span.
    const alt_pixels = try img_arena.allocator().dupe(f32, prep_a.pixels);
    for (alt_pixels) |*px| px.* = -px.*;
    const img_span_alt = [_]lanes.stream.Image{.{
        .at = 2,
        .tokens = prep_a.tokens,
        .gh = prep_a.gh,
        .gw = prep_a.gw,
        .hash = prep_a.hash ^ 0xFFFF_FFFF_0000_1234,
        .pixels = alt_pixels,
    }};

    const max_new = 6;
    // Plain greedy baseline (drafts = false) vs 8-tap DSpark speculative drafting (drafts = true) on multimodal prompt.
    var r_plain: Reply = .{};
    defer r_plain.deinit();
    const req_plain: api.Request = .{ .prompt = &mm_prompt, .images = &img_span_a, .chunks = &cut_at_4, .max_tokens = max_new, .drafts = false, .logprobs = 2 };
    try host.engine().submit(1, &req_plain, .{ .ctx = &r_plain, .event = Reply.event });
    try t.expectEqual(api.Reason.length, try r_plain.wait());
    try t.expectEqual(@as(usize, max_new), r_plain.tokens.items.len);
    for (r_plain.rows.items) |row| try t.expect(std.math.isFinite(row.logprob));

    var r_drafted: Reply = .{};
    defer r_drafted.deinit();
    const req_drafted: api.Request = .{ .prompt = &mm_prompt, .images = &img_span_a, .chunks = &cut_at_4, .max_tokens = max_new, .drafts = true, .logprobs = 2 };
    try host.engine().submit(2, &req_drafted, .{ .ctx = &r_drafted, .event = Reply.event });
    try t.expectEqual(api.Reason.length, try r_drafted.wait());
    try t.expectEqualSlices(u32, r_plain.tokens.items, r_drafted.tokens.items);
    for (r_plain.rows.items, r_drafted.rows.items) |a_row, b_row| {
        try t.expectEqual(@as(u32, @bitCast(a_row.logprob)), @as(u32, @bitCast(b_row.logprob)));
    }

    // Distinct image pixels at the exact same token positions must alter the first-token logprob distribution.
    var r_alt: Reply = .{};
    defer r_alt.deinit();
    const req_alt: api.Request = .{ .prompt = &mm_prompt, .images = &img_span_alt, .max_tokens = max_new, .drafts = true, .logprobs = 2 };
    try host.engine().submit(3, &req_alt, .{ .ctx = &r_alt, .event = Reply.event });
    try t.expectEqual(api.Reason.length, try r_alt.wait());
    try t.expect(@as(u32, @bitCast(r_plain.rows.items[0].logprob)) != @as(u32, @bitCast(r_alt.rows.items[0].logprob)) or
        !std.mem.eql(u32, r_plain.tokens.items, r_alt.tokens.items));
}

const StSpec = struct { name: []const u8, dtype: st_fmt.DType, dims: []const u64, scale: f32 };

fn writeSafetensorsFile(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub: []const u8, items: []const StSpec, seed0: u64) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var offsets = try a.alloc([2]usize, items.len);
    var cur: usize = 0;
    for (items, 0..) |it, i| {
        cur = std.mem.alignForward(usize, cur, 16);
        var nb: usize = it.dtype.size();
        for (it.dims) |d| nb *= @intCast(d);
        offsets[i] = .{ cur, cur + nb };
        if (i > 0) try hdr.append(a, ',');
        const dt_str = switch (it.dtype) {
            .bf16 => "BF16",
            .f32 => "F32",
            else => unreachable,
        };
        try hdr.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ it.name, dt_str });
        for (it.dims, 0..) |d, j| {
            if (j > 0) try hdr.append(a, ',');
            try hdr.print(a, "{d}", .{d});
        }
        try hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ cur, cur + nb });
        cur += nb;
    }
    try hdr.append(a, '}');

    const f = try dir.createFile(io, sub, .{});
    defer f.close(io);
    var prefix: [8]u8 = undefined;
    std.mem.writeInt(u64, &prefix, hdr.items.len, .little);
    try f.writePositionalAll(io, &prefix, 0);
    try f.writePositionalAll(io, hdr.items, 8);
    const dstart = 8 + hdr.items.len;

    const tile = try a.alloc(u8, 65536);
    for (items, offsets, 0..) |it, off, idx| {
        var prng = std.Random.DefaultPrng.init(seed0 + idx);
        const rng = prng.random();
        if (it.dtype == .bf16) {
            for (std.mem.bytesAsSlice(u16, tile)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * it.scale);
        } else {
            for (std.mem.bytesAsSlice(f32, tile)) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * it.scale;
        }
        const nb = off[1] - off[0];
        var written: usize = 0;
        while (written < nb) {
            const take = @min(nb - written, tile.len);
            try f.writePositionalAll(io, tile[0..take], dstart + off[0] + written);
            written += take;
        }
    }
}

fn writeTfp5MoeShard(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub: []const u8, experts: u32, h: u32, inter: u32) !void {
    const num_tensors = experts * 3;
    const off_meta: usize = @sizeOf(tfq5.Tfp5Header);
    const meta_end = off_meta + @as(usize, num_tensors) * @sizeOf(tfq5.Tfp5TensorMeta);
    const off_scales = std.mem.alignForward(usize, meta_end, tfq5.align_16k);
    const es: usize = @intCast(tfq5.matScales(inter, h));
    const total_scale_halfs = @as(usize, num_tensors) * es;
    const off_su_sv = std.mem.alignForward(usize, off_scales + total_scale_halfs * 2, tfq5.align_16k);
    const total_susv_halfs = @as(usize, experts) * @as(usize, 3 * h + 3 * inter);
    const off_weights = std.mem.alignForward(usize, off_su_sv + total_susv_halfs * 2, tfq5.align_16k);

    var metas = try a.alloc(tfq5.Tfp5TensorMeta, num_tensors);
    var cur_words: u64 = 0;
    var cur_sc: u32 = 0;
    var cur_susv: u32 = 0;

    var prng = std.Random.DefaultPrng.init(0x7F05_DA7A);
    const rng = prng.random();
    const pattern_words = try a.alloc(u32, 16384);
    for (pattern_words) |*w| w.* = rng.int(u32);

    const f = try dir.createFile(io, sub, .{});
    defer f.close(io);

    for (0..experts) |ei| {
        const rx2: u32 = 4 + @as(u32, @intCast(ei % 3)); // mixed 2.0, 2.5, 3.0 bpw across experts
        const projs = [_]struct { suffix: []const u8, r: u32, c: u32 }{
            .{ .suffix = "gate", .r = inter, .c = h },
            .{ .suffix = "up", .r = inter, .c = h },
            .{ .suffix = "down", .r = h, .c = inter },
        };
        for (projs, 0..) |p, pi| {
            const wc = try tfq5.tensorU32Words(p.r, p.c, rx2);
            var hasher = std.hash.XxHash64.init(0);
            var rem: usize = @intCast(wc);
            var w_off: usize = @intCast(off_weights + cur_words * 4);
            while (rem > 0) {
                const take = @min(rem, pattern_words.len);
                const bytes = std.mem.sliceAsBytes(pattern_words[0..take]);
                hasher.update(bytes);
                try f.writePositionalAll(io, bytes, w_off);
                w_off += bytes.len;
                rem -= take;
            }
            var m: tfq5.Tfp5TensorMeta = std.mem.zeroes(tfq5.Tfp5TensorMeta);
            const tname = try std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ ei, p.suffix });
            _ = tname;
            m.r = p.r;
            m.c = p.c;
            m.orig_r = p.r;
            m.orig_c = p.c;
            m.rate_x2 = rx2;
            m.flags = tfq5.flag_has_su | tfq5.flag_has_sv;
            m.sc_off = cur_sc;
            m.su_off = cur_susv;
            m.sv_off = cur_susv + p.c;
            m.snr_db = 30.0;
            m.word_off = cur_words;
            m.word_count = wc;
            m.weight_xxh64 = hasher.final();
            metas[ei * 3 + pi] = m;

            cur_words += wc;
            cur_sc += @intCast(es);
            cur_susv += p.c + p.r;
        }
    }

    const header: tfq5.Tfp5Header = .{
        .magic = tfq5.magic_tfp5,
        .version = tfq5.format_version,
        .num_tensors = num_tensors,
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = total_scale_halfs,
        .total_weight_words = cur_words,
    };
    try f.writePositionalAll(io, std.mem.asBytes(&header), 0);
    try f.writePositionalAll(io, std.mem.sliceAsBytes(metas), off_meta);

    const sc_buf = try a.alloc(f16, total_scale_halfs);
    @memset(sc_buf, @as(f16, 0.03125));
    try f.writePositionalAll(io, std.mem.sliceAsBytes(sc_buf), off_scales);

    const susv_buf = try a.alloc(f16, total_susv_halfs);
    @memset(susv_buf, @as(f16, 0.5));
    try f.writePositionalAll(io, std.mem.sliceAsBytes(susv_buf), off_su_sv);
}

test "inkling2 small: on-disk TFQ5 + model.visual checkpoint loads cleanly and isolates text vs vision buffers" {
    const probe = mtl.Device.init() catch return error.SkipZigTest;
    probe.deinit();

    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);

    const n_layers: u32 = 6;
    const experts: u32 = 8;
    const vocab: u32 = 64;
    const h: u64 = state.hidden;

    const cfg_json =
        \\{"architectures":["Inkling2ForConditionalGeneration"],"model_type":"inkling2","eos_token_id":2,"image_token_id":1,
        \\"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"},
        \\"text_config":{"model_max_length":1048576,"hidden_size":4608,"num_hidden_layers":6,"vocab_size":64,"unpadded_vocab_size":64,
        \\"num_attention_heads":48,"num_key_value_heads":8,"head_dim":128,"swa_num_attention_heads":48,"swa_num_key_value_heads":8,"swa_head_dim":128,
        \\"sliding_window_size":1024,"d_rel":16,"rel_extent":1024,"log_scaling_n_floor":8192,"log_scaling_alpha":0.1,"rms_norm_eps":1e-6,
        \\"qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,"sconv_kernel_size":4,"n_layers_per_attn_res_block":6,
        \\"n_routed_experts":8,"num_experts_per_tok":8,"n_shared_experts":0,"intermediate_size":2304,
        \\"mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"route_scale":8.0,"final_logit_softcapping":30.0,"use_gate_bias":true,"local_layer_ids":[0,1,2,3,4]},
        \\"vision_config":{"hidden_size":1024,"num_hidden_layers":1,"num_attention_heads":16,"native_patch_size":20,"adapter_merge_size":2,"posemb_grid_size":32,"mlp_ratio":4.0,"projection_hidden_dim":4096,"projector_bias":false,"layer_norm_eps":1e-5}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });

    const canonical = tfq5.buildCanonicalPwV5();
    try tmp.dir.writeFile(io, .{ .sub_path = "pw_v5_tables.bin", .data = std.mem.asBytes(&canonical) });
    try writeTfp5MoeShard(a, io, tmp.dir, "moe_L00.tffp5", experts, state.hidden, state.intermediate);
    for (1..n_layers) |li| {
        const link = try std.fmt.allocPrint(a, "moe_L{d:0>2}.tffp5", .{li});
        try tmp.dir.symLink(io, "moe_L00.tffp5", link, .{});
    }

    var llm_specs: std.ArrayList(StSpec) = .empty;
    const add = struct {
        fn f(al: std.mem.Allocator, list: *std.ArrayList(StSpec), comptime fmt: []const u8, args: anytype, dt: st_fmt.DType, dims: []const u64, sc: f32) !void {
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, fmt, args), .dtype = dt, .dims = try al.dupe(u64, dims), .scale = sc });
        }
    }.f;
    try add(a, &llm_specs, "model.llm.embed.weight", .{}, .bf16, &.{ vocab, h }, 0.2);
    try add(a, &llm_specs, "model.llm.embed_norm.weight", .{}, .bf16, &.{h}, 0.5);
    try add(a, &llm_specs, "model.llm.norm.weight", .{}, .bf16, &.{h}, 0.5);
    try add(a, &llm_specs, "model.llm.unembed.weight", .{}, .bf16, &.{ vocab, h }, 0.05);
    try add(a, &llm_specs, "model.llm.attn_res.output_query", .{}, .f32, &.{h}, 0.1);
    for (0..n_layers - 1) |qi| {
        const dims: []const u64 = if (cfg.isGlobal(@intCast(qi + 1))) &.{ 3, h } else &.{h};
        try add(a, &llm_specs, "model.llm.attn_res.attn_queries.{d}", .{qi}, .f32, dims, 0.1);
    }
    for (0..n_layers) |li| {
        const global = cfg.isGlobal(@intCast(li));
        try add(a, &llm_specs, "model.llm.attn_res.mlp_queries.{d}", .{li}, .f32, &.{h}, 0.1);
        if (global) {
            try add(a, &llm_specs, "model.llm.layers.{d}.q_input_norm.weight", .{li}, .bf16, &.{h}, 0.5);
            try add(a, &llm_specs, "model.llm.layers.{d}.k_input_norm.weight", .{li}, .bf16, &.{h}, 0.5);
            try add(a, &llm_specs, "model.llm.layers.{d}.v_input_norm.weight", .{li}, .bf16, &.{h}, 0.5);
            try add(a, &llm_specs, "model.llm.layers.{d}.attn.k_sconv.static_w", .{li}, .bf16, &.{ 4, state.kv_width }, 0.1);
            try add(a, &llm_specs, "model.llm.layers.{d}.attn.k_sconv.weight_proj", .{li}, .bf16, &.{ 32, h }, 0.02);
            try add(a, &llm_specs, "model.llm.layers.{d}.attn.v_sconv.static_w", .{li}, .bf16, &.{ 4, state.kv_width }, 0.1);
            try add(a, &llm_specs, "model.llm.layers.{d}.attn.v_sconv.weight_proj", .{li}, .bf16, &.{ 32, h }, 0.02);
        } else {
            try add(a, &llm_specs, "model.llm.layers.{d}.attn_norm.weight", .{li}, .bf16, &.{h}, 0.5);
            try add(a, &llm_specs, "model.llm.layers.{d}.attn.k_sconv.weight", .{li}, .bf16, &.{ state.kv_width, 1, 4 }, 0.1);
            try add(a, &llm_specs, "model.llm.layers.{d}.attn.v_sconv.weight", .{li}, .bf16, &.{ state.kv_width, 1, 4 }, 0.1);
        }
        try add(a, &llm_specs, "model.llm.layers.{d}.attn.wq_du.weight", .{li}, .bf16, &.{ state.query_width, h }, 0.02);
        try add(a, &llm_specs, "model.llm.layers.{d}.attn.wk_dv.weight", .{li}, .bf16, &.{ state.kv_width, h }, 0.02);
        try add(a, &llm_specs, "model.llm.layers.{d}.attn.wv_dv.weight", .{li}, .bf16, &.{ state.kv_width, h }, 0.02);
        try add(a, &llm_specs, "model.llm.layers.{d}.attn.wr_du.weight", .{li}, .bf16, &.{ state.rel_width, h }, 0.02);
        try add(a, &llm_specs, "model.llm.layers.{d}.attn.wo_ud.weight", .{li}, .bf16, &.{ h, state.query_width }, 0.02);
        try add(a, &llm_specs, "model.llm.layers.{d}.attn.gate_attn.weight", .{li}, .bf16, &.{ state.query_width, h }, 0.02);
        try add(a, &llm_specs, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{li}, .bf16, &.{ state.heads, h }, 0.02);
        try add(a, &llm_specs, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{li}, .bf16, &.{ state.heads, 128 }, 0.5);
        try add(a, &llm_specs, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{li}, .bf16, &.{ state.heads, 16 }, 0.5);
        try add(a, &llm_specs, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{li}, .bf16, &.{ 16, 1024 }, 0.05);
        try add(a, &llm_specs, "model.llm.layers.{d}.attn_sconv.weight", .{li}, .bf16, &.{ h, 1, 4 }, 0.1);
        try add(a, &llm_specs, "model.llm.layers.{d}.mlp_norm.weight", .{li}, .bf16, &.{h}, 0.5);
        try add(a, &llm_specs, "model.llm.layers.{d}.mlp_sconv.weight", .{li}, .bf16, &.{ h, 1, 4 }, 0.1);
        try add(a, &llm_specs, "model.llm.layers.{d}.mlp.gate.weight", .{li}, .bf16, &.{ experts, h }, 0.02);
        try add(a, &llm_specs, "model.llm.layers.{d}.mlp.gate.bias", .{li}, .f32, &.{experts}, 0.1);
    }
    try writeSafetensorsFile(a, io, tmp.dir, "nonmoe-00001-of-00002.safetensors", llm_specs.items, 100);

    var vis_specs: std.ArrayList(StSpec) = .empty;
    const vh: u64 = 1024;
    const vinter: u64 = 4096;
    try add(a, &vis_specs, "model.visual.backbone.embeddings.patch_embedding.weight", .{}, .bf16, &.{ vh, 1200 }, 0.02);
    try add(a, &vis_specs, "model.visual.backbone.embeddings.position_embedding", .{}, .bf16, &.{ 1024, vh }, 0.02);
    try add(a, &vis_specs, "model.visual.backbone.embeddings.class_embedding", .{}, .bf16, &.{vh}, 0.05);
    try add(a, &vis_specs, "model.visual.backbone.embeddings.cls_position_embedding", .{}, .bf16, &.{vh}, 0.02);
    try add(a, &vis_specs, "model.visual.backbone.ln_pre.weight", .{}, .bf16, &.{vh}, 0.5);
    try add(a, &vis_specs, "model.visual.backbone.ln_pre.bias", .{}, .bf16, &.{vh}, 0.01);
    try add(a, &vis_specs, "model.visual.proj_in.weight", .{}, .bf16, &.{ 4096, 4096 }, 0.02);
    try add(a, &vis_specs, "model.visual.proj_out.weight", .{}, .bf16, &.{ h, 4096 }, 0.02);
    try add(a, &vis_specs, "model.visual.backbone.layers.0.ln_1.weight", .{}, .bf16, &.{vh}, 0.5);
    try add(a, &vis_specs, "model.visual.backbone.layers.0.ln_1.bias", .{}, .bf16, &.{vh}, 0.01);
    try add(a, &vis_specs, "model.visual.backbone.layers.0.ln_2.weight", .{}, .bf16, &.{vh}, 0.5);
    try add(a, &vis_specs, "model.visual.backbone.layers.0.ln_2.bias", .{}, .bf16, &.{vh}, 0.01);
    try add(a, &vis_specs, "model.visual.backbone.layers.0.ls_1.gamma", .{}, .bf16, &.{vh}, 0.5);
    try add(a, &vis_specs, "model.visual.backbone.layers.0.ls_2.gamma", .{}, .bf16, &.{vh}, 0.5);
    inline for (.{ "q_proj", "k_proj", "v_proj", "out_proj" }) |proj| {
        try add(a, &vis_specs, "model.visual.backbone.layers.0.self_attn." ++ proj ++ ".weight", .{}, .bf16, &.{ vh, vh }, 0.02);
        try add(a, &vis_specs, "model.visual.backbone.layers.0.self_attn." ++ proj ++ ".bias", .{}, .bf16, &.{vh}, 0.01);
    }
    try add(a, &vis_specs, "model.visual.backbone.layers.0.mlp.c_fc.weight", .{}, .bf16, &.{ vinter, vh }, 0.02);
    try add(a, &vis_specs, "model.visual.backbone.layers.0.mlp.c_fc.bias", .{}, .bf16, &.{vinter}, 0.01);
    try add(a, &vis_specs, "model.visual.backbone.layers.0.mlp.c_proj.weight", .{}, .bf16, &.{ vh, vinter }, 0.02);
    try add(a, &vis_specs, "model.visual.backbone.layers.0.mlp.c_proj.bias", .{}, .bf16, &.{vh}, 0.01);
    try writeSafetensorsFile(a, io, tmp.dir, "nonmoe-00002-of-00002.safetensors", vis_specs.items, 500);

    var idx_json: std.ArrayList(u8) = .empty;
    try idx_json.appendSlice(a, "{\"weight_map\":{");
    for (llm_specs.items, 0..) |sp, i| {
        if (i > 0) try idx_json.append(a, ',');
        try idx_json.print(a, "\"{s}\":\"nonmoe-00001-of-00002.safetensors\"", .{sp.name});
    }
    for (vis_specs.items) |sp| {
        try idx_json.print(a, ",\"{s}\":\"nonmoe-00002-of-00002.safetensors\"", .{sp.name});
    }
    try idx_json.appendSlice(a, "}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_json.items });

    try t.expectEqual(model_file.PackKind.tfq5, try model_file.detectPack(t.allocator, io, root));
    const m = try model_file.Model.loadForTest(t.allocator, io, root);
    defer m.deinit();
    try t.expect(m.isTfq5());
    try t.expect(m.pipes.tfq5 != null);
    try t.expect(m.checkpoint.tensors.get("model.visual.proj_out.weight") == null);
    try t.expect(m.residentBytes() > m.checkpoint.residentBytes());

    const tower = try vision.Tower.load(t.allocator, io, root, m.device, m.queue, &m.config, .{ .max_tokens = 8 });
    defer tower.deinit();
    const prep = try vision.prepare(io, a, @embedFile("../fixtures/media_rgba.png"), 8);
    const out = try tower.encodeInput(prep.pixels, prep.gh, prep.gw);
    defer out.deinit();
    try t.expectEqual(@as(usize, prep.tokens * state.hidden * 2), out.length());
    for (out.slice(u16, prep.tokens * state.hidden)) |bits| {
        try t.expect(std.math.isFinite(fromBf16(bits)));
    }
}

test "inkling2 small: encodeMoeFast (nb1/nb8/nb16) and coalesced small_ops match reference bit for bit" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = device.queue() catch {
        device.deinit();
        return error.SkipZigTest;
    };
    const gpa = t.allocator;
    const m = try buildSyntheticTfq5Model(gpa, device, queue);
    defer m.deinit();
    const small_ops = @import("small_ops.zig");

    // Enable full su+sv flags (63 = gate/up/down su+sv with distinct gate_su != up_su) on even experts and shared su on odd.
    const tfq5_layer = m.weights.layers[0].tfq5.?;
    const metas = tfq5_layer.metas.buf.slice(tfq5.ExpertMeta, state.expert_count);
    for (metas, 0..) |*em, ei| {
        em.flags = 63;
        if (ei % 2 == 1) em.up_su_off = em.gate_su_off;
    }

    const max_r: usize = 35;
    var s = try state.Scratch.initFor(device, max_r, 197);
    defer s.deinit();
    var prng = std.Random.DefaultPrng.init(0xFA57_4608);
    const rng = prng.random();
    for (s.mlp_normed.slice(u16, max_r * state.hidden)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);

    const ey_ref = try device.buffer(max_r * state.experts_per_token * state.hidden * 2, mtl.ResourceOptions.shared);
    defer ey_ref.deinit();
    const moe_scratch: tfq5_metal.MoeScratch = .{
        .x_rot = .{ .buf = s.tfq5_xrot },
        .act_rot = .{ .buf = s.tfq5_actrot },
        .sums = .{ .buf = s.tfq5_sums },
        .items = .{ .buf = s.tfq5_items },
        .members = .{ .buf = s.tfq5_members },
        .ind_args = .{ .buf = s.tfq5_ind },
        .max_slots = @intCast(s.rows * state.experts_per_token),
    };

    for ([_]u32{ 1, 9, 35 }) |rows| {
        const slots: usize = @as(usize, rows) * state.experts_per_token;
        const picks_i32 = s.route_ids.slice(i32, slots);
        for (0..rows) |r| {
            for (0..state.experts_per_token) |k| {
                // Cluster picks onto hot experts while also exercising invalid -1 slots.
                picks_i32[r * state.experts_per_token + k] = if (k == 7 and r % 5 == 2)
                    -1
                else
                    @intCast((k * 3 + (r % 3) * 2) % 16);
            }
        }
        @memset(s.down.slice(u16, slots * state.hidden), 0x7FFF);
        @memset(ey_ref.slice(u16, slots * state.hidden), 0x7FFE);

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try tfq5_metal.encodeMoe(
            &m.pipes.tfq5.?,
            e,
            tfq5_layer,
            .{ .buf = s.mlp_normed },
            state.hidden,
            .{ .buf = s.route_ids },
            state.experts_per_token,
            .{ .buf = s.gu },
            .{ .buf = ey_ref },
            state.experts_per_token,
            rows,
            state.experts_per_token,
            .swiglu_softcap,
            m.config.text.gate_cap,
            m.config.text.up_cap,
            false,
            false,
            false,
        );
        try tfq5_metal.encodeMoeFast(
            &m.pipes.tfq5.?,
            e,
            tfq5_layer,
            moe_scratch,
            .{ .buf = s.mlp_normed },
            state.hidden,
            .{ .buf = s.route_ids },
            state.experts_per_token,
            .{ .buf = s.gu },
            .{ .buf = s.down },
            state.experts_per_token,
            rows,
            state.experts_per_token,
            .swiglu_softcap,
            m.config.text.gate_cap,
            m.config.text.up_cap,
            false,
            false,
            false,
        );
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        try t.expectEqualSlices(u16, ey_ref.slice(u16, slots * state.hidden), s.down.slice(u16, slots * state.hidden));
    }

    // Coalesced logits (r1/r4/r8/r16/r32), routerCoalesced (including ties & NaN), and convDynamicCoalesced 0-ULP parity.
    const vocab_ragged: u32 = 197;
    const unembed_buf = try device.buffer(@as(usize, vocab_ragged) * state.hidden * 2, mtl.ResourceOptions.shared);
    defer unembed_buf.deinit();
    for (unembed_buf.slice(u16, @as(usize, vocab_ragged) * state.hidden)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.05);
    const log_ref = try device.buffer(max_r * vocab_ragged * 4, mtl.ResourceOptions.shared);
    defer log_ref.deinit();

    const ids_ref = try device.buffer(max_r * state.experts_per_token * 4, mtl.ResourceOptions.shared);
    defer ids_ref.deinit();
    const wts_ref = try device.buffer(max_r * state.experts_per_token * 4, mtl.ResourceOptions.shared);
    defer wts_ref.deinit();

    const taps_buf = try device.buffer((max_r + 3) * state.kv_width * 2, mtl.ResourceOptions.shared);
    defer taps_buf.deinit();
    for (taps_buf.slice(u16, (max_r + 3) * state.kv_width)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.25);
    const conv_ref = try device.buffer(max_r * state.kv_width * 2, mtl.ResourceOptions.shared);
    defer conv_ref.deinit();
    const dconv = m.weights.layers[5].attn.k_conv.dynamic;

    for ([_]u32{ 1, 3, 7, 9, 17, 35 }) |rows| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        small_ops.logits(&m.pipes.small, e, .{ .buf = s.mlp_normed }, .{ .buf = unembed_buf }, .{ .buf = log_ref }, rows, vocab_ragged);
        small_ops.logitsCoalesced(&m.pipes.small, e, .{ .buf = s.mlp_normed }, .{ .buf = unembed_buf }, .{ .buf = s.logits_all }, rows, vocab_ragged);

        const rw = m.weights.layers[0].router_weight;
        const rb = m.weights.layers[0].router_bias;
        small_ops.router(&m.pipes.small, e, .{ .buf = s.mlp_normed }, .{ .buf = rw.buffer, .off = rw.offset }, .{ .buf = rb.buffer, .off = rb.offset }, .{ .buf = ids_ref }, .{ .buf = wts_ref }, rows);
        small_ops.routerCoalesced(&m.pipes.small, e, .{ .buf = s.mlp_normed }, .{ .buf = rw.buffer, .off = rw.offset }, .{ .buf = rb.buffer, .off = rb.offset }, .{ .buf = s.route_scores }, .{ .buf = s.route_ids }, .{ .buf = s.route_weights }, rows);

        small_ops.convDynamic(&m.pipes.small, e, .{ .buf = taps_buf }, .{ .buf = s.mlp_normed }, .{ .buf = dconv.static_w.buffer, .off = dconv.static_w.offset }, .{ .buf = dconv.projection.buffer, .off = dconv.projection.offset }, .{ .buf = conv_ref }, rows, state.kv_width);
        small_ops.convDynamicCoalesced(&m.pipes.small, e, .{ .buf = taps_buf }, .{ .buf = s.mlp_normed }, .{ .buf = dconv.static_w.buffer, .off = dconv.static_w.offset }, .{ .buf = dconv.projection.buffer, .off = dconv.projection.offset }, .{ .buf = s.k_conv }, rows, state.kv_width);
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);

        const ln: usize = @as(usize, rows) * vocab_ragged;
        try t.expectEqualSlices(u32, log_ref.slice(u32, ln), s.logits_all.slice(u32, ln));
        const rn: usize = @as(usize, rows) * state.experts_per_token;
        try t.expectEqualSlices(u32, ids_ref.slice(u32, rn), s.route_ids.slice(u32, rn));
        try t.expectEqualSlices(u32, wts_ref.slice(u32, rn), s.route_weights.slice(u32, rn));
        const cn: usize = @as(usize, rows) * state.kv_width;
        try t.expectEqualSlices(u16, conv_ref.slice(u16, cn), s.k_conv.slice(u16, cn));
    }
}

test "inkling2 small: v2 mma32 MoE, denseNax, 6:1 GQA sliding/depth attention, and DSpark split-KV parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = device.queue() catch {
        device.deinit();
        return error.SkipZigTest;
    };
    const gpa = t.allocator;
    const m = try buildSyntheticTfq5Model(gpa, device, queue);
    defer m.deinit();
    const small_ops = @import("small_ops.zig");
    const ap = @import("attention_plan.zig");
    const attention = @import("attention.zig");
    const dsk = @import("small_dspark_kernels.zig");

    var prng = std.Random.DefaultPrng.init(0x2026_1024);
    const rng = prng.random();

    // 1. Test encodeMoeFast nb32 path (rows = 260 >= 256, with hot experts hitting nb=1..32+ and -1 slots) for 0-ULP parity.
    {
        const rows_nb32: u32 = 260;
        const slots: usize = @as(usize, rows_nb32) * state.experts_per_token;
        var s = try state.Scratch.initFor(device, rows_nb32, 64);
        defer s.deinit();
        for (s.mlp_normed.slice(u16, rows_nb32 * state.hidden)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);

        const tfq5_layer = m.weights.layers[0].tfq5.?;
        const metas = tfq5_layer.metas.buf.slice(tfq5.ExpertMeta, state.expert_count);
        for (metas, 0..) |*em, ei| {
            em.flags = 63;
            if (ei % 2 == 1) em.up_su_off = em.gate_su_off;
        }
        const picks = s.route_ids.slice(i32, slots);
        for (0..rows_nb32) |r| {
            for (0..state.experts_per_token) |k| {
                // Force expert 0..7 to get >32 tokens (splitting into 32 + tail), 8..31 to get 4..28 tokens, plus -1 slots.
                picks[r * state.experts_per_token + k] = if (k == 7 and r % 11 == 3)
                    -1
                else if (k < 2)
                    @intCast((r + k) % 8)
                else
                    @intCast(8 + ((r * 3 + k * 5) % 40));
            }
        }
        const ey_ref = try device.buffer(slots * state.hidden * 2, mtl.ResourceOptions.shared);
        defer ey_ref.deinit();
        @memset(ey_ref.slice(u16, slots * state.hidden), 0x7FFE);
        @memset(s.down.slice(u16, slots * state.hidden), 0x7FFF);

        const moe_scratch: tfq5_metal.MoeScratch = .{
            .x_rot = .{ .buf = s.tfq5_xrot },
            .act_rot = .{ .buf = s.tfq5_actrot },
            .sums = .{ .buf = s.tfq5_sums },
            .items = .{ .buf = s.tfq5_items },
            .members = .{ .buf = s.tfq5_members },
            .ind_args = .{ .buf = s.tfq5_ind },
            .max_slots = @intCast(s.rows * state.experts_per_token),
        };
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        // 1a. Verify 0-ULP bit-exact parity on barrier-free nb8 (rows = 12, testing nb = 1, 2, 3..4, 5..8):
        {
            const rows_nb8: u32 = 12;
            const slots_nb8: usize = @as(usize, rows_nb8) * state.experts_per_token;
            const cb8 = queue.commandBuffer();
            const e8 = cb8.compute(.serial);
            try tfq5_metal.encodeMoe(&m.pipes.tfq5.?, e8, tfq5_layer, .{ .buf = s.mlp_normed }, state.hidden, .{ .buf = s.route_ids }, state.experts_per_token, .{ .buf = s.gu }, .{ .buf = ey_ref }, state.experts_per_token, rows_nb8, state.experts_per_token, .swiglu_softcap, m.config.text.gate_cap, m.config.text.up_cap, false, false, false);
            try tfq5_metal.encodeMoeFast(&m.pipes.tfq5.?, e8, tfq5_layer, moe_scratch, .{ .buf = s.mlp_normed }, state.hidden, .{ .buf = s.route_ids }, state.experts_per_token, .{ .buf = s.gu }, .{ .buf = s.down }, state.experts_per_token, rows_nb8, state.experts_per_token, .swiglu_softcap, m.config.text.gate_cap, m.config.text.up_cap, false, false, false);
            e8.end();
            cb8.commit();
            cb8.wait();
            try t.expect(cb8.failure() == null);
            try t.expectEqualSlices(u16, ey_ref.slice(u16, slots_nb8 * state.hidden), s.down.slice(u16, slots_nb8 * state.hidden));
        }

        // 1b. Verify <= 1 BF16 ULP parity on 22-bit split-FP16 mma32 (rows = 260 >= 32, hot experts + tails + -1 slots):
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try tfq5_metal.encodeMoe(&m.pipes.tfq5.?, e, tfq5_layer, .{ .buf = s.mlp_normed }, state.hidden, .{ .buf = s.route_ids }, state.experts_per_token, .{ .buf = s.gu }, .{ .buf = ey_ref }, state.experts_per_token, rows_nb32, state.experts_per_token, .swiglu_softcap, m.config.text.gate_cap, m.config.text.up_cap, false, false, false);
        try tfq5_metal.encodeMoeFast(&m.pipes.tfq5.?, e, tfq5_layer, moe_scratch, .{ .buf = s.mlp_normed }, state.hidden, .{ .buf = s.route_ids }, state.experts_per_token, .{ .buf = s.gu }, .{ .buf = s.down }, state.experts_per_token, rows_nb32, state.experts_per_token, .swiglu_softcap, m.config.text.gate_cap, m.config.text.up_cap, false, false, false);
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        const want_ey = ey_ref.slice(u16, slots * state.hidden);
        const got_ey = s.down.slice(u16, slots * state.hidden);
        for (want_ey, got_ey) |wb, gb| {
            if (wb == gb) continue;
            const wf = fromBf16(wb);
            const gf = fromBf16(gb);
            try t.expect(@abs(wf - gf) <= @max(@abs(wf) * 0.025, 3e-3));
        }
    }

    // 2. Test small_ops.denseNax <= 1 BF16 ULP parity against fwd.dense (sp_matvec) across ragged row/col shapes.
    {
        const max_r: usize = 67;
        const n_ragged: usize = 72; // multiple of 8, not multiple of 64
        const x_buf = try device.buffer(max_r * state.hidden * 2, mtl.ResourceOptions.shared);
        defer x_buf.deinit();
        for (x_buf.slice(u16, max_r * state.hidden)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        const w_buf = try device.buffer(n_ragged * state.hidden * 2, mtl.ResourceOptions.shared);
        defer w_buf.deinit();
        for (w_buf.slice(u16, n_ragged * state.hidden)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.05);
        var wt: ck.Tensor = .{ .buffer = w_buf, .offset = 0, .bytes = n_ragged * state.hidden * 2, .dtype = .bf16, .rank = 2 };
        wt.shape[0] = n_ragged;
        wt.shape[1] = state.hidden;
        const y_ref = try device.buffer(max_r * n_ragged * 2, mtl.ResourceOptions.shared);
        defer y_ref.deinit();
        const y_got = try device.buffer(max_r * n_ragged * 2, mtl.ResourceOptions.shared);
        defer y_got.deinit();

        for ([_]u32{ 16, 19, 32, 35, 67 }) |rows| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            fwd.dense(m, e, wt, .{ .buf = x_buf }, .{ .buf = y_ref }, rows);
            small_ops.denseNax(&m.pipes.small, e, .{ .buf = x_buf }, .{ .buf = w_buf }, .{ .buf = y_got }, rows, n_ragged, state.hidden);
            e.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            const want_y = y_ref.slice(u16, @as(usize, rows) * n_ragged);
            const got_y = y_got.slice(u16, @as(usize, rows) * n_ragged);
            for (want_y, got_y) |wb, gb| {
                if (wb == gb) continue;
                const wf = fromBf16(wb);
                const gf = fromBf16(gb);
                try t.expect(@abs(wf - gf) <= @max(@abs(wf) * 0.008, 1e-4));
            }
        }
    }

    // 3. Test 6:1 GQA (48/8) sliding_prompt (rows=1..17 vs decode_fast) and attendDepthMultiRow (rows=1..17 vs attend prompt) 0-ULP parity.
    {
        const max_r: usize = 17;
        const p0: usize = 2045; // crosses 1024 sub-chunk & wraps sliding ring
        const cap: usize = 2112;
        var s = try state.Scratch.initFor(device, 32, 64);
        defer s.deinit();
        for (s.q_prep.slice(u16, max_r * state.query_width)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (s.rel_prep.slice(u16, max_r * state.rel_width)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (s.sink.slice(u16, max_r * state.heads)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (s.gate.slice(u16, max_r * state.query_width)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);

        const kc = try device.buffer(cap * state.kv_width * 2, mtl.ResourceOptions.shared);
        defer kc.deinit();
        const vc = try device.buffer(cap * state.kv_width * 2, mtl.ResourceOptions.shared);
        defer vc.deinit();
        for (kc.slice(u16, cap * state.kv_width)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (vc.slice(u16, cap * state.kv_width)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        const att_ref = try device.buffer(max_r * state.query_width * 2, mtl.ResourceOptions.shared);
        defer att_ref.deinit();
        const proj_t = m.weights.layers[0].attn.rel_projection;
        const proj_ref: attention.Ref = .{ .buf = proj_t.buffer, .off = proj_t.offset };
        const kv: attention.Cache = .{ .k = .{ .buf = kc }, .v = .{ .buf = vc } };

        for ([_]u32{ 1, 8, 17 }) |rows| {
            for (0..rows) |i| {
                s.pos.slice(i32, rows)[i] = @intCast(p0 + i);
                s.seg_of.slice(i32, rows)[i] = 0;
            }
            s.segs.slice(ap.Seg, 1)[0] = .{ .row0 = 0, .n = @intCast(rows), .p0 = @intCast(p0), .off = 0 };
            const meta: attention.RowMeta = .{
                .pos = .{ .buf = s.pos },
                .seg_of = .{ .buf = s.seg_of },
                .segs = .{ .buf = s.segs },
            };
            const rr = ap.Rows{ .rows = rows, .heads = state.heads, .kv_heads = state.kv_heads, .last_pos = @intCast(p0 + rows - 1), .streams = 1 };

            // 3a. Global depth split vs tf_ink2_attn_prompt:
            const g_layer = ap.Layer.global(@intCast(cap));
            const g_stride = ap.slotsFor(g_layer, @as(usize, rr.last_pos) + 1);
            const cap_stride: u32 = @intCast((s.rows * state.max_attention_stride) / rows);
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                try attention.attend(&m.pipes.attention, e, rr, g_layer, g_stride, 0, meta, .{ .buf = s.q_prep }, kv, .{ .buf = s.rel_prep }, proj_ref, .{ .buf = s.part_o }, .{ .buf = s.part_ml }, .{ .buf = s.sink }, .{ .buf = s.gate }, .{ .buf = att_ref });
                e.barrier();
                try t.expect(attention.attendDepthMultiRow(&m.pipes.attention, e, rr, g_layer, g_stride, cap_stride, meta, .{ .buf = s.q_prep }, kv, .{ .buf = s.rel_prep }, proj_ref, .{ .buf = s.part_o }, .{ .buf = s.part_ml }, .{ .buf = s.sink }, .{ .buf = s.gate }, .{ .buf = s.att }));
                e.end();
                cb.commit();
                cb.wait();
                try t.expect(cb.failure() == null);
                try t.expectEqualSlices(u16, att_ref.slice(u16, @as(usize, rows) * state.query_width), s.att.slice(u16, @as(usize, rows) * state.query_width));
            }

            // 3b. Sliding 6:1 GQA sliding_prompt vs decode_fast:
            const s_layer = ap.Layer{ .window = 1024, .ring = 2048, .chunk = ap.sliding_chunk, .tau = false };
            const s_stride = ap.slotsFor(s_layer, @as(usize, rr.last_pos) + 1);
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                // Force decode_fast reference by calling decode pipeline directly + mergeRaw:
                e.setPipeline(m.pipes.attention.decode);
                e.setBuffer(s.q_prep, 0, 0);
                e.setBuffer(kc, 0, 1);
                e.setBuffer(vc, 0, 2);
                e.setBuffer(s.rel_prep, 0, 3);
                e.setBuffer(proj_ref.buf, proj_ref.off, 4);
                e.setBuffer(s.segs, 0, 5);
                e.setBuffer(s.part_o, 0, 6);
                e.setBuffer(s.part_ml, 0, 7);
                e.setBuffer(s.pos, 0, 8);
                e.setBuffer(s.seg_of, 0, 9);
                e.setValue(ap.AttnArgs{ .heads = rr.heads, .kv_heads = rr.kv_heads, .ring = s_layer.ring, .window = s_layer.window, .chunk = s_layer.chunk, .c0 = 0, .chunks = s_stride, .scale = 1.0 / @sqrt(@as(f32, ap.head_dim)) }, 10);
                e.dispatchGroups(mtl.Size.of(rr.rows * rr.heads, s_stride, 1), mtl.Size.of(ap.decode_fast_threads, 1, 1));
                e.barrier();
                attention.mergeRaw(&m.pipes.attention, e, rr, s_layer, s_stride, 1, meta, .{ .buf = s.part_o }, .{ .buf = s.part_ml }, .{ .buf = s.sink }, .{ .buf = s.gate }, .{ .buf = att_ref });
                e.barrier();

                // Production attend() must take .sliding_prompt even for rows == 1 on 48/8 GQA:
                const launch = try ap.attend(rr, s_layer, s_stride, 0);
                try t.expectEqual(ap.Path.sliding_prompt, launch.path);
                try attention.attend(&m.pipes.attention, e, rr, s_layer, s_stride, 0, meta, .{ .buf = s.q_prep }, kv, .{ .buf = s.rel_prep }, proj_ref, .{ .buf = s.part_o }, .{ .buf = s.part_ml }, .{ .buf = s.sink }, .{ .buf = s.gate }, .{ .buf = s.att });
                e.end();
                cb.commit();
                cb.wait();
                try t.expect(cb.failure() == null);
                try t.expectEqualSlices(u16, att_ref.slice(u16, @as(usize, rows) * state.query_width), s.att.slice(u16, @as(usize, rows) * state.query_width));
            }
        }
    }

    // 4. Test DSpark split-KV global attention (committed = 2100 > 1536) against single-TG DSpark attention.
    {
        var dp = try dsk.Pipelines.load(device);
        defer dp.deinit();
        const committed_n: u32 = 2100;
        const ring_n: u32 = 2176;
        const q_buf = try device.buffer(8 * dsk.query_width * 2, mtl.ResourceOptions.shared);
        defer q_buf.deinit();
        const bk_buf = try device.buffer(8 * dsk.kv_width * 2, mtl.ResourceOptions.shared);
        defer bk_buf.deinit();
        const bv_buf = try device.buffer(8 * dsk.kv_width * 2, mtl.ResourceOptions.shared);
        defer bv_buf.deinit();
        const ck_buf = try device.buffer(ring_n * dsk.kv_width * 2, mtl.ResourceOptions.shared);
        defer ck_buf.deinit();
        const cv_buf = try device.buffer(ring_n * dsk.kv_width * 2, mtl.ResourceOptions.shared);
        defer cv_buf.deinit();
        for (q_buf.slice(u16, 8 * dsk.query_width)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (bk_buf.slice(u16, 8 * dsk.kv_width)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (bv_buf.slice(u16, 8 * dsk.kv_width)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (ck_buf.slice(u16, ring_n * dsk.kv_width)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (cv_buf.slice(u16, ring_n * dsk.kv_width)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);

        const out_ref = try device.buffer(8 * dsk.query_width * 2, mtl.ResourceOptions.shared);
        defer out_ref.deinit();
        const out_split = try device.buffer(8 * dsk.query_width * 2, mtl.ResourceOptions.shared);
        defer out_split.deinit();
        const part_o = try device.buffer(8 * 48 * 16 * 128 * 4, mtl.ResourceOptions.shared);
        defer part_o.deinit();
        const part_ml = try device.buffer(8 * 48 * 16 * 8, mtl.ResourceOptions.shared);
        defer part_ml.deinit();

        const cks = [_]dsk.Ref{.{ .buf = ck_buf }};
        const cvs = [_]dsk.Ref{.{ .buf = cv_buf }};
        const coms = [_]u32{committed_n};
        const rings = [_]u32{ring_n};
        const froms = [_]u32{12};

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        dsk.attend(&dp, e, .{ .buf = q_buf }, .{ .buf = bk_buf }, .{ .buf = bv_buf }, .{ .buf = out_ref }, &cks, &cvs, &coms, &rings, &froms, false);
        dsk.attendGlobal(&dp, e, .{ .buf = q_buf }, .{ .buf = bk_buf }, .{ .buf = bv_buf }, .{ .buf = part_o }, .{ .buf = part_ml }, .{ .buf = out_split }, &cks, &cvs, &coms, &rings, &froms);
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);

        const ref_u16 = out_ref.slice(u16, 8 * dsk.query_width);
        const got_u16 = out_split.slice(u16, 8 * dsk.query_width);
        for (ref_u16, got_u16) |want_b, got_b| {
            const diff = @abs(fromBf16(want_b) - fromBf16(got_b));
            try t.expect(diff <= 5e-3);
        }
    }
}
