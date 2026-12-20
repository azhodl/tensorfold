//! Inkling 2 Small (H=4608, E=384, 8 blocks/taps) Metal pipelines and encoders.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_metal");
pub const plan = @import("inkling2_small_ops_plan");

pub const Ref = @import("inkling2_metal_ref").Ref;

pub const Pipelines = struct {
    embed_norm: mtl.Pipeline,
    ar: mtl.Pipeline,
    conv_dynamic: mtl.Pipeline,
    router: mtl.Pipeline,
    logits: mtl.Pipeline,
    attention_partial: mtl.Pipeline,
    capture_tap: mtl.Pipeline,
    logits_r1: mtl.Pipeline,
    logits_r4: mtl.Pipeline,
    logits_r8: mtl.Pipeline,
    logits_r16: mtl.Pipeline,
    logits_r32: mtl.Pipeline,
    route_scores_r1: mtl.Pipeline,
    route_scores_r4: mtl.Pipeline,
    route_scores_r16: mtl.Pipeline,
    route_scores_r32: mtl.Pipeline,
    route_select: mtl.Pipeline,
    conv_dynamic_coalesced: mtl.Pipeline,
    dense_nax: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.small_ops);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const prefix = "#define TF_ENABLE_NAX 1\n";
        const owned = if (device.tensorUnits())
            try std.mem.concat(std.heap.page_allocator, u8, &.{ prefix, text })
        else
            null;
        defer if (owned) |buf| std.heap.page_allocator.free(buf);
        const lib = try mtl.Library.fromSource(device, owned orelse text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const kinds = std.enums.values(plan.Kind);
        const extra_names = [_][:0]const u8{
            "tf_ink2_small_coalesced_logits_r1",
            "tf_ink2_small_coalesced_logits_r4",
            "tf_ink2_small_coalesced_logits_r8",
            "tf_ink2_small_coalesced_logits_r16",
            "tf_ink2_small_coalesced_logits_r32",
            "tf_ink2_small_route_scores_r1",
            "tf_ink2_small_route_scores_r4",
            "tf_ink2_small_route_scores_r16",
            "tf_ink2_small_route_scores_r32",
            "tf_ink2_small_route_select",
            "tf_ink2_small_conv_dynamic_coalesced",
            "tf_ink2_small_dense_nax",
        };
        const extra_threads = [_]u32{ 32, 128, 256, 256, 256, 32, 128, 256, 256, 256, 256, 256 };
        var pipes: [kinds.len + extra_names.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        for (kinds, 0..) |k, i| {
            pipes[i] = try mtl.Pipeline.init(device, lib, k.symbol(), false);
            made += 1;
            if (pipes[i].maxThreads() < k.threads()) return error.SmallOpsThreads;
        }
        for (extra_names, extra_threads, 0..) |name, req, i| {
            const idx = kinds.len + i;
            pipes[idx] = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            if (pipes[idx].maxThreads() < req) return error.SmallOpsThreads;
        }
        return .{
            .embed_norm = pipes[0],
            .ar = pipes[1],
            .conv_dynamic = pipes[2],
            .router = pipes[3],
            .logits = pipes[4],
            .attention_partial = pipes[5],
            .capture_tap = pipes[6],
            .logits_r1 = pipes[7],
            .logits_r4 = pipes[8],
            .logits_r8 = pipes[9],
            .logits_r16 = pipes[10],
            .logits_r32 = pipes[11],
            .route_scores_r1 = pipes[12],
            .route_scores_r4 = pipes[13],
            .route_scores_r16 = pipes[14],
            .route_scores_r32 = pipes[15],
            .route_select = pipes[16],
            .conv_dynamic_coalesced = pipes[17],
            .dense_nax = pipes[18],
        };
    }

    pub fn deinit(p: *Pipelines) void {
        inline for (@typeInfo(Pipelines).@"struct".field_names) |name| @field(p, name).deinit();
    }
};

const EmbedArgs = extern struct { rows: u32 };
pub fn embedNorm(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, table: Ref, weight: Ref, out: Ref, rows: u32) void {
    std.debug.assert(rows > 0);
    e.setPipeline(p.embed_norm);
    inline for (.{ ids, table, weight, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(EmbedArgs{ .rows = rows }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

const ARArgs = extern struct { sources: u32, queries: u32, rows: u32, blocks_stride: u32, partial_stride: u32, out_stride: u32 };
pub const ARRows = struct { rows: u32 = 1, blocks_stride: u32 = 0, partial_stride: u32 = 0, out_stride: u32 = 0 };
pub fn ar(p: *const Pipelines, e: mtl.ComputeEncoder, blocks: Ref, partial: Ref, queries: Ref, out: Ref, sources_: u32, queries_: u32, batch: ARRows) void {
    std.debug.assert(sources_ > 0 and sources_ <= plan.max_sources and queries_ > 0 and queries_ <= 3 and batch.rows > 0);
    e.setPipeline(p.ar);
    inline for (.{ blocks, partial, queries, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ARArgs{
        .sources = sources_,
        .queries = queries_,
        .rows = batch.rows,
        .blocks_stride = batch.blocks_stride,
        .partial_stride = batch.partial_stride,
        .out_stride = batch.out_stride,
    }, 4);
    e.dispatchGroups(mtl.Size.of(queries_, batch.rows, 1), mtl.Size.of(256, 1, 1));
}

const ConvArgs = extern struct { rows: u32, channels: u32 };
pub fn convDynamic(p: *const Pipelines, e: mtl.ComputeEncoder, taps: Ref, input: Ref, static_w: Ref, projection: Ref, out: Ref, rows: u32, channels: u32) void {
    std.debug.assert(rows > 0 and channels > 0 and channels % 128 == 0);
    e.setPipeline(p.conv_dynamic);
    inline for (.{ taps, input, static_w, projection, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ConvArgs{ .rows = rows, .channels = channels }, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

const RouteArgs = extern struct { rows: u32 };
pub fn router(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, weight: Ref, bias: Ref, ids: Ref, weights: Ref, rows: u32) void {
    std.debug.assert(rows > 0);
    e.setPipeline(p.router);
    inline for (.{ x, weight, bias, ids, weights }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(RouteArgs{ .rows = rows }, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

const LogitArgs = extern struct { rows: u32, vocab: u32 };
pub fn logits(p: *const Pipelines, e: mtl.ComputeEncoder, h: Ref, unembed: Ref, out: Ref, rows: u32, vocab: u32) void {
    std.debug.assert(rows > 0 and vocab > 0);
    e.setPipeline(p.logits);
    inline for (.{ h, unembed, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(LogitArgs{ .rows = rows, .vocab = vocab }, 3);
    e.dispatchThreads(mtl.Size.of(vocab, rows, 1), mtl.Size.of(32, 1, 1));
}

const RuntimeArgs = extern struct { count: u32, boundary: u32 };
pub fn attentionPartial(p: *const Pipelines, e: mtl.ComputeEncoder, prev: Ref, x: Ref, blocks: Ref, out: Ref, rows: usize, boundary: usize) void {
    const count: u32 = @intCast(rows * plan.hidden);
    e.setPipeline(p.attention_partial);
    inline for (.{ prev, x, blocks, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(RuntimeArgs{ .count = count, .boundary = @intCast(boundary) }, 4);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn captureTap(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, out: Ref, rows: usize, channel: usize) void {
    std.debug.assert(channel < plan.tap_channels);
    const count: u32 = @intCast(rows * plan.hidden);
    e.setPipeline(p.capture_tap);
    inline for (.{ x, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(RuntimeArgs{ .count = count, .boundary = @intCast(channel) }, 2);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn convDynamicCoalesced(p: *const Pipelines, e: mtl.ComputeEncoder, taps: Ref, input: Ref, static_w: Ref, projection: Ref, out: Ref, rows: u32, channels: u32) void {
    std.debug.assert(rows > 0 and channels > 0 and channels % 128 == 0);
    e.setPipeline(p.conv_dynamic_coalesced);
    inline for (.{ taps, input, static_w, projection, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ConvArgs{ .rows = rows, .channels = channels }, 5);
    e.dispatchGroups(mtl.Size.of((rows + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
}

const CoalescedSpec = struct { pipe: mtl.Pipeline, tile_r: u32, threads: u32 };

pub fn routerCoalesced(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, weight: Ref, bias: Ref, scores: Ref, ids: Ref, weights: Ref, rows: u32) void {
    std.debug.assert(rows > 0);
    const spec: CoalescedSpec = if (rows == 1)
        .{ .pipe = p.route_scores_r1, .tile_r = 1, .threads = 32 }
    else if (rows <= 4)
        .{ .pipe = p.route_scores_r4, .tile_r = 4, .threads = 128 }
    else if (rows <= 16)
        .{ .pipe = p.route_scores_r16, .tile_r = 16, .threads = 256 }
    else
        .{ .pipe = p.route_scores_r32, .tile_r = 32, .threads = 256 };
    e.setPipeline(spec.pipe);
    inline for (.{ x, weight, scores }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(RouteArgs{ .rows = rows }, 3);
    e.dispatchGroups(mtl.Size.of(plan.expert_count / 32, (rows + spec.tile_r - 1) / spec.tile_r, 1), mtl.Size.of(spec.threads, 1, 1));
    e.barrier();
    e.setPipeline(p.route_select);
    inline for (.{ scores, bias, ids, weights }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(RouteArgs{ .rows = rows }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn logitsCoalesced(p: *const Pipelines, e: mtl.ComputeEncoder, h: Ref, unembed: Ref, out: Ref, rows: u32, vocab: u32) void {
    std.debug.assert(rows > 0 and vocab > 0);
    const spec: CoalescedSpec = if (rows == 1)
        .{ .pipe = p.logits_r1, .tile_r = 1, .threads = 32 }
    else if (rows <= 4)
        .{ .pipe = p.logits_r4, .tile_r = 4, .threads = 128 }
    else if (rows <= 8)
        .{ .pipe = p.logits_r8, .tile_r = 8, .threads = 256 }
    else if (rows <= 16)
        .{ .pipe = p.logits_r16, .tile_r = 16, .threads = 256 }
    else
        .{ .pipe = p.logits_r32, .tile_r = 32, .threads = 256 };
    e.setPipeline(spec.pipe);
    inline for (.{ h, unembed, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(LogitArgs{ .rows = rows, .vocab = vocab }, 3);
    e.dispatchGroups(mtl.Size.of((vocab + 31) / 32, (rows + spec.tile_r - 1) / spec.tile_r, 1), mtl.Size.of(spec.threads, 1, 1));
}

const DenseTiledArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };
pub fn denseNax(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, out: Ref, rows: u32, n: u32, k: u32) void {
    std.debug.assert(rows > 0 and n > 0 and n % 8 == 0 and k > 0 and k % 256 == 0);
    e.setPipeline(p.dense_nax);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setValue(DenseTiledArgs{ .rows = rows, .n = n, .k = k, .ldy = n }, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.dispatchGroups(mtl.Size.of((rows + 63) / 64, (n + 63) / 64, 1), mtl.Size.of(256, 1, 1));
}
