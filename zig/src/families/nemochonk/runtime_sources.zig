//! Runtime Metal shader compilation fallback for NemoChonk when no precompiled `.metallib` is embedded.
const std = @import("std");
const mtl = @import("metal");
const srcs = @import("nemochonk_sources");

fn appendStripped(a: std.mem.Allocator, out: *std.ArrayList(u8), raw: []const u8) !void {
    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (std.mem.eql(u8, trimmed, "#pragma once")) continue;
        if (std.mem.startsWith(u8, trimmed, "#include \"")) continue;
        try out.appendSlice(a, line);
        try out.append(a, '\n');
    }
}

pub fn loadLibrary(gpa: std.mem.Allocator, device: mtl.Device, metallib_bytes: []const u8) !mtl.Library {
    if (metallib_bytes.len > 0) return mtl.Library.fromBytes(device, metallib_bytes);

    var hdr_buf: std.ArrayList(u8) = .empty;
    defer hdr_buf.deinit(gpa);
    for (srcs.headers) |hdr| {
        try appendStripped(gpa, &hdr_buf, hdr);
        try hdr_buf.append(gpa, '\n');
    }

    var units: [srcs.kernels.len][]u8 = undefined;
    var built: usize = 0;
    defer for (units[0..built]) |u| gpa.free(u);

    var slices: [srcs.kernels.len][]const u8 = undefined;
    for (srcs.kernels, 0..) |ksrc, i| {
        var ubuf: std.ArrayList(u8) = .empty;
        errdefer ubuf.deinit(gpa);
        try ubuf.ensureTotalCapacity(gpa, hdr_buf.items.len + ksrc.len + 4);
        try ubuf.appendSlice(gpa, hdr_buf.items);
        try appendStripped(gpa, &ubuf, ksrc);
        units[i] = try ubuf.toOwnedSlice(gpa);
        slices[i] = units[i];
        built += 1;
    }

    return mtl.Library.fromSources(device, &slices, mtl.CompileOptions.mlx());
}

test "nemochonk runtime_sources compiles all Metal units including Pixtral vision and DFlash2" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const lib = try loadLibrary(std.testing.allocator, device, "");
    defer lib.deinit();
    var k = try @import("kernels.zig").Kernels.init(device, lib);
    defer k.deinit();
    var df2 = try @import("dflash2_kernels.zig").Pipelines.load(device, lib);
    defer df2.deinit();
}
