//! NemoChonk (Mistral 5 Nano) Metal module & metallib construction.
const std = @import("std");
const lists = @import("metal_source_lists.zig");

pub fn metallib(b: *std.Build, flags: []const []const u8) std.Build.LazyPath {
    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib", "-o" });
    const out = link.addOutputFileArg("nemochonk.metallib");
    for (lists.nemochonk_kernels) |name| {
        const cc = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal" });
        cc.addArgs(flags);
        cc.addPrefixedDirectoryArg("-I", b.path(lists.nemochonk_dir));
        for (lists.nemochonk_headers) |hdr| cc.addFileInput(b.path(b.fmt("{s}/{s}", .{ lists.nemochonk_dir, hdr })));
        cc.addArg("-c");
        cc.addFileArg(b.path(b.fmt("{s}/{s}", .{ lists.nemochonk_dir, name })));
        cc.addArg("-o");
        link.addFileArg(cc.addOutputFileArg(b.fmt("nc_{s}.air", .{std.fs.path.stem(name)})));
    }
    return out;
}

fn sourcesModule(b: *std.Build) *std.Build.Module {
    const wf = b.addWriteFiles();
    var code: std.ArrayList(u8) = .empty;
    code.appendSlice(b.allocator, "pub const headers = [_][]const u8{\n") catch @panic("OOM");
    for (lists.nemochonk_headers) |hdr| {
        _ = wf.addCopyFile(b.path(b.fmt("{s}/{s}", .{ lists.nemochonk_dir, hdr })), hdr);
        code.appendSlice(b.allocator, b.fmt("    @embedFile(\"{s}\"),\n", .{hdr})) catch @panic("OOM");
    }
    code.appendSlice(b.allocator, "};\npub const kernels = [_][]const u8{\n") catch @panic("OOM");
    for (lists.nemochonk_kernels) |name| {
        _ = wf.addCopyFile(b.path(b.fmt("{s}/{s}", .{ lists.nemochonk_dir, name })), name);
        code.appendSlice(b.allocator, b.fmt("    @embedFile(\"{s}\"),\n", .{name})) catch @panic("OOM");
    }
    code.appendSlice(b.allocator, "};\n") catch @panic("OOM");
    return b.createModule(.{ .root_source_file = wf.add("nemochonk_sources.zig", code.items) });
}

pub fn module(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
    engine: *std.Build.Module,
    lanes: *std.Build.Module,
) *std.Build.Module {
    const nc = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemochonk/nemochonk.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "nemochonk_sources", .module = sourcesModule(b) },
            .{ .name = "core_bridge", .module = b.createModule(.{
                .root_source_file = b.path("zig/src/families/nemochonk/core_bridge.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "core", .module = engine }},
            }) },
        },
    });
    nc.addImport("lanes", lanes);
    return nc;
}
