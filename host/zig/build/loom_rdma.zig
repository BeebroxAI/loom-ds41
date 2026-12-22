const std = @import("std");

// Pin the same release for the HIP and CUDA host adapters, including out-of-tree builds.
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    const home = b.graph.environ_map.get("HOME") orelse @panic("HOME required for loom-rdma");
    const path = b.pathJoin(&.{ home, "loom/loom-rdma/1.0.0/rdma_core.zig" });
    return b.createModule(.{ .root_source_file = .{ .cwd_relative = path }, .target = target, .optimize = optimize, .link_libc = true });
}
