# Dev tools (oracle dumps + shadow check)

Built against horizon `wip/gpu-density-exact-tier` (see HORIZON_COMMIT.txt).
Files are copied into a horizon checkout as examples to regenerate data:

  cp dev-tools/opencl_leaf_dump.rs  crates/horizon-world/examples/
  cp dev-tools/opencl_graph_dump.rs crates/horizon-world/examples/
  cp dev-tools/opencl_shadow_check.rs crates/horizon-world/examples/

Regenerate (from the horizon checkout root, bundle = .local/horizon-client/26.3/worldgen):
  cargo run --release -q -p horizon-world --example opencl_leaf_dump -- <bundle> <out>/leaf-dump.txt 1048576
  cargo run --release -q -p horizon-world --example opencl_graph_dump -- <bundle> <out>/graph-dump-seed0.txt 0
  cargo run --release -q -p horizon-world --example opencl_graph_dump -- <bundle> <out>/graph-dump-seeds50.txt $(seq 0 49)
  cargo run --release -q -p horizon-world --example opencl_shadow_check -- <resources> <seed>
