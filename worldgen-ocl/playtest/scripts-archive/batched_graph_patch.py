import pathlib
base = pathlib.Path('$REPO/worldgen-ocl/crates/worldgen-ocl/src')

# ---- graph.rs ----
p = base / 'graph.rs'
t = p.read_text()
def rep(old, new):
    global t
    assert old in t, f"NOT FOUND:\n{old[:180]}"
    t = t.replace(old, new, 1)

rep("""    /// Number of leaf buffer args (mono only).
    pub mono_nslots: usize,
}""",
"""    /// Number of leaf buffer args (mono only).
    pub mono_nslots: usize,
    /// Batched variant (Phase 14.1): coords from a descriptor buffer,
    /// one launch covers many same-shaped chunks.
    pub batched: bool,
}""")

rep("""fn prepare_with_leaves_mode_mono(
    dump: &GraphDump,
    root: usize,
    leaf_map: &std::collections::BTreeMap<usize, usize>,
    segmented: bool,
    mono: bool,
) -> std::result::Result<PreparedGraph, String> {""",
"""fn prepare_with_leaves_mode_mono(
    dump: &GraphDump,
    root: usize,
    leaf_map: &std::collections::BTreeMap<usize, usize>,
    segmented: bool,
    mono: bool,
) -> std::result::Result<PreparedGraph, String> {
    prepare_with_leaves_mode_batched(dump, root, leaf_map, segmented, mono, false)
}

fn prepare_with_leaves_mode_batched(
    dump: &GraphDump,
    root: usize,
    leaf_map: &std::collections::BTreeMap<usize, usize>,
    segmented: bool,
    mono: bool,
    batched: bool,
) -> std::result::Result<PreparedGraph, String> {""")

# signature selection inside mono branch
rep("""        let geom_args = "uint count, int vol_min_x, int vol_min_y, int vol_min_z, int vol_sx, int vol_sy, int step_x, int step_y, int step_z";""",
"""        let geom_args = if batched {
            "uint count, uint vol_size, __global const int *desc"
        } else {
            "uint count, int vol_min_x, int vol_min_y, int vol_min_z, int vol_sx, int vol_sy, int step_x, int step_y, int step_z"
        };""")

rep("""        format!(
            "#pragma OPENCL FP_CONTRACT OFF\\n{JSEM_SOURCE}\\n{LEAVES_SOURCE}\\n{GRAPH_HELPERS}\\n__kernel void eval_root({signature}) {{\\n    size_t i = get_global_id(0);\\n    if (i >= (size_t)count) {{ return; }}\\n    uint loc_y = (uint)(i % (size_t)vol_sy);\\n    uint loc_x = (uint)((i / (size_t)vol_sy) % (size_t)vol_sx);\\n    uint loc_z = (uint)(i / ((size_t)vol_sy * (size_t)vol_sx));\\n    int raw_x = as_int((uint)vol_min_x + loc_x * (uint)step_x);\\n    int raw_y = as_int((uint)vol_min_y + loc_y * (uint)step_y);\\n    int raw_z = as_int((uint)vol_min_z + loc_z * (uint)step_z);\\n{body}\\n    out[i] = v{root};\\n}}\\n"
        )""",
"""        let header = if batched {
            "    uint chunk = (uint)(i / (size_t)vol_size);\\n    uint local = (uint)(i % (size_t)vol_size);\\n    const __global int *d = desc + chunk * 20u;\\n    uint sy_ = (uint)d[4];\\n    uint loc_y = local % sy_;\\n    uint loc_x = (local / sy_) % (uint)d[3];\\n    uint loc_z = local / (sy_ * (uint)d[3]);\\n    int raw_x = as_int((uint)d[0] + loc_x * (uint)d[6]);\\n    int raw_y = as_int((uint)d[1] + loc_y * (uint)d[7]);\\n    int raw_z = as_int((uint)d[2] + loc_z * (uint)d[8]);\\n"
        } else {
            "    uint loc_y = (uint)(i % (size_t)vol_sy);\\n    uint loc_x = (uint)((i / (size_t)vol_sy) % (size_t)vol_sx);\\n    uint loc_z = (uint)(i / ((size_t)vol_sy * (size_t)vol_sx));\\n    int raw_x = as_int((uint)vol_min_x + loc_x * (uint)step_x);\\n    int raw_y = as_int((uint)vol_min_y + loc_y * (uint)step_y);\\n    int raw_z = as_int((uint)vol_min_z + loc_z * (uint)step_z);\\n"
        };
        format!(
            "#pragma OPENCL FP_CONTRACT OFF\\n{JSEM_SOURCE}\\n{LEAVES_SOURCE}\\n{GRAPH_HELPERS}\\n__kernel void eval_root({signature}) {{\\n    size_t i = get_global_id(0);\\n    if (i >= (size_t)count) {{ return; }}\\n{header}{body}\\n    out[i] = v{root};\\n}}\\n"
        )""")

rep("""    Ok(PreparedGraph {
        source,
        perms,
        mono,
        mono_nslots: leaf_map.len(),
    })""",
"""    Ok(PreparedGraph {
        source,
        perms,
        mono,
        mono_nslots: leaf_map.len(),
        batched,
    })""")

p.write_text(t)
print("graph prepare ok")

# Session fields for batched caches (exec.rs)
p = base / 'exec.rs'
t = p.read_text()
def rep2(old, new):
    global t
    assert old in t, f"NOT FOUND:\n{old[:180]}"
    t = t.replace(old, new, 1)
rep2("""    pub program_mono: std::collections::HashMap<PreparedMonoKey, (usize, String)>,""",
"""    pub program_mono: std::collections::HashMap<PreparedMonoKey, (usize, String)>,
    /// Prepared batched graphs (Phase 14.1) by mono cache key.
    pub prepared_batched:
        std::collections::HashMap<PreparedMonoKey, Arc<crate::graph::PreparedGraph>>,
    /// Batched graph -> (program index, build options).
    pub program_batched: std::collections::HashMap<PreparedMonoKey, (usize, String)>,""")
t = t.replace("            program_mono: std::collections::HashMap::new(),",
              "            program_mono: std::collections::HashMap::new(),\n            prepared_batched: std::collections::HashMap::new(),\n            program_batched: std::collections::HashMap::new(),")
p.write_text(t)
print("exec fields ok")
