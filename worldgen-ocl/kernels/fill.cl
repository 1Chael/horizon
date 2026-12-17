/* Tier 1b device fill kernel (Phase 11.4): mirrors production
 * InterpolatedSampler bulk fill (density/interpolation.rs fill_cell)
 * per output point, including the repeated-addition Y accumulation.
 *
 * Lattice buffer layout: flat Y-innermost over the coarse volume.
 * Output layout: flat Y-innermost over the block volume.
 */

static float js_fill_lerp(float alpha, float first, float second) {
    return first + alpha * (second - first);
}

static int js_div_euclid_i(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r ^ b) < 0)) {
        q -= 1;
    }
    return q;
}

__kernel void fill_interpolated(__global const float *lattice,
                                __global float *out,
                                int vol_min_x, int vol_min_y, int vol_min_z,
                                int vol_sx, int vol_sy, int vol_sz,
                                int coarse_min_x, int coarse_min_y, int coarse_min_z,
                                int coarse_sx, int coarse_sy, int coarse_sz,
                                int cell_x, int cell_y, int cell_z,
                                float inv_x, float inv_y, float inv_z, int count) {
    size_t idx = get_global_id(0);
    if (idx >= (size_t)count) {
        return;
    }
    int y = (int)(idx % (size_t)vol_sy);
    int x = (int)((idx / (size_t)vol_sy) % (size_t)vol_sx);
    int z = (int)(idx / ((size_t)vol_sy * (size_t)vol_sx));
    int wx = vol_min_x + x;
    int wy = vol_min_y + y;
    int wz = vol_min_z + z;
    int cell[3];
    int loc[3];
    int mins[3];
    int cells[3];
    mins[0] = coarse_min_x;
    mins[1] = coarse_min_y;
    mins[2] = coarse_min_z;
    cells[0] = cell_x;
    cells[1] = cell_y;
    cells[2] = cell_z;
    int coord[3];
    coord[0] = wx;
    coord[1] = wy;
    coord[2] = wz;
    int coarse_sizes[3];
    coarse_sizes[0] = coarse_sx;
    coarse_sizes[1] = coarse_sy;
    coarse_sizes[2] = coarse_sz;
    float corners[8];
    for (int c = 0; c < 8; c++) {
        int pos[3];
        for (int a = 0; a < 3; a++) {
            int cell_a = js_div_euclid_i(coord[a] - mins[a], cells[a]);
            int p = cell_a + ((c >> a) & 1);
            int max_i = coarse_sizes[a] - 1;
            pos[a] = p < max_i ? p : max_i;
        }
        size_t li = (size_t)(pos[1] + (pos[0] + pos[2] * coarse_sx) * coarse_sy);
        corners[c] = lattice[li];
    }
    for (int a = 0; a < 3; a++) {
        int cell_a = js_div_euclid_i(coord[a] - mins[a], cells[a]);
        cell[a] = cell_a;
        loc[a] = coord[a] - (mins[a] + cell_a * cells[a]);
    }
    float alpha_z = (float)loc[2] * inv_z;
    float z00 = js_fill_lerp(alpha_z, corners[0], corners[4]);
    float z01 = js_fill_lerp(alpha_z, corners[2], corners[6]);
    float z10 = js_fill_lerp(alpha_z, corners[1], corners[5]);
    float z11 = js_fill_lerp(alpha_z, corners[3], corners[7]);
    float alpha_x = (float)loc[0] * inv_x;
    float low = js_fill_lerp(alpha_x, z00, z10);
    float high = js_fill_lerp(alpha_x, z01, z11);
    float increment = (high - low) * inv_y;
    int start_y = vol_min_y - (mins[1] + cell[1] * cells[1]);
    if (start_y < 0) {
        start_y = 0;
    }
    float value = low + increment * (float)start_y;
    for (int k = start_y; k < loc[1]; k++) {
        value += increment;
    }
    out[idx] = value;
}
