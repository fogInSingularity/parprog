#ifndef BITONIC_COMMON_H
#include "bitonic_common.h"
#endif

void tile_step(__local uint* tile, uint size, uint base, uint width, uint stride) {
    const uint lanes = get_local_size(0);
    for (uint id = get_local_id(0); id < size / 2; id += lanes) {
        const uint left = pair_start(id, stride);
        const uint right = left + stride;
        const uint2 pair = ordered(tile[left], tile[right], ((base + left) & width) == 0);
        tile[left] = pair.x;
        tile[right] = pair.y;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

__kernel void bitonic_tiles(__global uint* keys, uint merge_width, __local uint* tile, uint size) {
    const uint id = get_local_id(0);
    const uint lanes = get_local_size(0);
    const uint base = (uint)get_group_id(0) * size;
    for (uint i = id; i < size; i += lanes) {
        tile[i] = keys[base + i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (merge_width == 0) {
        for (uint width = 2; width <= size; width *= 2) {
            for (uint stride = width / 2; stride > 0; stride /= 2) {
                tile_step(tile, size, base, width, stride);
            }
        }
    } else {
        for (uint stride = size / 2; stride > 0; stride /= 2) {
            tile_step(tile, size, base, merge_width, stride);
        }
    }

    for (uint i = id; i < size; i += lanes) {
        keys[base + i] = tile[i];
    }
}
