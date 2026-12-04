#ifndef BITONIC_COMMON_H
#include "bitonic_common.h"
#endif

__kernel void compare_pairs(__global uint* keys, uint width, uint stride) {
    const uint left = pair_start(get_global_id(0), stride);
    const uint right = left + stride;
    const uint2 pair = ordered(keys[left], keys[right], (left & width) == 0);
    keys[left] = pair.x;
    keys[right] = pair.y;
}

__kernel void compare_quads(__global uint* keys, uint width, uint stride) {
    const uint half_stride = stride / 2;
    const uint id = get_global_id(0);
    const uint offset = id & (half_stride - 1);
    const uint a = 4 * (id - offset) + offset;
    const uint b = a + half_stride;
    const uint c = a + stride;
    const uint d = c + half_stride;
    const int ascending = (a & width) == 0;

    const uint2 ac = ordered(keys[a], keys[c], ascending);
    const uint2 bd = ordered(keys[b], keys[d], ascending);
    const uint2 ab = ordered(ac.x, bd.x, ascending);
    const uint2 cd = ordered(ac.y, bd.y, ascending);
    keys[a] = ab.x;
    keys[b] = ab.y;
    keys[c] = cd.x;
    keys[d] = cd.y;
}

uint4 merge_four(uint4 keys, int ascending) {
    const uint2 low = min(keys.lo, keys.hi);
    const uint2 high = max(keys.lo, keys.hi);
    const uint2 first = ascending ? low : high;
    const uint2 last = ascending ? high : low;
    return (uint4)(ordered(first.x, first.y, ascending), ordered(last.x, last.y, ascending));
}

__kernel void compare_octets(__global uint* keys, uint width, uint stride) {
    const uint step = stride / 4;
    const uint id = get_global_id(0);
    const uint offset = id & (step - 1);
    const uint left = 8 * (id - offset) + offset;
    const uint right = left + stride;
    const int ascending = (left & width) == 0;
    const uint4 a = (uint4)(keys[left], keys[left + step],
                           keys[left + 2 * step], keys[left + 3 * step]);
    const uint4 b = (uint4)(keys[right], keys[right + step],
                           keys[right + 2 * step], keys[right + 3 * step]);
    const uint4 low = min(a, b);
    const uint4 high = max(a, b);
    const uint4 first = merge_four(ascending ? low : high, ascending);
    const uint4 last = merge_four(ascending ? high : low, ascending);
    keys[left] = first.x;
    keys[left + step] = first.y;
    keys[left + 2 * step] = first.z;
    keys[left + 3 * step] = first.w;
    keys[right] = last.x;
    keys[right + step] = last.y;
    keys[right + 2 * step] = last.z;
    keys[right + 3 * step] = last.w;
}
