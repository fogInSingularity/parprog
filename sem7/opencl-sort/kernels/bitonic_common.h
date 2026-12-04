#ifndef BITONIC_COMMON_H
#define BITONIC_COMMON_H

uint pair_start(uint pair, uint stride) {
    const uint offset = pair & (stride - 1);
    return 2 * (pair - offset) + offset;
}

uint2 ordered(uint a, uint b, int ascending) {
    const uint low = min(a, b);
    const uint high = max(a, b);
    return ascending ? (uint2)(low, high) : (uint2)(high, low);
}

#endif
