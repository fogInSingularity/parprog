#ifndef GROUP_COLUMNS
#define GROUP_COLUMNS 8
#define GROUP_ROWS 8
#define VECTOR_WIDTH 4
#define ROWS_PER_ITEM 8
#define VECTORS_PER_ITEM 1
#define TILE_DEPTH 16
#endif

#define TILE_ROWS (GROUP_ROWS * ROWS_PER_ITEM)
#define TILE_COLUMNS (GROUP_COLUMNS * VECTORS_PER_ITEM * VECTOR_WIDTH)
#define GROUP_SIZE (GROUP_ROWS * GROUP_COLUMNS)

#ifdef TRANSPOSE_A
#define A_TILE(row, k) tile_a[k][row]
#else
#define A_TILE(row, k) tile_a[row][k]
#endif

__attribute__((reqd_work_group_size(GROUP_COLUMNS, GROUP_ROWS, 1)))
__kernel void multiply(__global const float* restrict a,
                       __global const float* restrict b,
                       __global float* restrict c,
                       uint n) {
#ifdef TRANSPOSE_A
    __local float tile_a[TILE_DEPTH][TILE_ROWS + 1];
#else
    __local float tile_a[TILE_ROWS][TILE_DEPTH + 1];
#endif
    __local float tile_b[TILE_DEPTH][TILE_COLUMNS];

    const uint x = get_local_id(0);
    const uint y = get_local_id(1);
    const uint lane = y * GROUP_COLUMNS + x;
    const uint tile_col = get_group_id(0) * TILE_COLUMNS;
    const uint tile_row = get_group_id(1) * TILE_ROWS;
    const uint local_col = x * VECTORS_PER_ITEM * VECTOR_WIDTH;
    const uint local_row = y * ROWS_PER_ITEM;
    float4 sums[ROWS_PER_ITEM][VECTORS_PER_ITEM] = {0};

    for (uint base = 0; base < n; base += TILE_DEPTH) {
        if (tile_row + TILE_ROWS <= n && base + TILE_DEPTH <= n) {
            #pragma unroll
            for (uint i = lane; i < TILE_ROWS * TILE_DEPTH / VECTOR_WIDTH; i += GROUP_SIZE) {
                const uint row = i / (TILE_DEPTH / VECTOR_WIDTH);
                const uint k = i % (TILE_DEPTH / VECTOR_WIDTH) * VECTOR_WIDTH;
                const float4 value = vload4(0, a + (tile_row + row) * n + base + k);
#ifdef TRANSPOSE_A
                A_TILE(row, k) = value.x;
                A_TILE(row, k + 1) = value.y;
                A_TILE(row, k + 2) = value.z;
                A_TILE(row, k + 3) = value.w;
#else
                vstore4(value, 0, &A_TILE(row, k));
#endif
            }
        } else {
            for (uint i = lane; i < TILE_ROWS * TILE_DEPTH; i += GROUP_SIZE) {
                const uint row = i / TILE_DEPTH;
                const uint k = i % TILE_DEPTH;
                const uint global_row = tile_row + row;
                A_TILE(row, k) = global_row < n && base + k < n ? a[global_row * n + base + k] : 0.0f;
            }
        }

        if (tile_col + TILE_COLUMNS <= n && base + TILE_DEPTH <= n) {
            #pragma unroll
            for (uint i = lane; i < TILE_DEPTH * TILE_COLUMNS / VECTOR_WIDTH; i += GROUP_SIZE) {
                const uint k = i / (TILE_COLUMNS / VECTOR_WIDTH);
                const uint col = i % (TILE_COLUMNS / VECTOR_WIDTH) * VECTOR_WIDTH;
                const float4 value = vload4(0, b + (base + k) * n + tile_col + col);
                vstore4(value, 0, &tile_b[k][col]);
            }
        } else {
            for (uint i = lane; i < TILE_DEPTH * TILE_COLUMNS; i += GROUP_SIZE) {
                const uint k = i / TILE_COLUMNS;
                const uint col = i % TILE_COLUMNS;
                const uint global_col = tile_col + col;
                tile_b[k][col] = base + k < n && global_col < n ? b[(base + k) * n + global_col] : 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll 4
        for (uint k = 0; k < TILE_DEPTH; ++k) {
            float4 values[VECTORS_PER_ITEM];
            #pragma unroll
            for (uint j = 0; j < VECTORS_PER_ITEM; ++j) {
                values[j] = vload4(0, &tile_b[k][local_col + j * VECTOR_WIDTH]);
            }
            #pragma unroll
            for (uint r = 0; r < ROWS_PER_ITEM; ++r) {
                const float4 value = (float4)(A_TILE(local_row + r, k));
                #pragma unroll
                for (uint j = 0; j < VECTORS_PER_ITEM; ++j) {
                    sums[r][j] = fma(value, values[j], sums[r][j]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (uint r = 0; r < ROWS_PER_ITEM; ++r) {
        const uint row = tile_row + local_row + r;
        if (row >= n) {
            break;
        }
        #pragma unroll
        for (uint j = 0; j < VECTORS_PER_ITEM; ++j) {
            const uint col = tile_col + local_col + j * VECTOR_WIDTH;
            if (col + VECTOR_WIDTH <= n) {
                vstore4(sums[r][j], 0, c + row * n + col);
            } else {
                for (uint k = 0; k < VECTOR_WIDTH && col + k < n; ++k) {
                    c[row * n + col + k] = sums[r][j][k];
                }
            }
        }
    }
}
