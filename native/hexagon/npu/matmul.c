// Runs on the Hexagon NPU: multiplies byte inputs with 4-bit or 8-bit weights. matmul_format.h has the exact arithmetic.
//
// The matrix unit only reads on-chip memory (VTCM). So inputs are copied there once, and the weights of 64 outputs at a time are
// unpacked there, multiplied with all rows, and overwritten by the next ones.
#include "../matmul_format.h"
#include "hmx.h"
#include "npu_os.h"
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

enum { VTCM_BYTES = 8 << 20, GROUP_ROWS = 64, INPUT_TILE = GROUP_ROWS * BE_NPU_TILE, WEIGHT_TILE = BE_NPU_TILE * BE_NPU_TILE };
enum { OUT_TILE = 2 * INPUT_TILE }; // high bytes of 64 rows x 32 outputs, then the low bytes

static unsigned resource;
static uint8_t *vtcm;

typedef struct {
    void *data;
    uint32_t bytes;
} Argument;

// One strip's codes to 8-bit weights. `step` is the distance between groups: 2 when two strips alternate.
static void unpack_strip(const uint8_t *strip, const BeNpuMatmul *m, uint8_t *out, uint32_t step) {
    const uint32_t tiles = m->columns / BE_NPU_TILE;
    const HVX_Vector *multipliers = (const HVX_Vector *)(strip + be_npu_blocks(m->columns) * BE_NPU_BLOCK_HEADER);
    const HVX_Vector *codes = multipliers + (tiles + 3) / 4;
    const HVX_Vector high_half = Q6_Vb_vsplat_R(0xF0), low_byte = Q6_V_vsplat_R(255);
    for (uint32_t t = 0; t < tiles; t++) {
        HVX_Vector *w = (HVX_Vector *)(out + t * step * WEIGHT_TILE);
        HVX_Vector by = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(multipliers[t / 4], 8 * (t % 4)), low_byte);
        by = Q6_V_vor_VV(by, Q6_Vw_vasl_VwR(by, 16));
        by = Q6_V_vor_VV(by, Q6_Vh_vasl_VhR(by, 8)); // the output's multiplier in all four of its bytes
        for (uint32_t i = 0; i < 8; i++) {
            HVX_Vector code;
            if (m->bits == 8) code = *codes++;
            else if (i % 2 == 0) code = Q6_V_vand_VV(Q6_Vh_vasl_VhR(*codes, 4), high_half);
            else code = Q6_V_vand_VV(*codes++, high_half);
            const HVX_VectorPair product = Q6_Wh_vmpy_VbVb(code, by);
            w[i] = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(product), Q6_V_lo_W(product), 7);
        }
    }
}

// Joins high and low bytes and copies the rows out. The high bytes have 128 added, so that they fit in an unsigned byte.
static void copy_out(const uint8_t *tile, uint32_t rows, int16_t *y, uint32_t outputs) {
    HVX_VectorPair joined;
    for (uint32_t r = 0; r < rows; r += 4) {
        const HVX_Vector high = *(const HVX_Vector *)(tile + r * BE_NPU_TILE), low = *(const HVX_Vector *)(tile + INPUT_TILE + r * BE_NPU_TILE);
        joined = Q6_W_vshuff_VVR(Q6_V_vxor_VV(high, Q6_Vb_vsplat_R(0x80)), low, -1);
        for (uint32_t i = 0; i < 4 && r + i < rows; i++)
            memcpy(y + (size_t)(r + i) * outputs, (const int16_t *)&joined + i * BE_NPU_TILE, BE_NPU_TILE * sizeof(int16_t));
    }
}

static void multiply_rows(const BeNpuMatmul *m, const uint8_t *weights, const uint8_t *x, int16_t *y, uint32_t row0, uint32_t rows) {
    const uint32_t tiles = m->columns / BE_NPU_TILE, blocks = be_npu_blocks(m->columns), strips = m->outputs / BE_NPU_TILE;
    const uint32_t strip_bytes = be_npu_strip_bytes(m->columns, m->bits), groups = (rows + GROUP_ROWS - 1) / GROUP_ROWS;
    uint8_t *biases = vtcm, *out = biases + 2 * blocks * BE_NPU_BLOCK_HEADER;
    out = (uint8_t *)(((uintptr_t)out + OUT_TILE - 1) & ~(uintptr_t)(OUT_TILE - 1));
    uint8_t *unpacked = out + 2 * OUT_TILE, *inputs = unpacked + 2 * tiles * WEIGHT_TILE;

    for (uint32_t r = 0; r < rows; r++)
        for (uint32_t t = 0; t < tiles; t++)
            memcpy(inputs + (r / GROUP_ROWS * tiles + t) * INPUT_TILE + r % GROUP_ROWS * BE_NPU_TILE,
                   x + (size_t)(row0 + r) * m->columns + t * BE_NPU_TILE, BE_NPU_TILE);

    for (uint32_t s = 0; s < strips;) {
        const uint32_t together = s + 1 < strips ? 2 : 1;
        for (uint32_t i = 0; i < together; i++) {
            const uint8_t *strip = weights + (size_t)(s + i) * strip_bytes;
            unpack_strip(strip, m, unpacked + i * WEIGHT_TILE, together);
            memcpy(biases + i * blocks * BE_NPU_BLOCK_HEADER, strip, blocks * BE_NPU_BLOCK_HEADER);
        }
        for (uint32_t b = 0; b < blocks; b++) {
            const uint32_t first = b * BE_NPU_BLOCK_TILES, left = tiles - first, n = left < BE_NPU_BLOCK_TILES ? left : BE_NPU_BLOCK_TILES;
            const uint8_t *w = unpacked + first * together * WEIGHT_TILE;
            for (uint32_t g = 0; g < groups; g++) {
                const uint8_t *in = inputs + (g * tiles + first) * INPUT_TILE;
                const uint32_t group_row = g * GROUP_ROWS, count = rows - group_row < GROUP_ROWS ? rows - group_row : GROUP_ROWS;
                if (together == 2) hmx_multiply_pair(in, n * INPUT_TILE - 1, w, n * 2 * WEIGHT_TILE - 1);
                else hmx_multiply(in, n * INPUT_TILE - 1, w, n * WEIGHT_TILE - 1);
                for (uint32_t i = 0; i < together; i++) {
                    const uint8_t *bias = biases + (i * blocks + b) * BE_NPU_BLOCK_HEADER;
                    hmx_store_bytes(bias, 1, out + i * OUT_TILE);
                    hmx_store_bytes(bias + BE_NPU_BLOCK_HEADER / 2, 2, out + i * OUT_TILE + INPUT_TILE);
                }
                (void)*(volatile uint8_t *)(out + together * OUT_TILE - 1); // waits for the matrix unit
                for (uint32_t i = 0; i < together; i++)
                    copy_out(out + i * OUT_TILE, count, y + ((size_t)b * m->rows + row0 + group_row) * m->outputs + (s + i) * BE_NPU_TILE, m->outputs);
            }
        }
        s += together;
    }
}

static int matmul(const Argument *a) {
    if (a[0].bytes != sizeof(BeNpuMatmul)) return BE_NPU_BAD_CALL;
    const BeNpuMatmul m = *(const BeNpuMatmul *)a[0].data;
    if (!m.rows || !m.columns || !m.outputs || m.columns % BE_NPU_TILE || m.outputs % BE_NPU_TILE || m.columns > BE_NPU_MAX_COLUMNS || (m.bits != 4 && m.bits != 8))
        return BE_NPU_BAD_SHAPE;
    const uint64_t weight_bytes = (uint64_t)(m.outputs / BE_NPU_TILE) * be_npu_strip_bytes(m.columns, m.bits);
    const uint64_t out_values = (uint64_t)be_npu_blocks(m.columns) * m.rows * m.outputs;
    if (a[1].bytes != weight_bytes || a[2].bytes != (uint64_t)m.rows * m.columns || a[3].bytes != out_values * sizeof(int16_t)) return BE_NPU_BAD_SHAPE;
    if (!vtcm) return BE_NPU_NOT_STARTED;
    if (compute_resource_hmx_lock(resource)) return BE_NPU_BUSY;
    // Half of the on-chip memory is plenty for everything but the inputs, which take the other half.
    const uint32_t most = VTCM_BYTES / 2 / (m.columns * GROUP_ROWS) * GROUP_ROWS;
    for (uint32_t row = 0; row < m.rows; row += most)
        multiply_rows(&m, a[1].data, a[2].data, a[3].data, row, m.rows - row < most ? m.rows - row : most);
    compute_resource_hmx_unlock(resource);
    return BE_NPU_OK;
}

static int start(void) {
    if (vtcm) return BE_NPU_OK;
    if (npu_full_speed(&resource)) return BE_NPU_NO_POWER;
    void *memory = 0;
    resource = npu_reserve(VTCM_BYTES, &memory);
    vtcm = resource ? memory : 0;
    return vtcm ? BE_NPU_OK : BE_NPU_BUSY;
}

// FastRPC calls this for everything. `call` holds the call's number and how many inputs and outputs follow.
__attribute__((visibility("default"))) int be_npu_invoke(uint64_t handle, uint32_t call, Argument *a) {
    (void)handle;
    const uint32_t number = call >> 24 & 31, inputs = call >> 16 & 255, outputs = call >> 8 & 255;
    if (number == 0) { // open: hand back any handle that isn't 0
        if (outputs) *(uint64_t *)a[inputs].data = 1;
        else *(uint64_t *)&a[inputs] = 1;
        return BE_NPU_OK;
    }
    if (number == 1) {
        if (resource) compute_resource_release(resource);
        resource = 0;
        vtcm = 0;
        return BE_NPU_OK;
    }
    if (number == BE_NPU_CALL_START) return start();
    if (number == BE_NPU_CALL_MATMUL && inputs == 3 && outputs == 1) return matmul(a);
    return BE_NPU_BAD_CALL;
}
