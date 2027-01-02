#pragma once
/* Several DeepSeek V4.1 chats in one pass: what the runtime, the engine and the tests share. Host only.
 *
 * A seat is one chat's memory: key/value pools, 128-token rings, odd-token carry, Engram history, drafter window.
 * Seat number = the engine's slot_idx. A pass holds M rows; each part gives `rows` neighbouring rows to one seat.
 * Weight kernels run all M rows at once. Attention and the memory writes run seat by seat. */
#include <cstdint>
#include <vector>

namespace bloodengine::spark {

inline constexpr uint32_t kSeatMaxChats  = 128u; /* seats, the engine's kMaxSparkBatchSlots */
inline constexpr uint32_t kSeatMaxRows   = 16u; /* rows in one pass, all seats together */
inline constexpr uint32_t kSeatExactRows = 8u;  /* up to here every row gets the same bits as alone */

struct SeatPart {
    uint32_t seat = 0u;              /* engine slot_idx */
    uint32_t pos = 0u;               /* chat position of the part's first row */
    uint32_t rows = 0u;              /* 1 = plain step, 2..8 = newest token + guesses */
    uint32_t row0 = 0u;              /* the part's first row in the pass */
    const int32_t* tokens = nullptr; /* host, `rows` entries */
};

struct SeatBatch {
    std::vector<SeatPart> parts; /* different seats, row0 = sum of the rows before it */
    uint32_t rows = 0u;          /* M, 1..kSeatMaxRows */
};

/* One seat's result of a checked pass. */
struct SeatOut {
    int32_t  emitted[8]{}; /* new tokens, in order */
    uint32_t n_emit = 0u;
    uint32_t drafted = 0u;
    uint32_t accepted = 0u;
    int32_t  bonus = 0;    /* the seat's next newest token */
};

/* What the row planner knows about one seat. */
struct SeatWant {
    uint32_t seat = 0u;
    uint32_t max_emit = 1u;    /* never check more rows than this */
    uint32_t n_guess = 0u;     /* guesses at hand, 0..7 */
    bool     copied = false;   /* the guesses come from the chat's own text, so the drafter does not run */
    float    p_accept[7]{};    /* chance that guess j is right, given that the ones before it are */
};

} // namespace bloodengine::spark
