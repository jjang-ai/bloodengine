#include "../spark/spark_m5_no_mtp_diag.h"

bool peer_request() {
    return bloodengine::spark::m5_mtp_diag::should_skip(true, 1u, true, 3u);
}
