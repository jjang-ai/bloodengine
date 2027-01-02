# BloodEngine Native Apple Silicon Metal Library (Metal 3.2 + Metal 4.0 NAX/MPP)
CXX       := clang++
METAL     := xcrun -sdk macosx metal
METALLIB  := xcrun -sdk macosx metallib

CXXFLAGS  := -std=c++20 -O3 -fobjc-arc -fPIC -Wall -Wextra -Wno-unused-parameter -I.
LDFLAGS   := -framework Metal -framework Foundation -lpthread

# Portable Metal 3.2 shaders (M1, M2, M3, M4, and M5 fallback) — ZERO Metal 4/MPP!
M3_AIR    := be_kernels_m3.air
M3_LIB    := be_kernels_m3.metallib
OPS_AIR   := be_kernels_ops.air
OPS_LIB   := be_kernels_ops.metallib

# M5+ Metal 4.0 MPP/NAX shaders — compiled completely separately!
M4_AIR    := be_kernels_m4_nax.air
M4_LIB    := be_kernels_m4_nax.metallib
OPTIONAL_M4 := $(if $(filter m3-only m3-only-tests,$(MAKECMDGOALS)),,$(M4_LIB))

CORE_OBJS := be_safetensors.o be_metal_ctx.o be_ops.o be_expert_pager.o be_engram.o be_vision.o be_spec.o be_prefix_cache.o be_hy41.o be_ling33.o be_lyber_api.o

.PHONY: all clean test-quant m3-only m3-only-tests

all: $(M3_LIB) $(OPS_LIB) $(OPTIONAL_M4) $(CORE_OBJS) libbe_lyber.a libbe_lyber.dylib be_lyber_cli be_eval_cli test_quant_parity test_affine_moe test_hy41_parity test_ling33_parity test_cache_and_spec test_janght_parity test_kda_chunk_parity

# Prove portable M1-M4 Metal 3.2 build compiles cleanly without Metal 4!
m3-only: $(M3_LIB) $(OPS_LIB) $(CORE_OBJS) libbe_lyber.a libbe_lyber.dylib be_lyber_cli
m3-only-tests: m3-only test_quant_parity test_cache_and_spec test_affine_moe

$(M3_AIR): be_kernels_m3.metal
	$(METAL) -std=metal3.2 -O3 -c $< -o $@

$(M3_LIB): $(M3_AIR)
	$(METALLIB) $< -o $@

$(OPS_AIR): be_kernels_ops.metal
	$(METAL) -std=metal3.2 -O3 -c $< -o $@

$(OPS_LIB): $(OPS_AIR)
	$(METALLIB) $< -o $@

$(M4_AIR): be_kernels_m4_nax.metal
	$(METAL) -std=metal4.0 -O3 -c $< -o $@

$(M4_LIB): $(M4_AIR)
	$(METALLIB) $< -o $@

%.o: %.mm be_lyber_api.h be_safetensors.h be_metal_ctx.h be_ops.h be_expert_pager.h be_engram.h be_vision.h be_spec.h be_prefix_cache.h be_hy41.h be_ling33.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

libbe_lyber.a: $(CORE_OBJS)
	ar rcs $@ $(CORE_OBJS)

libbe_lyber.dylib: $(CORE_OBJS) $(M3_LIB) $(OPS_LIB) $(OPTIONAL_M4)
	$(CXX) -shared $(CXXFLAGS) $(CORE_OBJS) $(LDFLAGS) -o $@

be_lyber_cli: be_lyber_cli.mm libbe_lyber.a $(M3_LIB) $(OPS_LIB) $(OPTIONAL_M4)
	$(CXX) $(CXXFLAGS) be_lyber_cli.mm libbe_lyber.a $(LDFLAGS) -o $@

be_eval_cli: be_eval_cli.mm libbe_lyber.a $(M3_LIB) $(OPS_LIB) $(OPTIONAL_M4)
	$(CXX) $(CXXFLAGS) be_eval_cli.mm libbe_lyber.a $(LDFLAGS) -o $@

test_janght_parity: test_janght_parity.mm libbe_lyber.a $(M3_LIB) $(OPS_LIB) $(OPTIONAL_M4)
	$(CXX) $(CXXFLAGS) test_janght_parity.mm libbe_lyber.a $(LDFLAGS) -o $@

test_kda_chunk_parity: test_kda_chunk_parity.mm libbe_lyber.a $(M3_LIB) $(OPS_LIB) $(OPTIONAL_M4)
	$(CXX) $(CXXFLAGS) test_kda_chunk_parity.mm libbe_lyber.a $(LDFLAGS) -o $@

test_affine_moe: test_affine_moe.mm $(CORE_OBJS) $(M3_LIB) $(OPS_LIB) $(OPTIONAL_M4)
	$(CXX) $(CXXFLAGS) test_affine_moe.mm $(CORE_OBJS) $(LDFLAGS) -o $@

test_quant_parity: test_quant_parity.mm $(CORE_OBJS) $(M3_LIB) $(OPS_LIB) $(OPTIONAL_M4)
	$(CXX) $(CXXFLAGS) test_quant_parity.mm $(CORE_OBJS) $(LDFLAGS) -o $@

test_hy41_parity: test_hy41_parity.mm $(CORE_OBJS) $(M3_LIB) $(OPS_LIB) $(OPTIONAL_M4)
	$(CXX) $(CXXFLAGS) test_hy41_parity.mm $(CORE_OBJS) $(LDFLAGS) -o $@

test_ling33_parity: test_ling33_parity.mm $(CORE_OBJS) $(M3_LIB) $(OPS_LIB) $(OPTIONAL_M4)
	$(CXX) $(CXXFLAGS) test_ling33_parity.mm $(CORE_OBJS) $(LDFLAGS) -o $@

test_cache_and_spec: test_cache_and_spec.mm $(CORE_OBJS) $(M3_LIB) $(OPS_LIB) $(OPTIONAL_M4)
	$(CXX) $(CXXFLAGS) test_cache_and_spec.mm $(CORE_OBJS) $(LDFLAGS) -o $@

clean:
	rm -f *.o *.air *.metallib *.a *.dylib be_lyber_cli be_eval_cli test_quant_parity test_affine_moe test_hy41_parity test_ling33_parity test_cache_and_spec test_janght_parity test_kda_chunk_parity
