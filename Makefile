CXX      := clang++
OBJCXX   := clang++
METAL    := xcrun -sdk macosx metal
METALLIB := xcrun -sdk macosx metallib

CXXFLAGS := -std=c++20 -O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Inative -Isrc -Iinclude
LDFLAGS  := -framework Metal -framework Foundation -lpthread

all: build/qwen38-test build/libqwen38_metal.dylib build/qwen38-http

metallib: build/qwen38.metallib

build:
	mkdir -p build

build/qwen38.air: metal/kernels_qwen38.metal metal/common.metal | build
	$(METAL) -std=metal4.1 -O3 -Imetal -c metal/kernels_qwen38.metal -o build/qwen38.air

build/prefill.air: metal/kernels_prefill.metal metal/kernels_r8.metal metal/kernels_r9.metal metal/common.metal | build
	$(METAL) -std=metal4.1 -O3 -Imetal -c metal/kernels_prefill.metal -o build/prefill.air

build/qwen38.metallib: build/qwen38.air build/prefill.air | build
	$(METALLIB) build/qwen38.air build/prefill.air -o build/qwen38.metallib

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(OBJCXX) -std=c++20 -O3 -fobjc-arc -Inative -c native/metal_bridge.mm -o build/metal_bridge.o

build/qwen38-test: src/test_main.cpp build/metal_bridge.o src/*.hpp | build
	$(CXX) $(CXXFLAGS) src/test_main.cpp build/metal_bridge.o -o build/qwen38-test $(LDFLAGS)

build/libqwen38_metal.dylib: src/c_api.cpp build/metal_bridge.o src/*.hpp | build
	$(CXX) $(CXXFLAGS) -shared -fPIC src/c_api.cpp build/metal_bridge.o -o build/libqwen38_metal.dylib $(LDFLAGS)

build/qwen38-http: src/http_server.cpp build/metal_bridge.o src/*.hpp include/mm_sidecar_client.hpp | build
	$(CXX) $(CXXFLAGS) src/http_server.cpp build/metal_bridge.o -o build/qwen38-http $(LDFLAGS)

clean:
	rm -f build/*.o build/*.air build/qwen38-test build/libqwen38_metal.dylib build/qwen38-http build/qwen38.metallib
