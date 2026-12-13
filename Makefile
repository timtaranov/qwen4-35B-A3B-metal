# qwen4-35B-A3B-metal: Qwen4-35B-A3B inference server for Apple silicon (Metal)
CXX      := clang++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -Isrc -Ibuild -Ivendor
OBJCFLAGS := $(CXXFLAGS) -fobjc-arc
LDFLAGS  := -framework Metal -framework Foundation -framework Accelerate -framework ImageIO -framework CoreGraphics
BUILD    := build

ENGINE_OBJS := $(BUILD)/engine.o $(BUILD)/vision.o $(BUILD)/gguf.o
SERVER_OBJS := $(BUILD)/main.o $(BUILD)/server.o $(BUILD)/chat.o $(BUILD)/sampler.o $(BUILD)/tokenizer.o $(BUILD)/httplib.o

all: qwen4-server $(BUILD)/qw-test $(BUILD)/vision-test

qwen4-server: $(SERVER_OBJS) $(ENGINE_OBJS)
	$(CXX) $^ $(LDFLAGS) -o $@

$(BUILD)/httplib.o: vendor/cpp-httplib/httplib.cpp
	@mkdir -p $(BUILD)
	$(CXX) -std=c++17 -O2 -w -Ivendor -c $< -o $@

$(BUILD)/kernels_metal.h: src/kernels.metal tools/embed_metal.py
	@mkdir -p $(BUILD)
	python3 tools/embed_metal.py $< $@

$(BUILD)/kernels_vision_metal.h: src/kernels_vision.metal tools/embed_metal.py
	@mkdir -p $(BUILD)
	python3 tools/embed_metal.py src/kernels_vision.metal $@ kernels_vision_metal_src

$(BUILD)/vision.o: src/vision.mm src/vision.h src/gguf.h $(BUILD)/kernels_vision_metal.h
	$(CXX) $(OBJCFLAGS) -c $< -o $@

$(BUILD)/engine.o: src/engine.mm src/engine.h src/gguf.h src/weights.h src/quant_tables.h $(BUILD)/kernels_metal.h
	$(CXX) $(OBJCFLAGS) -c $< -o $@

$(BUILD)/%.o: src/%.cpp $(wildcard src/*.h)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/qw-test: $(BUILD)/qw_test.o $(ENGINE_OBJS)
	$(CXX) $^ $(LDFLAGS) -o $@

$(BUILD)/vision-test: $(BUILD)/vision_test.o $(BUILD)/vision.o $(BUILD)/gguf.o
	$(CXX) $^ $(LDFLAGS) -o $@

clean:
	rm -rf $(BUILD) qwen4-server

.PHONY: all clean
