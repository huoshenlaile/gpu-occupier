NVCC    ?= nvcc
TARGET  := main
SRC     := main.cu

# Override on the command line if your GPU differs, e.g. `make ARCH=sm_86`.
ARCH    ?= sm_80

NVCCFLAGS := -O2 -arch=$(ARCH)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $<

clean:
	rm -f $(TARGET)

.PHONY: clean
