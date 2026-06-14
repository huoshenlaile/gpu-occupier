#include <cstdio>
#include <cstdlib>
#include <csignal>
#include <unistd.h>
#include <cuda_runtime.h>

#define CHECK(call)                                                            \
    do {                                                                       \
        cudaError_t _e = (call);                                              \
        if (_e != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(_e));                                  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

// One block, one thread. Spin until the host raises the stop flag.
// `stop` lives in host-mapped pinned memory; declaring it volatile forces the
// thread to re-read it from memory every iteration (no caching in a register),
// so it sees the host's write and returns -> the kernel actually terminates.
__global__ void spin_kernel(volatile int *stop) {
    // Read the (PCIe-mapped) flag only about once per second to minimize
    // polling overhead. __nanosleep saturates at ~1 ms per call, so a single
    // __nanosleep(1e9) would NOT sleep a second -- instead accumulate ~1 s from
    // many short sleeps and check the flag once per outer pass.
    const int SLEEPS_PER_CHECK = 1000;  // 1000 * ~1 ms ~= 1 s between flag reads
    while (!*stop) {
        for (int i = 0; i < SLEEPS_PER_CHECK; ++i) {
            __nanosleep(1000000U);  // ~1 ms (compute capability 7.0+)
        }
    }
}

static volatile sig_atomic_t caught = 0;

static void handle_sigint(int) {
    caught = 1;  // async-signal-safe: just set a flag, do CUDA work in main()
}

int main() {
    signal(SIGINT, handle_sigint);

    // Occupy every visible GPU (honors CUDA_VISIBLE_DEVICES).
    int nDev = 0;
    CHECK(cudaGetDeviceCount(&nDev));
    if (nDev == 0) {
        fprintf(stderr, "No CUDA devices found.\n");
        return 1;
    }

    // Per-device stop flag (host view) and its device-mapped pointer.
    int **h_stop = (int **)malloc(nDev * sizeof(int *));
    int **d_stop = (int **)malloc(nDev * sizeof(int *));

    for (int i = 0; i < nDev; ++i) {
        CHECK(cudaSetDevice(i));
        // Allow host<->device sharing of mapped pinned memory. Must be set
        // before this device's context is created (before the first alloc).
        CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));

        // Stop flag in zero-copy pinned memory: host writes it, device reads it
        // directly over PCIe, so updates are visible mid-kernel.
        CHECK(cudaHostAlloc(&h_stop[i], sizeof(int), cudaHostAllocMapped));
        *h_stop[i] = 0;
        CHECK(cudaHostGetDevicePointer(&d_stop[i], h_stop[i], 0));

        // Launch asynchronously so the host can watch for Ctrl+C.
        spin_kernel<<<1, 1>>>(d_stop[i]);
        CHECK(cudaGetLastError());

        cudaDeviceProp prop;
        CHECK(cudaGetDeviceProperties(&prop, i));
        printf("Spinning on GPU %d (%s)\n", i, prop.name);
    }
    printf("Occupying %d GPU(s), 1 block / 1 thread each. Press Ctrl+C to stop.\n",
           nDev);
    fflush(stdout);

    // Wait until the user presses Ctrl+C.
    while (!caught) {
        // Idle host loop; the GPUs keep spinning in the background.
    }

    // Actively tell every kernel to finish, then wait for them to return.
    printf("\nCtrl+C received. Signaling kernels to stop...\n");
    fflush(stdout);
    for (int i = 0; i < nDev; ++i) {
        *h_stop[i] = 1;
    }

    for (int i = 0; i < nDev; ++i) {
        CHECK(cudaSetDevice(i));
        CHECK(cudaDeviceSynchronize());  // returns once the kernel exits (no hang)
        CHECK(cudaFreeHost(h_stop[i]));
        CHECK(cudaDeviceReset());
    }
    free(h_stop);
    free(d_stop);
    printf("All kernels terminated cleanly.\n");
    return 0;
}
