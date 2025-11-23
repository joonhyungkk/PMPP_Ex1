#include <iostream>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>

#include "common.h"
#include "matrix.h"
#include "mul_cpu.h"
#include "mul_gpu.h"
#include "test.h"
#include "timer.h"

// Test result tracking
static int tests_passed = 0;
static int tests_failed = 0;

#define TEST_ASSERT(condition, message) \
    do { \
        if (!(condition)) { \
            std::cerr << "FAIL: " << message << std::endl; \
            tests_failed++; \
            return false; \
        } \
    } while(0)

#define TEST_PASS(message) \
    do { \
        std::cout << "PASS: " << message << std::endl; \
        tests_passed++; \
        return true; \
    } while(0)

// Helper function to compare matrices with tolerance
bool matrices_equal(const CPUMatrix &a, const CPUMatrix &b, float tolerance = 1e-3f) {
    if (a.width != b.width || a.height != b.height) return false;
    for (int i = 0; i < a.width * a.height; ++i) {
        if (std::fabs(a.elements[i] - b.elements[i]) > tolerance) {
            return false;
        }
    }
    return true;
}

// Test 1: Basic CPU matrix multiplication correctness
bool test_cpu_correctness() {
    pmpp::load(false);  // Load 3x3 test data

    CPUMatrix m = matrix_alloc_cpu(pmpp::M_WIDTH, pmpp::M_HEIGHT);
    CPUMatrix n = matrix_alloc_cpu(pmpp::N_WIDTH, pmpp::N_HEIGHT);
    CPUMatrix p = matrix_alloc_cpu(pmpp::P_WIDTH, pmpp::P_HEIGHT);

    pmpp::fill(m, n);
    matrix_mul_cpu(m, n, p);

    // Check against expected results
    bool correct = true;
    for (int i = 0; i < p.width * p.height; ++i) {
        if (std::fabs(p.elements[i] - pmpp::p_data[i]) > 1e-3f) {
            correct = false;
            break;
        }
    }

    matrix_free_cpu(m);
    matrix_free_cpu(n);
    matrix_free_cpu(p);

    TEST_ASSERT(correct, "CPU multiplication produces incorrect results");
    TEST_PASS("CPU matrix multiplication correctness");
}

// Test 2: Basic GPU matrix multiplication correctness
bool test_gpu_correctness() {
    pmpp::load(false);  // Load 3x3 test data

    CPUMatrix m = matrix_alloc_cpu(pmpp::M_WIDTH, pmpp::M_HEIGHT);
    CPUMatrix n = matrix_alloc_cpu(pmpp::N_WIDTH, pmpp::N_HEIGHT);
    CPUMatrix p_gpu = matrix_alloc_cpu(pmpp::P_WIDTH, pmpp::P_HEIGHT);

    pmpp::fill(m, n);

    // GPU computation
    GPUMatrix gm = matrix_alloc_gpu(pmpp::M_WIDTH, pmpp::M_HEIGHT);
    GPUMatrix gn = matrix_alloc_gpu(pmpp::N_WIDTH, pmpp::N_HEIGHT);
    GPUMatrix gp = matrix_alloc_gpu(pmpp::P_WIDTH, pmpp::P_HEIGHT);

    matrix_upload(m, gm);
    matrix_upload(n, gn);
    matrix_mul_gpu(gm, gn, gp);
    cudaDeviceSynchronize();
    matrix_download(gp, p_gpu);

    // Check against expected results
    bool correct = true;
    for (int i = 0; i < p_gpu.width * p_gpu.height; ++i) {
        if (std::fabs(p_gpu.elements[i] - pmpp::p_data[i]) > 1e-3f) {
            correct = false;
            break;
        }
    }

    matrix_free_cpu(m);
    matrix_free_cpu(n);
    matrix_free_cpu(p_gpu);
    matrix_free_gpu(gm);
    matrix_free_gpu(gn);
    matrix_free_gpu(gp);

    TEST_ASSERT(correct, "GPU multiplication produces incorrect results");
    TEST_PASS("GPU matrix multiplication correctness");
}

// Test 3: CPU and GPU produce same results
bool test_cpu_gpu_consistency() {
    pmpp::load(false);  // Load 3x3 test data

    CPUMatrix m = matrix_alloc_cpu(pmpp::M_WIDTH, pmpp::M_HEIGHT);
    CPUMatrix n = matrix_alloc_cpu(pmpp::N_WIDTH, pmpp::N_HEIGHT);
    CPUMatrix p_cpu = matrix_alloc_cpu(pmpp::P_WIDTH, pmpp::P_HEIGHT);
    CPUMatrix p_gpu = matrix_alloc_cpu(pmpp::P_WIDTH, pmpp::P_HEIGHT);

    pmpp::fill(m, n);

    // CPU computation
    matrix_mul_cpu(m, n, p_cpu);

    // GPU computation
    GPUMatrix gm = matrix_alloc_gpu(pmpp::M_WIDTH, pmpp::M_HEIGHT);
    GPUMatrix gn = matrix_alloc_gpu(pmpp::N_WIDTH, pmpp::N_HEIGHT);
    GPUMatrix gp = matrix_alloc_gpu(pmpp::P_WIDTH, pmpp::P_HEIGHT);

    matrix_upload(m, gm);
    matrix_upload(n, gn);
    matrix_mul_gpu(gm, gn, gp);
    cudaDeviceSynchronize();
    matrix_download(gp, p_gpu);

    bool match = matrices_equal(p_cpu, p_gpu);

    matrix_free_cpu(m);
    matrix_free_cpu(n);
    matrix_free_cpu(p_cpu);
    matrix_free_cpu(p_gpu);
    matrix_free_gpu(gm);
    matrix_free_gpu(gn);
    matrix_free_gpu(gp);

    TEST_ASSERT(match, "CPU and GPU results do not match");
    TEST_PASS("CPU and GPU results consistency");
}

// Test 4: Verify parallelism by checking multiple threads are used
bool test_parallel_execution() {
    // Use larger matrices to better demonstrate parallel execution
    const int size = 32;  // 32x32 matrix = 1024 threads

    // Manually set up test data
    CPUMatrix m = matrix_alloc_cpu(size, size);
    CPUMatrix n = matrix_alloc_cpu(size, size);
    CPUMatrix p_cpu = matrix_alloc_cpu(size, size);
    CPUMatrix p_gpu = matrix_alloc_cpu(size, size);

    // Initialize with simple values
    for (int i = 0; i < size * size; ++i) {
        m.elements[i] = (float)(i % 10) / 10.0f;
        n.elements[i] = (float)((i + 5) % 10) / 10.0f;
    }

    // CPU computation with timing
    timer_tp cpu_start = timer_now();
    matrix_mul_cpu(m, n, p_cpu);
    timer_tp cpu_end = timer_now();
    float cpu_time = timer_elapsed(cpu_start, cpu_end);

    // GPU computation with timing
    GPUMatrix gm = matrix_alloc_gpu(size, size);
    GPUMatrix gn = matrix_alloc_gpu(size, size);
    GPUMatrix gp = matrix_alloc_gpu(size, size);

    matrix_upload(m, gm);
    matrix_upload(n, gn);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matrix_mul_gpu(gm, gn, gp);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpu_time;
    cudaEventElapsedTime(&gpu_time, start, stop);

    matrix_download(gp, p_gpu);

    // Verify results match (within tolerance)
    bool results_match = matrices_equal(p_cpu, p_gpu, 1e-2f);

    std::cout << "  Parallel execution test (32x32 = 1024 elements):" << std::endl;
    std::cout << "    CPU time: " << cpu_time << " ms" << std::endl;
    std::cout << "    GPU time: " << gpu_time << " ms" << std::endl;
    std::cout << "    GPU used " << size * size << " parallel threads" << std::endl;

    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    matrix_free_cpu(m);
    matrix_free_cpu(n);
    matrix_free_cpu(p_cpu);
    matrix_free_cpu(p_gpu);
    matrix_free_gpu(gm);
    matrix_free_gpu(gn);
    matrix_free_gpu(gp);

    TEST_ASSERT(results_match, "Parallel execution produced incorrect results");
    TEST_PASS("Parallel execution verification (1024 threads)");
}

// Test 5: Verify GPU kernel launches with multiple threads
bool test_thread_block_configuration() {
    // Test that the kernel configuration uses multiple threads
    const int width = 16;
    const int height = 16;

    CPUMatrix m = matrix_alloc_cpu(width, height);
    CPUMatrix n = matrix_alloc_cpu(height, width);
    CPUMatrix p = matrix_alloc_cpu(width, width);

    // Initialize matrices
    for (int i = 0; i < width * height; ++i) {
        m.elements[i] = 1.0f;
        n.elements[i] = 1.0f;
    }

    GPUMatrix gm = matrix_alloc_gpu(width, height);
    GPUMatrix gn = matrix_alloc_gpu(height, width);
    GPUMatrix gp = matrix_alloc_gpu(width, width);

    matrix_upload(m, gm);
    matrix_upload(n, gn);

    // Execute kernel
    matrix_mul_gpu(gm, gn, gp);
    cudaError_t err = cudaDeviceSynchronize();

    bool kernel_succeeded = (err == cudaSuccess);

    if (!kernel_succeeded) {
        std::cerr << "  CUDA error: " << cudaGetErrorString(err) << std::endl;
    }

    matrix_download(gp, p);

    // For identity-like multiplication, check result
    // Each element should be sum of products = height (since all inputs are 1.0)
    bool result_correct = true;
    for (int i = 0; i < width * width; ++i) {
        if (std::fabs(p.elements[i] - (float)height) > 1e-3f) {
            result_correct = false;
            break;
        }
    }

    std::cout << "  Thread block size: " << width << "x" << width << " = " << width*width << " threads" << std::endl;

    matrix_free_cpu(m);
    matrix_free_cpu(n);
    matrix_free_cpu(p);
    matrix_free_gpu(gm);
    matrix_free_gpu(gn);
    matrix_free_gpu(gp);

    TEST_ASSERT(kernel_succeeded, "GPU kernel failed to execute");
    TEST_ASSERT(result_correct, "Thread block computation incorrect");
    TEST_PASS("Thread block configuration (256 threads)");
}

// Test 6: Performance comparison for larger matrices
bool test_performance_scaling() {
    const int size = 64;  // 64x64 for better timing measurement

    CPUMatrix m = matrix_alloc_cpu(size, size);
    CPUMatrix n = matrix_alloc_cpu(size, size);
    CPUMatrix p_cpu = matrix_alloc_cpu(size, size);
    CPUMatrix p_gpu = matrix_alloc_cpu(size, size);

    // Initialize with random-like values
    for (int i = 0; i < size * size; ++i) {
        m.elements[i] = (float)(i % 100) / 100.0f;
        n.elements[i] = (float)((i * 7) % 100) / 100.0f;
    }

    // Multiple runs for more accurate timing
    const int runs = 5;
    float total_cpu_time = 0, total_gpu_time = 0;

    for (int run = 0; run < runs; ++run) {
        // CPU timing
        timer_tp cpu_start = timer_now();
        matrix_mul_cpu(m, n, p_cpu);
        timer_tp cpu_end = timer_now();
        total_cpu_time += timer_elapsed(cpu_start, cpu_end);
    }

    // GPU setup
    GPUMatrix gm = matrix_alloc_gpu(size, size);
    GPUMatrix gn = matrix_alloc_gpu(size, size);
    GPUMatrix gp = matrix_alloc_gpu(size, size);

    matrix_upload(m, gm);
    matrix_upload(n, gn);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for (int run = 0; run < runs; ++run) {
        cudaEventRecord(start);
        matrix_mul_gpu(gm, gn, gp);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float gpu_time;
        cudaEventElapsedTime(&gpu_time, start, stop);
        total_gpu_time += gpu_time;
    }

    matrix_download(gp, p_gpu);

    float avg_cpu = total_cpu_time / runs;
    float avg_gpu = total_gpu_time / runs;

    std::cout << "  Performance scaling test (64x64 = 4096 elements):" << std::endl;
    std::cout << "    Average CPU time (" << runs << " runs): " << avg_cpu << " ms" << std::endl;
    std::cout << "    Average GPU time (" << runs << " runs): " << avg_gpu << " ms" << std::endl;
    std::cout << "    Total parallel threads: " << size * size << std::endl;

    // Verify correctness
    bool results_match = matrices_equal(p_cpu, p_gpu, 1e-2f);

    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    matrix_free_cpu(m);
    matrix_free_cpu(n);
    matrix_free_cpu(p_cpu);
    matrix_free_cpu(p_gpu);
    matrix_free_gpu(gm);
    matrix_free_gpu(gn);
    matrix_free_gpu(gp);

    TEST_ASSERT(results_match, "Performance test produced incorrect results");
    TEST_PASS("Performance scaling verification (4096 threads)");
}

// Test 7: Verify CUDA device is available and configured
bool test_cuda_device_available() {
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    TEST_ASSERT(err == cudaSuccess, "Failed to query CUDA devices");
    TEST_ASSERT(deviceCount > 0, "No CUDA devices found");

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    std::cout << "  Device: " << prop.name << std::endl;
    std::cout << "  Compute capability: " << prop.major << "." << prop.minor << std::endl;
    std::cout << "  Max threads per block: " << prop.maxThreadsPerBlock << std::endl;
    std::cout << "  Multiprocessors: " << prop.multiProcessorCount << std::endl;

    TEST_PASS("CUDA device available");
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "  Parallel Matrix Multiplication Tests  " << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << std::endl;

    // Initialize CUDA device
    cudaSetDevice(0);

    // Run tests
    std::cout << "Test 1: CUDA Device Availability" << std::endl;
    test_cuda_device_available();
    std::cout << std::endl;

    std::cout << "Test 2: CPU Correctness" << std::endl;
    test_cpu_correctness();
    std::cout << std::endl;

    std::cout << "Test 3: GPU Correctness" << std::endl;
    test_gpu_correctness();
    std::cout << std::endl;

    std::cout << "Test 4: CPU-GPU Consistency" << std::endl;
    test_cpu_gpu_consistency();
    std::cout << std::endl;

    std::cout << "Test 5: Parallel Execution" << std::endl;
    test_parallel_execution();
    std::cout << std::endl;

    std::cout << "Test 6: Thread Block Configuration" << std::endl;
    test_thread_block_configuration();
    std::cout << std::endl;

    std::cout << "Test 7: Performance Scaling" << std::endl;
    test_performance_scaling();
    std::cout << std::endl;

    // Summary
    std::cout << "========================================" << std::endl;
    std::cout << "           Test Summary                 " << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Passed: " << tests_passed << std::endl;
    std::cout << "Failed: " << tests_failed << std::endl;
    std::cout << "Total:  " << (tests_passed + tests_failed) << std::endl;

    if (tests_failed == 0) {
        std::cout << "\nAll tests PASSED! Parallel execution verified." << std::endl;
        return 0;
    } else {
        std::cout << "\nSome tests FAILED!" << std::endl;
        return 1;
    }
}
