import numpy as np
import time
import matplotlib.pyplot as plt

# Naive matrix multiplication
def naive_matmul(A, B):
    N = A.shape[0]
    C = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            for k in range(N):
                C[i, j] += A[i, k] * B[k, j]
    return C

# Blocked (loop-tiling) matrix multiplication
def blocked_matmul(A, B, block_size):
    N = A.shape[0]
    C = np.zeros((N, N))
    for ii in range(0, N, block_size):
        for jj in range(0, N, block_size):
            for kk in range(0, N, block_size):
                for i in range(ii, min(ii + block_size, N)):
                    for j in range(jj, min(jj + block_size, N)):
                        for k in range(kk, min(kk + block_size, N)):
                            C[i, j] += A[i, k] * B[k, j]
    return C

# Benchmark function
def benchmark(sizes, block_size):
    naive_times = []
    blocked_times = []

    for N in sizes:
        print(f"\nMatrix size: {N}x{N}")

        # Generate random matrices
        A = np.random.rand(N, N)
        B = np.random.rand(N, N)

        # Naive multiplication timing
        start = time.time()
        naive_matmul(A, B)
        end = time.time()
        naive_time = end - start
        naive_times.append(naive_time)
        print(f"Naive: {naive_time:.4f} seconds")

        # Blocked multiplication timing
        start = time.time()
        blocked_matmul(A, B, block_size)
        end = time.time()
        blocked_time = end - start
        blocked_times.append(blocked_time)
        print(f"Blocked: {blocked_time:.4f} seconds")

    return naive_times, blocked_times

# Run benchmark
sizes = [128, 256, 384]  # Adjust as needed
block_size = 32          # Block size for tiling
naive_times, blocked_times = benchmark(sizes, block_size)

# Plot results
plt.figure(figsize=(8, 6))
plt.plot(sizes, naive_times, label="Naive Multiplication", marker='o')
plt.plot(sizes, blocked_times, label=f"Blocked Multiplication (Block size={block_size})", marker='o')
plt.xlabel("Matrix Size (N x N)")
plt.ylabel("Execution Time (seconds)")
plt.title("Matrix Multiplication Performance: Naive vs Blocked")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
