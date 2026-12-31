---
title: From CPU and GPU Architecture to CUDA Matrix Multiplication and FlashAttention
date: 2026-12-31 10:00:00
description: Trace a pixel through a GPU warp, derive bandwidth limits, compare six CUDA GEMM kernels with source code and follow their data into FlashAttention.
tags:
  - Deep Learning
  - GPU
  - Transformer
  - CUDA
---

This article covers instruction execution, memory access and bandwidth limits on CPUs and GPUs. CUDA matrix multiplication and FlashAttention illustrate how thread assignment and data reuse affect runtime.

In one 4096 × 4096 matrix experiment, swapping the row and column assignments of neighboring threads increased throughput by a factor of 7.63.

<!-- more -->

[Hardware and bandwidth](#hardware) · [CUDA execution](#model) · [Six GEMM kernels](#gemm) · [Source and profiling](#lab) · [FlashAttention](#attention)

<a id="hardware"></a>

## 1. Instruction execution on CPUs and GPUs

![CPU control and cache resources on the left and GPU arithmetic lanes on the right](/images/flashattention/gpu-devotes-more-transistors-to-data-processing.png)

*CPU on the left, GPU on the right. Green represents arithmetic, yellow control, purple and blue caches. Areas are illustrative.*

### The work behind an array addition

Instructions and data are bit patterns in memory. The program counter identifies the instruction to fetch. Its opcode selects an operation such as addition, memory access or a branch. A memory instruction specifies registers and offsets for computing a data address. Fetching the instruction and retrieving the two operands can miss in different caches.

Take three nonoverlapping FP32 arrays and evaluate `C[i] = A[i] + B[i]`. Each element occupies four bytes. With i equal to 5 and bases 0x1000, 0x2000 and 0x3000, the offset is 20 bytes, or 0x14 in hexadecimal. Here is a simplified instruction sequence.

```text
offset = i << 2
r1 = load.fp32 [baseA + offset]     // 0x1014
r2 = load.fp32 [baseB + offset]     // 0x2014
r3 = add.fp32 r1, r2
store.fp32 [baseC + offset], r3     // 0x3014
```

Suppose A[5] = 1.5 and B[5] = 2.0. Follow the two values through the hardware.

1. **Fetch and decode.** The processor fetches machine instructions through the instruction cache. Decoding identifies register inputs and destinations. A compiler may fold address arithmetic, unroll a loop or vectorize several positions. The pseudocode shows dependencies.
2. **Form addresses.** An address generation unit combines base and offset. In a virtual memory system the TLB caches virtual-to-physical page mappings. Knowing the physical page and finding the data in cache are separate questions.
3. **Retrieve operands.** Suppose A hits in L1 data cache and 1.5 becomes available quickly. B misses through the hierarchy and its request reaches the memory controller. The two loads can overlap. Addition must wait until 2.0 arrives as well.
4. **Execute.** The floating-point unit produces 3.5. Forwarding can supply a dependent instruction directly without a round trip through memory.
5. **Store.** The store supplies a destination and the value. Common CPU designs buffer stores and use write-back caches. A dirty line may travel to the next level much later. One assignment does not imply one four-byte write on the memory pins.

Pipelining overlaps these steps. While adding element five, the processor may form an address for element six and fetch instructions for seven. Each element still follows the chain. Overlap becomes harder when each address depends on the previous result.

### Data dependencies and instruction-level parallelism

Imagine following an object through an index table. The next address is hidden inside the result of the current read.

```cpp
for (int step = 0; step < 100; ++step)
    i = next[i];
```

Even ten thousand multipliers cannot predict the address at step 80. The chain depends on how quickly each step finishes. At 100 ns per dependent miss, 100 misses cost about 10 μs.

A high-performance CPU core predicts branches to steer instruction fetch, searches an out-of-order window for independent instructions whose operands are ready, and uses several cache levels to keep reusable data close. A second independent traversal can overlap some waiting time with the first. True dependencies within one chain remain.

CPUs also have multiple cores, hardware threads and SIMD units. A 256-bit vector add can handle eight FP32 elements. Distinguish the completion time of one dependency chain from the throughput across many independent chains.

### Parallel execution across pixels

Consider a linear grayscale transformation. Each output depends only on its own input position.

```cpp
for (int i = 0; i < count; ++i)
    dst[i] = gain * src[i] + bias;
```

Pixel 900 need not wait for pixel 899. A GPU assigns pixels to many threads. Groups share instruction scheduling while using individual indices and registers. When one group waits on memory, another ready group can issue instructions. This workload can use the many green cells on the right.

| Observation | Typical CPU approach | Typical GPU approach |
|---|---|---|
| Cache miss | Find independent instructions and issue additional requests | Find ready work among resident warps |
| Same operation on many elements | SIMD instructions across multiple cores | Many threads cooperating under SIMT |
| Different branches | Predict scalar branches or mask vector lanes | Paths within a warp may execute in separate passes |
| Work assignment | Efficient single-core execution and task partitioning | Expose many independent tasks and schedule blocks |

Also locate the input. An image in CPU memory may cross PCIe to reach a discrete GPU. Here the data already resides in GPU memory. On an integrated SoC, the CPU, GPU and ISP may share physical memory and still contend for the same controller.

## 2. From cache lines to memory bandwidth

### After a cache miss

Why fetch more than four bytes for a float? Consider a CPU with 64-byte cache lines. A starts at aligned address 0x1000. The line containing A[5] spans 0x1000 through 0x103F, covering A[0] through A[15]. After filling it, a read of A[6] can usually hit the same line.

Now use only every sixteenth float, starting cold and never returning to unused neighbors. Both sequences consume 16 numbers.

| Access pattern | Lines | Bytes filled from below | Useful fraction |
|---|---:|---:|---:|
| A[0], A[1], …, A[15] | 1 | 64 B | 100% |
| A[0], A[16], …, A[240] | 16 | 1024 B | 6.25% |

This line-fill model ignores prefetching. Later we will count 32-byte GPU sectors. **Cache lines organize cached data, sectors describe transfer granularity for a request, and interface width counts parallel bits per transfer.** These quantities can differ.

### From the memory controller to a DRAM cell

When B[5] misses the last cache, the controller maps its physical address to a channel, bank, row and column. The mapping is implementation-specific. Think of a bank as a table with a row buffer.

| State of the target bank | Controller actions |
|---|---|
| Target row open | Read the selected columns from the row buffer |
| No row open | Activate the target row, wait for sensing, then read columns |
| Different row open | Precharge the bank, activate the target row and read columns |

A typical DRAM cell stores charge on a capacitor. Activation connects a row to bitlines. Sense amplifiers amplify small voltage differences and restore the cells. A column read selects part of the open row and transfers a burst across the interface. **Opening a row does not send the full row off chip.**

While one bank waits for activation the controller can arrange a transfer from another ready bank. Multiple banks provide concurrency. Banks sharing data pins still take turns on those pins. Independent channels provide additional parallel data paths.

### Width and transfer rate

Consider a channel with 64 data pins carrying one bit each per transfer. Eight transfers of eight bytes deliver 64 bytes. At 3200 MT/s, transfers are spaced approximately 0.3125 ns apart. Eight consecutive transfers occupy the bus for roughly 2.5 ns. Queueing, activation and waiting for the first data are additional. Dividing 64 bytes by bandwidth gives bus occupancy time, a poor estimate for the full latency of a random read.

Take a 256-bit interface delivering 16 Gbit/s per data pin. The theoretical rate is 256 × 16 ÷ 8 = 512 GB/s. The effective rate already accounts for transfers per clock. A controller schedules DRAM banks. Row changes, refreshes, read/write turnarounds and scattered requests affect sustained throughput.

Latency measures the delay until a request yields usable data. Bandwidth measures how many bytes cross the interface per second in steady state. Additional hardware threads allow more independent requests in flight.

### Estimate how much work saturates the interface

Suppose a memory level sustains 1 TB/s, mean response time is 400 ns and each independent request returns 128 useful bytes. These round numbers illustrate the model. Real accesses may break into smaller sectors.

Sustaining 10¹² bytes per second requires an average of 10¹² × 400 × 10⁻⁹ = **400,000 bytes in flight**, or about 3125 such requests. This is the steady-state relation between throughput, mean response time and outstanding work.

| Device-wide requests in flight | Throughput ceiling in this model | Effect of concurrency |
|---:|---:|---|
| 1 | 0.32 GB/s | Mostly waiting |
| 100 | 32 GB/s | Independent requests still help |
| 1000 | 320 GB/s | Capacity remains |
| 3125 | 1000 GB/s | Interface reaches its assumed limit |
| 6250 | Still at most 1000 GB/s | Queues may increase response time |

A thread may issue multiple independent loads, and several threads may share a transaction. A count of 3125 requests does not translate into 3125 threads. Beyond saturation, **more threads can lengthen queues while the pins continue transmitting at the same rate**.

### A vector add that cannot reach peak arithmetic throughput

For FP32 `C[i] = A[i] + B[i]` with device-memory inputs and outputs, each addition reads eight bytes and writes four. A hundred million elements move 1.2 GB. Even instantaneous addition would take at least 1.2 ms on the hypothetical 1 TB/s interface.

Assume 20 TFLOP/s available for this operation. Dividing peak throughput by bandwidth gives a crossover of 20 FLOP/B. Vector addition delivers just 1/12 FLOP/B, capping throughput at about 83.3 GFLOP/s. An efficient addition kernel can show a very small fraction of peak compute.

Distinguish three cases. Near sustainable copy bandwidth, reduce bytes. With low bandwidth and instructions waiting on loads, investigate concurrency, address dependencies and cache hits. Busy arithmetic pipelines with enough data may gain little from further memory tuning. Next, where does hardware find threads to execute while others wait?

<a id="model"></a>

## 3. GPU hardware organization

Consider a discrete GPU attached to a host. The CPU runs the application and driver, host memory holds the inputs and the GPU receives commands through its host interface. Its execution units obtain data from device memory. A matrix product involves two paths.

- **Work submission.** The host submits work through the runtime and driver. The GPU front end accepts the description and distributes independent work to processing clusters. The CPU need not issue individual commands to millions of threads.
- **Data movement.** A conventional discrete GPU program copies host inputs into device memory and retrieves the required outputs. Intermediate results can stay there when the next operation runs on the same device. A host transfer and repeated device memory reads during execution contribute separate costs.

![Full GA100 design with processing clusters, central L2 cache and memory controllers on both sides](/images/flashattention/ga100.png)

*Full GA100 design. The host interface sits at the top, the blue regions in the middle are L2, and the controllers on both sides connect to HBM2.*

### From the chip to one SM

Pick the upper-left graphics processing cluster (GPC). It contains smaller TPCs, each with two SMs. The full design shows eight GPCs with eight TPCs apiece and two SMs per TPC, totaling 128 SMs. The A100 product enables 108. Use the enabled count when estimating the throughput of a shipping device.

A streaming multiprocessor (SM) schedules and executes groups of threads. It contains arithmetic pipelines, register files, load/store units and on-chip storage that threads can share. The next figure expands one of these small SM rectangles.

The central L2 serves multiple SMs. Two SMs in opposite corners may need the first row of B. Their private registers are separate, but the later request may find data in L2 brought in by the first. If many SMs read disjoint arrays with little reuse, their requests converge on the memory controllers. The bandwidth ceiling from Section 2 applies to the aggregate.

### Execution pipelines and storage inside an SM

![An A100 SM with four scheduling partitions, register files, execution pipelines and shared storage](/images/flashattention/a100-sm.png)

*Four partitions in an A100 SM have individual schedulers and register files. They share the on-chip storage shown at the bottom.*

1. **Fetch and schedule.** Instruction caches sit near the top. Each partition’s scheduler looks among its warps for a ready instruction with available execution resources.
2. **Register file.** Each partition shows 16,384 32-bit registers. Four partitions total 65,536 registers or 256 KiB across the SM. Coordinates, pointers and partial sums consume this budget.
3. **Pipelines.** INT32 helps calculate addresses. FP32 handles ordinary single-precision arithmetic. Tensor Cores execute supported matrix multiply-accumulate instructions. SFUs support certain special functions. An ordinary float loop does not guarantee Tensor Core execution.
4. **LD/ST and storage.** Load/store units handle memory operations. The L1 data cache and shared memory share on-chip capacity. The 192 KB label does not describe a per-block shared-memory allowance.

## 4. CUDA thread organization and execution

Hardware has a fixed number of SMs, while images have arbitrary dimensions. CUDA lets programmers describe the work in problem coordinates and lets the device schedule it with available resources. Consider adding two 1000 × 700 images pixel by pixel.

### From image tiles to scheduling

1. Write a **kernel** describing the computation at a position. A **thread** is one execution instance with its own indices, register values and branch state.
2. Assign 32 adjacent columns across eight rows to a **block**. These 256 threads can exchange data through shared memory and synchronize. Block dimensions determine who can cooperate directly.
3. Cover the width with 32 blocks and the height with 88. The 2816 blocks form the **grid** of a launch. The program checks extra edge positions.
4. Hardware admits an entire block to an SM with sufficient resources. Consecutive groups of 32 threads within the block form **warps**. Schedulers select ready warps for instruction issue. Completed blocks free resources for more blocks.

Grid, block and thread describe coordinates of work. The SM and its schedulers determine when work runs. Warps group threads for instruction issue. A thread uses different functional units over time without permanently owning a CUDA core.

### Assigning blocks to SMs

![Eight independent blocks execute in waves on devices with different SM counts](/images/flashattention/automatic-scalability.png)

*Eight identical blocks run on two or four SMs. Each SM hosts one block at a time in this illustration.*

Ordinary grid blocks must tolerate arbitrary execution order. Hardware assigns a block to an SM with sufficient resources, where the block executes. Several blocks can reside on one SM subject to thread, register and shared-memory limits. Block zero need not finish before block one. Spin-waiting across blocks for a producer that has yet to be scheduled can deadlock an ordinary kernel.

### Launch parameters for a two-dimensional grid

Return to the two images, assuming tightly packed rows. The host function run defines the grid. The device function add2d handles one pixel.

```cpp
__global__ void add2d(const float* a, const float* b, float* c,
                      int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int i = y * width + x;
    c[i] = a[i] + b[i];
}

void run(const float* a, const float* b, float* c) {
    dim3 block(32, 8);
    dim3 grid((1000 + 31) / 32, (700 + 7) / 8);
    add2d<<<grid, block>>>(a, b, c, 1000, 700);
}
```

The three pointers passed to run refer to device-accessible memory. The CPU submits work to a CUDA stream. Launches are generally asynchronous to the host. The next CPU statement may execute before GPU completion. Host access to the result requires appropriate synchronization and data transfer.

![Two-dimensional block coordinates and local thread coordinates in a grid](/images/flashattention/grid-of-thread-blocks.png)

*Outer coordinates select a block. Inner coordinates select a thread in that block.*

| Name | Where to look | Meaning in this launch |
|---|---|---|
| Kernel | Function add2d | Program executed by each thread |
| Grid | First launch parameter | 32 × 88 blocks in this invocation |
| Block | Second launch parameter | 32 × 8 cooperating threads |
| Thread | threadIdx | An execution with individual register state |
| Warp | Grouped by linear thread rank within the block | Eight groups of 32 threads per block |
| SM | Physical streaming multiprocessor | Hosts blocks, schedules warps and executes instructions |

**A kernel defines the program. A grid defines the work in one launch.** Launch the same kernel again with different dimensions. gridDim counts blocks, blockDim counts threads, and both blockIdx and threadIdx start at zero.

### Trace one thread

Choose blockIdx = (3, 2) and threadIdx = (5, 6). The block origin is (96, 16). The local offset gives pixel (101, 22). Its row-major index is 22 × 1000 + 101 = 22101. An FP32 load from a uses a byte offset of 88404.

The grid contains 2816 blocks and 720896 threads for 700000 pixels. Only eight columns in the last block column and four rows in the last block row are valid. The guard retires 20896 extra threads. The grid can launch even when only a fraction fits at once.

### Warps and linear thread rank

Thirty-two is the hardware warp width for the NVIDIA CUDA execution model here. We describe a thread in code and analyze scheduling and coalescing across a warp. Linear thread rank varies fastest in x, then y, then z.

```cpp
int tid = threadIdx.x + blockDim.x *
          (threadIdx.y + blockDim.y * threadIdx.z);
int warp = tid / 32;
int lane = tid % 32;
```

Our example thread has rank 197, warp 6 and lane 5. Change to 16 × 16 and 256 threads still form eight warps, but warp zero spans two rows. A 33-thread block takes two warps, with just one active lane in the second. Threads from another block cannot fill those spare lanes.

| Block | Local coordinates in warp zero | Row-major access pattern |
|---|---|---|
| 32 × 8 | y=0, x=0…31 | One contiguous span |
| 16 × 16 | y=0 and 1, x=0…15 each | Two spans separated by the row pitch |
| 8 × 32 | y=0…3, x=0…7 each | Four spans, potentially efficient when aligned |

SIMT lets active threads execute an instruction using individual operands. A branch on lane parity has active threads on both paths, typically requiring separate passes with some lanes masked. A branch depending only on blockIdx.x is uniform across a warp. Modern independent thread scheduling still requires correct synchronization when threads communicate.

## 5. Memory access and scheduling within an SM

![Private thread storage, block shared memory and global memory](/images/flashattention/memory-hierarchy.png)

*Threads have private state, threads within a block can share memory, and different blocks can address global memory.*

Consider `sum += A[row*K+k] * B[k*N+col]`. Address arithmetic produces two pointers. Load instructions gather active addresses within a warp and coalesce them into requests. Ordinary cached loads can hit L1 or L2 before reaching device memory. Once the loads complete, register operands can feed a multiply-add.

| Location | Management | Reuse | Common misconception |
|---|---|---|---|
| Registers | Compiler, per thread | Carry partial sums | A function-local array always fits |
| Shared memory | Explicitly managed within a block | Exchange loaded elements | Readers can immediately use another thread’s writes |
| L1 / L2 | Hardware | Revisit cached regions | Every global load reaches DRAM |
| Global memory | Program allocation backed by device memory | Cross-block and cross-kernel results | Contiguous arrays alone guarantee coalescing |
| Local memory | Compiler, private to a thread | Temporary arrays and spills | Local always means on chip |

### Scheduling while waiting for data

Suppose W0, W1 and W2 are resident warps available to a scheduler. Events show dependency order and may be many cycles apart.

| Event | Instruction issued | Why progress is possible |
|---|---|---|
| A | W0 loads data | Addresses are ready |
| B | W1 multiplies and accumulates | W0 needs its load result, W1 has its own registers |
| C | W2 issues independent loads | Multiple requests can remain outstanding |
| D | W0 uses returned data | Dependencies clear and W0 becomes eligible again |

When all resident warps wait on data there may be no instruction to issue. Several independent accumulators per thread also expose instruction-level parallelism. GEMM uses both kinds of parallelism.

## 6. Register usage and occupancy

Occupancy divides resident warps per SM by the hardware maximum. Take the A100 limit of 64 warps and 65,536 32-bit registers. A 256-thread block using 64 registers per thread needs 16,384 registers. Ignoring allocation granularity and other constraints, four blocks fit, totaling 32 warps and at most 50% occupancy. At 128 registers per thread the register budget admits two blocks and at most 25% occupancy.

In practice, registers, shared memory, threads and block limits all constrain residency. Ask the compiler to report registers, shared memory and spills using the following options.

```bash
nvcc -O3 -arch=sm_80 -Xptxas=-v gemm.cu -o gemm
```

The command targets A100. Adjust the architecture for your device. High occupancy supplies more resident warps to choose from. Forcing accumulators out of registers to raise occupancy can introduce costly loads and stores. Register tiling in the next experiment exposes this tradeoff.

<a id="gemm"></a>

## 7. Optimizing matrix multiplication in CUDA

Eigen provides matrix multiplication on CPUs, and cuBLAS provides it on NVIDIA GPUs. Why implement it by hand? The operation is simple enough to measure the gap between a correct implementation and a fast one.

Compute C = AB with all three matrices stored by rows. Assume device-resident data and compare just the product. An order-4096 square has 16,777,216 outputs, each requiring 4096 multiply-adds, or about 137.4 billion floating-point operations in total. The rates reported below imply roughly 449 ms for the first kernel and 5.2 ms for cuBLAS. Both evaluate the same expression. Even the first exposes millions of independent outputs. Where does the time go?

Let A be M × K, B be K × N and C be M × N. This CPU loop specifies each output.

```cpp
for (int row = 0; row < M; ++row)
    for (int col = 0; col < N; ++col) {
        float sum = 0;
        for (int k = 0; k < K; ++k)
            sum += A[row*K+k] * B[k*N+col];
        C[row*N+col] = sum;
    }
```

The outer loops enumerate independent outputs, so grid coordinates can take their place. The inner loop accumulates one result and stays inside each thread initially. Splitting K would introduce a partial-sum reduction. Keep that dimension local for now and trace the addresses.

Use small examples to see thread ownership, then compare throughput on 4096 × 4096 squares. The tiny thread counts make the diagrams legible. The performance comparison uses the large matrices.

### 7.1 One dot product per thread

For two 5 × 5 inputs, C[0,0] needs the first row of A and the first column of B. The figure shows [0.3, 0.6, 0.6, 0.8, 0.0] and [0.6, 0.7, 0.1, 0.9, 0.7]. Their products sum to 0.18 + 0.42 + 0.06 + 0.72 + 0 = 1.38. A second thread can use that same row and the second column of B to compute C[0,1] independently.

![Two order-five matrices and six blocks in a two-dimensional grid](/images/flashattention/gemm-map.png)

*The 3 × 2 grid on the right contains blocks of two threads in x and three in y, for 36 positions.*

Start with x as the row and y as the column. Each direction covers six positions, so eleven threads exit outside the valid 5 × 5 region. The CPU allocates device memory, transfers A and B, launches the kernel and retrieves C after completion. The square kernel below gives each thread a private sum.

```cpp
int x = blockIdx.x * blockDim.x + threadIdx.x;
int y = blockIdx.y * blockDim.y + threadIdx.y;
int row = x, col = y;  // Step 2 uses row = y, col = x
if (row >= N || col >= N) return;
float sum = 0.0f;
for (int k = 0; k < N; ++k)
    sum += A[row * N + k] * B[k * N + col];
C[row * N + col] = sum;
```

The first kernel reaches 306.4 GFLOP/s, about 1.2% of cuBLAS. Keep the arithmetic loop intact and inspect the addresses that consecutive threads request together.

### 7.2 Row and column mapping for coalesced access

From one thread's perspective, successive reads of B still jump by a row after the swap. Why did throughput rise by a factor of 7.63? Freeze k and inspect all 32 threads in a warp. Assume the block spans 32 threads in x, the fastest varying thread coordinate. With N = 4096 and k = 0, the first four threads in the top-left block see these element offsets.

| Assignment | A offsets | B offsets | C store offsets |
|---|---|---|---|
| x selects a row | 0, 4096, 8192, 12288 | 0, 0, 0, 0 | 0, 4096, 8192, 12288 |
| x selects a column | 0, 0, 0, 0 | 0, 1, 2, 3 | 0, 1, 2, 3 |

![Four neighboring threads read A elements separated by a row in linear memory](/images/flashattention/gemm-stride.png)

*The lines fan out across A while all four threads read one value of B.*

![Four neighboring threads share one A element and read four consecutive B elements](/images/flashattention/gemm-contiguous.png)

*After the swap, threads share an A value and read a contiguous span of B. The two frames show different k values. Compare the spacing.*

Count the 32-byte sectors covering each warp access on devices of compute capability 6.0 or higher. With aligned starting addresses, the two load instructions originally touch 32 sectors for A and one for B. After the swap, A needs one sector and the 128 bytes of B fit in four. Going **from 33 sectors to five** explains the direction of the change. Caches, later iterations and stores also influence runtime.

Throughput reaches 2336.6 GFLOP/s. A row of B now loads contiguously, yet adjacent output rows still request that same span of B independently. Assigning each input to a designated loader can remove those repeated requests.

### 7.3 Cooperative loading into shared memory

Switch to 4 × 4 matrices. Four threads compute the top-left 2 × 2 outputs. In the first two k steps, each thread stages one A and one B value. The upper left loads A[0,0] and B[0,0], the upper right loads A[0,1] and B[0,1], and the bottom pair loads the second rows of both tiles.

After all four writers arrive, the upper left can compute A[0,0] × B[0,0] + A[0,1] × B[1,0]. The second product uses values staged by the upper-right and lower-left threads. Two global loads per thread supply four operands through cooperation.

Let 16 × 16 threads compute a tile of C for 16 iterations of k. If each thread fetches two numbers per iteration, that makes 8192 scalar loads. Yet the threads use just 256 distinct elements of A and 256 of B. Cooperatively loading those **512 numbers** into shared memory lets the block use each input 16 times.

![Threads stage the yellow A and B tiles in shared memory to compute the green output tile](/images/flashattention/gemm-shared.png)

*Four outputs share two input tiles. The first pass covers k = 0 and 1, the second k = 2 and 3. Both contribute to the red box.*

With a single buffer, threads wait for the tile to be filled before reading it and for all readers to finish before overwriting it. Threads at the boundary can zero-fill invalid inputs, participate in synchronization and guard the final store. Reusing the early return above could skip a load another thread needs. Hardware already coalesces and caches some global reads, and synchronization costs time. The measured gain here was about 27%.

### 7.4 One-dimensional register tiling

Version three reaches 2971.7 GFLOP/s. Inputs are on chip, yet the threads responsible for C[0,0] and C[1,0] each consume B[k,0] from shared memory. Even where broadcasts are possible, their accumulators live in different threads. Giving one thread both outputs lets one register operand serve twice.

For a 4 × 4 output use eight threads. Give each two neighboring results in one column.

![Each vertical outline assigns two outputs in one column to a thread](/images/flashattention/gemm-1d.png)

*Two outputs in a vertical rectangle share a column and therefore the same B element in every dot-product step.*

Eight threads stage a 4 × 2 tile of A and a 2 × 4 tile of B, two values per thread. For each k, a thread reads two A values and one B and updates two sums. After two k steps the inputs change while the accumulators survive. Throughput reaches 8986.1 GFLOP/s. The next column of threads still reads the same A pair.

### 7.5 Two-dimensional register tiling

Extend each thread’s assignment by one column. At fixed k take two A values and two B values. Their pairwise products update four partial sums in one small outer product.

```cpp
c00 += a0 * b0;    c01 += a0 * b1;
c10 += a1 * b0;    c11 += a1 * b1;
```

![Four threads each update a square of four outputs](/images/flashattention/gemm-2d.png)

*Four threads each own a 2 × 2 region. Each input feeds two accumulators.*

A thread updating r × c outputs loads r + c numbers from shared memory per iteration and performs r × c multiply-adds. Counting two operations per multiply-add and only FP32 input traffic at this boundary, 1 × 1, 2 × 2 and 8 × 8 tiles yield 0.25, 0.5 and 2 FLOP/byte respectively. The last case keeps 64 accumulators live. Register pressure can reduce resident warps or cause spills. We will see the same trade-off for the attention output.

Both versions produce a 4 × 4 tile. For one k, version four consumes eight sets of three operands, or 24. Version five consumes four sets of four, or 16. Both perform 16 multiply-adds. Staging the 16 input values now requires four per thread instead of two, so the loading loop must change too. Version five reaches 14243.5 GFLOP/s.

### 7.6 Vector loads and local transposition

Finally inspect one thread’s load instructions. Four scalars may take four scalar loads. Four aligned neighbors can use a single 128-bit load. In a two-dimensional tile the thread needs two B neighbors along a row and two A neighbors down a column. Row-major storage places the B pair together and the A pair a row apart.

To reuse B, a thread needs values from multiple rows of A. In the original layout, A[i,k] and A[i+1,k] are a row apart. Storing the tile as As[k][i] in shared memory makes consecutive i values adjacent at fixed k. The product remains AB.

![A tile is rearranged horizontally in shared memory for wide loads](/images/flashattention/gemm-transpose.png)

*The orange tile stores a₀₀, a₁₀, a₂₀ and a₃₀ consecutively, although they came from four separate rows.*

Coalescing concerns addresses across **different threads** executing one instruction. Vectorization lets **one thread** fetch neighboring values with a wider instruction. For example, a float4 load can fetch four consecutive FP32 values if the address is 16-byte aligned. Handle an incomplete tail separately. A wide load can reduce the instruction count while moving the same 16 bytes.

The last version reaches 18241.5 GFLOP/s. Larger per-thread tiles could cut load instructions further or exhaust registers. Compare throughput with register usage from the compiler.

### 7.7 Throughput at a fixed matrix size

![Six matrix multiplication kernels reach 306.4 to 18241.5 GFLOPS alongside a cuBLAS result of 26443.2](/images/flashattention/gemm-results.png)

*Square matrices of order 4096. Values are billions of floating-point operations per second. The final bar is cuBLAS. Ratios below use the plotted values.*

| Change | GFLOPS | Relative to previous | Share of cuBLAS |
|---|---:|---:|---:|
| One output per thread | 306.4 | — | 1.2% |
| Coalesced access | 2336.6 | 7.63× | 8.8% |
| Shared memory tiling | 2971.7 | 1.27× | 11.2% |
| 1D register tiling | 8986.1 | 3.02× | 34.0% |
| 2D register tiling | 14243.5 | 1.59× | 53.9% |
| Vectorized loads | 18241.5 | 1.28× | 69.0% |
| cuBLAS | 26443.2 | — | 100.0% |

Throughput grew **59.5 times**. The 69% figure compares two implementations in this particular test. In our attention example, the first product reduces over 64 features and the second over 4096 positions. Both shape and precision affect kernel selection, so these ratios tell us little about the speedup to expect for attention.

<a id="lab"></a>

## 8. CUDA experiments and profiling

[Download the six CUDA examples in gemm.cu](/code/flashattention/gemm.cu) · [Read on GitHub](https://github.com/yier06/yier06.github.io/blob/main/source/code/flashattention/gemm.cu)

This independent teaching program puts six work assignments in one executable. The measurements in Section 7 belong to the original experiment. The sample uses square FP32 matrices and ordinary multiply-adds without cuBLAS. Version 6 changes only the width of global loads, preserving the version 5 shared layout to isolate vectorization. This listing has not been compiled or benchmarked on a CUDA device for this article.

### 8.1 Trace the shared-memory kernel on paper

![A block row of A meets a block column of B to accumulate one tile of C](/images/flashattention/matrix-multiplication-with-shared-memory.png)

*Hold one output tile fixed. Sweep right through A and down through B. The narrow orange strips supply one dot product.*

Expand version 3 into a simple equivalent kernel. Launch 16 × 16 threads. At n = 35, the bottom-right block (2, 2) starts at (32, 32). Only its top-left 3 × 3 outputs are valid. The reduction covers 0–15, 16–31 and 32–34. Pad the final 13 missing positions with zero.

```cpp
__global__ void shared16(const float* a, const float* b, float* c, int n) {
    __shared__ float as[16][16], bs[16][16];
    int x = threadIdx.x, y = threadIdx.y;
    int r = blockIdx.y*16+y, s = blockIdx.x*16+x;
    float sum = 0;
    for (int k = 0; k < n; k += 16) {
        as[y][x] = (r<n && k+x<n) ? a[r*n+k+x] : 0;
        bs[y][x] = (s<n && k+y<n) ? b[(k+y)*n+s] : 0;
        __syncthreads();
        for (int t = 0; t < 16; ++t)
            sum += as[y][t] * bs[t][x];
        __syncthreads();
    }
    if (r<n && s<n) c[r*n+s] = sum;
}
```

Consider local thread (12, 1). Its output C[33,44] is out of bounds. Yet it loads A[33,12] in the first iteration. Local thread (0, 1) needs that exact value for C[33,32]. An early return would leave shared memory uninitialized at step 12. Output validity and participation in cooperative loading require separate decisions.

The first barrier makes the tile available before dot products start. The second prevents a fast warp overwriting data still needed by a slower warp. Both cover only the current block. Launch order in a common stream can establish dependencies between separate grid stages.

### 8.2 Why allocate an extra shared-memory column?

Consider 32 banks interleaved by 32-bit words. For a scalar warp access estimate the bank by taking the word address modulo 32. Let lane t read column zero of row t.

| Declaration | First four word offsets | Banks |
|---|---|---|
| float tile[32][32] | 0, 32, 64, 96 | 0, 0, 0, 0 |
| float tile[32][33] | 0, 33, 66, 99 | 0, 1, 2, 3 |

Distinct addresses in the same bank can split the first access into multiple passes. One extra column spreads the rows across banks. Reads of the same word can broadcast, so they do not constitute a 32-way conflict. Revisit the calculation for row reads, vector instructions and other layouts. Padding can also disrupt alignment.

### 8.3 Map register reuse to output coordinates

The sample uses T = 16 with 256 threads per block. R and C count output rows and columns per thread. Fix the block origin at (0, 0) and take x = 5 and y = 3.

| Version | Outputs per thread (row, column) | Output tile |
|---|---|---|
| v3 | (3,5) | 16 × 16 |
| v4 | (3,5), (19,5) | 32 × 16 |
| v5 and v6 | (3,5), (19,5), (3,21), (19,21) | 32 × 32 |

Why separate results by 16 positions? Adjacent x indices still select adjacent columns, and the second group starts in the next contiguous region. Computing four outputs per thread also changes grid dimensions. Keeping the v3 grid would launch redundant blocks.

Each participating v6 loader fetches four consecutive floats. Even an aligned allocation at n = 259 has a 1036-byte row stride. The second row starts 12 bytes past a 16-byte boundary. The example falls back to scalar accesses for widths indivisible by four. Test 256 or 1024 as well to exercise wide loads.

### 8.4 Check correctness before timing

```bash
nvcc -O3 -std=c++17 -arch=sm_80 -Xptxas=-v gemm.cu -o gemm
./gemm 35
./gemm 259
./gemm 256
./gemm 1024
compute-sanitizer --tool memcheck ./gemm 35
compute-sanitizer --tool racecheck ./gemm 35
ncu --set full --launch-skip 12 --launch-count 1 ./gemm 1024
```

The commands use Linux syntax. The program warms up once per version and copies results back for a double-precision CPU check. It compares every entry up to size 512 and samples 4096 positions for larger matrices. Inputs are small integers divided by 16 to expose indexing errors. General floating-point data calls for suitable relative and absolute tolerances.

Take the median of five CUDA event measurements per version, excluding transfers and CPU validation. A square product conventionally counts 2N³ FLOPs. For t milliseconds, GFLOP/s = 2N³ / (t × 10⁶). At N = 4096 the work is about 137.44 GFLOP. A hypothetical 10 ms run would deliver approximately 13,744 GFLOP/s.

The last command asks Nsight Compute to skip six launches per version for the first two versions and profile the first v3 launch. Change 12 to 24 for v5. Profilers may replay kernels. Compare event timings in a separate run.

| Observation | Next check |
|---|---|
| v2 greatly improves on v1 | Compare sectors per global load and store request against the thread mapping |
| v3 adds little | Inspect L1 and L2 hits, DRAM bytes and barrier waits together |
| v5 loses to v4 | Inspect registers per thread, spills, active warps and shared-memory conflicts |
| v6 makes no difference | Check for scalar fallback and inspect disassembly for wide loads |
| Comparing with cuBLAS | Match precision, TF32 policy, layouts, dimensions and timing boundaries |

### 8.5 From matrix multiplication to attention

So far we optimized work leading up to an output element. Who reads that output next? If its consumer only updates a much smaller result, we can extend the optimization across operators. Attention contains two matrix products separated by a softmax that needs information from the whole row.

<a id="attention"></a>

## 9. Computation and storage for one attention head

Take a sequence of N = 4096 tokens with head dimension d = 64. Consider one head in one example, without masking or dropout. Each row of Q is a query. Each row of K is a candidate key, paired with a row of content in V. Dot products score the matches. Softmax converts each row of scores to weights that sum to one. The output is a weighted sum of the values.

<div class="reg-eq"><math display="block"><mi>S</mi><mo>=</mo><mfrac><mrow><mi>Q</mi><msup><mi>K</mi><mi>T</mi></msup></mrow><msqrt><mi>d</mi></msqrt></mfrac><mo>,</mo><mspace width="0.6em"/><mi>P</mi><mo>=</mo><mi>softmax</mi><mo>(</mo><mi>S</mi><mo>)</mo><mo>,</mo><mspace width="0.6em"/><mi>O</mi><mo>=</mo><mi>P</mi><mi>V</mi></math></div>

```python
S = (Q @ K.transpose(-2, -1)) * (Q.shape[-1] ** -0.5)
P = S.softmax(dim=-1)
O = P @ V
```

Here the baseline explicitly materializes S and P. Assume scaling is folded into the first multiplication and each stage stores FP16 outputs. Internal accumulation can use FP32. A framework may fuse more operations, so three lines of Python alone cannot tell us how many kernels ran.

| Tensor | Shape | Size per tensor |
|---|---|---:|
| Q, K, V, O | 4096 × 64 | 512 KiB |
| Scores S, probabilities P | 4096 × 4096 | 32 MiB |

Where does the factor of 64 come from? A query with 64 components meets 4096 keys. Each row expands to 4096 scores before contracting to 64 output components.

![Separate kernels exchange S and P through global memory while a fused kernel consumes score tiles on chip](/images/flashattention/flow-en.svg)

*Figure 1. Orange marks matrices that survive across kernels. In green, each score tile has served its purpose by the next iteration.*

## 10. Why do kernels exchange data through global memory?

GPU streaming multiprocessors (SMs) execute thread blocks. Registers hold thread-local values, and shared memory lets threads in a block exchange data. Both are close to the execution units and limited in capacity. The SMs share a larger L2 cache backed by off-chip high-bandwidth memory (HBM).

Lifetime matters. Once the first kernel finishes, its thread blocks have retired. The next kernel may run on different SMs and cannot pick up the previous threads’ registers. Separate kernels typically hand off data through global memory addresses. **A global store is a program operation. Caching helps determine how many bytes actually cross the HBM interface.**

Follow the top-left 128 × 128 tile of scores through the three stages.

1. **Score the pairs.** A conventional matrix multiplication already uses tiles. Threads cooperate to load fragments of Q and K. With suitable layouts and types, Tensor Cores perform matrix multiply-accumulates. The kernel writes the 16,384 scores from this corner to their positions in S.
2. **Normalize the rows.** This corner holds only the first 128 scores of each row. Softmax must account for the other 3968. Threads reduce to a row maximum, subtract it, exponentiate, sum and normalize the weights, then store P. Warp shuffles can exchange partial results, with shared memory available for reductions across warps.
3. **Accumulate content.** The second matrix multiplication reads this tile of probabilities and multiplies it by the first 128 rows of V. The other column tiles contribute to the very same output rows.

Count each input once and each output once per stage, temporarily ignoring reloads within kernels.

| Stage | Read MiB | Write MiB | Total MiB |
|---|---:|---:|---:|
| QKᵀ / √d | 1 | 32 | 33 |
| Softmax | 32 | 32 | 64 |
| PV | 32.5 | 0.5 | 33 |
| Total | 65.5 | 64.5 | 130 |

Writing and reading S and P once each accounts for 4 × 32 = **128 MiB**. Overwriting S with P in place can save allocated space while leaving those four logical transfers intact. Memory footprint and traffic answer different questions.

### Would switching both matrix multiplications to cuBLAS save those 128 MiB?

The traffic remains as long as the three stages exchange full S and P matrices.

Even an efficient first GEMM still writes all of S. Passing a score tile directly to softmax inside the same thread block presents a mathematical problem. **Partial sums from a GEMM can be added directly. Probabilities normalized independently in separate tiles cannot simply be concatenated.** What should the accumulator hold instead?

## 11. What can we keep before finishing a row?

Split [1, 2, 3, 4] into [1, 2] and [3, 4]. Applying softmax separately gives approximately [0.269, 0.731] twice. Concatenating gives a sum of two. Dividing by two would still assign half the mass to each tile. Every score in the second tile exceeds its counterpart by two, so that tile deserves e² times the mass of the first.

Change the order of operations. Write one output row as a vector numerator U divided by a scalar denominator ℓ. Let sⱼ be a scaled score, vⱼ its value vector and m the largest score seen so far.

<div class="reg-eq"><math display="block"><mi>O</mi><mo>=</mo><mfrac><mrow><msub><mo>∑</mo><mi>j</mi></msub><msup><mi>e</mi><mrow><msub><mi>s</mi><mi>j</mi></msub><mo>−</mo><mi>m</mi></mrow></msup><msub><mi>v</mi><mi>j</mi></msub></mrow><mrow><msub><mo>∑</mo><mi>j</mi></msub><msup><mi>e</mi><mrow><msub><mi>s</mi><mi>j</mi></msub><mo>−</mo><mi>m</mi></mrow></msup></mrow></mfrac><mo>=</mo><mfrac><mi>U</mi><mi>ℓ</mi></mfrac></math></div>

Multiplying numerator and denominator by the same positive factor preserves their ratio. Subtracting m keeps every exponent nonpositive and avoids overflow. When a new tile arrives, set m′ to the larger of m and the new tile maximum. Every old score obeys the same identity.

<div class="reg-eq"><math display="block"><msup><mi>e</mi><mrow><mi>s</mi><mo>−</mo><mi>m</mi><mo>′</mo></mrow></msup><mo>=</mo><msup><mi>e</mi><mrow><mi>s</mi><mo>−</mo><mi>m</mi></mrow></msup><mo>·</mo><msup><mi>e</mi><mrow><mi>m</mi><mo>−</mo><mi>m</mi><mo>′</mo></mrow></msup></math></div>

The last factor is independent of the old score s. Rescale the two running sums once, then include the new tile. The sums below run only over incoming entries.

```text
α  = exp(m − m′)
wⱼ = exp(sⱼ − m′)
ℓ′ = α ℓ + Σ wⱼ
U′ = α U + Σ wⱼ vⱼ
```

If the new maximum is smaller, α = 1 and the old contributions stay unchanged. Even when the maximum increases, only **d + 2 numbers** need to persist per row. At d = 64 that is 66 numbers after 128 keys and still 66 after 4096. Temporary working tiles are additional.

## 12. Work through four scores

Let V = [10, 20, 30, 40], using scalar values for now. The first tile uses 2 as its reference, giving unnormalized weights [e⁻¹, 1]. The second raises the maximum to 4, so both old weights scale by e⁻² ≈ 0.135335.

![The first two weights shrink from 0.368 and 1 to 0.050 and 0.135 when the maximum changes](/images/flashattention/weights-en.svg)

*Figure 2. Both orange bars shrink by the same factor. The illustration expands the old weights for clarity. The program rescales only the two accumulated sums.*

| Scores processed | m | ℓ | U |
|---|---:|---:|---:|
| [1, 2] | 2 | 1.367879 | 23.678794 |
| Old contribution at reference 4 | 4 | 0.185122 | 3.204576 |
| Include [3, 4] | 4 | 1.553002 | 54.240960 |

The last step adds 30 × e⁻¹ + 40 to the numerator and e⁻¹ + 1 to the denominator. The output is about **34.9265**. The first tile owns only 0.185122 / 1.553002 ≈ 11.92% of the total weight, which explains why averaging the two local answers fails.

## 13. What does one GPU thread block do?

Follow the forward loop order in Section 3 of FlashAttention-2. Take 128 rows of Q and 128 rows of K with their corresponding values at a time. The 4096 queries form 32 groups. Each independently produces 128 output rows. Real kernels tune tile sizes to register limits, shared memory and head dimension.

![Independent thread blocks scan key tiles horizontally for different groups of queries](/images/flashattention/tiles-en.svg)

*Figure 3. A horizontal scan shares one set of row statistics. Rows can run concurrently. Only part of the grid is shown. Green marks the current tile for illustration. Blocks need no lockstep progress.*

**Keep the queries resident.** A thread block loads Qᵢ on chip for reuse throughout the loop. A 128 × 64 FP16 query tile occupies 16 KiB. Each row needs a maximum and a denominator. A 128 × 64 output accumulator takes 32 KiB in FP32, with another 1 KiB for the two FP32 row statistics. Threads share the work of holding these values.

**Score a tile.** Load Kⱼ and Vⱼ, each 16 KiB. The first matrix multiply produces 128 × 128 scores. Threads find row maxima, compute correction factors and form unnormalized weights E. These weights use the current maximum as their reference. Division by the final denominator can wait.

**Consume the weights immediately.** The second multiply computes E Vⱼ, bringing the shape back to 128 × 64. Add this to the accumulator already scaled by α. The score and weight tiles have now served their purpose. The next iteration can overwrite them. After 32 key/value tiles, divide each row by ℓ and store 16 KiB of Oᵢ.

Capacity matters. Even one full FP32 score tile would take 64 KiB. Threads hold matrix fragments, with registers and shared memory playing distinct roles. The logical matrices need not all coexist in shared memory. Oversized tiles can reduce the number of resident blocks per SM or cause register spills, sending local data back through the memory hierarchy.

### What role does the same tile play in each product?

Recall the register tiles in Section 7. Follow query zero and output channel zero. The first iteration visits keys 0–127 and the second visits keys 128–255. They produce distinct scores but update the same output channel.

| Product | Shapes in one iteration | Reduction axis | What happens next |
|---|---|---|---|
| Qᵢ Kⱼᵀ | (128 × 64) × (64 × 128) | 64 features | Use scores for row statistics and E |
| E Vⱼ | (128 × 128) × (128 × 64) | 128 keys | Retain contributions to 128 × 64 outputs |

Each product takes 128 × 128 × 64 = 1,048,576 multiply-adds. The first creates a fresh score tile each time. The second updates the same output tile. Suppose the second iteration raises one row's maximum from 2 to 4. Scale all 64 components of its old accumulator by exp(2 − 4) ≈ 0.1353 before adding the new contribution. Apply the same correction to the denominator. The first 128 scores can disappear while their contribution survives.

GEMM tiling lets inputs serve multiple operations on chip. Online softmax lets scores finish their last operation there. Actual Tensor Core instructions distribute matrix fragments across cooperating threads. The 2 × 2 per-thread example illustrates reuse without prescribing that thread layout.

### Why change the division of work between warps?

Algorithm 1 in the original paper places key/value tiles in the outer loop. It holds K and V fixed while updating partial outputs for different query tiles. Version 2 puts queries on the outside, exposing more independent thread blocks along a long sequence even with a small batch and few heads.

Within a block, suppose four warps each own different keys. They contribute to the same output rows and must communicate to combine results. Split the queries across those warps instead, share K and V, and each warp can finish its own rows. This reduces cross-warp shared-memory traffic and synchronization. Version 2 also delays output normalization until the end to avoid repeated divisions.

Two buffers can overlap transfers and arithmetic. While one supplies the current computation, asynchronously prefetch the next K and V into the other. If loading takes five time units and computing takes eight, four serial iterations take 52. An ideal pipeline takes 5 + 4 × 8 = 37. The byte count stays constant while exposed waiting time drops. Extra buffers also consume on-chip space.

## 14. How much traffic disappears? Pick a boundary first

The 130 MiB counted earlier describes transfers at three operator boundaries. At the fused operator boundary, reading Q, K and V and writing O adds up to just 2 MiB. That misses requests from different blocks for the same data.

Follow one row of Figure 3. One thread block reads 16 KiB of Q, scans 512 KiB each of K and V, then writes 16 KiB of O. Across 32 blocks that gives **33 MiB** of requests. Halve the query tile to 64 rows and 64 scans now request **65 MiB** for the same mathematics. Assume each input is loaded once within a block and ignore auxiliary statistics and extra transactions.

| Quantity | Counting boundary | What does it tell us? |
|---|---|---|
| 130 MiB | Three operator interfaces | How much data crosses stages? |
| 2 MiB | Fused operator interface | How large are the unique inputs and output? |
| 33 MiB | Requests from 128-row thread blocks | What happens when K and V are requested repeatedly? |
| Measured HBM bytes | Memory interface | How much traffic reaches device memory after caching? |

**Dividing 130 by 33 cannot predict speedup.** Conventional matrix multiplies reload tiles too. Repeated requests for K and V may hit L2, especially when the two together occupy just 1 MiB. Concurrent heads, batch size and scheduling can all change cache behavior.

### A Roofline view of bandwidth

The two matrix multiplications account for about 4N²d operations, or 4.295 GFLOPs counting two operations per multiply-add. For HBM arithmetic intensity, divide operations by **the HBM bytes measured during the same execution**. Halving that traffic at roughly constant work doubles the arithmetic supported per HBM byte.

With peak bandwidth B and peak throughput F at the relevant precision, even perfect overlap needs at least the larger of bytes / B and operations / F. Exponentials, reductions, synchronization and limited parallelism can push the runtime higher.

![A100 forward and backward traffic drops from 40.3 to 4.4 GB and runtime from 41.7 to 7.3 ms](/images/flashattention/measure-en.svg)

*Figure 4. HBM traffic and runtime use separate horizontal scales.*

The authors measured forward and backward together on an A100 with batch size 64, 16 heads, sequence length 1024 and head dimension 64. The baseline moved about 9.16 times as many HBM bytes and took about 5.71 times as long. This is a different configuration from our single-head, 4096-token forward example. The gap between those ratios also illustrates how much other work remains.

## 15. Why recompute scores in the backward pass?

Given the output gradient dO, the value gradient is dV = Pᵀ dO. We discarded P. Save one extra number per row during the forward pass, L = m + log ℓ. Backward can reload tiles of Q and K, recompute the scaled scores and recover local probabilities with exp(sⱼ − L). We still assume no dropout.

For 4096 rows, FP32 statistics take 16 KiB against 32 MiB for the FP16 probability matrix. That factor of 2048 compares only those two objects. Training still needs tensors including Q, K, V and O.

A second identity saves a row reduction. Let g be the gradient of one output row. Each probability gradient is the dot product of g with its value vector vⱼ. The weighted sum needed by the softmax derivative simplifies as follows.

<div class="reg-eq"><math display="block"><mo>∑</mo><msub><mi>p</mi><mi>j</mi></msub><mo>(</mo><mi>g</mi><mo>·</mo><msub><mi>v</mi><mi>j</mi></msub><mo>)</mo><mo>=</mo><mi>g</mi><mo>·</mo><mo>(</mo><mo>∑</mo><msub><mi>p</mi><mi>j</mi></msub><msub><mi>v</mi><mi>j</mi></msub><mo>)</mo><mo>=</mo><mi>g</mi><mo>·</mo><mi>O</mi></math></div>

One length-d dot product now lets each tile compute its score gradients pⱼ × (g · vⱼ − g · O). Reusing the forward output avoids another scan of the entire probability row for this weighted sum. Recomputing scores buys a reduction in memory traffic.

## 16. Test a partial final tile with NumPy

Use 137 queries and 259 keys with two-dimensional values. The code handles all queries together and tiles the key dimension. It checks the recurrence. It cannot simulate GPU register allocation or measure kernel speed.

```python
import numpy as np

def tiled(q, k, v, block):
    m = np.full((len(q), 1), -np.inf)
    den = np.zeros_like(m)
    num = np.zeros((len(q), v.shape[1]))
    for j in range(0, len(k), block):
        sl = slice(j, j + block)
        s = (q @ k[sl].T) / np.sqrt(q.shape[1])
        new = np.maximum(m, s.max(axis=1, keepdims=True))
        alpha = np.exp(m - new)
        w = np.exp(s - new)
        num = alpha * num + w @ v[sl]
        den = alpha * den + w.sum(axis=1, keepdims=True)
        m = new
    return num / den

rng = np.random.default_rng(42)
q = rng.normal(size=(137, 64))
k = rng.normal(size=(259, 64))
v = rng.normal(size=(259, 2))
s = (q @ k.T) / np.sqrt(q.shape[1])
w = np.exp(s - s.max(axis=1, keepdims=True))
ref = (w / w.sum(axis=1, keepdims=True)) @ v

for block in (1, 32, 128, 259):
    out = tiled(q, k, v, block)
    np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)
    print(block, np.max(np.abs(out - ref)))
```

With a tile size of one, each step sees a single key. At 128, the final tile holds only three keys. At 259, everything fits in one iteration. The same update handles all three extremes. The example uses NumPy’s double precision. GPU mixed precision and different reduction orders change rounding, so choose a suitable tolerance there. Masked variants also need to handle fully masked rows within a tile to avoid subtracting two negative infinities.

## 17. When can image matching discard the correlation matrix?

Two images each have 128 × 128 feature locations with 64 components per descriptor. Global matching produces 16,384 × 16,384 similarities. One FP16 correlation matrix alone takes **512 MiB**.

If each source point only needs its expected target position, use source features as Q, target features as K and target coordinates (x, y) as V. Preserve the model’s temperature and feature normalization. Each tile updates the weighted horizontal and vertical sums, the denominator and the maximum. The 16,384 × 2 output coordinates occupy just 128 KiB even in FP32. The NumPy example is a small version of this shape.

If two candidates each have half the mass, their expected position lies between them. A later stage that needs both peaks or repeatedly samples a correlation volume loses information if we keep only coordinates. Consider retaining candidates, recomputing on demand or storing the correlations. A specific GPU kernel may also impose shape constraints on two-dimensional values.

A useful optimization question is **what information will the next operator need, and how long must we keep it?** Dense attention still evaluates every valid query-key pair, keeping the main arithmetic cost at O(N²d). When the consumer needs only a weighted sum, each score can finish its last job on chip.

## References

- [Keter, CUDA fundamentals](https://cuda.keter.top/prev_concept/) covers the execution model, thread hierarchy and matrix multiplication.
- [NVIDIA, CUDA C++ Programming Guide 12.6](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html) supplies the CPU/GPU comparison, grid, block scheduling, memory and tiled matrix product diagrams.
- [NVIDIA, Ampere Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/), figures 4 and 5 show the full GA100 and one SM.
- NVIDIA’s [Ampere tuning guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html#occupancy), [coalescing guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory) and [vectorized memory access example](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/) cover resource limits and memory instructions.
- [AI算法工程师Power, GPU matrix multiplication optimization](https://www.bilibili.com/video/BV14uSHB8E56/) provides the progression, frames and benchmark data in Section 7. Frame times are 02:27, 04:55, 05:25, 06:23, 07:03, 08:52, 10:37 and 11:33.

- [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) derives the running maximum and normalizer.
- [FlashAttention](https://arxiv.org/abs/2205.14135) presents tiled computation in Algorithm 1. Figure 4 here uses data from the left panel of its Figure 2.
- [FlashAttention-2](https://arxiv.org/abs/2307.08691) explains query parallelism and warp partitioning in Section 3.
