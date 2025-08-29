/*
 * Copyright (c) 2025, Osayamen Jonathan Aimuyo
 * All rights reserved.
 *
 * This file is part of the Kleos Project and is licensed under the BSD 3-Clause License.
 * See the LICENSE file in the root directory for full terms.
 */

//
// Created by oja7 on 11/17/24.
//

#ifndef SCHEDULER_CUH
#define SCHEDULER_CUH

#include <cub/cub.cuh>
#include <cutlass/array.h>

#include "../atomics.cuh"
#include "../types.cuh"

namespace kleos::scheduler {
    // Schedule tasks to processors
    // processors: total number of processors available
    // dqt: dispatch queue type (default is stride)
    // WSet: work set type (must be register variable)
    template<
        unsigned int processors,
        DQType dqt = DQType::stride,
        typename WSet
    >
    requires(processors > 0 && isRegisterV<WSet>)
    __device__ __forceinline__
    void schedule(WSet& wSet, const uint& cSetB,
    const uint& canSchedule, const uint& qIdx, uint& lRQIdx,
    const uint& gRQIdx, uint* __restrict__ const& rQ,
    TQSignal* __restrict__ const& pDB) {
        auto sig = TQSignal{0U, 0U}; // Initialize signal with zeros
        
        // Main scheduling loop for complete work sets
        for (uint k = 0; k < cSetB; ++k) {
            // Fill work set with processor IDs from ready queue
            #pragma unroll
            for (uint l = 0; l < WSet::kElements; ++l) {
                wSet[l] = rQ[(gRQIdx + lRQIdx++) % processors];
            }
            
            // Signal each processor in work set
            #pragma unroll
            for (uint l = 0; l < WSet::kElements; ++l) {
                // Generate signal for this task
                sig.encodeSig(DQ::next<dqt>(qIdx, k * WSet::kElements + l));
                // Send signal to processor's doorbell
                signalPayload(pDB + wSet[l], &sig);
            }
        }
        
        // Handle residual tasks that don't fill a complete work set
        const auto residue = canSchedule - cSetB * WSet::kElements;
        #pragma unroll
        for (uint l = 0; l < WSet::kElements; ++l) {
            if (l < residue) {
                // Assign residual tasks to processors
                wSet[l] = rQ[(gRQIdx + lRQIdx++) % processors];
            }
        }
        
        // Signal processors for residual tasks
        #pragma unroll
        for (uint l = 0; l < WSet::kElements; ++l) {
            if (l < residue) {
                // Generate signal for residual task
                sig.encodeSig(DQ::next<dqt>(qIdx, cSetB * WSet::kElements + l));
                // Send signal to processor's doorbell
                signalPayload(pDB + wSet[l], &sig);
            }
        }
    }

    // Main scheduler loop that coordinates task distribution to processors
    // processors: total number of processors
    // sL: number of subscriber queues per warp
    // wS: warp size (default 32)
    // blockQStride: stride between queues in a block
    template<
        unsigned int processors,
        unsigned int sL = (THREADS - WARP_SIZE) / WARP_SIZE,
        unsigned int wS = WARP_SIZE,
        unsigned int blockQStride = ACC::TNx::value,
        typename WarpScan = cub::WarpScan<uint>,
        typename SQState,
        typename TQState,
        typename WSet
    >
    requires (processors > 0 && wS == 32 &&
        isRegisterV<SQState> && isRegisterV<TQState> && isRegisterV<WSet>)
    __device__ __forceinline__
    void schedulerLoop(SQState& sQState, TQState& tqState, WSet& wSet,
        const unsigned int& tQOffset,
        const unsigned int& gTbO,
        uint& lTt, uint& processorTally,
        uint& gRQIdx, uint& scheduled,
        typename WarpScan::TempStorage* __restrict__ const& wSt,
        unsigned int* __restrict__ const& sQ,
        uint* __restrict__ const& rQ,
        TQSignal* __restrict__ const& pDB,
        const bool& isMedley = false) {
        uint queueSlot;
        uint taskTally;
        
        // Calculate total tasks and initial queue slot using warp scan
        WarpScan(wSt[0]).InclusiveSum(lTt, queueSlot, taskTally);
        __syncwarp(); // Ensure all threads in warp are synchronized
        queueSlot -= lTt; // Adjust queue slot to get starting index
        auto prefixTaskSum = 0U; // Cumulative sum of scheduled tasks
        constexpr auto pL = processors / wS; // Processors per warp
        
        // Main scheduling loop while there are tasks to schedule
        while (taskTally) {
            // Find available processors if none are currently known
            while (!processorTally) {
                // Scan processor queue to identify ready processes
                // 扫描处理器队列检查就绪状态
                uint lPt = 0U; // Local processor tally
                #pragma unroll
                for (uint j = 0; j < pL; ++j) {
                    // Check if processor is ready by atomic exchange
                    const auto readiness = atomicExch(sQ + (j * wS + threadIdx.x),
                        observed) == ready;  // ← 这里检查处理器状态
                    lPt += readiness;
                    sQState[j] = readiness; // Store readiness state
                }
                // Handle remaining processors that don't fit evenly in warps
                if (threadIdx.x < processors - pL * wS) {
                    const auto readiness = atomicExch(sQ + (pL * wS + threadIdx.x),
                        observed) == ready;
                    lPt += readiness;
                    sQState[pL] = readiness;
                }
                
                // Aggregate processor tally across the warp
                uint startIdx;
                WarpScan(wSt[1]).InclusiveSum(lPt, startIdx, processorTally);
                startIdx -= lPt;
                
                // Write ready processor IDs to the ready queue (rQ)
                const auto qSIdx = gRQIdx + prefixTaskSum;
                #pragma unroll
                for (uint j = 0; j < SQState::kElements; ++j) {
                    if (sQState[j]) {
                        // Store processor ID in ready queue
                        rQ[(qSIdx + startIdx++) % processors] = j * wS + threadIdx.x;
                    }
                }
                
                if (processorTally) {
                    // Ensure writes to rQ are visible to all threads in warp
                    __syncwarp();
                }
            }
            
            // Schedule tasks to available processors
            const auto tasks = cute::min(processorTally, taskTally);
            prefixTaskSum += tasks;
            scheduled += tasks;
            processorTally -= tasks;
            taskTally -= tasks;
            
            // Schedule tasks if current thread has tasks to schedule
            if (lTt > 0 && queueSlot < prefixTaskSum) {
                auto tasksToSchedule = umin(lTt, prefixTaskSum - queueSlot);
                lTt -= tasksToSchedule;
                
                // Handle subscriber queues (Medley mode)
                if (isMedley) {
                    if constexpr (sL > 0) {
                        #pragma unroll
                        for (uint j = 0; j < sL; ++j) {
                            if (tqState[j].tasks > 0 && tasksToSchedule) {
                                // Calculate number of tasks that can be scheduled from this queue
                                const auto canSchedule = cute::min(tasksToSchedule, tqState[j].tasks);
                                const auto qIdx = DQ::next(j * wS + threadIdx.x, tqState[j].tQTail);
                                tasksToSchedule -= canSchedule;
                                tqState[j].tasks -= canSchedule;
                                // Update queue tail for next scheduling pass
                                tqState[j].tQTail += canSchedule;
                                const auto cSetB = canSchedule / WSet::kElements;
                                // Call schedule function to dispatch tasks
                                schedule<processors>(wSet, cSetB, canSchedule, qIdx,
                                    queueSlot, gRQIdx, rQ, pDB);
                            }
                        }
                    }
                }
                
                // Handle regular task queues
                #pragma unroll
                for (uint j = sL; j < TQState::kElements; ++j) {
                    if (tqState[j].tasks && tasksToSchedule) {
                        const auto canSchedule = cute::min(tasksToSchedule, tqState[j].tasks);
                        // Calculate queue head position
                        const auto qHead = (wS * (gTbO + (j - sL)) + threadIdx.x) * blockQStride + tqState[j].tQTail;
                        const auto qIdx = tQOffset + qHead;
                        tasksToSchedule -= canSchedule;
                        tqState[j].tasks -= canSchedule;
                        // Update queue tail for partial scheduling
                        tqState[j].tQTail += canSchedule;
                        const auto cSetB = canSchedule / WSet::kElements;
                        // Call schedule function with block queue type
                        schedule<processors, DQType::block>(wSet, cSetB, canSchedule,
                            qIdx, queueSlot, gRQIdx, rQ, pDB);
                    }
                }
            }
        }
        
        // Reset queue tails after scheduling is complete
        #pragma unroll
        for (uint j = sL; j < TQState::kElements; ++j) {
            tqState[j].tQTail = 0;
        }
        
        // Update global ready queue index
        gRQIdx = (gRQIdx + prefixTaskSum) % processors;
    }

    // Processor Interrupt scheduler (sPI)
    // Handles scheduling of interrupt signals to processors
    // processors: total number of processors
    // wS: warp size (default 32)
    template<
        unsigned int processors,
        unsigned int wS = WARP_SIZE,
        typename WarpScan = cub::WarpScan<uint>,
        typename SQState
    >
    __device__ __forceinline__
    void sPI(SQState& sQState,
        unsigned int* __restrict__ const& rQ,
        uint* __restrict__ const& sQ,
        TQSignal* __restrict__ const& pDB,
        uint& gRQIdx,
        typename WarpScan::TempStorage* __restrict__ const& wSt,
        uint* __restrict__ scratch, // scratchpad pre-filled with 1s (1 = needs interrupt)
        const uint& processorTally) {
        // Ensure state type is uint
        static_assert(cuda::std::is_same_v<typename SQState::value_type, uint>);
        __syncwarp(); // Synchronize all threads in warp
        
        // Prepare interrupt signal (type=0, value=1)
        constexpr auto sig = TQSignal{0U, 1U};
        
        // Calculate number of processors to handle per thread
        const auto tS = processorTally / wS + (threadIdx.x < processorTally % wS);
        
        // Calculate new ready queue index with wrap-around
        const auto gRO = gRQIdx + (threadIdx.x * (processorTally / wS) +
            cute::min(threadIdx.x, processorTally % wS));
        gRQIdx = gRO % processors;
        
        // Load processor IDs from ready queue into registers
        #pragma unroll
        for (uint i = 0; i < SQState::kElements; ++i) {
            if (i < tS) {
                sQState[i] = rQ[(gRQIdx + i) % processors];
            }
        }
        
        // Send interrupt signals to processors
        #pragma unroll
        for (uint i = 0; i < SQState::kElements; ++i) {
            if (i < tS) {
                const auto pid = sQState[i];
                // Send interrupt signal to processor's doorbell
                signalPayload(pDB + pid, &sig);
                // Mark processor as interrupted in scratchpad
                scratch[pid] = 0U;
            }
        }
        
        __syncwarp(); // Ensure all interrupts are processed
        
        // Consolidate findings from scratchpad and populate new ready queue
        constexpr auto pL = processors / wS; // Processors per warp
        uint uI = 0U; // Uninterrupted processor count
        
        // Load scratchpad status into registers
        #pragma unroll
        for (uint i = 0; i < pL; ++i) {
            sQState[i] = scratch[i * wS + threadIdx.x];
        }
        // Handle remaining processors that don't fit evenly in warps
        if (threadIdx.x < processors % wS) {
            sQState[pL] = scratch[pL * wS + threadIdx.x];
        }

        // Count uninterrupted processors
        #pragma unroll
        for (uint i = 0; i < pL; ++i) {
            uI += sQState[i];
        }
        if (threadIdx.x < processors % wS) {
            uI += sQState[pL];
        }

        // Calculate total pending processors and starting index
        uint startIdx;
        uint pending;
        WarpScan(*wSt).InclusiveSum(uI, startIdx, pending);
        startIdx -= uI;
        
        // Enqueue all pending processors into ready queue
        #pragma unroll
        for (uint i = 0; i < pL; ++i) {
            if (sQState[i]) {
                rQ[startIdx++] = i * wS + threadIdx.x;
            }
        }
        if (threadIdx.x < processors % wS && sQState[pL]) {
            rQ[startIdx] = pL * wS + threadIdx.x;
        }
        
        __syncwarp(); // Ensure ready queue updates are visible
        
        // Prepare for second phase of interrupt handling
        auto remaining = pending / wS + (threadIdx.x < pending % wS);
        cuda::std::array<uint, SQState::kElements> pids{};
        
        // Load processor IDs from ready queue into registers
        #pragma unroll
        for (uint i = 0; i < SQState::kElements; ++i) {
            const auto idx = i * wS + threadIdx.x;
            sQState[i] = idx < pending;
            if (sQState[i]) {
                pids[i] = rQ[idx];
            }
        }

        // Process remaining interrupts
        while (remaining) {
            #pragma unroll
            for (uint j = 0; j < SQState::kElements; ++j) {
                if (sQState[j]) {
                    const auto pid = pids[j];
                    // Check if processor is ready for interrupt
                    const auto isReady = atomicExch(sQ + pid, observed) == ready;
                    sQState[j] = !isReady;
                    if (isReady) {
                        // Send interrupt and decrement remaining count
                        remaining -= 1;
                        signalPayload(pDB + pid, &sig);
                    }
                }
            }
        }
    }
    // Main scheduler entry point (start function)
    // processors: total number of processors
    // subscribers: number of subscriber queues (default SUBSCRIBERS)
    template<
        unsigned int processors,
        unsigned int subscribers = SUBSCRIBERS,
        typename WST
    >
    requires(processors > 0 && cuda::std::is_same_v<WST, cub::WarpScan<uint>::TempStorage>)
    __device__ __forceinline__
    void start(WST* __restrict__ const& wSt,
        uint* __restrict__ const& interruptScratch,
        BitSet* __restrict__ const& bitSet,
        const unsigned int& sO, // scheduler offset
        const unsigned int& gtQCL, // global task queue count limit
        unsigned int* __restrict__ const& sInterrupts, // subscriber interrupts
        unsigned int* __restrict__ const& tQHeads, // task queue heads (shared)
        unsigned int* __restrict__ const& gtQHeads, // global task queue heads
        unsigned int* __restrict__ const& taskBound, // task bound (shared)
        unsigned int* __restrict__ const& rQ, // ready queue (shared)
        unsigned int* __restrict__ const& sQ, // status queue (global)
        TQSignal* __restrict__ const& pDB) { // processor doorbells (global)
        
        uint scheduled = 0U; // Total tasks scheduled
        constexpr auto wS = 32U; // Warp size
        constexpr auto sQsL = cute::ceil_div(processors, wS);
        static_assert(sQsL <= 32); // Ensure we don't exceed register capacity

        // Validate subscribers configuration
        static_assert(subscribers % wS == 0);
        constexpr auto sL = subscribers / wS; // Subscriber queues per warp
        
        // Initialize register buffers
        constexpr auto dQL = 2; // Default queue limit
        constexpr auto wSz = 16U; // Work set size
        constexpr auto bSw = sizeof(uint) * 8U; // Bitset width
        static_assert(dQL <= bSw);
        
        // Register state containers
        cutlass::Array<TQState, dQL + sL> tqState{}; // Task queue state
        cutlass::Array<uint, sQsL> sQState{}; // Status queue state
        cutlass::Array<uint, wSz> wSet{}; // Work set
        
        // Initialize states
        tqState.fill({0U,0U});
        sQState.fill(0U);
        
        const uint dT = gtQCL / (wS * dQL); // Default task distribution
        
        uint gRQIdx = 0U; // Global ready queue index
        uint processorTally = processors; // Initially all processors available
        
        // Load initial task bound
        auto tTB = atomicLoad<cuda::thread_scope_block>(taskBound);
        
        // Main scheduling loop
        while (scheduled < tTB) {
            // Scan task queues for new tasks
            uint lTt = 0U; // Local task tally
            #pragma unroll
            for (uint i = 0; i < sL; ++i) {
                const auto tasks = atomicLoad<cuda::thread_scope_block>(tQHeads +
                    (i * wS + threadIdx.x)) - tqState[i].tQTail;
                tqState[i].tasks = tasks;
                lTt += tasks;
            }

            // Task queue organization as 3-D tensor (B, Q, T)
            if (dT > 0) {
                auto sBS = bitSet[threadIdx.x];
                // First pass - handle special case (i=0)
                #pragma unroll
                for (uint j = sL; j < decltype(tqState)::kElements; ++j) {
                    const auto pJ = j - sL;
                    if (const auto isVisited = sBS.get(pJ % bSw); !isVisited) {
                        const auto qIdx = wS * pJ + threadIdx.x;
                        const auto tasks = atomicExch(gtQHeads + qIdx, tQHeadGroundState);
                        if (tasks) {
                            sBS.set(pJ % bSw);
                        }
                        tqState[j].tasks = tasks;
                        lTt += tasks;
                    }
                }
                bitSet[threadIdx.x] = sBS;
                
                // Schedule observed tasks (first pass)
                schedulerLoop<processors>(sQState, tqState, wSet, sO, 0, lTt,
                    processorTally, gRQIdx, scheduled,
                    wSt, sQ, rQ, pDB, true);

                // Subsequent passes (i=1..dT-1)
                for (uint i = 1; i < dT; ++i) {
                    const uint sBIdx = threadIdx.x + (i * dQL / bSw) * wS;
                    sBS = bitSet[sBIdx];
                    #pragma unroll
                    for (uint j = sL; j < decltype(tqState)::kElements; ++j) {
                        const auto pJ = j - sL;
                        const uint bIdx = (i * dQL + pJ) % bSw;
                        if (const auto isVisited = sBS.get(bIdx); !isVisited) {
                            const auto qIdx = wS * (dQL * i + pJ) + threadIdx.x;
                            const auto tasks = atomicExch(gtQHeads + qIdx, tQHeadGroundState);
                            if (tasks) {
                                sBS.set(bIdx);
                            }
                            tqState[j].tasks = tasks;
                            lTt += tasks;
                        }
                    }
                    bitSet[sBIdx] = sBS;
                    // Schedule observed tasks
                    schedulerLoop<processors>(sQState, tqState, wSet, sO, i * dQL,
                        lTt, processorTally, gRQIdx, scheduled,
                        wSt, sQ, rQ, pDB);
                }
            }
            
            // Handle residual tasks that don't fit in the main distribution
            if (threadIdx.x < gtQCL - dT * dQL * wS) {
                const uint sBIdx = threadIdx.x + (dT * dQL / bSw) * wS;
                auto sBS = bitSet[sBIdx];
                #pragma unroll
                for (uint j = sL; j < decltype(tqState)::kElements; ++j) {
                    const auto pJ = j - sL;
                    if (const auto qIdx = wS * (dQL * dT + pJ) + threadIdx.x; qIdx < gtQCL) {
                        const uint bIdx = (dT * dQL + pJ) % bSw;
                        if (const auto isVisited = sBS.get(bIdx); !isVisited) {
                            const auto tasks = atomicExch(gtQHeads + qIdx, tQHeadGroundState);
                            if (tasks) {
                                sBS.set(bIdx);
                            }
                            tqState[j].tasks = tasks;
                            lTt += tasks;
                        }
                    }
                }
                bitSet[sBIdx] = sBS;
            }
            
            // Schedule any remaining tasks
            schedulerLoop<processors>(sQState, tqState, wSet, sO, dQL * dT,
                lTt, processorTally, gRQIdx, scheduled,
                wSt, sQ, rQ, pDB, dT == 0);

            // Update task bound (only thread 0)
            if (!threadIdx.x) {
                tTB = atomicLoad<cuda::thread_scope_block>(taskBound);
            }
            tTB = __shfl_sync(0xffffffff, tTB, 0); // Broadcast to all threads
        }
        
        // Interrupt subscribers to notify completion
        static_assert(subscribers % wS == 0);
        #pragma unroll
        for (uint i = 0; i < sL; ++i) {
            const auto sid = i * wS + threadIdx.x;
            atomicExch_block(sInterrupts + sid, 1U);
        }
        
        // Interrupt any remaining processors
        sPI<processors, wS>(sQState, rQ, sQ, pDB, gRQIdx, wSt, interruptScratch, processorTally);
    }
}
#endif //SCHEDULER_CUH
