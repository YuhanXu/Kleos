/*
 * Copyright (c) 2025, Osayamen Jonathan Aimuyo
 * All rights reserved.
 *
 * This file is part of the Kleos Project and is licensed under the BSD 3-Clause License.
 * See the LICENSE file in the root directory for full terms.
 */

/**
 * @file moe.cuh
 * @brief Mixture of Experts (MoE) core implementation
 * 
 * This file contains the core implementation of the Mixture of Experts architecture,
 * including:
 * - State management functions
 * - Device-side forward pass kernel
 * - Host-side forward pass wrappers
 * - Performance benchmarking utilities
 * 
 * The implementation supports both single-expert and multi-expert modes.
 */

#ifndef KLEOS_MOE_CUH
#define KLEOS_MOE_CUH

#include "../arch.cuh"
#include "../debug.cuh"
#include "../os/os.cuh"
#include "../os/processor/processor.cuh"
#include "fffn.cuh"
#include "gate.cuh"
#include "../telemetry.cuh"

namespace kleos::moe{
    /**
     * @brief Clear internal state buffers
     * @tparam threads Number of threads per block
     * @tparam blocks Number of blocks
     * @tparam processors Number of processor blocks
     * @tparam c Combine mode (multithreaded or singlethreaded)
     * @tparam jT Job type (training or inference)
     * @tparam OZ Output size
     * @tparam Element Element type
     * @param outP Output buffer pointer
     * 
     * This function clears all internal state buffers including:
     * - Output buffer
     * - Loss buffers (in training mode)
     * - Processor doorbells
     * - Queue heads and states
     */
    template<
        uint threads,
        uint blocks,
        uint processors,
        CombineMode c,
        JobType jT,
        uint OZ,
        typename Element
    >
    __device__ __forceinline__
    void clearState(Element* __restrict__ const& outP) {
        // A barrier must occur after below otherwise, undefined behavior results.
        auto* __restrict__ pDB = bookkeeping.pDB();        // Processor DoorBells (处理器门铃信号数组指针)
        auto* __restrict__ sQ = bookkeeping.sQ();          // State Queue (状态队列指针)
        auto* __restrict__ gBp = bookkeeping.gBp();        // Gradient Buffer pointer (梯度缓冲区指针)
        const auto gtQCl = bookkeeping.gtQCl;              // Global Task Queue Count Limit (全局任务队列计数限制)
        auto* __restrict__ tQH = bookkeeping.tQH();        // Task Queue Heads (任务队列头指针)
        auto* __restrict__ tSA = bookkeeping.tSA();        // Task State Array (任务状态数组指针)
        auto* __restrict__ pSA = bookkeeping.pSA();        // Processor State Array (处理器状态数组指针)
        constexpr auto gBz = Bookkeeping::gBz();           // Gradient Buffer size (梯度缓冲区大小)
        auto* __restrict__ eCSync = bookkeeping.eCSync();  // Expert Compute Synchronization (专家计算同步变量指针)
        const auto idx = threads * blockIdx.x + threadIdx.x;
        if constexpr (c == CombineMode::multithreaded) {
            // clear output buffer
            for (uint i = idx; i < OZ; i += blocks * threads) {
                outP[i] = Element(0.0f);
            }
        }
        if constexpr (jT == JobType::training) {
            // clear loss buffers
            for (uint i = idx; i < gBz; i += blocks * threads) {
                gBp[i] = 0.0f;
            }
        }
        // clear processor doorbells
        for (uint i = idx; i < processors; i += blocks * threads) {
            pDB[i] = TQSignal{0U, 0U};
            sQ[i] = observed;
        }
        for (uint i = idx; i < gtQCl; i += blocks * threads) {
            tQH[i] = tQHeadGroundState;
            tSA[i] = 0U;
        }
        for (uint i = idx; i < ACC::E::value; i += blocks * threads) {
            pSA[i] = 0U;
        }
        if (!idx) {
            *eCSync = 0U;
        }
    }
    /**
     * @brief MoE forward pass kernel
     * @tparam S Sequence length
     * @tparam P Projection dimension
     * @tparam H Hidden dimension
     * @tparam PX Projection expansion dimension
     * 
     * This kernel implements the complete MoE forward pass, including:
     * - Gating computation
     * - Expert selection and processing
     * - Output combination
     * 
     * @param iP Input pointer (activations, gate weights, expert weights, biases)
     * @param oP Output pointer (gate output, MoE output)
     * @param sb Sequence bit for synchronization
     */
    template<
        unsigned S = ACC::S::value,
        unsigned int P = ACC::P::value,
        unsigned int H = ACC::H::value,
        unsigned int PX = ACC::PX::value
    >
    __global__ __maxnreg__(ACC::PeakHardware::registers::value) void forward(
        const void* __restrict__ iP, /* A, G, B, D*/ void* __restrict__ oP /*G, O*/,
        const __grid_constant__ uint16_t sb) {
        /* 
         * MoE前向传播核心实现
         * 输入:
         * iP - 输入指针(包含激活值/门控权重/专家权重/偏置)
         * oP - 输出指针(门控输出/MoE输出)
         * sb - 同步序列位
         */
        // 硬件配置参数
        using GPUType = ACC::PeakHardware;  ///< GPU硬件类型
        constexpr auto blocks = GPUType::blocks::value;  ///< 总块数 156
        constexpr auto processors = GPUType::OS::processorBlocks::value; ///< 处理器块数 155
        constexpr auto sharedSize = ACC::sharedSize::value; ///< 共享内存大小
        constexpr auto threads = GPUType::OS::threads::value; ///< 每块线程数 46080
        constexpr auto d = ACC::DTK::value;  ///< Token丢弃模式
        constexpr auto c = ACC::CM::value;    ///< 组合模式
        using Element = ACC::Element;         ///< 元素类型
        using ElementC = ACC::ElementC;       ///< 计算中间类型

        // printf("Yuhan!!! blocks = %u\n", blocks);
        // printf("Yuhan!!! processors = %u\n", processors);
        // printf("Yuhan!!! sharedSize = %u\n", sharedSize);
        // printf("Yuhan!!! threads = %u\n", threads);

        const auto lE = bookkeeping.nLx;  ///< 本地专家数量
        
        // 指针分割(按内存布局切分输入输出指针)
        const auto* __restrict__ gP = CONST_CAST_TO(Element, iP) + S * H;  ///< 门控权重指针
        const auto* __restrict__ ePu = gP + H * PX;  ///< 专家上升权重指针
        const auto* __restrict__ ePd = ePu + lE * P * H;  ///< 专家下降权重指针
        const auto* __restrict__ bU = ePd + lE * H * P;   ///< 上升偏置指针
        const auto* __restrict__ bd = bU + lE * P;        ///< 下降偏置指针
        auto* __restrict__ gOp = CAST_TO(Element, oP);     ///< 门控输出指针
        auto* __restrict__ mOp = gOp + S * PX;            ///< MoE输出指针
        __shared__ __align__(16) cuda::std::byte workspace[sharedSize]; ///< 共享内存工作区
        clearState<threads, blocks, processors, c, ACC::JT::value, S * H>(mOp); ///< 初始化状态

        // 准备输入/输出张量
        const auto activations = make_tensor(  ///< 激活值张量 [S,H]
            cute::make_gmem_ptr(CONST_CAST_TO(Element, iP)),
                    cute::Layout<cute::Shape<cute::Int<S>, cute::Int<H>>,
                            cute::Stride<cute::Int<H>, cute::_1>>{});
        const auto gateWeights = make_tensor(  ///< 门控权重张量 [PX,H]
            cute::make_gmem_ptr(gP),
            cute::Layout<cute::Shape<cute::Int<PX>, cute::Int<H>>,
                cute::Stride<cute::Int<H>, cute::_1>>{});
        
        // 专家权重张量
        const auto expertsUp = make_tensor(    ///< 上升专家权重 [L,P,H]
            cute::make_gmem_ptr(ePu),
            make_layout(make_shape(lE, cute::Shape<cute::Int<P>, cute::Int<H>>{}),
                cute::LayoutRight{}));
        const auto expertsDown = make_tensor(  ///< 下降专家权重 [L,H,P] 
            cute::make_gmem_ptr(ePd),
            make_layout(make_shape(lE, cute::Shape<cute::Int<H>, cute::Int<P>>{}),
                cute::LayoutRight{}));
        
        // 偏置张量
        const auto biasUp = make_tensor(       ///< 上升偏置 [L,P]
            cute::make_gmem_ptr(bU),
            make_layout(cute::make_shape(lE, P),
                cute::Stride<cute::Int<P>, cute::_1>{}));
        const auto biasDown = make_tensor(     ///< 下降偏置 [L,H]
            cute::make_gmem_ptr(bd),
            make_layout(make_shape(lE, cute::Int<H>{}),
                cute::Stride<cute::Int<H>, cute::_1>{}));

        // 输出张量
        const auto gateOutput = make_tensor(   ///< 门控输出 [S,PX]
            cute::make_gmem_ptr(gOp),
            cute::Layout<cute::Shape<cute::Int<S>, cute::Int<PX>>,
                cute::Stride<cute::Int<PX>, cute::_1>>{});
        const auto moeOutput = make_tensor(    ///< MoE输出 [S,H]
            cute::make_gmem_ptr(mOp),
            cute::Layout<cute::Shape<cute::Int<S>, cute::Int<H>>,
                cute::Stride<cute::Int<H>, cute::_1>>{});

        // 1. 执行门控计算
        gate::forward(activations, gateWeights, gateOutput, CAST_TO(ElementC, workspace));
        
        // printf("Yuhan!!! ACC::DBZ::value = %u\n", ACC::DBZ::value); // 152
        // printf("Yuhan!!! ACC::SBZ::value = %u\n", ACC::SBZ::value); // 4
        // 根据块ID分配不同任务
        if (blockIdx.x + 1 < blocks) { // blockIdx.x < 155, 0-154
            // 2. 前驱块负责数据分发和预处理
            if (blockIdx.x < ACC::DBZ::value) { // blockIdx.x < 152, 0-151做dispatch
                packet::dispatch<ACC::DBZ::value, d, ACC::SBZ::value>(activations, workspace, sb);
            }
            // 3. 处理器块执行GEMM计算 Processor Blocks
            processor::start(workspace, gateOutput, moeOutput, sb); // 0-154都是processor
        }
        else { // last block, blockIdx.x = 155
            // 4. 最后一个块执行专家选择和结果组合
            os::start<processors, d>(workspace, expertsUp, expertsDown, biasUp, biasDown, sb);
        }
    }

    /**
     * @brief Benchmark MoE forward pass on host
     * @tparam skip Number of warmup iterations
     * @tparam trials Number of benchmark iterations
     * @param iP Input pointer
     * @param oP Output pointer
     * @param duration[out] Measured duration in milliseconds
     * 
     * This function performs benchmark measurements of the MoE forward pass,
     * including warmup iterations and timing synchronization.
     */
    template<uint skip = 50, uint trials = 100>
    __host__ __forceinline__
    void forwardHostBench(const void* const& __restrict__ iP, void* __restrict__ const& oP, float& duration){
        #if KLEOS_NVTX
        kleosRange forwardRange{__PRETTY_FUNCTION__ + std::string(", seqNo: ") + std::to_string(seqBit)};
        #endif
        KLEOS_ASSERT(isInitialized, "Not initialized!");
        KLEOS_CHECK_CUDA(cudaSetDevice(nvshmem_team_my_pe(NVSHMEMX_TEAM_NODE)));
        cudaEvent_t start, stop;
        KLEOS_CHECK_CUDA(cudaEventCreate(&start));
        KLEOS_CHECK_CUDA(cudaEventCreate(&stop));
        /// Consume precompiled macros
        constexpr auto blocks = ACC::PeakHardware::blocks::value;
        constexpr auto threads = ACC::PeakHardware::OS::threads::value;
        #pragma unroll
        for (uint i = 0; i < skip; ++i) {
            forward<<<blocks, threads, 0, kleosStream>>>(iP, oP, seqBit);
            seqBit = sbs::next(seqBit);
        }
        // Call forward pass
        KLEOS_CHECK_CUDA(cudaEventRecord(start, kleos::kleosStream));
        if constexpr (ACC::E::value > 1) {
            #pragma unroll
            for (uint i = 0; i < trials; ++i) {
                forward<<<blocks, threads, 0, kleosStream>>>(iP, oP, seqBit);
                seqBit = sbs::next(seqBit);
            }
        }
        else {
            // regular FFN forward
            fffn<<<blocks, threads, 0, kleosStream>>>(iP, oP);
        }
        KLEOS_CHECK_CUDA(cudaEventRecord(stop, kleos::kleosStream));
        // float time;
        // KLEOS_CHECK_CUDA(cudaEventElapsedTime(&time, start, stop));
        // printf("Yuhan!!! epRank: %u took %.2fms\n", kleos::hostBookkeeping.rank, time);
        KLEOS_CHECK_CUDA(cudaStreamSynchronize(kleosStream));
        KLEOS_CHECK_CUDA(cudaEventElapsedTime(&duration, start, stop));
        duration = duration / trials;
        KLEOS_CHECK_CUDA(cudaEventDestroy(start));
        KLEOS_CHECK_CUDA(cudaEventDestroy(stop));
    }

    /**
     * @brief Host wrapper for MoE forward pass
     * @param iP Input pointer
     * @param oP Output pointer
     * 
     * This function provides a host-side interface to launch the MoE forward pass.
     * Automatically selects between MoE and standard FFN based on expert count.
     */
    __host__ __forceinline__
    void forwardHost(const void* const& __restrict__ iP, void* const& __restrict__ oP){
        #if KLEOS_NVTX
        kleosRange forwardRange{__PRETTY_FUNCTION__ + std::string(", seqNo: ") + std::to_string(seqBit)};
        #endif
        KLEOS_ASSERT(isInitialized, "Not initialized!");
        KLEOS_CHECK_CUDA(cudaSetDevice(nvshmem_team_my_pe(NVSHMEMX_TEAM_NODE)));
        /// Consume precompiled macros
        constexpr auto blocks = ACC::PeakHardware::blocks::value;
        constexpr auto threads = ACC::PeakHardware::OS::threads::value;
        // Call forward pass
        if constexpr (ACC::E::value > 1) {
            forward<<<blocks, threads, 0, kleosStream>>>(iP, oP, seqBit);
            seqBit = sbs::next(seqBit);
        }
        else {
            // regular FFN forward
            fffn<<<blocks, threads, 0, kleosStream>>>(iP, oP);
        }
    }
}
#endif //KLEOS_MOE_CUH
