/******************************************************************************
 * Copyright (c) 2024, Osayamen Jonathan Aimuyo.
 * 
 * @file main.cu
 * @brief MoE (Mixture of Experts)模型CUDA实现主文件
 * @note 使用KLEOS框架进行高效并行计算
 ******************************************************************************/
#include <fmt/ranges.h>          // 格式化输出库
#include <thrust/generate.h>     // thrust生成算法
#include <thrust/random.h>       // thrust随机数生成

#include "correctness.cuh"       // 正确性检查工具
#include "include/kleos/bootstrap.cuh"  // KLEOS初始化
#include "include/kleos/moe/moe.cuh"    // MoE核心实现

/// @brief 运行MoE模型的主函数
/// @note 使用KLEOS框架进行加速计算
__host__ __forceinline__
void runOS() {
    // 初始化KLEOS运行时环境
    kleos::initialize();
    const auto rank = kleos::getRank();
    // generate random input tile and eye weights
    // 定义模型关键维度参数
    constexpr auto S = kleos::ACC::S::value;  // 序列长度
    constexpr auto H = kleos::ACC::H::value;  // 隐藏层维度
    constexpr auto E = kleos::ACC::E::value;  // 专家数量
    constexpr auto P = kleos::ACC::P::value;  // 专家内部维度
    constexpr auto PX = kleos::ACC::PX::value; // 门控输出维度
    const auto nLx = kleos::hostBookkeeping.nLx; // 当前节点负责的本地专家数量

    // printf("Yuhan!!! S = %u\n", S); // 1024
    // printf("Yuhan!!! H = %u\n", H); // 8192
    // printf("Yuhan!!! E = %u\n", E); // 64
    // printf("Yuhan!!! P = %u\n", P); // 3584
    // printf("Yuhan!!! PX = %u\n", PX); // 64
    // printf("Yuhan!!! nLx = %u\n", nLx); // 64/8 = 8

    // 内存区域大小计算（单位：元素数量）：
    constexpr unsigned long aZ =  S * H;    // 输入激活值区域 = 序列长度(S) * 隐藏层大小(H)
    constexpr auto gwZ = aZ + PX * H;       // 门控权重区域 = 输入区域 + 专家数(PX) * 隐藏层(H)
    // scale this to number of experts
    const auto bZ =  gwZ + nLx * P * H;     // 专家上行权重 = 门控区 + 本地专家数 * 中间层(P) * 隐藏层(H)
    const auto b2Z =  bZ + nLx * P * H;     // 专家下行权重 = 上行权重区 + 相同大小
    const auto dZ =  b2Z + nLx * (P + H);   // 偏置区 = 下行权重区 + 本地专家数*(中间层+隐藏层)
    const auto gZ = dZ + S * PX;            // 门控输出缓存区 = 偏置区 + 序列长度*专家数
    const auto cZ = gZ + S * H;             // 最终输出区 = 门控输出区 + 序列长度*隐藏层
    cuda::std::byte* p;
    // 分配设备内存并初始化为0
    KLEOS_CHECK_CUDA(cudaMallocAsync(&p, cZ * sizeof(float), kleos::kleosStream));
    KLEOS_CHECK_CUDA(cudaMemsetAsync(p, 0, cZ * sizeof(float), kleos::kleosStream));
    // 主机分配内存
    auto* hP = std::calloc(cZ, sizeof(float)); // void*
    auto* fHp = static_cast<float*>(hP); // float*
    using Element = kleos::ACC::Element;
    auto* __restrict__ eHp = static_cast<Element*>(hP); // Element*
    {
        #if KLEOS_NVTX
        kleos::kleosRange forwardRange{"Host Data Prep"};
        #endif
        // 初始化随机数生成器
        thrust::default_random_engine rng(47 * (rank + 42));
        thrust::normal_distribution<float> dist(0, 5);  // 均值为0，标准差为5的正态分布
        
        // 生成激活值(输入数据)
        thrust::generate(fHp, fHp + aZ, [&] { return dist(rng); });
        // 生成门控权重
        thrust::generate(fHp + aZ, fHp + aZ + E * H, [&] { return dist(rng); });
        // Expert weights
        // loop for number of experts
        for (uint i = 0; i < nLx; ++i) {
            // expert up
            thrust::generate(fHp + gwZ + i * (P * H), fHp + gwZ + (i + 1) * (P * H),
                [&] { return dist(rng); });
            thrust::generate(fHp + bZ + i * (P * H), fHp + bZ + (i + 1) * (P * H),
                [&] { return dist(rng); });
        }
        // bias
        std::ranges::fill(fHp + b2Z, fHp + dZ, 0.0f);
        constexpr cutlass::NumericConverter<Element, float> conv{};
        for (uint i = 0; i < dZ; ++i) {
            eHp[i] = conv(fHp[i]); // 之前cudaMallocAsync按照float，现在
        }
    }
    KLEOS_CHECK_CUDA(cudaMemcpyAsync(p, eHp, sizeof(Element) * dZ,
        cudaMemcpyHostToDevice,
        kleos::kleosStream));
    float timed = 0;
    kleos::moe::forwardHostBench<30, 70>(p, p + dZ * sizeof(Element), timed);
    printf("epRank: %u took %.2fms\n", kleos::hostBookkeeping.rank, timed);
    KLEOS_CHECK_CUDA(cudaPeekAtLastError());
    kleos::finalize();
    std::free(hP);
}

/// @brief 参考实现函数(用于验证正确性)
/// @note 使用固定参数配置进行基准测试
__host__ __forceinline__
void runReference() {
    /*
        def __init__(self, num_tokens, use_deepgemm) -> None:
        self.architectures = ["Ernie4_5_MoeForCausalLM"]
        self.num_tokens = num_tokens # 1024
        self.hidden_size = 8192
        self.moe_intermediate_size = 3584
        self.moe_num_experts = 64
        self.moe_k = 4
        self.hidden_act = "silu"
        self.num_attention_heads = 64
        self.model_config = self.build_model_config()
        self.use_deepgemm = use_deepgemm # 1
    */
    // 参考实现的固定维度参数
    constexpr auto S = 8192;  // 固定序列长度 Sequence length
    constexpr auto H = 8192;  // 固定隐藏层维度 Hidden dimension
    constexpr auto E = 64;  // 固定专家数量 
    constexpr auto P = 3584;  // 固定专家内部维度 intermediate_size
    constexpr auto PX = E;  // 门控输出维度=专家数量 Projection expansion dimension
    constexpr unsigned long aZ =  S * H;
    constexpr auto gwZ = aZ + PX * H;
    // scale this to number of experts
    constexpr auto nLx = E;
    constexpr auto bZ =  gwZ + nLx * P * H;
    constexpr auto b2Z =  bZ + nLx * P * H;
    constexpr auto dZ =  b2Z + nLx * (P + H);
    constexpr auto gZ = dZ + S * PX;
    constexpr auto cZ = gZ + S * H;
    void* p;
    KLEOS_CHECK_CUDA(cudaMallocAsync(&p, cZ * sizeof(float), kleos::kleosStream));
    KLEOS_CHECK_CUDA(cudaMemsetAsync(p, 0, cZ * sizeof(float), kleos::kleosStream));
    auto* hP = std::calloc(cZ, sizeof(float));
    auto* fHp = static_cast<float*>(hP);
    using ET = float;
    auto* __restrict__ eHp = static_cast<ET*>(hP);
    auto* __restrict__ dP = static_cast<ET*>(p);
    {
        #if KLEOS_NVTX
        kleos::kleosRange forwardRange{"Host Data Prep"};
        #endif
        thrust::default_random_engine rng(47 * 42);
        thrust::normal_distribution<float> dist(0, 5);
        // Activations, Gate weights, expert weights
        thrust::generate(fHp, fHp + b2Z, [&] { return dist(rng); });
        if constexpr (!cuda::std::is_same_v<ET, float>) {
            constexpr cutlass::NumericConverter<ET, float> conv{};
            for (uint i = 0; i < dZ; ++i) {
                eHp[i] = conv(fHp[i]);
            }
        }
    }
    KLEOS_CHECK_CUDA(cudaMemcpyAsync(p, eHp, sizeof(ET) * dZ,
        cudaMemcpyHostToDevice,
        kleos::kleosStream));
    auto* __restrict__ act = dP;
    auto* __restrict__ gateWeights = dP + aZ;
    auto* __restrict__ expertWeights = dP + gwZ;
    auto* __restrict__ bias = dP + b2Z;
    auto* __restrict__ gateOutput = dP + dZ;
    auto* __restrict__ moeOutput = dP + gZ;
    // 执行参考实现的专家网络计算
    kleos::rExpert<S, H, P, E>(act,
        gateWeights, expertWeights, bias, gateOutput, moeOutput, nLx);
    // 将门控输出结果拷贝回主机
    KLEOS_CHECK_CUDA(cudaMemcpyAsync(eHp, gateOutput, sizeof(ET) * S * PX, cudaMemcpyDeviceToHost,
        kleos::kleosStream));
    // 同步CUDA流确保计算完成
    KLEOS_CHECK_CUDA(cudaStreamSynchronize(kleos::kleosStream));
    // 将输出数据转换为张量格式并打印
    const auto cGo = make_tensor(eHp,
            cute::Layout<cute::Shape<cute::Int<S>, cute::Int<E>>,
            cute::Stride<cute::Int<E>, cute::_1>>{});
    print_tensor(cGo);  // 输出门控计算结果
}
/// @brief 程序入口
/// @note 执行MoE模型计算并测量性能
int main() {
    runOS();  // 运行优化的MoE实现
}
