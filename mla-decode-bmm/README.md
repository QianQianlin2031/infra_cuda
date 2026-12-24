# MLA decode 的小 M 矩阵乘法优化

**第一个实验**　给 DeepSeek MLA 解码末尾的 V 上投影写一个 BF16 CUDA kernel。在单卡上测出它在哪些形状下值得替换 `torch.bmm`。第一版只做 16 个头、1 个 token，第二版让多个 token 复用权重。需要进一步扩大收益时，再研究把输出量化放进同一个 kernel。

这里已有可运行的 PyTorch 基线、正确性检查和 RTX 5060 Laptop 的原始记录。自定义 CUDA kernel 和 GB300 性能结果留待实现与验证。所有输入均为合成数据，无需下载模型。

## 从源码确定工作量

MLA 把注意力计算保留在压缩的 512 维空间。解码时，注意力先得到每个头的 512 维向量，再用每个头自己的权重还原为 128 维，随后交给输出线性层 `o_proj`。本项目只处理其中的 512 → 128 这一步。

```text
X[M,H,512] × W[H,512,128] → Y[M,H,128]
Y[m,h,n] = sum_k X[m,h,k] * W[h,k,n]
```

- `H` 是本卡的头数，也是 BMM 的 batch 维。每个头独立做一次 `[M,512] @ [512,128]`。`M` 是这一轮的 decode token 数，普通单步解码下每条活跃序列贡献一个 token。
- [DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/blob/main/config.json) 有 16 个头。[DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) 有 128 个头。两者这一步的 K、N 相同。单卡可直接测两种形状。16 头也可模拟 V3 按 8 路均分后的单卡形状，实验不包含多卡通信。
- 按顺序读 vLLM v0.23.0 的 [decode 调用和量化分支](https://github.com/vllm-project/vllm/blob/v0.23.0/vllm/model_executor/layers/attention/mla_attention.py#L714-L765)、[权重拆分](https://github.com/vllm-project/vllm/blob/v0.23.0/vllm/model_executor/layers/attention/mla_attention.py#L774-L855) 和 [实际 BMM](https://github.com/vllm-project/vllm/blob/v0.23.0/vllm/model_executor/layers/attention/mla_attention.py#L898-L921)。[主干](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/attention/mla_attention.py) 可搜 `_v_up_proj`。其他后端和量化配置可能走不同路径，集成前记录实际 shape、stride、dtype 和调用次数。

有两个容易影响结论的细节。第一，框架已经用 `out=out.transpose(0, 1)` 直接写回 token 在前的布局。基线也这样做，避免人为增加一次拷贝。第二，假设原始 `kv_b_proj` 的 `[out,in]` 权重连续，每个头的 K、V 权重前后相邻。取出 V 后，逻辑形状为 `[H,512,128]`，元素步长为 `(131072,1,512)`。打包后变成 `(65536,1,512)`。两者的 K 维都连续。

## 先复现基线

需要支持当前 GPU 的 CUDA 版 PyTorch。用 `python` 代表该环境的解释器，在本目录运行。

```bash
python bench.py --heads 16 --tokens 1 2 4 --check-only
python bench.py --json results/baseline-kv.json
python bench.py --layout packed --json results/baseline-packed.json
```

在 GB300 上先运行同一组命令。记录 `nvidia-smi`、`nvcc --version` 和仓库提交号。脚本会记录 GPU 型号、架构、SM 个数、L2 容量、PyTorch 版本和 CUDA 运行时版本。根据 [NVIDIA 的架构表](https://developer.nvidia.com/cuda/gpus)，RTX 5060 和 GB300 的计算能力分别为 12.0 和 10.3。用同一份源码在各自机器构建。分派阈值、最佳 tile 和专用指令都要在目标卡上验证。

### 已测结果

RTX 5060 Laptop 8 GB，32 MiB L2，Windows，驱动 610.62，PyTorch 2.12.1+cu130。表中均为 `torch.bmm` 的微秒数，每个样本取一次 CUDA Graph 中 64 次调用的平均值，再对 31 个样本取中位数。

| H | M | 原布局，同一份 V | 原布局，轮换 V | 打包，轮换 V |
|---:|---:|---:|---:|---:|
| 16 | 1 | 4.25 | 7.90 | 7.94 |
| 16 | 4 | 5.28 | 7.84 | 7.78 |
| 16 | 16 | 5.50 | 7.84 | 7.81 |
| 16 | 32 | 5.79 | 7.84 | 7.81 |
| 128 | 1 | 24.07 | 47.44 | 47.44 |
| 128 | 4 | 30.40 | 48.08 | 48.11 |
| 128 | 32 | 34.05 | 48.34 | 48.40 |

[原布局数据](results/rtx5060-kv.json) 和 [打包数据](results/rtx5060-packed.json) 含全部 48 个测量条件的原始样本、P90 和误差。所有 BF16 结果通过 FP32 对照，最大相对 L2 误差约 0.00168。打包只改变头间步长，计时不含一次性打包成本。24 组配对中，中位延迟变化幅度均小于 1%，目前没有理由优先做这种打包。

`same` 反复使用同一份权重，`rotate` 轮换多份权重，X 和输出地址保持不变。默认轮换的有效 V 权重总量至少为 `max(128 MiB, 3 × L2)`，可用 `--pool-mib` 指定。未打包时实际分配还包括 K 部分。轮换降低了跨次缓存复用机会，不能保证每次都从显存读取。以上结果只反映这台笔记本的合成负载。

**为什么先看小 M？** 每个头只读一次权重时，计算量为 `2MKN` FLOP，BF16 权重为 `2KN` 字节。仅计权重的算术强度为 `M` FLOP/byte。16 头的 V 权重共 2 MiB，128 头共 16 MiB。实测轮换权重时，M 从 1 增到 32，延迟几乎不变。下一步要用计数器区分访存吞吐、访存延迟和并行度不足。单看 TFLOPS 或这张表无法定位瓶颈。

## 自己实现的顺序

### 1. 先算对一个头的一列，再扩展到全部头

用 CUDA C++ 写 `M=1` 的 batched GEMV。第一版允许每线程计算一个输出作对照。第二版让一个 warp 算一个 `(h,n)` 的 512 项点积，每个 lane 处理 `lane + 32*i`，用 FP32 累加，再用 shuffle 归约，最后写 BF16。先比较每个 CTA 放 4 或 8 个 warp。16 头时共有 2048 个输出，分别启动 512 或 256 个 CTA。用实际 SM 数和 profiler 解释哪一种更好。

按这个顺序看 [NVIDIA 归约示例](https://github.com/NVIDIA/cuda-samples/blob/master/cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu) 和 [PyTorch 自定义 C++ / CUDA 算子教程](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)。手写扩展时要在 PyTorch 当前 CUDA stream 上启动 kernel，输出写入传入的缓冲区。把编译、分配和调参放在图捕获之前。

写一个 `candidate.py`，提供 `run(x, w, out)`，直接写入 `out`。三个张量均为 BF16，形状和步长见上文。先只测试已经支持的形状。

```bash
python bench.py --candidate candidate --heads 16 --tokens 1 --check-only
python bench.py --candidate candidate --heads 16 --tokens 1 --json results/m1.json
```

`--check-only` 用随机、全零和逐行不同的 one-hot 输入与 FP32 结果比对。计时前还会检查 eager 输出和图重放最后一次输出。初始容差为 `rtol=1e-2, atol=2e-3`，JSON 记录最大绝对误差和相对 L2 误差。若修改精度或分块归约方式，应单独检查误差分布。

### 2. 让一份权重服务多个 token

固定 `(h,n)`，每次加载一段 W，同时更新 2 或 4 个 token 的累加器。对比逐 token 重读 W 的版本，记录寄存器数、溢出、L2 流量和活跃 warp。然后试 16 字节向量化加载，确认地址对齐并处理尾部。每次只改变一个因素。

M 再变大时，加入沿 M、N 维分块的实现，和前面版本及库实现比较。需要学习 Tensor Core 时可参考 [CUTLASS 的矩阵乘法指南](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)。把库实现保留作回退，根据 GB300 实测选择切换条件，单独用奇数 M 和新随机种子复核。

```bash
python bench.py --candidate candidate --tokens 1 2 3 4 7 8 15 16 31 32 --check-only
python bench.py --candidate candidate --seed 73 --json results/gb300-compare.json
```

### 3. 将 128 维投影和一组 FP8 输出量化放在同一 CTA

vLLM 有 [MLA 输出量化的图融合](https://github.com/vllm-project/vllm/blob/main/vllm/compilation/passes/fusion/mla_attn_quant_fusion.py)。在上面的分组 FP8 分支里，仍能看到投影之后单独调用 `per_token_group_fp8_quant`。先用 Nsight Systems 确认目标版本和配置确实执行了这两步。只在输出需要按 128 个元素分组量化时尝试此实验，普通 BF16 模型可止于第 2 步。

一个头正好输出 128 个值，可以让一个 CTA 持有一个 token、一个头的全部结果，在片内求最大绝对值，直接输出 FP8 数据和一个 scale。对齐 [vLLM 的量化语义](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/utils/fp8_utils.py)，包括原来 BF16 的舍入点、`eps`、scale 舍入方式和存储布局。先支持行优先的 FP32 scale，再按实际后端补充 UE8M0 或对齐要求。检查全零、离群点、饱和值、scale 和反量化误差。

**收益和代价可以提前算。** 省下一次独立量化启动和 `4 × M × H × 128` 字节的 BF16 中间结果读写。M=1、H=16 时只有 8 KiB，而且一头一个 CTA 只会启动 16 个 CTA。若因此降低并行度，融合可能反而变慢。优先试 H=128 或稍大的 M。这里的字节数是逻辑读写量，实际显存流量需用 profiler 测。

这一步需要另加 FP8 输出与 scale 的测试接口。现有脚本只计 BF16。对照组必须用同配置的 `torch.bmm + vLLM 原生量化`，以两步总时间衡量收益。若使用合成输入，明确报告为算子实验。

## 怎样判断值得放进简历

1. **正确性**　保留形状、步长、误差和失败用例。至少覆盖两种头数、非 2 的幂次 M、两种权重布局或明确的回退分支。
2. **性能**　先选定主测范围，例如 H=16、M=1/2/4，分别报告同权重和轮换权重的绝对微秒数。至少独立复跑三轮。展示比初版和比 `torch.bmm` 各自快多少，保留慢的形状。P90 是每组调用平均值的分位数，不能当成线上请求尾延迟。
3. **解释**　用 Nsight Systems 核对调用次数和额外拷贝，用 Nsight Compute 对照 DRAM 读字节、L2 命中率、SM 活跃度、寄存器和长记分牌等待。计时和采集计数器分开跑，注意 [Nsight Compute 默认的缓存控制](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#cache-control) 会影响实验。
4. **集成**　如果独立算子稳定胜出，给 `_v_up_proj` 加带条件的可关闭分支。可在 GB300 试 [DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite) 的 BF16 路径，先确认命中该分支。固定并发、上下文长度、输出长度和 CUDA Graph 设置，验证输出及每个输出 token 的耗时（TPOT）。只有实际测过整模型，才报告 TPOT 变化。

简历可在有数据后写成「为 DeepSeek MLA 解码实现 BF16 小批量 BMM，针对 ___ 形状采用 ___，在单卡 GB300 的 ___ 权重访问模式下，相对 ___ 将算子中位延迟从 ___ μs 降至 ___ μs，覆盖 ___ 组正确性测试。」若只有某个区间领先，明确写出区间。

## 另外两个可选项目

| 方向 | 可独立验证的问题 | 取舍 |
|---|---|---|
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) 的 MoE down projection | 单卡 128 个专家、top-8、每路 768 → 2048。比较直接索引权重的 GEMV 和按专家分组的 GEMM。在相同 token 数下改变热门专家集中度，把分组和还原顺序的成本一起计时。 | 最能延续 routing 研究。要控制路由分布、排序和 padding，适合第二个项目。参考 [vLLM 的专家分配](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/fused_moe.py) 与 [Triton Group GEMM](https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html)。 |
| Residual Add + RMSNorm + FP8 | 试验一次片内归约与重读输入之间的取舍，输出残差、量化值和 scale，比较不同隐藏维度。 | 适合先练向量加载和归约。[vLLM 已有融合实现](https://github.com/vllm-project/vllm/blob/main/docs/design/fusions.md)，需要与现有融合算子比较才能说明额外收益。 |
