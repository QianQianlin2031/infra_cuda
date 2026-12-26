# NVFP4 MoE 权重搬运优化

一个可独立运行的单卡实验。用自写 CUDA kernel 把当前请求实际用到的 W13 权重搬到显存，同一专家只搬一次。后续 token 分块重复使用显存里的副本。所有权重、输入和路由都由固定随机种子生成，无需模型文件。

**要回答的工程问题**是多用多少显存，可以少读多少主机内存，最终能否缩短整层 MoE 延迟。项目保留 FlashInfer 的矩阵乘法实现，在算子输入侧改权重位置和搬运调度。它消除的是多次跨主机链路取同一份权重的需求，GPU 内部仍可以多次读取。

[从 GB300 开始](#在-gb300-上运行) · [实测结果](RESULTS.md) · [Nsight 验证](PROFILING.md) · [CUDA 源码](w13/kernels.cu) · [双缓冲实现](w13/staging.py)

## 在 GB300 上运行

在已有的 Linux、CUDA PyTorch 和 FlashInfer NVFP4 环境中执行。以下命令都在本目录运行。建议只暴露一张空闲 GPU，保留第一次运行的版本信息。依赖可参考 [FlashInfer 安装文档](https://docs.flashinfer.ai/installation.html)。FlashInfer 第一次使用特定算子时可能需要编译或加载配套内核。

```bash
export CUDA_VISIBLE_DEVICES=0
python -m unittest discover -s tests -v
python -m w13.suite --target gb300 --out runs/first
```

默认先跑原生融合路由，再跑预路由。两组都使用 8192 tokens、随机均匀路由和 1/4 热点路由，W2 放在主机内存。每个任务独立启动进程，生成原始 JSON 和同一目录下的 `summary.csv`。输出目录须为新目录，省略 `--out` 会自动按时间命名。

基础对照成功后，跑完整矩阵和逆序复测。`--dry-run` 只打印每条命令。

```bash
python -m w13.suite --target gb300 --extended --out runs/full
python -m w13.suite --target gb300 --extended --reverse --out runs/reverse
```

扩展矩阵包含 token 数扫描、临界分块、标量与向量访存对照、W2 常驻显存、计入路由成本的整层比较，以及不同暂存空间下的分片实验。若某项不兼容，程序会报错退出，已完成任务的结果保留。可用 `--dry-run` 取出后续单条命令。所有 GB300 性能结论均需在目标机器验证。

## 为什么可能省掉一半的跨链路读

`prefill` 形状取自公开的 [GLM-5 配置](https://huggingface.co/zai-org/GLM-5/blob/main/config.json)。256 个路由专家，隐藏维 6144，中间维 2048，每个 token 选 8 个专家。W13 表示合并的 gate 和 up 权重。每字节存两个 FP4 数，块缩放因子一直留在 GPU。

- 每个专家 W13 占 `2 × 2048 × 6144 ÷ 2 = 12 MiB`。全层 W13 共 3 GiB，W2 另占 1.5 GiB。
- 记第 e 个专家的 token 数为 `n_e`，token 分块宽度为 `B`。假设不同分块没有跨块缓存复用，直接访问需要读取 `12 MiB × Σ ceil(n_e / B)`。只搬活跃专家需要 `12 MiB × Σ 1[n_e > 0]`。
- 8192 tokens 均衡分给 256 个专家时，每个专家获得 256 个 token。若 `B=192`，模型预测直接读取 6 GiB，一次搬运为 3 GiB。显存读写、启动、同步和结果合并都有成本，整层提速要另测。

相同的平均负载也能对应不同的传输量。把 6144 tokens 的均衡路由改动 128 个路由位置，一半专家从 192 降到 191，另一半变成 193，预测读量就从 3 GiB 变为 4.5 GiB。

```bash
python -m w13 plan --shape prefill --tokens 6144 8192 --patterns balanced boundary
```

这个模型只预测 W13 有效载荷。`--tile` 默认 192，控制模型和访存探针，也可用于显式切分 FC1。它不会修改 FlashInfer 或 PyTorch 的内部 tile。实际 kernel 的选择、缓存命中和链路事务都会影响实测字节数。

## 如何公平比较

| 测试 | 计时范围 | 适合回答的问题 |
|---|---|---|
| `traffic` | 每个 token tile 扫描一次权重并计算校验值 | 搬运是否正确，模拟访存能否减少 |
| `fc1` | 逐专家原生 NVFP4 矩阵乘法和输出拼接 | 真实 FC1 访存和计算的合计时间怎样变化 |
| `flashinfer --routing fused` | 从 logits 到融合路由、FC1、激活、FC2 和汇总 | 不改变融合调用时，整块拷贝能否胜过 UVA |
| `flashinfer --routing routed` | 从相同的预打包 Top-K 到最终输出 | 已有路由结果时，按专家和按分片搬运是否值得 |
| `flashinfer --routing online` | 每次从 logits 重算 sigmoid、Top-K、归一化和打包，再搬运和计算 | 把路由拆出之后，能否胜过原始融合入口 |

除 `resident` 之外，所有当次搬运都在计时内。`online` 会用同一批 logits、输入、W13、W2 和缩放参数执行 `fused_uva`，把它同时作为数值参考和额外计时基准。`routed` 只在同一组内与 `uva` 对比，不能用它与另一组 `fused` 相除来宣称整层加速。所有测试都从现成的 logits 或路由开始，均不包含生成 logits 的上游投影、模型其他层或请求调度。

- 路由采用单组 sigmoid、零偏置和全局缩放 2.5。按 [FlashInfer 预路由接口](https://docs.flashinfer.ai/generated/flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe.html) 用高 16 位表示专家 ID，低 16 位保存 BF16 权重位型。选择性搬运和计算读取同一份打包结果，避免两次 Top-K 分歧。
- [融合接口](https://docs.flashinfer.ai/generated/flashinfer.fused_moe.trtllm_fp4_block_scale_moe.html) 不暴露本次路由给外部搬运 kernel，因此只支持 `uva copy resident`。预路由的参数约定参考 [vLLM 的 NVFP4 适配实现](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/experts/trtllm_nvfp4_moe.py)。
- `fc1` 使用 [PyTorch scaled_mm](https://docs.pytorch.org/docs/2.12/generated/torch.nn.functional.scaled_mm.html)，提前完成 token 分组，按专家顺序返回 BF16 输出。`--split-fc1` 可人为把大专家切成多个 GEMM，单独检验多次发起计算的影响。默认不做这种切分。
- 合成数据采用随机 FP4 编码和常数 E4M3 块缩放。常数对布局重排不敏感。本实验检验相同输入下改变权重放置是否保持输出，不能证明真实 checkpoint 的量化精度。

## 八种权重路径

下表的显存只指 W13 数据缓冲区。使用 `prefill` 形状，每片 64 个专家。W2、缩放、激活、输出、参考结果与库工作区额外占用显存。

| 模式 | 主机侧 W13 搬运 | W13 显存 | 主要用途 |
|---|---|---:|---|
| `uva` | 计算 kernel 按需直接访问 | 0 | 原始对照 |
| `copy` | 每步整块 H2D | 3072 MiB | 检验自写 kernel 是否值得 |
| `scalar` | 每个活跃专家一次，32 位合并访问 | 3072 MiB | 固定掩码、网格与字节数的消融 |
| `active` | 每个活跃专家一次，128 位向量访问 | 3072 MiB | 路由稀疏时减少传输量 |
| `serial` | 按片搬活跃专家，单缓冲 | 768 MiB | 最小化临时存储 |
| `pipeline` | 按片搬活跃专家，双缓冲 | 1536 MiB | 让 SM 搬运和计算有机会重叠 |
| `pipeline_copy` | 按片整块 H2D，双缓冲 | 1536 MiB | 测试稠密路由和异步拷贝 |
| `resident` | 计时前一次性 H2D | 3072 MiB | 权重常驻参考，不参与候选推荐 |

`mark_experts` 在设备上标记活跃专家，不把活跃数读回 CPU。`stage_w13` 每个 CTA 负责一个专家的一段 32 KiB，256 线程各读 8 个 `uint4`，用 64 位基址并检查尾部。未选中的行不写入，专家的局部索引不变。`active` 只节省传输量，全尺寸缓冲区仍然需要分配。

双缓冲用独立 CUDA stream 和事件管理两个槽。计算必须等搬运完成，搬运复用某个槽之前必须等该槽上次的计算结束。FlashInfer 分片保留全局路由权重，传入各自的 `local_expert_offset` 与 `local_num_experts`，在 FP32 中累加局部贡献。FC1 只需按专家拼接。分片调用、空分片以及合并开销全部计时。`--budget-mib` 只筛掉 W13 缓冲区超过预算的模式。

```bash
python -m w13 bench --backend flashinfer --routing routed --shape prefill \
  --modes uva serial pipeline pipeline_copy --chunk-experts 64 --budget-mib 1536 \
  --patterns uniform hot striped --json runs/shards.json
```

`hot` 只使用前四分之一专家，`striped` 令同一批热点分散到每第四个专家，二者负载直方图相同。它们是压力测试。实际负载需要用对应路由分布重新评估。

## 本机和 CPU 入口

Python 3.10+。使用已有 CUDA PyTorch 环境即可运行访存测试，自写 kernel 通过 [NVRTC](https://docs.nvidia.com/cuda/nvrtc/) 即时编译，无需独立的 nvcc 构建步骤。原生 FC1 另需支持 NVFP4 的 GPU、PyTorch 和 CUDA 库。CPU 只需 PyTorch 即可运行 `plan` 与非 GPU 测试。

```bash
python -m unittest discover -s tests -v
python -m w13 bench --backend traffic --tokens 1536 2048 --patterns balanced boundary hot
python -m w13.suite --target fc1 --extended --graph --out runs/local
```

默认采用 page-locked 主机内存，通过 [CUDA 映射](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html) 取得设备访问地址并检查别名。若目标环境使用可分页内存，可单独加 `--host-memory pageable` 重测。该选项需要硬件支持和 vLLM 的 CPU tensor 视图函数，禁用图捕获。不要混用两种内存路径的数字。

## 结果判读

- 每个模式预热后先验证数值，再收集逐次 CUDA Event 和同步墙钟耗时，最后再验证一次。`traffic` 要求逐 warp 校验一致。浮点输出必须为有限数，参考结果非全零，相对 L2 不超过 1%，最大绝对误差除以参考最大绝对值不超过 2%。这两个阈值是项目验收条件。对纯搬运优先检查 `exact`。
- `gpu_p50_ms`、`gpu_p90_ms` 和 `wall_p50_ms` 共同反映临界路径。`vs_uva` 和 `vs_copy` 都是基线 P50 除以候选 P50。`online` 额外报告 `vs_fused_uva`。`torch_peak_mib` 来自 PyTorch 分配器，包含测试参考张量，不能当作整卡显存。
- 每种模式开始预热前释放上次未使用的分配器缓存，计时内不会清空缓存。若预留显存峰值超过设备总量或开始采样时可用显存为 0，`memory_pressure` 会标记异常。未报警也不能排除所有系统内存干扰。
- 只有 FlashInfer 正式计时会推荐复测候选。门槛为 GPU P50 至少降低 5%，P90 和同步墙钟中位数都不回退。`online` 同时要求通过两条 UVA 对照。存在显存压力标记时不推荐。推荐只针对当前负载，复测后再决定如何调度。
- `python -m w13.report runs/first/*.json --out runs/first/rebuilt.csv` 可重新导出 CSV。只输入 `bench` 的 JSON。不要把 `plan` 理论值、`profile` 时间或不同接口的采样合并进同一条加速比。

进一步的正确性约束、运行排错和计数器采集见 [验证指南](PROFILING.md)。
