# 本机验证记录

**结论只适用于这次单卡合成 FC1 实验。** 在全部专家都活跃时，分片异步 H2D 比整块拷贝快，且 W13 临时显存减半。在人为设置的 1/4 热点场景下，只搬活跃专家收益最大。换到 GB300，仍需用真实 FlashInfer MoE 和 C2C 计数验证。

## 测试条件

- 实现版本 [7b15148](https://github.com/QianQianlin2031/infra_cuda/commit/7b1514845285b900faa6d5bf4dbfb753f86ceeb7)。Windows，RTX 5060 Laptop GPU，PyTorch 2.12.1+cu130，CUDA 13.0，驱动 610.62。
- `prefill` 形状，8192 tokens，Top-8，256 个专家，每专家 12 MiB 的打包 W13，合计 3 GiB。主机使用 pinned memory，种子 42，单片 64 个专家。默认 eager，不切分单专家的 token 维。
- 计时包含每步需要的搬运、逐专家 NVFP4 `scaled_mm`、等待和输出拼接。输入生成、token 分组、首次分配与预热在计时外。`resident` 在计时前一次性完成搬运。没有测量 W2、激活、Top-K 路由和最终 token 汇总。
- `uniform` 有 256 个活跃专家，每个分配 216 至 295 个 token。`hot` 与 `striped` 都只有 64 个活跃专家，后者把同样的负载分散到所有分片。热点是人为构造的稀疏压力测试。

## 正序结果

各列给出 GPU 时间 **P50 / P90，单位 ms**。每种方式预热 4 次，采样 21 次。表中显存为 W13 数据缓冲区大小，不含激活、缩放、参考输出和库工作区。

| 方式 | W13 MiB | 全专家 uniform | 连续热点 hot | 分散热点 striped |
|---|---:|---:|---:|---:|
| `uva` | 0 | 649.79 / 651.53 | 955.92 / 965.58 | 944.85 / 964.40 |
| `copy` | 3072 | 249.46 / 249.83 | 242.87 / 242.93 | 242.92 / 242.96 |
| `scalar` | 3072 | 266.65 / 267.06 | 79.12 / 79.20 | 79.15 / 79.20 |
| `active` | 3072 | 266.95 / 267.58 | 79.18 / 79.26 | 79.11 / 79.18 |
| `serial` | 768 | 269.67 / 269.83 | 82.46 / 82.51 | 82.21 / 82.27 |
| `pipeline` | 1536 | 269.75 / 269.85 | 82.70 / 82.77 | 82.49 / 82.64 |
| `pipeline_copy` | 1536 | 233.97 / 234.29 | 227.64 / 227.72 | 232.22 / 232.29 |
| `resident` | 3072 | 25.21 / 25.31 | 18.92 / 19.00 | 18.89 / 18.97 |

### 能从这些数据得出什么

1. **稠密时要比较强基线。** `pipeline_copy` 用时 233.97 ms，相比 UVA 的 649.79 ms，速度比为 2.78×。与整块拷贝的 249.46 ms 相比，延迟下降 6.21%，W13 缓冲区从 3072 MiB 减少到 1536 MiB。需要时间线确认具体重叠比例。
2. **稀疏时控制传输量。** `hot` 下，`active` 搬运 64 个专家，逻辑有效载荷为 768 MiB。相对整块拷贝 242.87 ms，时间降至 79.18 ms，速度比 3.07×。`active` 保留了完整的地址空间。若仅能留出 768 MiB 数据缓冲区，`serial` 的 82.46 ms 也是可选点。
3. **向量化收益尚无证据。** 保持活跃掩码、逻辑搬运量和 CTA 数量相同，`scalar` 与 `active` 在各组都很接近。这里不能把按路由少搬数据的提升写成向量化带来的提升。使用 SM 的双缓冲也没有稳定超过单缓冲。
4. **基准实现影响结论。** 本机每个非空专家单独发起 GEMM，内部 tile 由库决定。不能用 192 的分析模型反推这些耗时对应的实际链路字节，也不能把它们当作 FlashInfer 分组 GEMM 或整模型的提速。

### 稳定性和异常排查

复测时同时反转负载与模式顺序，每种方式预热 3 次，采样 13 次。24 个相同配置的 P50 相对正序最大偏差小于 0.45%。两次运行共 48 组，各组计时前后的输出校验都与对应 UVA 逐元素相同。逆序样本中，全专家的 `pipeline_copy` 为 233.98 ms，连续热点的 `active` 为 79.38 ms。

调试时曾发现，连续切换负载后，分散热点的 `active` 异常升至约 345 ms，新进程单独运行则约为 79 ms。检查发现 PyTorch 缓存分配器的预留量能超过物理显存。现在每种方式都在预热前释放空闲缓存，并记录预留峰值与采样前可用量。表中两轮复测预留峰值不超过 5392 MiB，采样前可用量至少 1607 MiB。未采集操作系统迁移轨迹，显存压力是有证据支持的解释，具体迁移行为未确认。

## 复现命令

```bash
python -m w13 bench --backend fc1 --shape prefill --tokens 8192 \
  --patterns uniform hot striped \
  --modes uva copy scalar active serial pipeline pipeline_copy resident \
  --warmup 4 --samples 21 --json runs/fc1-final.json

python -m w13 bench --backend fc1 --shape prefill --tokens 8192 \
  --patterns striped hot uniform \
  --modes resident pipeline_copy pipeline serial active scalar copy uva \
  --warmup 3 --samples 13 --json runs/fc1-reverse.json

python -m w13.report runs/fc1-final.json runs/fc1-reverse.json --out runs/fc1-summary.csv
```

## GB300 验收条件

- 使用 [验证指南](PROFILING.md) 分别核对原始融合路径、预路由路径和计入路由的在线路径。保留所有失败或回退案例。
- 固定 W2 在 HBM，验证原方案是否真的重复跨链路取 W13，检查搬运 kernel 与 FC1 的 RX 总字节。没有计数器时，传输量结论标成模型预测。
- 把 W2 放回主机，比较单层 P50、P90、墙钟时间和 W13 临时显存，再决定是否值得采用。如果传输量降低而单层变慢，优先排查额外调度、分片汇总和 W2 争用。
