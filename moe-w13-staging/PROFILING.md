# GB300 验证指南

用正式计时判断整层有没有变快，用 Nsight Compute 核对跨链路字节数，用 Nsight Systems 检查重叠和等待。三种采集分开运行，固定设备、种子、内存类型和工作负载。

## 1. 固定环境和参考结果

在已有 NVFP4 环境里，从项目子目录运行。先确认 FlashInfer 有两个入口。

```bash
export CUDA_VISIBLE_DEVICES=0
python -c 'import torch, flashinfer.fused_moe as m; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability()); print([x for x in dir(m) if x.startswith("trtllm_fp4_block_scale")])'
nvidia-smi
python -m unittest discover -s tests -v
python -m w13.suite --target gb300 --out runs/base
```

`prefill` 形状的 W13 和 W2 共需约 4.5 GiB 主机存储。还需预留显存给 W13 暂存、块缩放、激活、参考输出和库工作区。测试先用小分配验证映射和字节搬运。没有 FlashInfer 时，单元测试会用独立的小型数学实现验证调度，并在支持的 GPU 上执行原生 NVFP4 FC1。测试通过仍需跑真实 FlashInfer。

用下列命令直接检验把外部路由计入后的开销。`fused_uva` 是本组的原生融合参考，`uva` 是外部路由加直接读。先检查两者的结果差异，再检查 `active` 相对于两者的延迟。

```bash
python -m w13 bench --backend flashinfer --routing online --shape prefill \
  --tokens 8192 --patterns uniform hot --modes uva copy active resident \
  --warmup 5 --samples 30 --json runs/online.json
python -m w13.report runs/online.json --out runs/online.csv
```

如果融合路由与外部决策偏差超限，程序会中止。先对 `balanced` 路由复现，再核对当前版本的 routing method、归一化、score 位型和缩放因子。保留失败用例。仅在预路由组正确时，结论也仅限已经拿到 Top-K 的场景。

## 2. 核对 W13 的 RX 字节

为避免 W2 混入，下面三次采集都将 W2 放在显存。每个进程只在预热和校验完成后开启一次 profiler，采集一次前向。需要 Nsight Compute、计数器权限和设备上可用的 RX 字节计数器。使用 [NCU CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/) 查询本机的名称与后缀。

```bash
ncu --query-metrics --query-metrics-mode all | grep -Ei 'ctc.*rx.*bytes|c2c.*rx.*bytes'
python -m w13.ncu --out runs/rx --dry-run
python -m w13.ncu --out runs/rx
```

默认候选为 `ctc__rx_bytes_data_user.sum`。如本机名称不同，用 `--metric` 指定含义相同、以字节为单位的聚合计数。若设备没有等价指标，请保留为缺测。不要用吞吐百分比或吞吐速率顶替累计字节数。

程序保留每种模式的 `.ncu-rep`、原始 CSV、负载 JSON，并输出 `rx.json`。可用 `python -m w13.ncu --out runs/rx --analyze-only` 重新解析。按每次 launch 列出字节数，标有 `modeled` 的字段均为模型值。核对以下三项。

| 组别 | 关注对象 | 预期现象与排查 |
|---|---|---|
| `uva` | FC1 GEMM 和所有 kernel RX 合计 | 对照 `Σ ceil(n_e/B)`。若已接近唯一权重大小，先查真实 tile、调度和缓存复用 |
| `active` | `mark_experts`、`stage_w13`、FC1 和全部 launch | 主机读取主要转移到 `stage_w13`。FC1 的 RX 下降，全部 kernel 的 RX 也应降低 |
| `resident` | 计时前已搬完 W13 | 检查背景与其他主机流量。流量较大时先排查设备共享和 W2 位置 |

三个运行使用相同路由与环境，解析器对空数据、重复 ID、单位错误和条件不一致报错。`1 - active_RX / uva_RX` 是捕获窗口内 kernel 的 RX 降幅，仍可能包含背景流量。只有在 `resident` 足够低、启动清单与形状一致、路由分布相符时，才可主要归因于 W13。程序不会自动扣除背景流量。

`copy` 和 `pipeline_copy` 会显式发起 H2D，拷贝引擎的字节可能不在 kernel 表中。它们不参与上述 RX 相除。可在 Systems 的 memcpy 记录中独立核对每轮请求的字节量。不要把 kernel 表缺失的 DMA 流量视作 0。

## 3. 核对时间线和双缓冲

[Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/) 可按 CUDA profiler API 限定采集区间。示例使用默认的主机 W2，观察实际争用。每轮都有独立 NVTX 范围。

```bash
mkdir -p runs/timeline
for mode in uva copy active serial pipeline pipeline_copy; do
  nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "runs/timeline/$mode" python -m w13 profile \
    --backend flashinfer --routing routed --shape prefill --tokens 8192 \
    --patterns uniform --modes "$mode" --chunk-experts 64 --w2 host --samples 3
done
```

- 对齐 NVTX 的 `step`。检查单缓冲中的搬运与计算是否顺序执行，双缓冲中第 j+1 片搬运是否和第 j 片计算重叠。两个 stream 出现并不代表完全重叠。
- 查第一个搬运气泡、两次槽复用的等待、最终 FP32 汇总和每片额外调度。若 W2 也在主机，预取与 FC2 可能争抢同一链路。用 `--w2 hbm` 进行控制实验。
- 用 `--patterns striped` 重测，把热点分布到全部分片。再把 `--chunk-experts` 分别设为 32、64、128，比较分片开销和临时显存。
- 回到 `bench` 无 profiler 的原始采样验证时间变化。不要拿两次不同采集的时间相除。若计算有效带宽，应使用对应同一操作和相同工作量的字节、持续时间，并区分 GB/s 和 GiB/s。

## 4. 检查边界与复现性

```bash
python -m w13 bench --backend flashinfer --routing routed --shape prefill \
  --tokens 6144 --patterns balanced boundary --w2 hbm \
  --modes uva copy scalar active resident --samples 30 --json runs/boundary.json
python -m w13.suite --target gb300 --extended --reverse --seed 73 --out runs/repeat
```

先用相同 seed 只反转运行顺序以检查漂移，再单独变更 seed。对照版本、GPU、主机内存类型、图捕获开关、W2 位置和形状。换 seed 后直接用各自运行内的 UVA 作为分母。

| 症状 | 处理 |
|---|---|
| 缺少预路由入口 | 用 `--routing fused --modes uva copy resident` 完成整块对照。要验证选择性搬运需有兼容的 `trtllm_fp4_block_scale_routed_moe` |
| NVRTC 找不到或不支持目标架构 | 检查 PyTorch 的 CUDA 版本和对应 NVRTC 动态库。先尝试 `python -m w13 bench --tokens 512 --modes active` |
| pinned 内存分配失败 | 检查主机空闲内存、容器及锁页限制。先用 `--shape small` 验证，再在一致的内存路径上复测 |
| 显存紧张 | 尝试 `--modes uva serial pipeline --chunk-experts 32 --budget-mib 768`，同时预留参考结果与算子工作区 |
| 前后顺序改变导致时间突变 | 查看 `torch_reserved_mib`、`free_before_mib`、`memory_pressure`，先把可疑 case 放进独立进程，保持种子和图模式不变 |
| 分片输出异常 | 检查本机 FlashInfer 版本的全局专家 ID、本地偏移、零贡献空分片和最终归一化。从 `serial` 与 `active` 对照开始 |
| 图捕获异常 | 默认先跑 eager。确认预热完成、地址稳定、使用 pinned memory，再单独测 `--graph` |

## 嵌入其他预路由算子

```python
from w13.staging import HostBank, W13Runner

# 在初始化时创建，用同一 CUDA stream 复用
bank = HostBank.wrap(cpu_w13)
stage = W13Runner(bank, "active")

def forward(packed_routes):
    def consume(weights, first):
        return my_routed_moe(packed_routes, weights, first)
    return stage(packed_routes, consume)
```

`cpu_w13` 是已经按目标算子要求打包的连续 CPU uint8 权重，首地址与每专家长度按 16 字节对齐。`packed_routes` 为连续的 CUDA int32 [T, K]，全局专家 ID 必须合法且与实际消费的路由一致。未激活的行可能未初始化，消费方不能让这些行参与输出。调用方需保持主机权重和工作区存活，直到流上任务或图回放完成。

`consume` 必须在当前流调度，返回不与搬运槽共享存储的结果。分片时，第一个专家编号是 `first`，片长为 `len(weights)`，W2 与缩放因子必须取同一片。整层采用全局分数，局部无匹配专家时贡献为零。FC1 分片可用 `merge="cat"` 对专家顺序排列的互不重叠行拼接。完整适配见 [FlashLayer](w13/operators.py)。
