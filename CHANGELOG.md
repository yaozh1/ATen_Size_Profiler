# 变更记录

## 0.2.3

v0.2.2 之后的版本：新增按算子筛选采集，以及用于定位打崩进程算子的崩溃
现场模式。Release 提供 `aten_size_profiler-0.2.3-py3-none-any.whl`。

### 新增

- 新增配置 `ops`（默认空，采集全部 ATen 算子），支持 YAML 和逗号分隔的
  环境变量 `ATEN_SIZE_PROFILER_OPS`。条目形如 `aten.mm`（匹配该算子的
  所有 overload）或 `aten.mm.default`（只匹配该 overload），不在列表中的
  算子直接执行、不记录。运行结束时从未匹配到算子的条目会发出
  `RuntimeWarning`。
- `metadata` 新增 `ops` 和 `unmatched_ops`。
- 新增崩溃现场模式（第一期），用于定位打崩进程的 ATen 算子：
  - 新增配置 `crash_mode`/`ATEN_SIZE_PROFILER_CRASH_MODE`（默认 `false`，
    开启后对运行无可观测影响之外的常规报表变化见下）。每个 ATen 调用
    执行前先把输入元数据写入同目录的 `.jsonl`（每 Rank 一份），算子返回
    后原地把状态改写为 `done`/`raised`；进程被算子打崩时，最后一条仍为
    `running` 的记录即出事算子。
  - 新增 `crash_sync`/`ATEN_SIZE_PROFILER_CRASH_SYNC`（默认 `true`）：
    工具在 GPU 算子前后同步，记录精确、只保留最近 1 条；关闭后不同步，
    保留最近 64 条，作为区间提示。每条记录带 `synced` 字段。
  - 新增 `crash_kernel_name`/`ATEN_SIZE_PROFILER_CRASH_KERNEL_NAME`：
    用户自填 kernel/任务名，原样写入 trace 头部，留空时取作业环境变量。
  - 新增 `crash_excel`/`ATEN_SIZE_PROFILER_CRASH_EXCEL`（默认 `false`）：
    开启时保留完整调用记录，正常退出导出 Excel；崩溃/被杀时用新增的
    `python -m aten_size_profiler.crash_convert <trace.jsonl>` 转换，
    崩溃算子不计入统计，写入 metadata 的 `crashed_op` 等字段。
  - `metadata` 新增 `crash_mode`、`crash_sync`、`crash_kernel_name`、
    `crash_trace_file`、`crash_excel`；转换报表另带 `trace_*`、
    `crashed_*`、`iteration_complete` 等字段。
  - 新增 `examples/check_crash_mode.py` 并纳入 core 回归。
  - 受影响文件：`crash_trace.py`、`crash_convert.py`（新增）、
    `dispatch_mode.py`、`runtime.py`、`iteration.py`、`config.py`、
    `collector.py`（`TensorInfo` 末尾新增 `storage_offset` 字段）。
- `crash_convert` 新增对 `raised`（算子抛出可被捕获的 Python 异常、进程
  未必崩溃，例如 NVIDIA CUDA 的 `torch.AcceleratorError`）的识别：metadata
  新增 `raised_op`、`raised_call_seq`、`raised_iteration`、`raised_thread`、
  `raised_inputs`，结构与 `crashed_*` 一致；没有 `crashed_op` 但出现过
  `raised` 记录时，`trace_status` 为 `raised`，不再显示成容易误读的
  `complete`；若同一 trace 里既有 `raised` 又有真正的 `crashed`，
  `trace_status` 以 `crashed` 为准，`raised_*` 字段仍保留最近一次
  `raised` 的信息。仅在崩溃模式下可能出现，不影响常规报表。

### 修复

- `python -m aten_size_profiler.crash_convert` 在崩溃模式的同款环境变量下
  运行时，导入包会触发自动采集，退出时把被转换的 trace 重写为空运行，
  丢失崩溃现场。现在该命令不再启动采集，`examples/check_crash_mode.py`
  新增对应用例。
- 同步模式下标记为 `raised` 的记录不再被后续算子覆盖：异常被上层接住、
  程序继续运行时，转换报表仍能给出 `raised_op`，`trace_status` 为
  `raised`。不同步模式压缩时也会保留这条记录。
- 设置 `TARGET_ITER` 时，记录窗口之外启动的异步错误不再被算到窗口内第一
  个算子头上：记录由关闭转为开启时先同步一次（并先写下 trace 头部），
  错误在写记录之前暴露，`trace_status` 为 `unfinished`，不给出错误的
  崩溃算子。
- 更正已知限制中 SIGKILL 的表述（`trace_status` 为 `crashed`，与算子
  崩溃无法区分），补充同步关闭时错误可能在结束标记之后触发、以及
  `torch.compile` 生成的 kernel 不在 ATen 层这两项限制。

### 验证状态

- PyTorch 2.13.0（ROCm/HIP 6.3、DTK 26.04）：`core --distributed` 回归通过，
  含新增的 `check_ops_filter.py` 和 `check_crash_mode.py`。
- 崩溃现场模式用真实的算子崩溃验证：`aten.index_select` 越界索引触发
  HSA VMFault（进程 SIGABRT、core dump），同步开时精确指向该算子；同步
  关时按设计输出区间提示；`OPS` 过滤、`CRASH_EXCEL` 转换、双 Rank 各自
  分文件均通过。
- 未在 0.2.3 上运行：`full`、`--installed`、NVIDIA CUDA、跨节点分布式。

## 0.2.2

v0.2.1 之后的版本：新增内存布局记录，放宽 PyTorch 版本要求，修复与
`torch.profiler` 同时使用时的崩溃。Release 提供
`aten_size_profiler-0.2.2-py3-none-any.whl`。

### 新增

- 新增配置 `record_memory_format`（默认 `false`），支持 YAML 和环境变量
  `ATEN_SIZE_PROFILER_RECORD_MEMORY_FORMAT`。开启后按 `is_contiguous()`
  记录 4D、5D 输入 Tensor 的内存布局：4D 为 `NCHW`/`NHWC`，5D 为
  `NCDHW`/`NDHWC`，两种格式都成立为 `ambiguous`，都不成立为
  `non_contiguous`。其他维度不调用 `is_contiguous()`，布局记为 `null`，
  Tensor 照常记录；不支持 `is_contiguous()` 的 4D、5D 输入也记为
  `null`。名称只表示内存排列顺序。
- 开启时 `input_tensors` 末尾追加 `memory_layout`，`detail` 和
  `unique_shapes` 末尾追加 `input_memory_layouts`，列表中非 4D/5D 输入用
  `null` 占位；`unique_shapes` 中同一分组布局不一致的输入显示为 `mixed`。
  关闭时列结构与 0.2.1 相同。
- `metadata` 新增 `record_memory_format`。
- `export_collector()` 新增关键字参数 `record_memory_format`，默认按记录
  中是否存在布局自动决定是否输出布局列。

内存布局不参与 `unique_shapes` 去重，不改变 `record_stride` 语义，不触发
GPU 同步，不新增依赖。

### 变更

- PyTorch 最低版本由 2.13 调整为 2.9，维护者已确认 2.9.0 及以上可用；
  GitHub Actions 仍使用 CPU 版 PyTorch 2.13.0。
- `pyproject.toml` 不再声明 PyTorch 依赖，pip 安装时不会安装或替换环境中
  的 PyTorch；需预先安装与 CPU/CUDA/ROCm 匹配的 PyTorch。PyYAML、openpyxl
  仍按依赖自动安装。
- 包元数据新增作者和项目链接（Homepage、Repository、Issues）。
- 根目录 README 精简；包内 README 改为按使用流程编写的说明，补充报表各
  Sheet 字段和 metadata 字段说明。

### 修复

- 设置了 `target_iter` 时，同时使用
  `torch.profiler.profile(with_stack=True)` 会导致进程 SIGSEGV 退出（包括
  Megatron-Bridge 的 `pytorch_profiler_collect_callstack`），与是否已过目标
  iteration 和 `record_*` 开关无关。原因是 Profiler 替换的
  `nn.Module.__call__` 第一个参数不叫 `self`，而 PyTorch 的 Python tracer
  会按 `self` 读取模块对象。现已改名，并新增回归检查
  `examples/check_torch_profiler.py`。0.2.1 受影响。

### 验证状态

- PyTorch 2.13.0 CPU：`core --distributed` 回归通过，包括新增的
  `check_torch_profiler.py`（该检查在修复前的代码上以 SIGSEGV 失败）。
- Python 3.12、PyTorch 2.11.0（DTK 26.10，HIP 7.2）：Megatron-Bridge 4 节点
  16 卡训练同时开启 `torch.profiler`（`with_stack=True`）与本工具
  （`target_iter=1`、`optimizer_step`），训练正常完成，16 个 Rank 报表均
  导出，抽查 Rank 0、8、15 的 `iteration_complete` 为 `true`。仅用于确认
  该崩溃已修复，不代表支持 Megatron 等复杂训练引擎。
- 未在 0.2.2 上重新运行：`full`、`--installed`、GPU 回归。

## 0.2.1

v0.2.0 发布后的修复版本，不新增采集能力。

### 修复

- `optimizer_step` 模式改用 `Optimizer.register_step_post_hook` 推进
  iteration，修复 LR Scheduler 包装 `step()` 后的 `__func__` 错误和
  Optimizer 对象泄漏。
- `optimizer.step()` 抛异常后重试时，不再混入失败尝试记录的算子；
  Optimizer 或 LR Scheduler 先于 Profiler 创建、Profiler 重复启停、
  新 Optimizer 复用已释放 Optimizer 的对象 id 时同样生效。
- `GradScaler.step()` 的正常更新和跳过更新都计为一次训练 iteration。
- 目标 iteration 未完整完成时，导出前清空不完整调用，`metadata` 记录
  `iteration_phase` 和 `iteration_complete`。
- `forward` 模式以首次出现的顶层 `nn.Module` 作为 forward 边界；出现带
  参数的非根顶层模块时发出 `RuntimeWarning`，`metadata` 记录根模块和其他
  顶层模块。
- `enabled=false` 时不进入 TorchDispatchMode。
- Nested Tensor 等不支持元数据访问的输入不再导致采集崩溃。
- `out=` 参数按算子 schema 的 `is_out` 排除，覆盖 `topk.values`、
  `max.dim_max` 等非 `out` 命名的输出参数。
- `mp.spawn` 等未设置 `RANK` 的场景缓存 Rank 信息，Process Group 销毁后
  导出或期间没有 ATen 算子时仍使用正确的 Rank 文件名。
- `metadata.distributed_initialized` 表示采集或停止期间曾观察到
  Process Group 已初始化，显式停止和退出时自动导出语义一致。
- `stop_profiler()` 只把 Profiler 自身的 Mode 从栈中取出，不再调用用户
  TorchDispatchMode 的 `__exit__`/`__enter__`；无法取出时停止采集并发出
  `RuntimeWarning`。
- Profiler Mode 声明支持 Higher Order Operator，并作为 infra Mode 运行。
- 超过 Excel 32,767 字符的单元格截断为 32,767 字符并以
  `...<TRUNCATED>` 结尾，`metadata` 记录 `truncated_cells` 和
  `truncated_sheets`。
- 导出失败后再次调用 `stop_profiler()` 或退出时自动导出不再抛
  `UnboundLocalError`。
- 缓存每个 ATen 算子的名称、`out=` 参数排除集合和分布式 Rank 信息，减少
  每次调用的 Python 开销；性能收益尚未在稳定负载环境下复测。

### 配置与报表变化

- 新增 `record_scalar_args`（默认 `true`）：记录标量参数，包括数值、布尔、
  字符串、`None`、`dtype`、`device`、`memory_format` 和 `layout`。
- `detail` Sheet 新增 `scalar_args` 列；`unique_shapes` 去重键加入
  `scalar_args`，同一 shape 组合可能因标量参数不同而拆分为多行。
- `metadata` 新增 `record_scalar_args`、`iteration_phase`、
  `iteration_complete`、`forward_root_module`、`other_top_level_modules`、
  `parameterized_non_root_modules`、`truncated_cells` 和
  `truncated_sheets`。

### 兼容性说明

- `iteration_mode` 只接受 `forward` 和 `optimizer_step`，其他值（包括
  `manual`）直接报 `ValueError`。
- `output_filename` 必须是不含目录、扩展名为 `.xlsx` 的文件名；
  `export_collector()` 的目标路径也必须以 `.xlsx` 结尾。不符合时报
  `ValueError`，不会创建目录或文件。
- 超长单元格从写入原值改为截断，下游解析 `detail.input_paths`、`stack`
  等 JSON 列时需检查 `metadata.truncated_cells`。

### 文档、测试和 CI

- 新增根目录 `README.md` 和本文件；`pyproject.toml` 增加
  `readme = "README.md"`。根目录 README 说明直接使用源码（设置
  `PYTHONPATH`）和 pip 安装两种方式；包内 `aten_size_profiler/README.md`
  保留详细配置和使用说明。
- 补充已知限制：`optimizer_step` 模式下训练 step 之间的验证 forward、默认
  持续采集的内存和行数风险、`unique_shapes` 与内存聚合 API 的去重差异、
  多次运行覆盖报表。
- 新增 `tests/run_regression.py` 统一回归入口（`smoke`、`core`、`full`，
  可选 `--distributed`、`--installed`）和对应的 `examples/check_*.py`。
- 新增 GitHub Actions 工作流 `.github/workflows/ci.yml`，复用
  `tests/run_regression.py` 运行 `smoke`、`core`、`installed-package` 和
  手动触发的 `full`，只做源码验证，不包含发布流程。
- `.gitignore` 增加构建和测试产物。

### 验证状态

- PyTorch 2.13.0（ROCm/HIP 6.3）：CPU 和 AMD GPU 上 `full --distributed`
  回归（含稳定性和真实模型推理、训练）、`smoke --installed` 安装包检查、
  双 Rank GPU DDP 检查通过。
- PyTorch 2.14.0（HIP 7.2.26333）：维护者在独立环境中验证 `smoke`、`core`
  回归，Mode 生命周期检查，CNN/Transformer 在 CPU/GPU 上的推理和训练，
  双卡 RCCL DDP，单机 8 卡真实模型 DDP 通过；稳定性检查和 `--installed`
  不在本次验证范围内。
- GitHub Actions：`smoke`、`core`、`installed-package` 通过；`full` 仅手动
  触发，尚未在 GitHub 上运行。
- 未验证：NVIDIA CUDA、跨节点分布式。

## 0.2.0

首个发布版本。

- 通过 TorchDispatchMode 采集 `aten::` 算子输入 Tensor 的 shape、dtype、
  device、stride、numel、element_size 和 logical_bytes。
- 导出 `summary`、`unique_shapes`、`detail`、`input_tensors` 和
  `metadata` 五个 Sheet 的 Excel 报表；任一 Sheet 超过 1,048,576 行时报错。
- 支持 YAML 和环境变量配置，`import aten_size_profiler` 时自动启用，进程
  退出时自动导出。
- 支持 `forward` 和 `optimizer_step` 两种模式下的指定 iteration 采集。
- 分布式运行时每个 Global Rank 写入独立的 `*_rank<N>.xlsx` 报表。
- 提供 `pause_profiler()`、`resume_profiler()` 和 `stop_profiler()`。

## 维护说明

- 版本号以 `aten_size_profiler.__version__` 为准，`pyproject.toml` 通过
  动态版本读取，二者无需分别修改。
- 本文件记录源码维护范围，不代表所有硬件、训练框架或分布式场景均已
  支持。
