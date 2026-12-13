# HiSE-GLSN
Implementation of HiSE, a compact history-dependent state encoding framework for modeling port-transition dependencies and supporting link prediction and next-port prediction in global liner shipping networks (GLSN).

## Reproducibility package

**HiGE = HiSN + DiSE**。HiSN 是图表示，DiSE 是编码器，HiGE 是完整方法。

本包使用同一批已固定的 120 艘长轨迹船舶。原始挂靠序列在 `data/trajectories.csv`。两个任务的样本、图和协议分别放在 `data/link_prediction/` 与 `data/next_port/`。续程预测按 MMSI 划分为 80 艘训练、20 艘验证、20 艘测试；链路预测使用独立的固定港口对划分。

训练图均有向有权。HiSN 使用平滑、目标流重叠度 0.85、最大秩 20；HiGE 不用门控。链路预测标签为无序物理港口对。训练读取冻结的图与候选，不会自动从原始 CSV 重建图。

包根目录可直接运行两个任务入口。实验内部代码按职责分开放置：

| 目录或文件 | 用途 |
| --- | --- |
| `run_link_prediction.py` | 链路预测入口 |
| `run_next_port_prediction.py` | 下一港口预测入口 |
| `run_random_walk.py` | 两个任务共用的无参数基线入口 |
| `hige/link/` | 链路训练与指标 |
| `hige/next_port/` | 续程训练、多步评分与集成 |
| `hige/models/` | DiSE 和八种 FON 编码器 |
| `hige/shared/` | 加载冻结图、状态采样与游走 |
| `data/`、`reference_predictions/` | 固定实验输入与归档分数 |
| `results/`、`work/` | 运行后生成的指标表、日志与检查点 |

历史预测统一放在 reference_predictions/，下设 link/ 和 next_port/。其中 HiGE 链路的四份学习器分数可重建集成分数；校验值随同保存。这个目录只存历史分数与评估校验信息，不含模型权重。

用 NumPy 复算已归档的神经模型预测，无需 GPU：

```bash
python run_link_prediction.py recorded
python run_next_port_prediction.py recorded
```

运行后，`results/recorded/link.csv` 包含 AP、ROC-AUC、MRR、Hits@1/5/10；`results/recorded/next_port.csv` 包含真实港口的一、二、三步到达概率 A1/A2/A3、三者平均 Mean、完整三步路径概率 FP3 和下一港 Top-1。A1/A2/A3 是给实际到达港的平均概率，不是 Top-k 命中率。`next_port_seeds.csv` 记录三个 HiGE 集成种子和样本标准差；`next_port_paired.csv` 的区间仅反映当前固定预测的按船重采样。

在 Linux、Python 3.10 和 CUDA 环境训练，版本见 `versions.txt`：

```bash
python run_link_prediction.py train --gpu 0
python run_next_port_prediction.py train --gpu 0
```

- 链路：默认训练一个 HiGE 学习器和八种 FON 编码器。各 15 轮；HiGE 批量 64，FON 批量 4096。七种 FON 编码器使用整张训练图，GraphSAINT-RW 保留训练子图采样。加 `--repeat` 可复现四个独立 HiGE 学习器及其集成。每档共用 100 个测试正例、100 个随机负例及每正例 50 个排名负例。
- 续程：HiGE 用三个种子，每个种子四个学习器；八种 FON 编码器各用一个种子、四个学习器，采用原各自的训练目标和 15 轮预算。验证、测试查询均固定。训练结果在 `results/train/`，检查点和日志在 `work/`。
- 非神经游走：Linux 环境执行 `python run_random_walk.py`，在同一小数据上计算两个任务的一阶与状态条件游走基线。续程用精确传播概率，链路用固定的二步、三步平均分数，并另存各步；输出在 `results/walk/`。这一步不使用 GPU。

精简包保留两个独立入口、共享训练与评估代码、冻结图和游走基线。扰动、阈值扫描、消融及旧构图入口均留在原包。小数据适合运行和核查两项流程，分数不等同于论文全数据结果。
