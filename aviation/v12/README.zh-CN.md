# V12 · A320 燃油势模型与 CUDA 训练

[English](README.md)

Shanwei Yang、Zhiye Xu 联合研究代码。模型学习固定空气距离下，两种 Mach 数设置的模拟燃油差值。

## 训练和复现

在当前目录创建独立 Python 3.13 环境。先按 [中英文 CUDA 安装教程](https://github.com/TonyMaxwell17/CUDA-Setup-Windows) 确认显卡驱动和 Python 解释器，再运行以下命令。

~~~powershell
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu132
python -m pip install numpy==2.5.4 pandas==3.0.6 matplotlib==3.11.2
python scripts/03b_train_exact_potential_and_param_matched.py --smoke
python scripts/03b_train_exact_potential_and_param_matched.py
python scripts/plot_model_comparison.py
~~~

短测每个种子训练 5 轮。完整实验每个种子最多训练 100 轮，早停后保存最佳验证集权重。三个模型各运行 5 个随机种子，预测结果、指标和模型权重生成到 results/ 和 models/。脚本会显示执行设备并检查梯度所在设备。CUDA 不可用时会明确报告 CPU 执行。

- [模型定义与特征工程](scripts/03_train_fair_models_and_ablations.py)
- [PyTorch 训练驱动](scripts/03b_train_exact_potential_and_param_matched.py)
- [数据和固定划分](data/)
- [GPU 复算记录](reference/gpu_replay.json)

## 模型结构

V12 使用共享权重的燃油势模型，将单 Mach 状态的预测势相减。序列长度为 16，特征包括高度、温度、温度梯度、剩余质量、Mach 数和距离。在燃油势差值中，55 项三次多项式中的 34 项与 Mach 数无关并自动抵消，保留 21 项有效项。共享质量路径模型用于消融实验。

![V12 研究框架](figures/framework_v12.png)

该图同时展示了后续决策门控步骤。本目录完整复现的是模型训练阶段。

## 实验结果

| 模型 | 参数量 | 验证 MAE（g） | 锁定集 MAE（g） | 锁定集中位绝对误差（g） |
| --- | ---: | ---: | ---: | ---: |
| MLP | 30,843 | 6.458 | 31.722 | 0.233 |
| LSTM | 33,388 | 6.898 | 36.366 | 0.201 |

锁定集包含 100 个历史航班、2,700 个场景与 10,800 个相关的模拟输出。10 月回顾测试包含 359 个航班。基于验证集，两个主模型中选用 MLP。误差表示与模拟器输出的一致性，真实节油效果仍需实际测量。

![各划分平均与中位误差](figures/replayed_error_comparison.png)

2027 年 1 月 2 日在 RTX 5070 Laptop GPU、PyTorch 2.12.0+cu132 下执行短测及完整实验。15 次训练的验证集、10 月测试集、锁定集各项数值与存档完全一致，实际运行耗时除外。MLP、LSTM 和共享质量消融的本次耗时分别为 53.53、48.52、41.26 秒。

## 其他图表与来源

- [模型对照和消融实验](figures/fair_ablation_v12.pdf)
- [物理约束与分布外泛化](figures/phys_consistency_ood_v12.pdf)
- [校准与风险覆盖](figures/calibration_risk_v12.pdf)
- [数据来源与许可](../README.md#3-verification-and-attribution)

校准、分布外和 V11 消融图来自原有研究存档，对应汇总指标保存在 reference/。本次复算覆盖 V12 训练阶段，未重跑这些额外阶段。
