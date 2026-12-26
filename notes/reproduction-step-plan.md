# RBHF 实现与验证顺序

## 当前批次：Wang 等，arXiv:2103.12960v1

2026 年 12 月 15 日新增。**批次已批准，[第五步已通过](steps/step-05/report.md)，[第六步加密单点已通过](steps/step-06/report.md)，[第七步已执行，部分符合文献](steps/step-07/report.md)。** 本表记录审批及进度；[物理方案](physics-plan.md#wang-2021-v1)给出原文定位、方程、输入、数值假设和表 I 基准。目标为对称物质的全 Dirac 空间 RBHF，独立于第四步的非对称物质扩展。

| 步骤与审阅文件 | 本步交付及进入下一步的条件 | 依赖和计算量 | 审批 |
|---|---|---|---|
| 第五步 · [方案](steps/step-05/plan.md) · [伪代码](steps/step-05/pseudocode.md) | 四组外态势与 Thompson 方程，正能极限、相位、交换和线性解通过检查 | 复用第一步的 Bonn 输入与正能测试；中等 | approved |
| 第六步 · [方案](steps/step-06/plan.md) · [伪代码](steps/step-06/pseudocode.md) | Bonn A 单点的三个自能分量，附录 B 自旋迹和两种能量算法相互验证，检查网格与截断 | 依赖第五步；高 | approved |
| 第七步 · [方案](steps/step-07/plan.md) · [伪代码](steps/step-07/pseudocode.md) | 三套势的饱和性质、Bonn A 全空间曲线与仅正能态包络，对照表 I 和图 1–4，输出偏差及稳定性 | 依赖第六步；高，可分批续算 | approved |

三个步骤均为 `code-allowed`，每步保留方案、伪代码和执行后的报告。2026 年 12 月 15 日，用户答复“是”，一次性批准本批总表、物理方案与第五至第七步的全部方案及伪代码；达标后自动顺序推进。若方法或输入有实质冲突、偏差原因不明且影响后续判断，或必须修改目标和范围，则先暂停说明。记录未收敛点及原因，不能将旧结果或文献值作为本次计算结果。

已新增独立命令 `rbhf full-dirac`，数据和图存入 `results/wang-2021-v1/`，另用 `results/key-quantities.wang-2021-v1.json` 与 `results/visualization.wang-2021-v1.png` 汇总。原有命令、结果和第四步待确认事项均保留。

## 历史批次：Brockmann–Machleidt

用户授权依据所给论文编写计算项目。以下为本次实现范围和验收顺序。各步均为 `code-allowed`，符号、近似和输入来源统一见[物理方案](physics-plan.md)。

1. [两体势与方程](steps/step-01/plan.md)及[算法](steps/step-01/pseudocode.md)。建立真空数值基准。
2. [核物质自洽](steps/step-02/plan.md)及[算法](steps/step-02/pseudocode.md)。使用第一步的分波核并解场方程。
3. [运行与验证](steps/step-03/plan.md)及[算法](steps/step-03/pseudocode.md)。使用第二步的输出做数据对照、网格检查和绘图。

依次完成，数值收敛与符合文献是独立的判据。不能根据论文目标调节相互作用。由于每个步骤都包含可执行的数值工作，没有单独的纯推导步骤。

## 计算记录

三个步骤均已执行。参见[两体基准](steps/step-01/report.md)、[自洽与分波](steps/step-02/report.md)、[状态方程与网格诊断](steps/step-03/report.md)和[验证记录](../validation/reproduction-checklist.md)。

## 新增请求：二阶、四阶、六阶对称能

2026 年 12 月 13 日，用户提出计算高阶对称能。现有三步只覆盖对称物质，不能直接产生固定总密度下对非对称参数的导数。

4. [非对称物质与对称能方案](steps/step-04/plan.md)及[算法](steps/step-04/pseudocode.md)。分类为 code-allowed。原批准范围为 Bonn B、总密度 $\rho=0.16\,\mathrm{fm}^{-3}$；该基线计算已完成，系数稳定性诊断见第四步报告。2026 年 12 月 13 日，用户追加要求计算 Bonn A、Bonn C 并与 Bonn B 对比。修订后的第四步方案现纳入三套势在共同参考密度和拟合条件下的比较，暂不扫描密度；本范围修订待用户确认，确认前不启动 A、C 计算。

本次批量确认覆盖本总表、[物理方案的新增目标](physics-plan.md)、第四步原方案与算法。既有三步的完成状态不变。2026 年 12 月 13 日，用户回复“嗯”，确认原 Bonn B 方案及算法，第四步原范围状态改为 approved；Bonn B 实施和结果记录见[第四步报告](steps/step-04/report.md)。随后用户要求扩展至 Bonn A、C。依据范围变更门槛，修订后的[第四步方案](steps/step-04/plan.md)待用户重新确认；确认决定将在此处记录。
