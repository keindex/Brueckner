# Bonn A、B、C 对称核物质饱和密度

采用零温、自旋饱和对称核物质和全 Dirac 空间 RBHF，$J_{\max}=10$。两组均从零场逐点自洽求解，不复用历史检查点。主结果用[项目主网格](../../config/wang-refined.toml)，[对照配置](cutoff-3gev.toml)只改变中间相对动量积分上限；高动量对数积分节点随上限移动。这里的上限不是介子顶角形状因子的截断参数。

总重子数密度为 $\rho=\rho_n+\rho_p=2k_F^3/(3\pi^2)$。按 Wang 等（arXiv:2103.12960v1）式（20）计算扣除静质量的每核子能量，式（21）独立检查。在最低采样点附近以 $0.01\,\mathrm{fm}^{-1}$ 的费米动量步长加密，对 $E/A$ 关于 $\rho$ 进行九点四次拟合，取区间内唯一满足 $\mathrm{d}(E/A)/\mathrm{d}\rho=0$、$\mathrm{d}^2(E/A)/\mathrm{d}\rho^2>0$ 的极小值。每个极小值回代求解一次；另用局部九点三次样条验证密度。

| 相互作用 | 上限（GeV） | $\rho_0$（$\mathrm{fm}^{-3}$） | $k_{F0}$（$\mathrm{fm}^{-1}$） | $(E/A)_0$（MeV） | $K_\infty$（MeV） | 收敛点数（扫描 + 回代） | 回代减拟合能量（MeV） | 样条减拟合密度（$\mathrm{fm}^{-3}$） |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Bonn A | 30 | 0.173574 | 1.369700 | -14.80716 | 233.10 | 17 + 1 | +4.58e-06 | -2.70e-06 |
| Bonn B | 30 | 0.153675 | 1.315219 | -13.03764 | 155.43 | 17 + 1 | -5.59e-07 | -1.02e-06 |
| Bonn C | 30 | 0.137109 | 1.266152 | -12.01721 | 125.45 | 17 + 1 | -1.82e-06 | +3.99e-06 |
| Bonn A | 3 | 0.190885 | 1.413799 | -15.66654 | 217.25 | 17 + 1 | +8.82e-07 | -5.17e-07 |
| Bonn B | 3 | 0.163294 | 1.342108 | -13.60769 | 157.01 | 18 + 1 | -7.39e-07 | -1.89e-09 |
| Bonn C | 3 | 0.142489 | 1.282499 | -12.40602 | 129.40 | 18 + 1 | +5.66e-08 | -2.18e-09 |

全部六个极小值均通过七点、十一点四次拟合和九点三次拟合的稳定性检查。两组饱和密度均按 Bonn A、B、C 依次降低。改变积分上限带来的位移明显超过改换拟合方法的影响，不能由此认定某个上限已达到连续极限。详情见[前期截断诊断](../../notes/keindex-comparison.md)。

## 复算

从项目根目录执行以下命令。原始输出：[主配置扫描与回代](30gev/scan.json)、[截断对照扫描与回代](3gev/scan.json)。[数值汇总](key-quantities.json)包含各势的拟合、残差、回代检查、[历史加密网格](../wang-2021-v1/check/scan.json)和[论文表 I 对照值](../wang-2021-v1/reference.json)。后两项仅用于比较，未参与拟合。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m rbhf full-dirac eos --potentials ABC --config config/wang-refined.toml --directory results/bonn-abc-saturation/30gev --kf 1.24 1.27 1.32 1.37 1.40 --workers 5
.\.venv\Scripts\python.exe -X utf8 -m rbhf full-dirac eos --potentials ABC --config results/bonn-abc-saturation/cutoff-3gev.toml --directory results/bonn-abc-saturation/3gev --kf 1.24 1.29 1.35 1.41 1.47 --workers 5
```
