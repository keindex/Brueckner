# Bonn A、B、C：径向格点和积分上限检查

按[本批方案](../../../notes/bonn-abc-convergence-plan.md)执行。体系为零温对称核物质，采用全 Dirac 空间 RBHF；保持 Bonn 参数、起始能约定、角平均、分波和插值方案一致，仅改变下表列出的径向网格、积分上限和已注明的容差。$\rho=2k_F^3/(3\pi^2)$，能量扣除核子静质量。

## 饱和点

| 径向点数 + 尾部点数 | 上限（GeV） | Bonn A：$\rho_0$ | Bonn B：$\rho_0$ | Bonn C：$\rho_0$ |
|---:|---:|---:|---:|---:|
| [84 + 0](../3gev/scan.json) | 3 | 0.19088490 | 0.16329437 | 0.14248876 |
| [84 + 0](../30gev/scan.json) | 30 | 0.17357424 | 0.15367510 | 0.13710913 |
| [96 + 0](../../wang-2021-v1/check/scan.json) | 30 | 0.17456659 | 0.15405833 | 0.13720815 |
| [120 + 0](n120-3gev/scan.json) | 3 | 0.19088457 | 0.16329509 | 0.14248921 |
| [120 + 0](n120-30gev/scan.json) | 30 | 0.17552678 | 0.15443175 | 0.13729693 |
| [120 + 26](n120-150gev/scan.json) | 150 | 0.17552732 | 0.15443201 | 0.13729687 |
| [168 + 0](n168-30gev/scan-audited.json) | 30 | 0.17601339 | 0.15461994 | 0.13733748 |

密度单位均为 $\mathrm{fm}^{-3}$。表中保留较多位数用于比较数值变化，不能将末位理解为物理精度。84 点和 96 点使用前批保存数据，本次逐点核对原始配置、迭代历史和能量后重新拟合；120 和 168 点为本批计算。84 点的场与能量步长容差为 $10^{-3}$、$10^{-4}\,\mathrm{MeV}$，其余均为 $10^{-4}$、$10^{-5}\,\mathrm{MeV}$。

![饱和密度的格点与上限对照](density-convergence.png)

## 进一步加密的结果

30 GeV、168 点的饱和点如下。拟合窗口与阶数变化量仅衡量局部插值敏感性，不代表总理论或数值误差。

| 势 | $(E/A)_0$（MeV） | $K$（MeV） | 拟合密度最大偏移（fm^-3） | 独立回代减拟合能量（MeV） |
|:---:|---:|---:|---:|---:|
| A | -14.8808838 | 226.2618 | 8.525e-06 | -1.643e-06 |
| B | -13.0699904 | 154.5143 | 1.011e-06 | -2.484e-07 |
| C | -12.0416618 | 125.3349 | 1.133e-06 | +6.024e-06 |

固定 30 GeV 时，84、96、120、168 点的饱和密度均随加密上移，最近一次变化有所缩小，但 Bonn A 仍有约 0.28% 的变化，B、C 分别约 0.12%、0.030%。因此不能把 168 点值当作已确立的连续极限。

120 点 30→150 GeV 的密度变化最大约 $5.4\times10^{-7}$ fm^-3，小于拟合窗口敏感性；能量变化约 $10^{-5}$ MeV，与迭代停止精度相近。30 GeV 以上尾部在本轮精度下很小，主要剩余差异来自 30 GeV 以下求积网格。

150 GeV 的完整扫描使用 120+26 点。168+36 点、150 GeV 的预计算已停止，仅保留中间文件，不计入结果；本轮 168 点的完整扫描仅为 30 GeV。

## 单独变化量

所有差值为后者减前者；分别使用各组自己的饱和点。

| 变化 | 势 | $\Delta\rho_0$（$\mathrm{fm}^{-3}$） | $\Delta(E/A)_0$（MeV） | $\Delta K$（MeV） |
|---|:---:|---:|---:|---:|
| 84 → 96 点，30 GeV | A | +0.00099234 | -0.02963952 | -2.8594 |
| 84 → 96 点，30 GeV | B | +0.00038324 | -0.01292976 | -0.4043 |
| 84 → 96 点，30 GeV | C | +0.00009901 | -0.00902183 | -0.0069 |
| 96 → 120 点，30 GeV | A | +0.00096019 | -0.02915002 | -2.6122 |
| 96 → 120 点，30 GeV | B | +0.00037342 | -0.01284377 | -0.3508 |
| 96 → 120 点，30 GeV | C | +0.00008878 | -0.00990967 | -0.0546 |
| 120 → 168 点，30 GeV | A | +0.00048661 | -0.01493408 | -1.3680 |
| 120 → 168 点，30 GeV | B | +0.00018819 | -0.00657372 | -0.1648 |
| 120 → 168 点，30 GeV | C | +0.00004056 | -0.00551863 | -0.0518 |
| 3 → 30 GeV，120 点 | A | -0.01535779 | +0.80057299 | +10.4348 |
| 3 → 30 GeV，120 点 | B | -0.00886334 | +0.54425659 | -2.3157 |
| 3 → 30 GeV，120 点 | C | -0.00519229 | +0.36984752 | -4.0240 |
| 30 → 150 GeV，120 点 | A | +0.00000053 | -0.00001624 | -0.0014 |
| 30 → 150 GeV，120 点 | B | +0.00000026 | -0.00000886 | -0.0002 |
| 30 → 150 GeV，120 点 | C | -0.00000006 | -0.00001145 | +0.0084 |

![饱和区每核子能量](eos-convergence.png)

## 核验与适用范围

各组均使用区间内部正曲率极小值，通过七、九、十一个点及三、四次拟合检查；极小值重新自洽回代，并以三次样条独立验证。每个检查点均校验完整物理参数、网格、迭代设置、密度换算和双能量公式闭合。失败点保留在原扫描中，图上相应曲线断开，不使用其他方案的点填补。

168 点方案中，Bonn C 的 kF=1.24 fm^-1 默认 mixing=0.3 启动失败（nonpositive Dirac mass）。保留原记录；同一网格和收敛容差下 mixing=0.01 与 0.03 的独立重算均收敛，能量差小于 $5\times10^{-6}$ MeV。审计表采用 mixing=0.01 的逐点结果，并在 [审计扫描](n168-30gev/scan-audited.json) 中记录配置和失败来源。

150 GeV 方案原样保留相应 30 GeV 的节点和权重，仅追加尾部。逐元素检查覆盖多个费米动量和总动量。固定动量处的能量差、拟合窗口敏感性和回代误差均保存于 [key-quantities.json](key-quantities.json)。同一迭代轨迹首次达到原较松容差时的能量和饱和密度也已对照保存。

本检查主要针对径向求积和指定积分上限范围。保持不变的角度、空穴积分、插值及分波设置仍需分别检查；30 至 150 GeV 的尾部很小本身不能证明 3 至 30 GeV 区间已达到连续极限。

### 失败点（不影响本表已通过的局部饱和拟合）

- n120-30gev，Bonn C，C-1.340000000.json：nonpositive Dirac mass。

## 复算

在项目根目录运行。各组扫描均可用 `--resume` 继续；不修改配置时仅复用同一方案的检查点。原扫描中保留的失败点会重试；审计版扫描由最后的恢复命令重新构建。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m rbhf full-dirac eos --potentials ABC --config results/bonn-abc-saturation/refinement/n120-3gev.toml --directory results/bonn-abc-saturation/refinement/n120-3gev --kf 1.28 1.34 1.41 --workers 3 --resume
.\.venv\Scripts\python.exe -X utf8 -m rbhf full-dirac eos --potentials ABC --config config/wang-dense.toml --directory results/bonn-abc-saturation/refinement/n120-30gev --kf 1.27 1.32 1.37 --workers 3 --resume
.\.venv\Scripts\python.exe -X utf8 -m rbhf full-dirac eos --potentials ABC --config results/bonn-abc-saturation/refinement/n120-150gev.toml --directory results/bonn-abc-saturation/refinement/n120-150gev --kf 1.27 1.32 1.37 --workers 3 --resume
.\.venv\Scripts\python.exe -X utf8 -m rbhf full-dirac eos --potentials ABC --config results/bonn-abc-saturation/refinement/n168-30gev.toml --directory results/bonn-abc-saturation/refinement/n168-30gev --kf 1.27 1.32 1.37 --workers 3 --resume
.\.venv\Scripts\python.exe -X utf8 -m rbhf full-dirac point --potential C --kf 1.24 --config results/bonn-abc-saturation/refinement/retries/n168-30gev-mixing001.toml --output results/bonn-abc-saturation/refinement/retries/C-1.240000000-m001.json --resume
.\.venv\Scripts\python.exe -X utf8 -m rbhf full-dirac point --potential C --kf 1.24 --config results/bonn-abc-saturation/refinement/retries/n168-30gev-damped.toml --output results/bonn-abc-saturation/refinement/retries/C-1.240000000.json --resume
.\.venv\Scripts\python.exe -X utf8 -m rbhf full-dirac point --potential C --kf 1.2668543768173572 --config results/bonn-abc-saturation/refinement/n168-30gev.toml --output results/bonn-abc-saturation/refinement/n168-30gev/C-1.266854377.json --resume
.\.venv\Scripts\python.exe -X utf8 scripts/recover_bonn_c_scan.py
.\.venv\Scripts\python.exe -X utf8 scripts/summarize_bonn_convergence.py
```

相关求解器与拟合的 17 项现有测试已通过；本批没有修改物理求解器。汇总审计脚本、C 点恢复脚本和原始点检查点均保留。完整数值表见 [saturation.csv](saturation.csv)，矢量图见 [密度对照 PDF](density-convergence.pdf) 和 [能量曲线 PDF](eos-convergence.pdf)。
