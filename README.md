# RBHF · 核物质的 Dirac–Brueckner 计算

本项目有两条独立的计算路线。复现 **Wang 等，arXiv:2103.12960v1** 用 `full-dirac`，其余命令沿用 Brockmann–Machleidt 正能态方案。两条路线的 $U_V$ 符号意义不同，不能混用结果。

## Wang 等 v1 · 全 Dirac 空间

**部分复现。** 图 2 的三个动量相关场与论文红线在读图精度内相符；图 3 的已收敛部分相符。图 1、4 的能量偏差超过项目目标，Bonn A 高密度有未收敛点。表 I 中 Bonn C 四项均符合预定的初步对照标准，Bonn A、B 不全符合。不能用收敛单点替代整条状态方程的验证。

[原文与公式定位](notes/physics-plan.md#wang-2021-v1) · [图 1–4 和表 I 对照](results/visualization.wang-2021-v1.png) · [数值稳定性图](results/wang-2021-v1/diagnostics.png) · [逐项结果与误差](results/key-quantities.wang-2021-v1.json) · [复现报告](notes/steps/step-07/report.md)

在项目根目录使用下列 PowerShell 命令。新环境先按下方安装步骤安装 `.[dev]`，独立角动量校验需要 SymPy。仅第一条命令依赖已有结果；它读取保存的数据和本地论文提取件，不重跑多体计算。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m rbhf full-dirac compare
.\.venv\Scripts\python.exe -X utf8 -m rbhf full-dirac point --potential A --kf 1.35 --config config/wang-refined.toml
.\.venv\Scripts\python.exe -X utf8 scripts/reproduce_wang.py --workers 3 --resume
```

[完整批处理](scripts/reproduce_wang.py)按顺序运行两体检验、单点网格检查、三套势扫描、仅正能态对照及绘图。去掉 `--resume` 从头计算。默认单进程，内存不足时用 `--workers 1`。`--resume` 检查输入、复用相容的已完成结果，未完成的场迭代从检查点继续，失败的全空间点从零场重试。若要重建已保存的仅正能态响应表，去掉 `--resume`。只试某组密度时请指定单独的 `--directory`，避免覆盖正式扫描汇总。

| 入口或文件 | 内容 | 输出（相对 `results/wang-2021-v1/`） |
|---|---|---|
| `python -m rbhf.full_dirac.checks` | 式（6）至（8）、附录 A、正能极限和散射长度 | [kernel-checks.json](results/wang-2021-v1/kernel-checks.json) |
| `full-dirac validate` | 式（18）至（23）、附录 B、网格和积分上限 | [point/validation.json](results/wang-2021-v1/point/validation.json) |
| `full-dirac point` | 单点谱、三场、自能矩阵元、两种能量、迭代历史 | `point/single.json` 或 `--output` |
| `full-dirac eos` | 图 1–4 全空间数据、式（22）与表 I | 批处理指定 [refined](results/wang-2021-v1/refined/scan.json)、[check](results/wang-2021-v1/check/scan.json) 等独立目录 |
| `full-dirac pes` | 图 2–4 的两点拟合对照，按动量对分别计算压缩模量 | [pes/pes.json](results/wang-2021-v1/pes/pes.json) |
| `python -m rbhf.full_dirac.validation` | 主扫描完成后，抽检四个密度的非网格矩阵元插值 | [trace-probes.json](results/wang-2021-v1/trace-probes.json) |
| `full-dirac compare` | 校准原图、计算差值、重绘两张汇总图 | [reference.json](results/wang-2021-v1/reference.json)、上列图与总汇 |

主网格使用 [wang-refined.toml](config/wang-refined.toml)，[论文点数](config/wang-paper.toml)只作数值诊断，不把项目选取的积分映射当作作者程序。`full-dirac point` 和 `full-dirac eos` 不传配置时使用论文点数。批处理保留未通过结果，退出码 `1` 表示存在失败点或未达标，不代表没有写出数据；文件或参数错误为 `2`。仅绘图的 `compare` 成功生成报告时返回 `0`，请读取其中的 `status` 判断复现程度。计算代码位于 [src/rbhf/full_dirac](src/rbhf/full_dirac/)。

## Brockmann–Machleidt · 原有正能态路线

本项目按照 Brockmann 与 Machleidt 的 [The Dirac-Brueckner Approach](papers/Brockmann_1996_The_Dirac_Brueckner_Approach/Brockmann_1996_The_Dirac_Brueckner_Approach.md) 第 3、4 节，实现零温、自旋饱和无限核物质计算。原文把这一正能态近似称为 DBHF。程序从表 2 的 Bonn A、B、C 介子参数生成势，求解介质 Thompson 方程和自洽场，给出每核子能量、分波贡献、状态方程和饱和性质。新增的两物种扩展用于固定总密度下提取偶阶对称能，推导与近似见[第四步推导](notes/steps/step-04/derivation.md)。

**验证结论**　Bonn B 默认网格在 $k_F=1.35\,\mathrm{fm}^{-1}$ 的计算结果为 $\mathcal E/A=-13.0351\,\mathrm{MeV}$，原文表 3 为 $-13.55\,\mathrm{MeV}$。真空散射长度与表 2 很接近。核物质的高密度能量、饱和点和压缩模量仍有偏差，详见[验证报告](validation/reproduction-checklist.md)。表中核物质结果仅用于对照，不参与求解和调参。

## 环境安装与原有命令

在当前项目根目录打开 PowerShell。工作区的 `.venv` 已安装本包，无需激活环境。

```powershell
.\.venv\Scripts\rbhf.exe point --potential B --kf 1.35 --output results/point-bonn-b.json
```

`--kf` 输入费米动量，单位为 $\mathrm{fm}^{-1}$。`--potential` 可取 `A`、`B` 或 `C`。上面的命令会在终端打印能量分解、自洽场、单粒子谱和分波，完整记录写入 [point-bonn-b.json](results/point-bonn-b.json)。

在新机器或干净的项目副本中，使用 Python 3.11 或更高版本创建环境。依赖及版本范围见 [pyproject.toml](pyproject.toml)。单独运行程序可将 `".[dev]"` 换成 `.`。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m rbhf --help
```

Linux 和 macOS 下用 `python3 -m venv .venv`，将后续命令中的 `.\.venv\Scripts\python.exe` 和 `.\.venv\Scripts\rbhf.exe` 分别换成 `.venv/bin/python` 和 `.venv/bin/rbhf`。数值运算在 CPU 上完成，求解时将 BLAS 限为单线程。安装完成后数值求解可离线运行，无需读取论文文件或额外势文件。Wang 对比入口另需本地 v1 原文、内容索引及其图片。

## 原有命令行

| 命令 | 用途 | 默认输出 |
|---|---|---|
| `point` | 单个密度自洽求解，式（95）至（104） | `results/point.json` |
| `eos` | 扫描一组费米动量，估计饱和性质，对照表 3、5、7、8 | `results/eos.json` |
| `asymmetric` | 固定总密度下独立求解组成，逐点保存检查点 | `results/asymmetric.json` |
| `symmetry` | 提取二阶、四阶、六阶系数并检查稳定性 | `results/symmetry-bonn-b.json`、CSV、PNG |
| `vacuum` | 自由空间阈值散射长度，对照表 2 | [vacuum.json](results/vacuum.json) |
| `validate` | 重算三套势的真空与核物质基准、Bonn B 扫描和敏感性，含表 4 分波 | [key-quantities.json](results/key-quantities.json) |
| `plot` | 读取已保存的 `point`、`eos` 或 `validate` 文件绘图 | [visualization.png](results/visualization.png) |

## 二阶、四阶、六阶对称能

新增两个费米面、两个有效质量及独立中子质子场的非对称物质求解器。默认保持 Bonn B 正能态参考谱近似；推广假设及归一化见[第四步推导](notes/steps/step-04/derivation.md)。

令 $\delta=(\rho_n-\rho_p)/\rho$。固定总密度下，若相应导数存在，定义

$$
e(\rho,\delta)=e(\rho,0)+S_2\delta^2+S_4\delta^4+S_6\delta^6+\cdots,\qquad
S_{2j}=\frac{1}{(2j)!}\left.\frac{\partial^{2j}e}{\partial\delta^{2j}}\right|_{\rho,0}.
$$

先计算 $\rho=0.16\,\mathrm{fm}^{-3}$。三组网格见 [coarse](config/symmetry-coarse.toml)、[medium](config/symmetry-medium.toml)、[refined](config/symmetry-refined.toml)。脚本默认逐点独立求解 $\delta=0,\pm0.05,\ldots,\pm0.60$，镜像场仅用于初值，每一点仍重算残差和能量。每完成一点保存检查点，添加 `--resume` 可接续兼容的文件。

中网格十阶拟合的有限窗口参数为 $S_2=28.76595$、$S_4=0.83903$、$S_6=-4.31632\,\mathrm{MeV}$。网格变化分别为 $0.20737$、$11.18491$、$332.69501\,\mathrm{MeV}$，三个原点导数均未通过稳定性目标，正式值保留为 `null`。见[诊断 JSON](results/symmetry-bonn-b.json)、[CSV](results/symmetry-bonn-b.csv)及[拟合稳定性图](results/symmetry-bonn-b.png)。

```powershell
./.venv/Scripts/python.exe scripts/symmetry_scan.py --config config/symmetry-medium.toml --output results/asymmetric-bonn-b-medium.json --resume
./.venv/Scripts/python.exe scripts/symmetry_scan.py --config config/symmetry-refined.toml --delta 0 .05 -.05 .10 -.10 .15 -.15 .20 -.20 .25 -.25 .30 -.30 --output results/asymmetric-bonn-b-refined.json
./.venv/Scripts/python.exe -m rbhf symmetry --input results/asymmetric-bonn-b-refined.json --compare results/asymmetric-bonn-b-medium.json
./.venv/Scripts/python.exe scripts/validate_asymmetric.py
```

单个组成可用 `asymmetric --density 0.16 --delta 0.1 --config config/symmetry-medium.toml --output results/asymmetric-point.json`。非对称求解默认场残差目标为 $10^{-8}\,\mathrm{MeV}$，最多 $40$ 次试算，配置文件可覆盖。`solve_asymmetric()` 输入总密度和组成，返回两个质量、四个场、能量分解及历史。

`symmetry` 输出 JSON、CSV 和 PNG。`value_mev` 只在该阶通过数值诊断时填值，否则为 `null`；`finite_window_estimate_mev` 保留指定窗口和幂次的拟合参数。有限窗口参数不等于原点 Taylor 导数。图显示窗口与网格稳定性，自由气体值仅作算法基准。命令返回码 `1` 表示至少一阶尚未确定，仍正常生成诊断文件。见[计算报告](notes/steps/step-04/report.md)。

## 高动量积分上限

Bonn B 在默认 $30\,\mathrm{GeV}$ 网格上[追加积分至 $150\,\mathrm{GeV}$](config/high-cutoff-150-from-default.toml)，保留原有节点、权重和表 2 介子参数。[十三点对照](results/high-cutoff-eos-comparison.csv)中，每核子能量的最大变化为 $0.0601\,\mathrm{keV}$。在 $k_F=1.35$ 和 $1.60\,\mathrm{fm}^{-1}$，结果仍比表 3 高 $0.51491$ 和 $2.22657\,\mathrm{MeV}$。见[状态方程图](results/high-cutoff-150-from-default-bonn-b-scan.png)。

第一条命令复算两个代表点。第二条命令读取各组已保存的 JSON，生成[跨网格对照表](results/high-cutoff-comparison.csv)、[逐点能量变化](results/high-cutoff-eos-comparison.csv)和[分波对照图](results/high-cutoff-comparison.png)。其他上限、积分阶数和饱和区扫描的复算命令见[高截断报告](notes/steps/step-03/high-cutoff.md)。

```powershell
.\.venv\Scripts\rbhf.exe eos --potential B --kf 1.35 1.60 --config config/high-cutoff-150-from-default.toml --output results/high-cutoff-150-from-default-bonn-b.json
.\.venv\Scripts\python.exe scripts/high_cutoff_comparison.py
```

## Python 接口

```python
from rbhf import Grid, Settings, solve

result = solve(1.35, potential="B")
print(result.energy_mev, result.mass_ratio)
print(result.scalar_mev, result.vector_mev)
print(result.kinetic_mev, result.potential_mev)
print(result.waves_mev["3S1"], result.waves_mev["3D1"])
print(result.spectrum(1.35))
print(result.history[-1])

other = solve(
    1.35,
    potential="B",
    grid=Grid(j_max=10),
    settings=Settings(tolerance=1e-4, angle_average_start=True),
)
print(other.energy_mev - result.energy_mev)
```

`solve()` 接受 $k_F$。已知总重子数密度 $\rho$ 时，先计算 $k_F=(3\pi^2\rho/2)^{1/3}$。`spectrum(p)` 返回参考谱的 $(\mathcal U(p),\epsilon_p)$，输入单位为 $\mathrm{fm}^{-1}$，输出单位为 $\mathrm{MeV}$。在费米面以上该函数沿用已求得的常量场。仅在两个拟合点直接用式（98）求单粒子势。迭代未收敛时会抛出 `rbhf.ConvergenceError`，可从异常的 `history` 读取迭代记录。

## 物理实现

| 原文 | 计算内容 | 代码 |
|---|---|---|
| 表 2，式（61）至（64）、（73） | 六种介子的质量、耦合、形状因子和同位旋 | [model.py](src/rbhf/model.py) |
| 式（39）、（43）至（47）、（75）至（88） | 角积分、螺旋度振幅到 $LSJ$ 分波的变换和耦合道 | [potential.py](src/rbhf/potential.py) |
| 式（26）至（30）、（49）至（51）、（95）至（96） | 角平均 Pauli 算符、径向求积、两体梯形图和真空阈值 | [quadrature.py](src/rbhf/quadrature.py)、[thompson.py](src/rbhf/thompson.py) |
| 式（91）至（104） | 单空穴与双空穴积分、参考谱、自洽质量和能量 | [matter.py](src/rbhf/matter.py)、[solver.py](src/rbhf/solver.py) |
| 表 2 至 5、7、8 | 参考数据、差值、饱和拟合和画图 | [reference.py](src/rbhf/reference.py)、[reporting.py](src/rbhf/reporting.py)、[plotting.py](src/rbhf/plotting.py) |

论文 Markdown 的式（65）至（67）、（75）、（85）存在缺项或乱码，已对照同目录原始 PDF。页码、符号和积分测度见[物理方案](notes/physics-plan.md)。

1. 取 $M=938.926\,\mathrm{MeV}$、$\hbar c=197.327\,\mathrm{MeV\,fm}$。内部动量用 $\mathrm{MeV}$。六种介子为 $\pi,\eta,\rho,\omega,\delta,\sigma$。$\pi$ 和 $\eta$ 采用赝矢耦合，用真空质量按式（79）转换一次。矢量介子保留式（86）、（88）中固定的 $f_v/M$。反对称性要求 $(-1)^{L+S+T}=-1$。
2. 给定试探质量 $\tilde M=M+U_S$ 后，重算介质中的势和 $\tilde G$。令 $\mathbf s=(\mathbf p+\mathbf h)/2$、$\mathbf q=(\mathbf p-\mathbf h)/2$。中间动量 $k$ 的能量为 $\sqrt{\tilde M^2+s^2+k^2}$，Pauli 算符取角平均。每个分波块把式（95）化为线性方程组，耦合道联合求解。
3. 默认为两个占据态使用式（100）的 $\tilde z=\tilde E_p+\tilde E_h$，其中 $\tilde E_p=\sqrt{\tilde M^2+p^2}$。也可以按式（96）改用 $2\sqrt{\tilde M^2+s^2+q^2}$。两种方式都保留外腿的旋量归一化因子。连续谱中的常量 $U_V$ 在能量分母中抵消。
4. 用式（98）算出两个参考动量处的单粒子势，匹配 $\mathcal U(p)=\tilde M U_S/\tilde E_p+U_V$。消去 $U_V$ 后用带区间保护的割线法求解标量场。质量收敛后重新做双空穴积分，获得各分波对 $V/A$ 的贡献。耦合效应已计入相关对角元。

$$
\rho=\frac{2k_F^3}{3\pi^2},\qquad
\frac{\mathcal E}{A}=\frac{3}{k_F^3}\int_0^{k_F}p^2\left(\frac{M\tilde M+p^2}{\tilde E_p}-M\right)dp+\frac{V}{A},\qquad
\epsilon_p=\tilde E_p+U_V.
$$

能量积分中的动量和质量须用相同单位。密度公式使用 $\mathrm{fm}^{-1}$ 得到 $\mathrm{fm}^{-3}$。每核子总能和动能均已扣除自由核子静质量，负值表示束缚。单粒子能量 $\epsilon_p$ 保留静质量。

## 参数与收敛

`point` 和 `eos` 接受 `--config`。按 [refined.toml](config/refined.toml) 的格式写入想修改的字段即可。论文没有给出完整的积分网格和参考动量，下列默认值属于本项目的数值选择。

| TOML 节 | 字段 | 默认值 | 含义 |
|---|---|---|---|
| `grid` | `j_max` | $8$ | 最大总角动量，支持 $0$ 至 $12$ |
| `grid` | `n_k`、`n_tail` | $8$、$44$ | 两个低动量区间各自的求积阶数、对数尾区阶数 |
| `grid` | `n_theta` | $72$ | 介子交换角积分阶数 |
| `grid` | `n_s`、`n_q`、`n_t` | $8$、$7$、$2$ | 半总动量、相对动量或空穴角、双空穴夹角的分段求积阶数 |
| `grid` | `k_max` | $30000\,\mathrm{MeV}$ | 中间态动量积分上限，独立于表 2 的顶点截断质量 $\Lambda_\alpha$ |
| `grid` | `tail_split`、`n_tail_upper` | 不分段、$0$ | 可选的对数尾部分界动量（$\mathrm{MeV}$）及上段点数。上段点数计入 `n_tail`，分界须在对数尾区内部 |
| `grid` | `exponent` | $1$ | 式（73）各顶点的指数，改变它也会改变模型 |
| `solver` | `fit_low`、`fit_high` | $0$、$1$ | 参考动量占 $k_F$ 的比例，要求 $0\le p_1<p_2\le k_F$ |
| `solver` | `initial_mass_ratio` | $0.65$ | 初始 $\tilde M/M$ |
| `solver` | `tolerance`、`max_iterations` | $0.001\,\mathrm{MeV}$、$20$ | 标量场绝对残差阈值和最大试算次数 |
| `solver` | `angle_average_start` | `false` | `false` 用式（100），`true` 对起始能用式（96）的角平均 |

## 如何读结果

- JSON 的 `eos` 每行对应一个密度。`energy_mev`、`kinetic_mev`、`potential_mev`、`mass_ratio`、`scalar_mev`、`vector_mev` 为主要结果。`waves_mev` 给出势能分解，`spectrum` 给出参考谱，`history` 保存每次试算。顶层 `units`、`constants`、`environment`、`mesons` 和每行 `grid`、`settings` 用于复算。
- `paper` 只在有相同表列动量时出现，`delta` 是计算值减论文值。曲线上的连线只用于阅读。`table4_waves_mev` 对照表 4，把 $4\le J\le J_{\max}$ 合并为一项。`sensitivity` 里的 `delta_to_default` 是相对默认算法的变化。
- `saturation` 在离散最低点及其两侧各两个连续有效点上拟合二次函数。曲率为正且顶点位于内侧三点的范围时，给出 $k_{F,0}$、$\rho_0$、$\mathcal E_0/A$ 及 $K=k_{F,0}^2\,d^2(\mathcal E/A)/dk_F^2$。条件不足时为 `null`。`fit_rmse_mev` 描述局部拟合残差。压缩模量对采样间隔和窗口敏感。
- `field_residual_mev` 是末次标量场不动点残差的绝对值。`linear_residual` 记录线性方程的最大相对残差。`min_reciprocal_gain` 是物理右端项放大率的倒数指标，不能用作完整条件数。小于 $10^{-3}$ 时终端报警，需检查网格和潜在极点。
- 退出码 `0` 表示成功，`1` 表示存在求解失败点或验证阈值未满足，`2` 表示参数、文件或其他运行错误。自洽失败时该行标记为 `failed`，记录错误及可用的迭代历史，不填入伪收敛能量。画图仅使用收敛点。

## 已计算的结果与局限

下表把各势在默认网格上的五点拟合结果与原文表 5 对照。每格按“计算值 / 论文值”排列。

| 势与数据 | $k_{F,0}$（$\mathrm{fm}^{-1}$） | $\mathcal E_0/A$（$\mathrm{MeV}$） | $K$（$\mathrm{MeV}$） |
|---|---:|---:|---:|
| Bonn A [CSV](results/eos-bonn-a.csv) · [JSON](results/eos-bonn-a.json) | $1.3678 / 1.40$ | $-14.8724 / -15.59$ | $256.8 / 290$ |
| Bonn B [CSV](results/eos-bonn-b.csv) · [JSON](results/key-quantities.json) | $1.3250 / 1.37$ | $-13.0653 / -13.60$ | $192.2 / 249$ |
| Bonn C [CSV](results/eos-bonn-c.csv) · [JSON](results/eos-bonn-c.json) | $1.2903 / 1.32$ | $-11.8997 / -12.26$ | $170.2 / 185$ |

![Bonn B 的能量、与论文的差值、有效质量、两个自能场、分波和参数敏感性](results/visualization.png)

在 $k_F=1.60\,\mathrm{fm}^{-1}$，Bonn B 的每核子能量比论文高 $2.227\,\mathrm{MeV}$。使用 $40\,\mathrm{GeV}$ 的[加密网格](results/refined-bonn-b.json)后仍高 $2.195\,\mathrm{MeV}$。最大单项分波差出现在 ${}^1P_1$。固定质量的截断扫描中，该通道在 $5$ 至 $7\,\mathrm{GeV}$ 变化剧烈。低密度 $k_F=0.8\,\mathrm{fm}^{-1}$ 的默认解也触发强放大警告。这两组[截断](results/cutoff-diagnostic.json)和[低密度](results/low-density-diagnostic.json)结果单列为诊断。主扫描覆盖 $1.0$ 至 $1.6\,\mathrm{fm}^{-1}$，不宜把数值收敛直接解读为整个密度区间的物理精度。

Brockmann–Machleidt 路线限于正能态、动量无关的标量场和类时矢量场、连续谱、粒子粒子梯形图及双空穴线能量。非对称物质使用第四步明确记录的电荷交换和条件角平均推广。负能外态与空间矢量自能只在上述 Wang 对称物质路线实现。两条路线均未实现有限核、显式三体力、有限能散射或伤痕积分。

## 复查与测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m ruff format --check src tests scripts
.\.venv\Scripts\python.exe scripts/cutoff_study.py
.\.venv\Scripts\rbhf.exe eos --potential B --kf 0.8 0.9 --output results/low-density-diagnostic.json
```

[两体核报告](notes/steps/step-01/report.md)、[核物质报告](notes/steps/step-02/report.md)和[网格与饱和拟合报告](notes/steps/step-03/report.md)分别给出计算依据、数值结果和未解决的偏差。

## GitHub 对照

对照当前项目与 [keindex/DBHF](https://github.com/keindex/DBHF) 的复算结论见 [`notes/keindex-comparison.md`](notes/keindex-comparison.md)，固定对方提交、Bonn A、默认分波与截断的数值表见 [`results/keindex-comparison/eos-comparison.csv`](results/keindex-comparison/eos-comparison.csv)。已在两边都将 $J_{\max}$ 提到 $10$ 且将高分辨率 $3\,\mathrm{GeV}$ 网格作比较，在 $k_F=1.35\,\mathrm{fm}^{-1}$ 得到相差约 $1.4\,\mathrm{keV}$。该局部一致性不能替代全密度积分收敛；本项目的论文复现状态仍为“部分复现”，$30\,\mathrm{GeV}$ 高动量 $^1P_1$ 项另有显著网格敏感性。