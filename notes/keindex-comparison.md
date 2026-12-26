# `keindex/DBHF` 对照：能量差异来自哪里

**日期：2026-12-17。** 本对照固定 GitHub 仓库提交 `0139fd8d6cb0213e3d2c4059927bd9bb8e44588d`，只重算 Bonn A 对称核物质；没有改本项目求解器，也没有覆盖原 Wang 结果。完整逐点数据、配置、场残差和能量闭合误差见 [`summary.json`](../results/keindex-comparison/summary.json) 与 [`eos-comparison.csv`](../results/keindex-comparison/eos-comparison.csv)。

## 结论

用户所见的“大差异”首先不是两个 Bonn A 势或两个能量公式算错了，而是**比较时使用了不同的最大分波**：GitHub 仓库的普通配置取 $J_{\max}=1$；当前目录 Wang v1 全空间扫描取 $J_{\max}=10$。在 $k_F=1.35\,\mathrm{fm}^{-1}$、两者都用 $2\,\mathrm{GeV}$ 相对动量上限时，DBHF 自己把 $J_{\max}$ 从 $1$ 提到 $10$，$E_{20}$ 就从 $-3.346$ 变为 $-15.301\,\mathrm{MeV}$，移动了 $-11.956\,\mathrm{MeV}$。本项目在 $J_{\max}=1$、同为 $2\,\mathrm{GeV}$ 时得到 $-3.366\,\mathrm{MeV}$，与 GitHub 默认的 $-3.346\,\mathrm{MeV}$ 仅差 $0.021\,\mathrm{MeV}$。本项目原 $30\,\mathrm{GeV}$ 存档值为 $-14.784302\,\mathrm{MeV}$，与 GitHub 默认值表面相差 $-11.438744\,\mathrm{MeV}$。控制变量结果显示，添加高分波改变约 $-11.956\,\mathrm{MeV}$，随后把本项目 $J=10$ 上限从 $2$ 提至 $30\,\mathrm{GeV}$ 改变约 $+0.556\,\mathrm{MeV}$，余量主要来自网格。

调整到相同 $J_{\max}=10$ 后，当前项目的 $2\,\mathrm{GeV}$ 结果与 GitHub 的低阶默认数值网格相差 $0.012$–$0.150\,\mathrm{MeV}$；把两边都加密到 $3\,\mathrm{GeV}$ 方案后，相差约 **$0.0014\,\mathrm{MeV}$（$1.4\,\mathrm{keV}$）**。这说明两个程序实现的主要方程在抽查点上一致；其余小差别来自有限数值网格、外场/积分求积与插值，而不是 $10\,\mathrm{MeV}$ 量级的程序错误。

另有一个不可忽略的限定：原来的 $30\,\mathrm{GeV}$ 路线在高动量 $^1P_1$ 通道显示非单调截断敏感性。**不能据“截断更大”就认为当前 $30\,\mathrm{GeV}$ 全空间扫描一定比 GitHub 的 $2$–$3\,\mathrm{GeV}$ 解更接近连续极限。** 这一问题也与本项目先前留下的“部分复现”结论相符，未在这里通过调参或拼接数值消除。

## EOS 数值对照

除左侧 $J_{\max}=1$ 默认对照外，表内其余量均采用相同 $2\,\mathrm{GeV}$ 截断；“GitHub $J=10$”是对方标准配置只改 $J_{\max}$ 的复算，“本项目 $J=10$”是本项目原细网格（$84$ 个中间动量、$64$ 个投影角）下的独立重算。$\Delta E_{J=10}$ 是“本项目减 GitHub”，不是论文误差。

| $k_F$ ($\mathrm{fm}^{-1}$) | GitHub 默认 $J_{\max}=1$ | GitHub $J_{\max}=10$ | 本项目 $J_{\max}=1$ | 本项目 $J_{\max}=10$ | $\Delta E_{J=10}$ ($\mathrm{MeV}$) |
|---:|---:|---:|---:|---:|---:|
| 1.10 | -6.970 | -12.467 | -6.978 | -12.479 | -0.012 |
| 1.20 | -6.146 | -13.836 | -6.156 | -13.854 | -0.018 |
| 1.30 | -4.540 | -14.939 | -4.555 | -14.968 | -0.030 |
| 1.35 | -3.346 | -15.301 | -3.366 | -15.340 | -0.039 |
| 1.40 | -1.822 | -15.471 | -1.852 | -15.524 | -0.053 |
| 1.50 | +2.463 | -14.958 | +2.403 | -15.049 | -0.090 |
| 1.60 | +8.940 | -12.664 | +8.825 | -12.814 | -0.150 |

以上均为 $E_{20}$，即动能与 G 矩阵势能的每粒子双空穴表达式，扣除了自由核子静质量。两程序也各自计算 $E_{21}$ 作自洽检查。GitHub 的 $J_{\max}=10$ 扫描每点报告的 $E_{20}$ 与 $E_{21}$ 之差为 $0.00065$–$0.00320\,\mathrm{MeV}$，末步场残差为 $0.033$–$0.046\,\mathrm{MeV}$。因此这些检查支持其“有限离散方程的固定点已收敛”，但**不**说明分波、动量截断或论文复现精度已收敛。

## 差异的具体来源

### 1. 普通配置截断到 $J=1$，是主因

GitHub 的 [`configs/standard.json`](https://github.com/keindex/DBHF/blob/0139fd8d6cb0213e3d2c4059927bd9bb8e44588d/configs/standard.json#L1-L15) 写明：Bonn A、$n_k=32$、$k_{\max}=2000\,\mathrm{MeV}$、$J_{\max}=1$、$12$ 个投影角、$8$ 个占据外场动量节点和每种角积分 $4$ 点；配置中场残差阈值为 $0.05\,\mathrm{MeV}$。可复用的 [`SolverConfig`](https://github.com/keindex/DBHF/blob/0139fd8d6cb0213e3d2c4059927bd9bb8e44588d/src/dbhf/solvers/config.py#L20-L38) 的默认值还更粗，$n_{\mathrm{field}}=4$、$n_{\mathrm{hole}}=4$、$J_{\max}=1$。主 EOS 表是在对应结果文件中记录的 `standard.json` 配置下重新计算的。

用相同的 GitHub 程序、相同密度和低阶配置，只改 $J_{\max}$ 得到：

| $J_{\max}$ | 1 | 2 | 3 | 4 | 6 | 8 | 10 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $E_{20}$ ($\mathrm{MeV}$) | -3.346 | -16.713 | -14.179 | -15.734 | -15.403 | -15.322 | -15.301 |

这个短分波序列本身非单调，因此 $J_{\max}=10$ 也不被当作已经通过无限分波收敛测试的证据。冻结场的分波诊断中，$J=2$ 项总势能约 $-12.430\,\mathrm{MeV}$；其中张量耦合的 $^3P_2$–$^3F_2$ 通道约 $-6.810\,\mathrm{MeV}$。它们在默认 $J_{\max}=1$ 计算里完全不存在。该冻结场分解用于展示遗漏哪些相互作用通道，不能直接等同于重新自洽后 EOS 的能量差。

### 2. 两程序用的 Bonn A 不是差异来源

程序逐项比较了 $\pi,\eta,\sigma,\delta,\omega,\rho$ 的质量、$g^2/(4\pi)$、单极形状因子截断、同位旋类型和张量比，全部逐项相等；$M=938.926\,\mathrm{MeV}$ 也完全相等。只有单位常数的表示不同：$\hbar c=197.3269804$ 与 $197.327\,\mathrm{MeV\,fm}$，差约 $2.0\times10^{-5}\,\mathrm{MeV\,fm}$，不足以解释 MeV 级偏差。验证明细见 [`potential-match.json`](../results/keindex-comparison/potential-match.json)；相互作用输入可在 [GitHub `bonn.py`](https://github.com/keindex/DBHF/blob/0139fd8d6cb0213e3d2c4059927bd9bb8e44588d/src/dbhf/physics/bonn.py#L20-L128) 与[本项目 `model.py`](../src/rbhf/model.py#L1-L51)核对。

两边的对称核物质计算均保留四类正/负能外部 Dirac 配对、只在 Thompson 梯形中传播正能中间态、按 Pauli 阻塞取正能费米海，并各自报告式（20）、式（21）型能量。因此不应把全 Dirac 外态和正能默认分波混为一谈：GitHub 的“full-Dirac”不代表它的普通输入已经收敛到高 $J$。

### 3. $2$–$3\,\mathrm{GeV}$ 以上仍有网格和插值的末位差别

GitHub 的标准 EOS 网格在各求积维度都比当前精细配置粗，且将场用线性插值；本项目使用 $84$ 个中间动量、$64$ 个投影角、$24$ 个费米海径向点和 $12$ 个夹角点，并在动量格点之间对谱场使用保形三次插值。外动量/空穴格点、求积节点、积分映射和自洽停止阈值也不完全相同。这些量级小于分波与高动量效应，但能影响最终几十到几百 keV；上表相同 $J=10$、$2\,\mathrm{GeV}$ 的最大差值 $0.150\,\mathrm{MeV}$ 出现在 $k_F=1.60\,\mathrm{fm}^{-1}$，不能仅归因于单一个数值旋钮。

将双方都放到较高分辨率方案，在 $k_F=1.35\,\mathrm{fm}^{-1}$ 得到：

| 量 | 当前项目（$J=10$, $3\,\mathrm{GeV}$） | GitHub（`paper_resolution.json` 的 $J=10$, $3\,\mathrm{GeV}$） |
|---|---:|---:|
| $E_{20}$ ($\mathrm{MeV}$) | -15.470173 | -15.468799 |
| $E_{21}$ ($\mathrm{MeV}$) | -15.470168 | -15.468800 |
| 费米面 $U_S$ ($\mathrm{MeV}$) | -380.8653 | -380.8645 |
| 费米面 $U_0$ ($\mathrm{MeV}$) | +301.3828 | +301.3802 |
| 费米面 $U_V$ ($\mathrm{MeV}$) | -9.3691 | -9.3689 |

GitHub 一侧沿用 `paper_resolution.json` 网格，但将混合系数设为 $0.7$、场残差阈值收紧到 $10^{-4}\,\mathrm{MeV}$；本项目保留 refined 设置。这里仍是“网格配置相近但不完全相同”的独立复算，不是严格逐节点同输入。结果的差值为 $-0.001374\,\mathrm{MeV}$；高分辨率 GitHub 计算的场残差为 $2.73\times10^{-5}\,\mathrm{MeV}$。因此 GitHub Bonn A 对称程序并非算出一个根本不同的物理分支；仅拿它默认 $J=1$ 的输出与本项目 $J=10$ 输出相比才会产生巨大表观差异。

另对 $k_F=1.35\,\mathrm{fm}^{-1}$ 的两个代表性 $P,q,W$ 几何，使用相同 $J\le10$、$24$ 动量点、$24$ 角点、$2\,\mathrm{GeV}$ 网格和完全相同的三场，比较了两套程序的静态势矩阵元、Thompson 传播子以及两个起始能下的反对称 $G$ 矩阵。各相对 Frobenius 差在 $10^{-14}$ 附近，传播子差约 $10^{-16}$。详见 [`matched-probe.json`](../results/keindex-comparison/matched-probe.json)。这验证的是两个几何点上的计算链，不应夸大为整个积分域或全 EOS 的独立证明。

### 4. 为什么不能直接把 $30\,\mathrm{GeV}$ 结果当成“更正确”

先冻结本项目 $2\,\mathrm{GeV}$、$J=10$ 的三场，只改变高动量积分上限。在当前求积规则下，动能固定为 $+14.60634\,\mathrm{MeV}$：

| $k_{\max}$ ($\mathrm{GeV}$) | 固定场 $E_{20}$ ($\mathrm{MeV}$) | $^1P_1$ 势能贡献 ($\mathrm{MeV}$) | $J=2$ 势能合计 ($\mathrm{MeV}$) |
|---:|---:|---:|---:|
| 2 | -15.34034 | +3.16000 | -12.43010 |
| 3 | -15.46107 | +3.04547 | -12.43047 |
| 5 | -16.12458 | +2.38296 | -12.43049 |
| 30 | -14.82256 | +3.68513 | -12.43049 |

由于只延伸高动量部分，这里的 $J=2$ 势能几乎不变；$2$ 到 $30\,\mathrm{GeV}$ 的非单调改变集中在 $J=1$，尤其是单态 $^1P_1$ 通道。此表是**固定场灵敏度**，不是各截断下重做完全自洽后的 EOS。

再用对数求积只在 $2\,\mathrm{GeV}$ 以上按区间追加节点、不挪动原节点：$^1P_1$ 值从 $3.1600$（$2\,\mathrm{GeV}$）到 $3.0455$（$3$），到 $2.3828$（$5$），在 $7.5\,\mathrm{GeV}$ 跳到 $4.1629$，最后在 $30\,\mathrm{GeV}$ 附近为 $3.6254$。加密本身没有消掉这段非单调性，说明单纯扩大上限不足以证明高动量积分已收敛。$7.5\,\mathrm{GeV}$ 起，诊断还在全部 $13$ 个采样总动量上检出低于费米面粒子谱 $2E_F^+$ 阈值的 $^1P_1$ 离散谱模；这是对高动量结构的警告，**不是已完成极点/主值分析，也不足以断言它就是全部偏差的唯一机制**。对开道极点，GitHub 传播子明确要求另作主值处理而不是靠随意加 $i\epsilon$。[本项目既有径向谱诊断](../src/rbhf/full_dirac/validation.py#L100-L136) 也观察过 $^1P_1$ 谱随网格移动。详数见 [`nested.json`](../results/keindex-comparison/nested.json) 与 [`frozen.json`](../results/keindex-comparison/frozen.json)。

## 验证范围与复算

GitHub 仓库自身在 [`README.md`](https://github.com/keindex/DBHF/blob/0139fd8d6cb0213e3d2c4059927bd9bb8e44588d/README.md#L1-L17) 明确写明论文曲线尚未完成数值复现认证，保存结果也将 `integration_converged` 和 `paper_reproduction_validated` 标为 `false`。当前项目第七步同样标为部分复现；高密度 $1.6\,\mathrm{fm}^{-1}$ 的 **30 GeV** Bonn A 解失败，没有用失败点插值或和另一套截断拼接。可复查原说明[步骤报告](steps/step-07/report.md#L1-L6)和高密度结果[`A-1.600000000.json`](../results/wang-2021-v1/refined/A-1.600000000.json)。

本次对照所用密度、求解状态和逐点残差记录在 CSV；源代码不是 GitHub 的副本，所用公开修订固定在提交 `0139fd8d6cb0213e3d2c4059927bd9bb8e44588d`。快速重算已保存的固定场分波和截断检查：

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\compare_keindex.py frozen
.\.venv\Scripts\python.exe -X utf8 scripts\compare_keindex.py nested
.\.venv\Scripts\python.exe -X utf8 scripts\summarize_keindex.py
```

在该仓库克隆仍位于 `tmp/keindex-dbhf` 时，可复算两点逐节点势/传播子/G 矩阵核对及 Bonn 参数核对：

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\compare_keindex.py matched --repo tmp\keindex-dbhf
.\.venv\Scripts\python.exe -X utf8 scripts\compare_keindex.py potential --repo tmp\keindex-dbhf
```

原始 GitHub 运行与高分辨率控制变量配置分别保存于 [`standard/`](../results/keindex-comparison/standard/)、[`standard-J10/`](../results/keindex-comparison/standard-J10/)、[`paper-numba-cold.json`](../results/keindex-comparison/paper-numba-cold.json)，复算驱动为[`compare_keindex.py`](../scripts/compare_keindex.py)及[`summarize_keindex.py`](../scripts/summarize_keindex.py)。