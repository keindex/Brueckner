# 第四步：二阶、四阶、六阶对称能

## 状态与范围

分类为 code-allowed。原方案于 2026 年 12 月 13 日获批，批准范围仅为 Bonn B。用户随后要求也计算 Bonn A 和 Bonn C 并进行对比；这是范围修订，当前修订版待用户确认。原方案确认不视为对本次修订版的确认。实施前检查确认：原有程序仅计算对称物质，没有非对称能量样本。这里的阶数指非对称参数的幂次，不是多体微扰阶数。

权威符号来源为[原物理方案](../../physics-plan.md)及其中 Brockmann–Machleidt 文献；新增定义见下文。固定 Bonn A、B、C 三套势及其原有参数，使用相同的零温、自旋饱和、正能态、动量无关标量场及类时矢量场近似。保持各势原有的质量、能量零点、旋量归一化和介子参数，不重新拟合相互作用，不称为全 Dirac 空间结果。

本次仅比较总密度 $\rho=0.16\,\mathrm{fm}^{-3}$，它是共同参考密度，不预设为模型饱和密度；暂不进行密度扫描。Bonn B 已有结果作为基线，只补算 Bonn A 和 Bonn C。三套势采用相同的非对称度采样、拟合窗口、拟合阶数和提取定义。对 A、C 分别执行中网格、加密网格及紧容差诊断，并用 B 已保存的对应诊断检查可比性。跨势主比较采用共同中网格、$|\delta|\le0.60$ 窗口及十阶偶多项式有限窗口估值；只有满足原方案稳定性判据的系数才标为已确定的 Taylor 系数。

## 物理定义

固定总密度，沿用每核子能量 $e=\mathcal E/A$ 扣除自由静质量的约定：

$$
\delta=\frac{\rho_n-\rho_p}{\rho},\qquad \rho=\rho_n+\rho_p,\qquad \rho_{n,p}=\frac{\rho}{2}(1\pm\delta),\qquad k_{F,n/p}=\left(\frac{3\pi^2\rho}{2}\right)^{1/3}(1\pm\delta)^{1/3}.
$$

若原点附近具备所需的可微性，则

$$
e(\rho,\delta)=e(\rho,0)+S_2\delta^2+S_4\delta^4+S_6\delta^6+\cdots,\qquad S_{2j}(\rho)=\left.\frac{1}{(2j)!}\frac{\partial^{2j}e}{\partial\delta^{2j}}\right|_{\rho,\delta=0},\quad j=1,2,3.
$$

三个系数单位均为 $\mathrm{MeV}$，阶乘分别为 $2$、$24$、$720$。对称物质密度导数不能替代固定密度的组成导数；纯中子物质与对称物质能量差不能单独分离三个系数。

## 必需的求解扩展

1. 分别处理 $nn$、$pp$、$np$ 道、两个费米面和占据态积分。重建自旋与电荷道的反对称迹，不套用共同同位旋简并因子；检查质量分裂时必要的道耦合。
2. 每个组成独立求解四场 $U_{S,n}$、$U_{S,p}$、$U_{V,n}$、$U_{V,p}$，参考动量取各物种自身费米面内的两点。不能冻结对称物质场。
3. 从介子顶点和 Dirac 旋量推广两有效质量的势核，并在质量相等时逐分波回归现有势核；不能把两质量平均后直接代入现有函数。
4. 对 $sk>0$，广义角平均 Pauli 算符为

$$
a=\frac{k_{F,1}^2-s^2-k^2}{2sk},\qquad b=\frac{s^2+k^2-k_{F,2}^2}{2sk},\qquad \overline Q_{12}=\frac12\max\{0,\min(1,b)-\max(-1,a)\}.
$$

在 $sk=0$ 时使用两粒子占据判据的极限。传播子明确沿用原模型的中间态动量角平均近似，分别使用两有效质量，不隐含共同费米面或质量平均。

5. 按实际两个费米海积分能量，输出动能、各道势能及总能；独立验证双占据态积分等于单粒子势占据态平均的一半。

## 高阶提取与误差检查

初始采样 $\delta=0,\pm0.05,\pm0.10,\ldots,\pm0.60$，根据首点误差调整并记录步长。独立计算互换中子质子的点，检查偶对称性，再使用能量偶部。

同时使用中心差分与缩放偶多项式拟合。最高幂取 $6$、$8$、$10$，检查 $|\delta|\le0.30,0.45,0.60$ 的窗口。记录步长、条件数、拟合残差及随网格、容差的变化。拟合残差不单独充当完整误差条。

检查含 $\delta^4\ln|\delta|$ 和 $\delta^6\ln|\delta|$ 的候选模型。若支持非解析项或差分无稳定平台，则报告导数定义的高阶系数未确定，不能把有限窗口拟合参数冒充 Taylor 系数。对数项在原点按极限处理，并明确其自变量约定。

检查的文献动机：Wellenhofer、Holt、Kaiser，Divergence of the isospin-asymmetry expansion of the nuclear equation of state in many-body perturbation theory，arXiv:1603.02935。该文的二阶微扰结果不是本项目 RBHF 的直接基准，不能据此预先宣告本模型必然发散。

## 验收与保存

- 对称极限：势核、Pauli 算符、场与能量回归现有实现；不同积分路线的差异应随网格加密减小。保留现有测试。
- 自由气体极限：核验三个解析系数。用已知八阶、十阶和对数项的合成能量检验截断误差、阶乘和失效判别。自由气体值只作基准。
- 首点从场残差目标 $10^{-8}\,\mathrm{MeV}$ 起步，报告实际可达值。场残差不等于能量误差；由能量复算变化传播系数误差。三个系数的数值变化目标分别取 $0.1$、$0.02$、$0.02\,\mathrm{MeV}$，只是验收目标，不预先保证物理精度。逐阶标记未收敛。
- 扩展现有命令行，提供非对称单点和系数提取入口，保留参数校验及失败语义。
- results/asymmetric-bonn-b.json 保存原始能量样本、两个费米动量、两有效质量、四场、网格、残差和迭代记录。
- results/symmetry-bonn-b.json 及 results/symmetry-bonn-b.csv 保存三个系数、单位、定义、误差估计、收敛状态与提取诊断；未确定值留空并记录原因。
- The saved figure results/symmetry-bonn-b.png compares finite-window estimates for all three orders across fit windows and polynomial degrees. report.md records commands, validation and limitations.

### Bonn A、B、C 对比（本次范围修订）

- 为 Bonn A 和 Bonn C 分别保存完整非对称能量采样与对称能提取结果：results/asymmetric-bonn-a.json、results/asymmetric-bonn-c.json、results/symmetry-bonn-a.json、results/symmetry-bonn-c.json，并保留 CSV 导出。
- 保存跨势汇总 results/symmetry-bonn-abc-comparison.csv 和 results/symmetry-bonn-abc-comparison.json，逐势列出 $S_2$、$S_4$、$S_6$ 的估值、误差诊断和收敛状态；未确定的 Taylor 系数留空，有限窗口估值单独标识。
- 保存跨势图 results/symmetry-bonn-abc-comparison.png，以共同拟合设置比较三套势，并显示各自网格/容差敏感度。
- 更新本步 report.md，记录新增计算命令、跨势比较条件、验证结果、未收敛项和适用范围。验收要求：A、B、C 在同一参考密度和共同拟合约定下均有可核查结果；不得将有限窗口拟合值误称为收敛 Taylor 系数。

本修订版待用户确认。确认后完成 A、C 计算及与既有 B 结果的共同条件比较；本次范围限于参考密度 $\rho=0.16\,\mathrm{fm}^{-3}$。实际结果和未通过的数值判据以本目录 report.md 为准；不以场迭代收敛代替高阶系数收敛。
