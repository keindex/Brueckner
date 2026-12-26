# 非对称物质与对称能的计算约定

权威符号、真空参数和正能态归一化沿用[物理方案](../../physics-plan.md)所指的 Brockmann–Machleidt 文献。这里记录本项目对两个费米面、两个有效质量的推广；不把推广假设说成原文已经给出的非对称物质结果。

## 组成和两质量势核

固定总密度 $\rho=\rho_n+\rho_p$，定义

$$
\delta=\frac{\rho_n-\rho_p}{\rho},\qquad
k_{F,n/p}=\hbar c\left(\frac{3\pi^2\rho}{2}\right)^{1/3}(1\pm\delta)^{1/3},\qquad
\widetilde M_i=M+U_{S,i}.
$$

本节动量和质量以 $\mathrm{MeV}$ 表示，输入密度以 $\mathrm{fm}^{-3}$ 表示。每核子能量扣除真空静质量 $M$。每个组成都重新求解场，不冻结对称物质场。

采用原文静态介子顶点和正能态旋量。质量随物种和外腿改变；赝矢耦合转换和张量耦合的分母仍为真空质量。直接矩阵元的四腿质量为 $(\widetilde M_n,\widetilde M_n,\widetilde M_p,\widetilde M_p)$，电荷交换矩阵元为 $(\widetilde M_p,\widetilde M_n,\widetilde M_n,\widetilde M_p)$，顺序为第一粒子的出、入腿及第二粒子的出、入腿。

有序电荷基底 $(np,pn)$ 中，同位旋矢量算符的对角元为 $-1$，非对角元为 $2$。以 $D$ 和 $X$ 分别表示显式旋量计算的直接与电荷交换核，反对称化后的同位旋矢量贡献为

$$
V_{np}^{(1)}=-D+2\eta_{L'S'}X,\qquad \eta_{LS}=(-1)^{L+S}.
$$

同位旋标量贡献只保留直接核。等质量时 $X=D$，给出同位旋为 $1$ 的权重 $+1$ 和同位旋为 $0$ 的权重 $-3$，逐分波回归原程序。质量不同时保留 $L=J$ 扇区中的单态—三重态混合；相反宇称不耦合。没有平均两种质量。

## 两费米面的传播子

令 $\boldsymbol p_1=\boldsymbol s+\boldsymbol k$、$\boldsymbol p_2=\boldsymbol s-\boldsymbol k$。当 $sk>0$ 时，中间态同时在两个费米海外等价于 $a<t<b$，其中

$$
a=\frac{k_{F,1}^2-s^2-k^2}{2sk},\qquad b=\frac{s^2+k^2-k_{F,2}^2}{2sk},\qquad
t=\cos\angle(\boldsymbol s,\boldsymbol k).
$$

记 $\ell=\max(-1,a)$、$u=\min(1,b)$，则

$$
\overline Q=\frac{\max(0,u-\ell)}{2},\qquad
\overline t=\frac{u+\ell}{2}\quad (u>\ell),
$$

$$
\overline{p_1^2}=s^2+k^2+2sk\overline t,\qquad
\overline{p_2^2}=s^2+k^2-2sk\overline t.
$$

对中间能量采用允许角区间的条件平均动量，是参考谱角平均近似的明确推广。每个平均动量都在对应费米面外，双空穴起始态的传播子分母保持负值。等费米面时 $\overline t=0$，回归原程序。无允许区间时权重为零；$sk=0$ 时用阶跃极限。

径向节点 $k_\nu$ 的离散传播子为

$$
D_\nu=w_\nu k_\nu^2\overline Q_\nu
\frac{\widetilde M_1\widetilde M_2}{E_1(\overline p_1)E_2(\overline p_2)}
\frac{1}{E_1(p)+E_2(h)-E_1(\overline p_1)-E_2(\overline p_2)},
\quad E_i(p)=\sqrt{p^2+\widetilde M_i^2}.
$$

所有分波均解 Thompson 线性系统，不加经验展宽。常量矢量场在起始能与中间态能量之差中代数抵消。

## 四场自洽与能量归一化

每种粒子在自己的两个参考动量 $p_{i,1}$、$p_{i,2}$ 上匹配

$$
U_i(p)=\frac{\widetilde M_i}{E_i(p)}(\widetilde M_i-M)+U_{V,i}.
$$

两点相减，定义

$$
d_i=\frac{\widetilde M_i(p_{i,2}^2-p_{i,1}^2)}{E_i(p_{i,1})E_i(p_{i,2})[E_i(p_{i,1})+E_i(p_{i,2})]},
\qquad R_i=\frac{U_i(p_{i,1})-U_i(p_{i,2})}{d_i}-(\widetilde M_i-M).
$$

联立求解 $R_n=R_p=0$，再由任一点解两个矢量场。因此用两个质量变量并未少解两个场方程。默认参考动量为 $0$ 和各自的费米动量。

电荷道分波迹只乘磁简并因子 $2J+1$；同种粒子的单粒子势额外乘 $2$，混合粒子乘 $1$。不能沿用对称物质的共同同位旋简并因子。

两空穴积分用 $\boldsymbol p=\boldsymbol s+\boldsymbol q$、$\boldsymbol h=\boldsymbol s-\boldsymbol q$，在两个实际费米球内积分。每道几何权重为

$$
\frac{6s^2q^2\,ds\,dq\,dt}{k_{F,n}^3+k_{F,p}^3}.
$$

另乘旋量归一化和分波迹，最后将 $nn$、$pp$、$np$ 三项相加；混合项已含两个有序取向。独立检查混合项的两条计算路线：

$$
\frac{V}{A}=\frac{1}{2\rho}\sum_{i=n,p}\rho_i\langle U_i\rangle,\qquad
\left(\frac{V}{A}\right)_{np}=\frac{3}{k_{F,n}^3+k_{F,p}^3}
\int_0^{k_{F,n}}p^2U_{np}(p)\,dp.
$$

动能沿用原文参考谱旋量表达式：

$$
\frac{T}{A}=\sum_{i=n,p}\frac{\rho_i}{\rho}
\frac{3}{k_{F,i}^3}\int_0^{k_{F,i}}p^2\left[\frac{M\widetilde M_i+p^2}{E_i(p)}-M\right]dp.
$$

## 系数与数值诊断

所需导数存在时，定义

$$
e(\rho,\delta)=e_0+S_2\delta^2+S_4\delta^4+S_6\delta^6+\cdots,\qquad
S_{2j}=\frac{1}{(2j)!}\left.\frac{\partial^{2j}e}{\partial\delta^{2j}}\right|_{\rho,0}.
$$

正负组成分别执行场残差和能量积分。互换质量可作为镜像点初值，但不直接复制镜像能量。偶部用于提取，奇部用作物种交换误差指标。奇部很小不说明偶部积分误差很小。

令 $f(x)=[e(x)+e(-x)]/2-e(0)$，中心模板为

$$
\widehat S_2(h)=\frac{f(h)}{h^2},\qquad
\widehat S_4(h)=\frac{f(2h)-4f(h)}{12h^4},\qquad
\widehat S_6(h)=\frac{f(3h)-6f(2h)+15f(h)}{360h^6}.
$$

模板存在更高幂截断误差。另用缩放偶多项式与奇异值分解拟合，最高幂取 $6$、$8$、$10$，窗口取 $0.30$、$0.45$、$0.60$。未覆盖窗口不得参与完整稳定性检验。

对数候选项使用 $\delta^4\ln|\delta|$ 与 $\delta^6\ln|\delta|$，不把窗口缩放吸收到对数内。窗口、截断、网格及场容差变化是诊断，不是统计误差。变化过大时保存有限窗口拟合值，正式导数值留空；不据此证明物理非解析性。

## 自由气体基准

令 $k=\hbar c(3\pi^2\rho/2)^{1/3}$、$E=\sqrt{M^2+k^2}$，相对论自由气体系数为

$$
S_2^{\rm FG}=\frac{k^2}{6E},\qquad
S_4^{\rm FG}=\frac{k^2(10k^4+11k^2M^2+4M^4)}{648E^5},
$$

$$
S_6^{\rm FG}=\frac{k^2(176k^8+428k^6M^2+477k^4M^4+260k^2M^6+56M^8)}{34992E^9}.
$$

它们只用于验证算法和阶乘，不作为 Bonn B 相互作用体系的结果。
