# Dirt RT 矩降噪器的数学架构

漫反射和镜面各自维护原始时域历史与最终空域历史。每帧用重投影后的原始历史累积新样本，再依次执行六级全分辨率空域滤波。快速光响应在时域混合前，用当前帧 1 spp 探针和上一帧最终空域结果判断灯光变化。

## 信号和存储

令 $Y$ 为一次入射光估计的亮度，$\omega$ 为入射方向。光照状态为

$$
(\mu,\mathbf m,B,\mathbf c,q)
=\bigl(E[Y],\,E[Y\omega],\,E[Y^2],\,(E[\mathrm{Co}],E[\mathrm{Cg}]),\,1/\sqrt{N_{\rm eff}}\bigr).
$$

漫反射在 EON 路径上估计几何半球内的入射光测度 $L_i\,d\omega$。关闭 EON 时，漫反射样本带有 Disney $F_d/\pi$ 因子。镜面估计 $p_{\rm VNDF}L_i\,d\omega$，合成时用 $f_s|N\cdot\omega|/p_{\rm VNDF}$ 查询其方向分布。这里 $p_{\rm VNDF}$ 是 GGX 采样 PDF，滤波状态中的 $q$ 量化有效样本数。[漫反射测度](../../doc/hemisphere_diffuse_decoder.md) · [镜面测度](../../doc/specular_path_guiding.md)

有效的 1 spp 输入设 $q=1$ 和 $B=Y^2$，无效光照包以 $q=0$ 标记。每个包占 16 字节，四个 FP16 对依次存放 `(M_x,M_y)`、`(M_z,Y)`、`(Co,Cg)`、`(sqrt(B),q)`。光照权重对 $\mu,\mathbf m,B,\mathbf c$ 统一线性混合，二阶矩在读取时平方、混合后开方。光照门控只读取亮度、方向矩和方差估计，色度跟随同一组权重。[状态编解码](core/state.glsl)

## 重投影与时域累积

漫反射在 ray1 确定第一处不透明命中后，用几何法线、相机和物体运动构造表面足迹。上一帧的四个双线性 tap 要通过历史帧戳和足迹校验。同一组有效 tap 重建原始与最终历史，有效双线性权重之和给出覆盖率 $c$。重建时按完全相关传播 $q_h=\sum a_jq_j$，其中 $a_j$ 为归一化有效权重。[漫反射重投影](history/diffuse_reprojection.glsl)

镜面分别查找主表面和虚像历史。虚像点沿视线放在 $d+t_{\rm hit}g$ 处，$d$ 为主表面距离，$g$ 为依赖视角和粗糙度的主方向因子。按材质签名、法线、平面距离、像素足迹和命中类型校验 tap，再按视角变化及 hitT 一致性混合表面与虚像结果。完全镜面使用首个反射命中的法线展开虚像平面，在上一帧相机空间逐 tap 校验点到平面的距离。部分有效 tap 按覆盖率贡献历史。反射天空时用方向重投影。hitT 还用于跟踪和发布虚像距离，空间滤波的镜面几何引导来自主表面。[镜面重投影](passes/reproject_specular.glsl)

设 $C$ 为可设定的原始时域上限，$q_f=1/\sqrt C$。计算权重时，当前样本与旧历史的 $q$ 先各自钳到至少 $q_f$。覆盖率不足时，再将历史的有效 $q$ 提高到至少 $\min(1,q_c\sqrt{(1-c)/c})$。无有效历史或 $C\le1$ 时直接使用当前帧。

用钳制后的 $v_c=q_c^2$ 和 $v_h=q_h^2$，按独立时域创新求当前帧权重

$$
\alpha_0=\frac{v_h}{v_c+v_h}.
$$

如果 $v_c\alpha_0^2+v_h(1-\alpha_0)^2<1/C$，取方程 $v_c\alpha^2+v_h(1-\alpha)^2=1/C$ 的较大根，并钳到 1

$$
\alpha_0=\min\!\left(1,\frac{v_h+\sqrt{\max\bigl((v_c+v_h)/C-v_cv_h,0\bigr)}}{v_c+v_h}\right).
$$

新样本为 1 spp、覆盖率为 1 且历史有效样本数达到 $C$ 时，较大根为 $2/(C+1)$。快速光响应给出 $d\in[0,1]$，最终权重为 $\alpha=\alpha_0+(1-\alpha_0)d$。用 $\alpha$ 混合光照矩，使用**原始输入**的 $q$ 写回

$$
q_{\rm out}=\sqrt{\alpha^2q_{\rm current}^2+(1-\alpha)^2q_{\rm history}^2}.
$$

原始时域结果写入历史并作为空域输入。最终空域结果单独发布给合成、下一帧的光响应和路径引导。[时域公式](core/state.glsl) · [时域派发](passes/temporal.glsl) · [发布](passes/publish.glsl)

## 空域门控

每一级使用中心点和四对对称 tap。前三层使用固定坐标，后三层从蓝噪声表取旋转角。全分辨率的第 4、5 级加帧相位。探针使用静态旋转，并按探针半径倍率缩放其旋转偏移。各 tap 的基础质量、亮度和方向系数、相关因子均固定在模型中。[全分辨率漫反射模型](models/spatial_diffuse_model.glsl) · [镜面和探针模型](models/spatial_model.glsl)

当前漫反射模型固定采样位置，用 1–64 spp 的漫反射入射矩训练。训练涵盖高低 spp 相邻的区域，优化亮度与方向矩的误差及梯度，并用独立样本估计校准 $q$。更新模型时应成组使用其基础质量、门控系数、因子载荷和方差先验。

对中心 $i$ 和邻居 $j$，定义单样本的亮度尺度 $V^Y$ 和方向尺度 $V^M$

$$
P=(1-q^2)\max(B-\mu^2,0)+q^2p^2\mu^2,\qquad
V^Y=P,\qquad V^M=\max(P+\mu^2-\|\mathbf m\|^2,0).
$$

$p$ 为拟合的低样本先验。全分辨率漫反射使用 $p=1.370231628$ 和接收像素 $i$ 的样本数定标。镜面和两路探针使用 $p=1.8594836$ 及对称联合方差。对 $k\in\{Y,M\}$，归一化分母为

$$
D^k_{i\leftarrow j}=(V_i^k+V_j^k)\,q_i^2
\quad\text{（全分辨率漫反射）},
\qquad
D^k_{ij}=V_i^kq_i^2+V_j^kq_j^2
\quad\text{（镜面与探针）}.
$$

中心定标使高 $N_{\rm eff}$ 像素更严格地接收低 $N_{\rm eff}$ 邻居。在零命中的有效像素上，邻居的 $V_j^k$ 仍能给分母提供尺度。两点各自的 $q$ 都参与其单样本方差的估计。

光照距离和 tap 权重为

$$
d_{\rm light}=\sqrt{
\lambda_Y^2\,\frac{(\mu_i-\mu_j)^2}{D^Y}
+\lambda_M^2\,\frac{\|\mathbf m_i-\mathbf m_j\|^2}{D^M}},
\qquad
w_j=b_j\,e^{-(d_{\rm light}+d_{\rm plane}+d_{\rm spec})}.
$$

分母以 $10^{-20}$ 托底。归一化残差限幅后转为 FP16 计算平方和，光照矩用 FP32 累加。几何距离 $d_{\rm plane}$ 用逆视深度 $z=1/\max(\mathrm{viewZ},10^{-4})$ 拟合中心局部平面。两侧同号斜率取绝对值较小者。邻居的绝对平面残差除以 $\max(0.003|z_i|,10^{-8})$，距离上限为 80。漫反射取不透明命中深度，镜面取主表面深度。[几何权重](core/geometry.glsl)

镜面降噪引导在入口使用 $r=\max(\sqrt{\alpha_{\rm GGX}},r_{\min})$，$r_{\min}$ 默认取 0.075。主方向 $\mathbf R$、探针聚合、快速光响应和空间权重都从这份引导读取粗糙度。时域几何重投影从主表面缓冲读取材质粗糙度。镜面 tap 的角距离为 $\tfrac12\|\mathbf R_i-\mathbf R_j\|^2$，拒绝强度近似 $r_i^{-4}-1$，粗糙度距离使用 $k_r|r_i-r_j|$。下限取零时，完全镜面要求方向相同。[引导入口](passes/prepare.glsl) · [空域实现](core/spatial.glsl)

## 空域相关性

均值和二阶矩用 $a_j=w_j/\sum w$ 混合。令 $b'_j=a_jq_j$ 与因子载荷 $f_j\in[0,1]$，有效样本尺度由半正定相关模型传播

$$
q_{\rm out}^2
=\sum_j(1-f_j^2)(b'_j)^2+\left(\sum_j f_j b'_j\right)^2.
$$

模型等价于相关矩阵 $\operatorname{diag}(1-f^2)+ff^\mathrm T$。它包含所有邻居之间的交叉相关，所有载荷为 1 时退化为 $q_{\rm out}=\sum a_jq_j$。探针坐标舍入后若两个 tap 指向同一 texel，额外补上 $2b'_j b'_k(1-f_jf_k)$，使该对样本完全相关。[因子载荷与别名处理](models/spatial_model.glsl)

## 4×4 快速光响应

每个 4×4 块选取最近块中心的有效像素作代表，在其几何平面内按深度加权聚合当前帧 1 spp 矩，排除天空和无效样本。聚合使用 $q_\mathrm{probe}^2=\sum a_j^2 q_j^2$。经过五级探针滤波后，与同一块内已在全分辨率重投影的上一帧最终空域矩比较。历史聚合另乘几何覆盖率，并按完全相关重建其 $q$。[探针聚合](passes/reduce.glsl) · [历史比较](passes/compare.glsl)

镜面聚合把每个主方向当成正入射 GGX 反射波瓣的轴。令 $a=r^4$。该波瓣的一阶矩长度 $\rho$ 满足 $1-\rho=2a(a-1-\log a)/(1-a)^2$，两个端点取连续极限。按几何权重混合向量 $\rho\mathbf R$，归一化得到聚合方向，再用一阶矩长度反查有效粗糙度。实现通过加权中心差形式减少窄波瓣的消减误差。[方向聚合与反查](core/lobe.glsl)

设 $D_Y,D_M$ 为当前与历史探针各自估计量方差之和。光响应为

$$
T=0.75\,\frac{(\Delta\mu)^2}{D_Y}+0.25\,\frac{\|\Delta\mathbf m\|^2}{D_M},
\qquad d=1-e^{-\lambda T}.
$$

镜面按有效粗糙度标定 $\lambda$。聚合粗糙度变化还会按历史兼容度 $\eta$ 将响应提高到 $1-(1-d)\eta$。最后将响应值按双线性、几何和历史覆盖率上采样到全分辨率，再修正当前帧时域权重。[响应比较](passes/compare.glsl) · [响应上采样](passes/temporal.glsl)

## 派发与资源

| Iris 入口 | 操作 |
| --- | --- |
| `composite50.csh` | 准备两路深度及镜面主方向与粗糙度 |
| `composite51–57.csh` | 漫反射聚合、五级探针滤波、光响应比较 |
| `composite58–65.csh` | 漫反射原始时域、六级空域、发布 |
| `composite66–73.csh` | 镜面聚合、五级探针滤波、全分辨率重投影、光响应比较 |
| `composite74–81.csh` | 镜面原始时域、六级空域、发布 |
| `composite81.fsh` | 解码两路光照矩及合成 PSR 折射 |

漫反射 SSBO 用 8 个平面，镜面用 5 个平面。各自的历史读写布局由缓冲接口定义。空域链每个 tap 读取一份光照包和一份几何引导，两个通道串行交替使用 `colortex4/5`。`momentDiffuseDepth` 存 F32 漫反射视深度，`colortex3` 存镜面引导，`colortex6` 暂存镜面当前帧的矩。探针逻辑尺寸为 $\lceil W/4\rceil\times\lceil H/4\rceil$，Iris 使用相对半尺寸图像以容纳余数块。[通道缓冲](buffers/) · [Iris 绑定](../shaders.properties)

`moment_filter_256x281.rgba8ui` 的前 256 行是旋转码，其余 25 行是 GGX 一阶矩逆查表。资源以整型纹理绑定，使用最近邻采样。模型表头记录各自的 SHA-256。[纹理](textures/) · [模型](models/)
