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

每一级使用中心点和四对对称 tap。全分辨率直接累加已经读入的中心矩，前三层使用固定坐标，后三层从蓝噪声表取旋转角，第 4、5 级加帧相位。探针前两级使用紧邻的 3×3 采样，后三层使用以探针 texel 为单位的固定偏移和静态旋转。按舍入后的采样坐标计算基础核的径向二阶矩，并计入探针的 4×4 聚合贡献，全分辨率和探针的名义均方根半径分别为 44.66 和 45.35 个全分辨率像素。[全分辨率模型](models/spatial_full_model.glsl) · [探针模型](models/spatial_probe_model.glsl)

全分辨率的漫反射和镜面共用按中心有效样本数拟合的模型。训练固定采样位置，使用 1–64 spp 漫反射入射矩，覆盖高低 spp 相邻的区域，优化亮度与方向矩的误差及梯度，并用独立样本校准 $q$。基础质量、门控系数、因子载荷和方差先验按模型一并部署。探针系数在按同一几何规则聚合的 4×4 入射矩上单独训练，输入为 1–64 spp，半数迭代使用 1 spp。独立样本的帧间差异用于校准 $q$ 并抑制低频斑块。

对中心 $i$ 和邻居 $j$，定义单样本的亮度尺度 $V^Y$ 和方向尺度 $V^M$

$$
P=(1-q^2)\max(B-\mu^2,0)+q^2p^2\mu^2,\qquad
V^Y=P,\qquad V^M=\max(P+\mu^2-\|\mathbf m\|^2,0).
$$

$p$ 为低样本先验。全分辨率空域使用 $p=0.987630785$，探针空域使用 $p=0.808021486$，时域光响应比较使用 $p=1.8594836$。空域滤波器按接收像素 $i$ 的有效样本数定标。第 $\ell$ 级的亮度或方向分母为

$$
D^X_{i\leftarrow j}
=2q_i^2\bigl[(1-\eta_\ell)V_i^X+\eta_\ell V_j^X\bigr],\qquad
\eta_\ell=\operatorname{sigmoid}\!\left(\beta_\ell+
   \frac{s_\ell}{1+(N_{*,\ell}q_i^2)^4}\right),\qquad X\in\{Y,M\}.
$$

$N_{*,\ell},\beta_\ell,s_\ell$ 来自全分辨率拟合，每个中心只计算一次 $\eta_\ell$。高置信度阶段可以降低邻域方差的占比，抑制孤立强亮样本借自己的方差放宽门控。两点各自的 $q$ 仍参与各自的单样本方差估计。4×4 探针取 $\eta_\ell=1/2$，即 $D^X=(V_i^X+V_j^X)q_i^2$。[拟合常数](models/spatial_full_model.glsl) · [空域实现](core/spatial.glsl)

令 $S$ 为归一化光照残差的平方和。全分辨率的光照权重采用 $e^{-x^2}$，4×4 探针采用 $e^{-x}$，其中 $x=\min(\sqrt S,80)$。

$$
S=\lambda_Y^2\,\frac{(\mu_i-\mu_j)^2}{D^Y}
+\lambda_M^2\,\frac{\|\mathbf m_i-\mathbf m_j\|^2}{D^M},
\qquad
w_j=b_j\,e^{-(d_{\rm light}+d_{\rm plane}+d_{\rm spec})},
\qquad
d_{\rm light}=\begin{cases}
\min(S,6400) & \text{全分辨率}, \\
x & \text{探针}.
\end{cases}
$$

分母以 $10^{-20}$ 托底。归一化残差限幅后转为 FP16 计算平方和，光照矩用 FP32 累加。几何距离 $d_{\rm plane}$ 用逆视深度 $z=1/\max(\mathrm{viewZ},10^{-4})$ 拟合中心局部平面。两侧同号斜率取绝对值较小者。邻居的绝对平面残差除以 $\max(0.003|z_i|,10^{-8})$，距离上限为 80。漫反射取不透明命中深度，镜面取主表面深度。[几何权重](core/geometry.glsl)

镜面引导从纹理法线、视线及 $r=\sqrt{\alpha_{\rm GGX}}$ 计算 GGX 主方向。几何准备使用带深度、方向和粗糙度边缘权重的 5×5 高斯核，聚合主方向及 GGX 一阶矩，再由一阶矩反解粗糙度。去除平滑视线变化后，方向散布的标准差记为 $\sigma_{\rm local}$。时域重投影和时域粗糙度比较使用主表面的材质粗糙度。[引导入口](passes/prepare.glsl)

第 $\ell$ 级按材质波瓣宽度、屏幕采样足迹和局部方向散布确定角向容差。$K_\ell$ 是该级核的每轴方差，$G_{\rm view}$ 是单位视线每像素角向导数平方和的一半，$s_{\rm dir}$ 是镜面角向拒绝强度，默认值为 4。

$$
V_\theta=\frac{r_i^4}{1-r_i^4}
          +(K_\ell+1/3)G_{\rm view}+\sigma_{\rm local}^2,\qquad
d_{\rm spec}=\frac{s_{\rm dir}\|\mathbf R_i-\mathbf R_j\|^2}{2V_\theta}
              +k_r|r_i-r_j|.
$$

平面镜在 $r=0$ 时仍有由采样足迹给出的角向容差。每一级只在中心计算 $V_\theta$，邻域继续读取原有的光照包和几何包。[角向足迹](core/specular_guide.glsl) · [空域实现](core/spatial.glsl)

## 空域相关性

均值和二阶矩用 $a_j=w_j/\sum w$ 混合。令 $b'_j=a_jq_j$ 与因子载荷 $f_j\in[0,1]$，有效样本尺度由半正定相关模型传播

$$
q_{\rm out}^2
=\sum_j(1-f_j^2)(b'_j)^2+\left(\sum_j f_j b'_j\right)^2.
$$

模型等价于相关矩阵 $\operatorname{diag}(1-f^2)+ff^\mathrm T$。它包含所有邻居之间的交叉相关，所有载荷为 1 时退化为 $q_{\rm out}=\sum a_jq_j$。探针坐标舍入后若两个 tap 指向同一 texel，额外补上 $2b'_j b'_k(1-f_jf_k)$，使该对样本完全相关。[探针别名处理](models/spatial_probe_model.glsl)

## 4×4 快速光响应

每个 4×4 块选取最近块中心的有效像素作代表，按深度平面加权并排除天空。当前独立 RawRT 的 $q$ 按有效权重计算为 $q=\sqrt{\sum_i w_i^2q_i^2}/\sum_i w_i$。等权完整块在 1 spp 输入下得到 $q=0.25$。空块输出无效状态。漫反射先滤波当前帧聚合矩，再与重投影的上一帧空域矩比较。

镜面先在全分辨率重投影上一帧的最终空域矩。每块以深度权重乘历史覆盖率，在同一组像素上同时聚合当前 1 spp 和重投影历史。若归一化聚合权重为 $a_i$，当前的 $q^2=\sum_i a_i^2q_i^2$，历史的 $q=\sum_i a_i q_i$。两路随后走同一套五级漫反射探针，共用深度、采样位置和旋转。光照权重与 $q$ 各自计算。[探针聚合](passes/reduce.glsl) · [成对滤波](passes/spatial_pass.glsl)

设 $D_Y,D_M$ 为当前与历史探针各自估计量方差之和。光响应为

$$
T=0.75\,\frac{(\Delta\mu)^2}{D_Y}+0.25\,\frac{\|\Delta\mathbf m\|^2}{D_M},
\qquad d=1-e^{-\lambda T}.
$$

镜面采用恒定的 $\lambda$。每个有效重投影供体的材质保留率为 $\exp(-k_r|r_\mathrm{now}-r_\mathrm{prev}|)$，两端使用相同精度的材质粗糙度。按历史重投影与块聚合的同一组权重求出平均保留率 $\eta$，再把响应更新为 $1-(1-d)\eta$。最后按双线性、几何和历史覆盖率上采样响应，修正当前帧时域权重。[响应公式](core/probe.glsl) · [响应上采样](passes/temporal.glsl)

## 派发与资源

| Iris 入口 | 操作 |
| --- | --- |
| `composite50.csh` | 准备两路深度，在共享瓦片中生成 5×5 镜面引导 |
| `composite51–57.csh` | 漫反射聚合、五级探针滤波、光响应比较 |
| `composite58–65.csh` | 漫反射原始时域、六级空域、发布 |
| `composite66.csh` | 重投影全分辨率镜面原始历史与最终空域历史 |
| `composite67–72.csh` | 镜面成对聚合与五级漫反射探针滤波，末级输出光响应 |
| `composite74–81.csh` | 镜面原始时域、六级空域、发布 |
| `composite81.fsh` | 解码两路光照矩及合成 PSR 折射 |

漫反射 SSBO 用 8 个平面，镜面用 5 个平面。各自的历史读写布局由缓冲接口定义。空域链每个 tap 读取一份光照包和一份几何引导，两个通道串行交替使用 `colortex4/5`。`momentDiffuseDepth` 存 F32 漫反射视深度，`colortex3` 存镜面引导，`colortex6` 暂存镜面当前帧的矩。探针逻辑尺寸为 $\lceil W/4\rceil\times\lceil H/4\rceil$，Iris 用相对半尺寸图像存储几何和门控以容纳余数块。镜面成对光照包复用 `colortex4/5` 上的两块区域。全分辨率重投影原始历史暂存镜面 SSBO 的 N0，供时域混合读取。[通道缓冲](buffers/) · [Iris 绑定](../shaders.properties)

`colortex3` 的前三个分量依次存镜面 F32 视深度、编码主方向、FP16 粗糙度与方向散布。`moment_filter_table.rgba8ui` 的前 256 行存蓝噪声旋转码，后 25 行存 GGX 一阶矩反解表。模型表头记录来源参数的 SHA-256。[纹理](textures/) · [模型](models/)
