# 着色器模块与数据契约

入口文件负责声明阶段和编译选项，算法放在模块中。修改时先确认信号的测度、坐标系和写入阶段，再修改计算；文件名中的 composite 编号是宿主调度接口。

## 从哪里开始读

| 层 | 文件或目录 | 职责 |
| --- | --- | --- |
| 调度和设置 | `shaders.properties`、`lib/settings.glsl` | RT 分组、资源分配、纹理绑定、用户选项 |
| RT 入口 | `ray0..6.rgen`、`lib/rt/raytrace_rgen.glsl` | 主可见性、续追、折射端点、缓存更新和太阳遮挡 |
| 场景接口 | `lib/rt/raytrace/scene.glsl` | 发射射线、解码材质、实体运动和材质签名 |
| 瞬时记录 | `lib/rt/raytrace/types.glsl` | 第一跳、引导、介质和折射链的寄存器数据 |
| 表面散射 | `lib/rt/raytrace/bsdf.glsl`、`lobe_selection.glsl` | BSDF/PDF/解析权重与离散分支概率 |
| 路径策略 | `lib/rt/raytrace/bounces.glsl`、`path_trace.glsl` | 第一跳采样、后续混合采样、NEE、缓存终止和轮盘赌 |
| 引导和折射 | `lib/rt/raytrace/guiding.glsl`、`refraction.glsl` | 历史重投影、混合 PDF、虚拟折射端点 |
| 介质与光源 | `lib/rt/raytrace/medium.glsl`、`lighting.glsl` | 段吸收/发射、太阳可见性、缓存查询 |
| 基础数学 | `lib/math/random.glsl`、`sampling.glsl`、`noise.glsl` | 随机序列、正交基和方向采样、程序噪声 |
| 微表面 | `lib/pbr/ggx.glsl`、`fresnel.glsl` | GGX、Smith 遮蔽和 Fresnel |
| 光照表示 | `lib/lighting/maxent.glsl`、`maxent_encode.glsl` | 方向矩、RGB 编码、余弦投影和引导分布 |
| 反射解码 | `lib/lighting/specular_maxent.glsl`、`specular_cdf/` | 材质调制、响应拟合与独立系数数据 |
| 缓冲与降噪 | `lib/buffers/`、`denoiser/` | 通用缓冲 ABI、矩包与历史、统计传播、派发实现 |

`lib/common.glsl` 和 `lib/rt/raytrace/transport.glsl` 保留为聚合入口。后者依赖先包含 `scene.glsl`；各 RT 阶段的资源声明由 raygen 聚合文件提供。纯数学模块不应引入屏幕缓冲或 RT 描述符。

## 一帧的数据流

| 阶段 | 工作和发布点 |
| --- | --- |
| prepare / gbuffers | 清除覆盖层，写入光栅覆盖颜色与深度 |
| ray0，组 0 | 主射线可见性、材质/几何、重投影反射历史 |
| ray1 / ray2 / ray3，组 1 | 漫反射背景续追、反射续追、几何折射端点；读取 ray0 发布的当前表面 |
| ray4，组 2 | 稀疏缓存分配；发布当前相机状态，续追完成前不能提前发布 |
| ray5，组 3 | 更新驻留体素；读取上一帧过滤后的缓存作为提案与递归光照 |
| ray6，组 3 | 从太阳侧追踪会影响视锥的光空间列，记录最近地形遮挡 |
| composite3 | 缓存原地时域处理；漫反射重投影由 ray1 准备 |
| composite4 | 从 ray6 的深度生成两层 Min/Max 遮挡范围 |
| composite5 | 在半分辨率遍历太阳空间深度，积分可见亮段并保存截断距离 |
| composite50 | 准备漫反射与镜面各自的深度及镜面方向引导 |
| composite51–65 | 漫反射 4×4 光响应、原始时域、六级空间滤波、最终历史发布 |
| composite66–81 | 镜面虚像重投影、4×4 成对光响应、原始时域、六级空间滤波、最终历史发布 |
| composite81（绘制） | 解码漫反射和镜面方向矩、解析折射端点、组合光照，按命中距离重建太阳雾并计算透射 |
| composite82 / 90–94 / 98 / 99 | 覆盖层合成与暗角、辉光金字塔与模糊及粗层合并、色调映射输出、曝光统计 |

RT 的 `rt.groups = 0 1 1 1 2 3 3` 表达跨组依赖。ray5 写入辐亮度缓存，ray6 写入太阳遮挡深度。合成阶段读取已发布的结果。漫反射和镜面依次复用 `colortex4/5` 光照图。[降噪派发与资源](../shaders/denoiser/ARCHITECTURE.md#派发与资源)

相机投影从 Vulkanite 的四个近面角点构造，包含视角摇晃和投影偏移。ray4 发布当前帧的完整投影及其逆矩阵。后处理用逆矩阵重建主射线，太阳遮挡用投影的裁剪平面，历史查询用保存的上一帧投影。[共享相机状态](../shaders/lib/rt/camera_state.glsl)

大气 LUT 随 `rainStrength` 更新湿微滴的消光和散射。湿层只随海拔变化，雨强决定其密度。透射表在第四个 FP16 通道记录湿层光学深度，日盘、地表直射和太阳雾使用同一透射率。湿层的多次散射用双流估计进入原有 LUT，给阴天保留漫射天光。[大气介质](../shaders/lib/atmosphere/model.glsl)

太阳体积雾用 Vulkanite 的场景加速结构生成 512×512 的平行太阳光遮挡深度。光线只发往可能影响视锥中雾点的列，记录实心和镂空地形的最近命中。两层 Min/Max 分别覆盖 4×4 和 16×16 个深度 texel。半分辨率 DDA 沿视线遍历太阳空间，成段积分已判定受光的区间，并按视线透射率差优先细分贡献大的混合区间。到达细分预算后，用蓝噪声播种的加权样本估计剩余区间。积分在首个表面或雾距截断。全分辨率用截断距离筛选邻域样本，深度边缘缺少匹配样本时用另一蓝噪声图块做 4 步重算。消光用高度雾解析积分，并与大气 LUT 的清空气段合成。[雾体模块](../shaders/lib/volume_fog/)

主折射由 ray3 的 `TraceRefractionPSR()` 处理。`Trace()` 只服务 ray1/ray2，后续顶点仍可选择反射、漫反射或透射。旧的主射线 fallback 和未使用的第一跳随机折射分支已经移除。

## 数学接口

| 对象 | 契约 |
| --- | --- |
| 方向 | `wo`、`wi` 从表面向外；`rd_i` 指向表面。方向和表面法线均为单位向量 |
| 粗糙度 | 材质 `R.x` 是 GGX alpha；Disney/EON 的感知粗糙度取其平方根 |
| 折射比 | `etaRatio = eta_i / eta_t`，与 GLSL `refract` 相同；辐亮度透射权重包含该比值的平方 |
| 反射求值 | `evaluateSpecularBRDF` 返回 `f * NoL`、VNDF 的方向 PDF；扩展重载同时返回 `f * NoL / q` |
| 透射采样 | `sampleTransmissionWeight` 返回已约分的 `f_t * abs(NoL) / q_t`，调用者再除以离散透射概率 |
| 拒绝样本 | 越出有效几何半球时贡献为零，不能重新归一化剩余方向的 PDF；透射拒绝不能重标成缓存反射 |
| 混合提案 | 选择概率独立于随后采样的微表面法线；PDF 包含所有有权重的方向提案 |
| 漫反射矩 | EON 模式记录 `Li / p` 的方向能量矩，合成阶段施加 BRDF、余弦和材质颜色；旧 Disney 模式保留 `Fd/pi` 调制 |
| 反射矩 | 记录 `(q_vndf / p) * Li` 的方向矩；合成查询使用 `F * G2/G1` 响应。不能按漫反射矩直接解码 |
| 统计 | 滤波均值与二阶矩保持线性混合，历史存 `sqrt(E[Y²])` 和 `q = 1/sqrt(Neff)` |

方向矩满足 `length(v) <= omega`，在该线性空间累积和插值。EON 与基础余弦投影复用同一标量响应。系数文件只保存运行时所需常量；实现注释描述输入域、输出意义和数值边界，避免加入未公开稿件身份或推导文本。已有许可证仍保留。

## 存储边界

屏幕 SSBO 按 8×8 tile 存储 `uvec4`。漫反射有八个平面，镜面有五个平面。原始时域和最终空间结果各存一份光照矩。写入端将 RMS 与 q 放在末尾的 FP16 对，历史签名负责拒绝旧版数据。

漫反射深度存于 `momentDiffuseDepth`。镜面用 `colortex3` 存放主表面深度、预滤后的 GGX 主方向与粗糙度，以及局部方向散布的标准差。空间滤波在 `colortex4/5` 间交替，镜面当前帧原始输入暂存于 `colortex6`。低分辨率探针存储几何代表点与覆盖率。镜面两路探针复用光照乒乓纹理，时域材质保留率来自重投影供体。Iris 在派发间提供 image 与 SSBO 可见性。

表面射线的 payload 有五个 32 位字。发射时重心坐标的两个字承载 ray cone，最近命中阶段返回 FP32 距离、几何索引、图元索引及重心坐标。raygen 按需从 Vulkanite 的 40 字节顶点记录读取属性和纹理梯度。Vulkanite 将旋转烘入顶点，TLAS 实例只保存平移，因此三角形的边向量可以直接用来求世界空间 UV 梯度。

实体材质用底色贴图槽查询 Vulkanite 提供的法线和镜面贴图。两张贴图各自计算 mip 与采样足迹，限制在实体当前面的 UV 边界内。镜面贴图的平滑度使用过滤结果，材质 ID、SSS 和发光编码从基准级 texel 读取，镜面端点沿用地形的规则。缺失的贴图保留对应的默认材质值。材质菜单的实体 LabPBR 开关同步控制宿主绑定和着色器读取。[实体材质绑定](../shaders/lib/rt/vulkanite/entity_pbr.glsl)

ray1、ray2 和 ray5 的太阳可见性使用第二个命中组与四字 payload。未命中阶段标记可见，候选命中阶段负责 alpha 裁切与介质透射，遇到有效遮挡即终止。ray1 提前发布漫反射表面和运动数据，直接光求解完成后才生成下一跳 BSDF 方向。ray4 的宽高写作 `1.01`，以适配 Vulkanite 将小于等于 1 的值解释为屏幕比例的派发规则。

着色器不能使用 `packed` 作为标识符；`audit_shader_pipeline.py` 会在剥离注释后扫描该保留字。

## 屏幕空间 L1

EON 开启时，漫反射和镜面反射路径首次续追命中不透明表面后，可查询上一帧的最终漫反射矩。两帧相机需要位于同一维度且同处空气或水中。用该命中点的物体运动和上一帧相机做投影，再按历史帧戳、几何法线和深度平面校验双线性采样。有效覆盖不足一半时回退到继续追踪。[L1 读取](../shaders/denoiser/history/screen_diffuse_cache.glsl)

命中后按当前材质和出射方向计算漫反射出射光，累加一次并跳过该面的漫反射 NEE。选中漫反射时在采样下一跳方向前终止。漫反射路径先用路径引导生成第一条续追射线，并在跳数允许继续追踪时查询 L1。满足复用条件的漫反射路径以 1/16 的概率绕过 L1 和 L2，用实追结果刷新历史。普通缓存未命中时，体素 L2 按设置的起始跳数接管后续漫反射。光影包的 **稀疏辐射率缓存** 菜单提供 **屏幕空间 L1** 开关，默认开启。[路径接入](../shaders/lib/rt/raytrace/path_trace.glsl)

空气中的镜面反射 L1 未命中按瓦片提交 L2 请求。水中的 L1 未命中在第一个不透明反射命中处采样地形发光面，并对光线路程施加水体吸收。

## 验证入口

```powershell
python -B tools/audit_shader_pipeline.py --label current
python -B tools/audit_shader_pipeline.py --label eon_off -D EON_ENABLED=0
python -B tools/audit_moment_split.py --background
python -B tools/audit_screen_diffuse_cache.py --background
python -B tools/audit_transport_math.py --gpu
python -B tools/benchmark_transport.py --baseline-ref 75023be947703564b2867678abbc576049a46ad0
```

静态编译需要 Vulkan SDK 的 `glslangValidator` 和 `spirv-val`。工具从 `VULKAN_SDK` 或 `PATH` 查找。数值审计需要 NumPy，GPU 算术审计和微基准还需要 ModernGL。产物全部写入 `temp/`。编译脚本模拟 Iris 对选项定义的替换，随后验证 SPIR-V；自动绑定位置只用于静态检查，不证明宿主运行时描述符匹配。

测试边界与性能证据见 [本轮优化记录](transport_optimization.md)。

## 非 PT 模块补充

| 模块 | 职责 |
| --- | --- |
| `denoiser/passes/` | 几何准备、4×4 光响应、重投影、原始时域、空间滤波和发布 |
| `denoiser/core/` | 16 字节矩包、方差模型、时域权重、方向矩聚合和空间滤波 |
| `denoiser/models/` | 全分辨率漫反射、镜面和探针的冻结权重 |
| `lib/buffers/radiance_cache/{storage,allocator,sampling}.glsl` | 缓存 ABI/查找、单写者分配、带校验的采样 |
| `post/resolve_refraction.glsl` | PSR 屏幕端点复用、当前像素回退和环境解码 |
| `denoiser/debug/` | 按当前 `DEBUG_VIEW` 生成并显示诊断数据 |
| `lib/post_processing/gaussian_blur.glsl` | 横纵向共享的对称高斯核；适配器指定轴和图像 |
| `lib/post_processing/exposure_response.glsl` | 曝光标定、瞳孔模型、适应响应 |
| `lib/post_processing/tonemap_coefficients.glsl` | 显示映射固定系数，独立于求值代码 |

六级空间滤波和 4×4 探针的模型、统计传播及缓冲生命周期见[矩降噪器的数学架构](../shaders/denoiser/ARCHITECTURE.md)。自动曝光另由一个 128 线程工作组计算，仅线程 0 发布 FrameData。
