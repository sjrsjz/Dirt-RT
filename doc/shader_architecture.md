# 着色器模块与数据契约

入口文件负责声明阶段和编译选项，算法放在模块中。修改时先确认信号的测度、坐标系和写入阶段，再修改计算；文件名中的 composite 编号是宿主调度接口。

## 从哪里开始读

| 层 | 文件或目录 | 职责 |
| --- | --- | --- |
| 调度和设置 | `shaders.properties`、`lib/settings.glsl` | RT 分组、资源分配、纹理绑定、用户选项 |
| RT 入口 | `ray0..7.rgen`、`lib/rt/raytrace_rgen.glsl` | 主可见性、续追、折射端点、缓存更新、太阳遮挡和首表面直接光 |
| 场景接口 | `lib/rt/raytrace/scene.glsl` | 发射射线、解码材质、实体运动和材质签名 |
| 瞬时记录 | `lib/rt/raytrace/types.glsl` | 第一跳、引导、介质和折射链的寄存器数据 |
| 表面散射 | `lib/rt/raytrace/bsdf.glsl`、`lobe_selection.glsl` | BSDF/PDF/解析权重与离散分支概率 |
| 路径策略 | `lib/rt/raytrace/bounces.glsl`、`path_trace.glsl`、`primary_di.glsl` | 第一跳采样、后续混合采样、首表面联合 NEE、缓存终止和轮盘赌 |
| 引导和折射 | `lib/rt/raytrace/guiding.glsl`、`refraction.glsl` | 历史重投影、混合 PDF、虚拟折射端点 |
| 介质与光源 | `lib/rt/raytrace/medium.glsl`、`lighting.glsl` | 段吸收/发射、太阳可见性、缓存查询 |
| 基础数学 | `lib/math/random.glsl`、`sampling.glsl` | 随机序列、正交基和方向采样 |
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
| ray5，组 3 | 在驻留探针处采样球面、太阳和方块光源，读取上一帧过滤后的缓存估计递归光照 |
| ray6，组 3 | 从太阳侧追踪会影响视锥的光空间列，记录最近地形遮挡 |
| ray7，组 3 | 读取材质与两路引导，联合采样首表面直接光，叠加到 ray1 和 ray2 的原始光照矩 |
| composite3 | 缓存原地时域处理；漫反射重投影由 ray1 准备 |
| composite4 | 从 ray6 的深度生成两层 Min/Max 遮挡范围 |
| composite5 | 在半分辨率积分受光区间，根据重投影置信度更新体积光历史 |
| composite6 | 沿太阳投影方向做固定 7 点一维高斯滤波，供全分辨率合成使用 |
| composite50 | 准备漫反射与镜面各自的深度、镜面方向引导及 5×5 倒数击中距离预滤波 |
| composite51–65 | 漫反射 4×4 光响应、原始时域、六级空间滤波、最终历史发布 |
| composite66–81 | 镜面虚像重投影、4×4 成对光响应、原始时域、六级空间滤波、最终历史发布 |
| composite81（绘制） | 解码漫反射和镜面方向矩、解析折射端点、组合光照，按命中距离重建太阳雾并计算透射 |
| composite82（计算 / 绘制） | 后置 TAA 时域抗锯齿解析，随后执行可选 5-tap CAS 锐化、覆盖层合成与暗角 |
| composite90–94 / 98 / 99 | 辉光金字塔与模糊及粗层合并、色调映射输出、曝光统计 |

RT 的 `rt.groups = 0 1 1 1 2 3 3 3` 表达跨组依赖。ray5、ray6、ray7 分别写入辐亮度缓存、太阳遮挡深度和降噪器输入，三者互不依赖。漫反射和镜面依次复用 `colortex4/5` 光照图。[降噪派发与资源](../shaders/denoiser/ARCHITECTURE.md#派发与资源)

相机投影从 Vulkanite 的四个近面角点构造，包含视角摇晃和投影偏移。ray4 发布当前帧的完整投影及其逆矩阵。后处理用逆矩阵重建主射线，太阳遮挡用投影的裁剪平面，历史查询用保存的上一帧投影。[共享相机状态](../shaders/lib/rt/camera_state.glsl)

大气 LUT 随 `rainStrength` 更新湿微滴的消光和散射。湿层只随海拔变化，雨强决定其密度。透射表在第四个 FP16 通道记录湿层光学深度，日盘、地表直射和太阳雾使用同一透射率。湿层的多次散射用双流估计进入原有 LUT，给阴天保留漫射天光。[大气介质](../shaders/lib/atmosphere/model.glsl)

太阳体积雾用 Vulkanite 的场景加速结构生成 512×512 的 RTWSM 遮挡深度。光线只发往可能影响视锥中雾点的列，记录实心和镂空地形的最近命中。雾半径 R 限制视线在太阳投影平面上的位移。视线与太阳方向夹角 θ 小于 90° 时，沿视线最远积分到 min(R / sin θ, 383) 格，正对太阳时取 383 格。其余方向保持 R 格。首个表面始终限制积分终点，阴影列裁剪、历史重投影和全分辨率合成使用同一覆盖范围。

两层 Min/Max 分别覆盖 4×4 和 16×16 个深度 texel。半分辨率 DDA 沿视线遍历太阳空间，找出受光区间的首尾边界，在区间内用蓝噪声抖动的 16 步采样估计散射。全分辨率用积分终点筛选邻域样本，深度边缘缺少匹配样本时用 6 步重算。消光用高度雾解析积分。[雾体模块](../shaders/lib/volume_fog/)

启用体积光时，主表面和覆盖层前的局部散射由 RTWSM 的受光区间决定，整段仍保留大气消光。表面超出雾距时，用大气 LUT 的全程累积辐亮度减去雾距内的累积值，仅对剩余远段应用相机天空可见度。天空像素保留原始天空散射和近段透射修正。关闭体积光时，仍使用完整的大气透视。

体积光历史以首个光柱交界面重投影。双线性邻域限定横向位置，径向位置、观察方向、积分终点和交界面到终点的穿深共同决定高斯置信度。每像素用空闲的 FP16 通道记录累积长度，最高 12 帧，最大历史权重为 11/12。偶数帧的时域结果存入 A，奇数帧存入 B。composite6 把沿光柱方向的滤波结果写入已读完的另一张图。高斯核的 σ 固定为 1.5 个半分辨率像素，积分终点和穿深差异会降低邻居贡献。下一帧只读取未经空间滤波的时域结果。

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

漫反射深度存于 `momentDiffuseDepth`。镜面用 `colortex3` 存放主表面深度、预滤后的 GGX 主方向与粗糙度、局部方向散布的标准差，以及 5×5 预滤波后的倒数击中距离 `invHit`。空间滤波在 `colortex4/5` 间交替，镜面当前帧原始输入暂存于 `colortex6`。低分辨率探针存储几何代表点与覆盖率。镜面两路探针复用光照乒乓纹理，时域材质保留率来自重投影供体。Iris 在派发间提供 image 与 SSBO 可见性。

表面射线的 payload 有五个 32 位字。发射时重心坐标的两个字承载 ray cone，最近命中阶段返回 FP32 距离、几何索引、图元索引及重心坐标。raygen 按需从 Vulkanite 的 40 字节顶点记录读取属性和纹理梯度。Vulkanite 将旋转烘入顶点，TLAS 实例只保存平移，因此三角形的边向量可以直接用来求世界空间 UV 梯度。

实体材质用底色贴图槽查询 Vulkanite 提供的法线和镜面贴图。两张贴图各自计算 mip 与采样足迹，限制在实体当前面的 UV 边界内。镜面贴图的平滑度使用过滤结果，材质 ID、SSS 和发光编码从基准级 texel 读取，镜面端点沿用地形的规则。缺失的贴图保留对应的默认材质值。材质菜单的实体 LabPBR 开关同步控制宿主绑定和着色器读取。[实体材质绑定](../shaders/lib/rt/vulkanite/entity_pbr.glsl)

ray1、ray2、ray5 和 ray7 的太阳可见性使用第二个命中组与四字 payload。未命中阶段标记可见，候选命中阶段负责 alpha 裁切与介质透射，遇到有效遮挡即终止。阴影射线携带出发时的介质编号，穿出水面时按水中距离计算吸收。ray4 的宽高写作 `1.01`，以适配 Vulkanite 将小于等于 1 的值解释为屏幕比例的派发规则。

## 直接光与缓存

ray1 在 `DIF_N_SURFACE` 中发布漫反射有效位和材质镜面概率。ray7 结合两路重投影引导与 GGX 密度为方块光源候选打分。两路共享选中的光源和阴影检测，按同一重采样概率补偿，再分别使用各自的路径提案 PDF 做 MIS。太阳也共享一次可见性检测。透明首表面与 PSR 漫反射背景位于不同位置，此时 ray1 记录背景法线、粗糙度和距离，ray7 分别采样两个端点。直接光在降噪前写回，保留反射命中距离与虚拟法线。[联合采样](../shaders/lib/rt/raytrace/primary_di.glsl)

方块光源只在第一条 BSDF 射线命中时与首表面 NEE 配对。主世界的首条续追射线和后续水中射线命中表面时，ray1、ray2 为缓存未覆盖的分量补采一次太阳。L1 和 L2 分别判断漫反射和镜面分量能否复用。此处按当前材质的粗糙度判断镜面宽度，避免把窄高光平滑掉。太阳采样在路径终止前执行，下一条射线命中日盘时按实际采样的分量与其做 MIS。理想镜面和折射保持原追踪路径。

白天水面折射的端点落在屏幕外时，ray7 在真实端点读取空气侧 L2 历史，缺少历史或端点在水中时从端点向日盘中心检测遮挡。此分支直接写回 PSR 传输平面，合成时跳过当前像素的背景光。日盘中心近似使用积分后的太阳辐照度，缓存未命中时仅计算直射和自发光。

### 体素 L2

当主表面 GGX α 低于 `RADIANCE_CACHE_FIRST_REFLECTION_THRESHOLD`（默认 0.25）且反弹上限至少为 3 时，ray2 在首次反射命中处保留 L1，跳过漫反射和镜面分量的 L2 查询。未被 L1 覆盖的分量仍按原规则采样太阳并续追。反射路径的砖块请求随 L2 查询推迟到下一次命中。阈值设为 0 可恢复原策略。反弹上限为 2 时没有续追预算，因此保留 L2 兜底。

ray5 的球面射线未命中时移除日盘。`RADIANCE_CACHE_PROBE_NEE` 控制额外的方块光源采样。设球面密度为 U、光源密度为 L，探针存储球面平均值，两种采样得到的发光项分别乘以 U/(U+L)，递归反射项保持原权重。[探针采样](../shaders/lib/rt/radiance_cache_rgen.glsl)

每个颜色通道存储总能量、一阶矩和对称无迹二阶矩的五个独立分量。线性矩先做时域平均，再用 g⁻³ 二阶解析近似解码，并用投影一阶矩和二阶矩限制余弦响应。直接日光单独存储探针到日盘中心的 RGB 透射率。读取时用当前太阳方向、大气透射率和接收面的余弦或 GGX 响应计算直射。探针射线击中受光面时，反弹回来的日光属于间接光，进入 9DOF 矩。[矩编码与解码](../shaders/lib/buffers/radiance_cache/moments.glsl)和[日光重建](../shaders/lib/lighting/radiance_cache_sun.glsl)

每份记录占 64 字节，含 27 个 FP16 系数、FP16 有效样本数、32 位更新计数器和一个 RGB8 透射率字（余 8 位保留）。4,096 个砖块的当前与历史载荷合计 32 MiB。默认按砖块分四帧更新，重新分配的砖块立即初始化。调试视图 53 显示滤波后的 9DOF 响应，55 另计太阳直射。两者都使用材质着色法线。

着色器不能使用 `packed` 作为标识符；`audit_shader_pipeline.py` 会在剥离注释后扫描该保留字。

## 屏幕空间 L1

EON 开启时，漫反射和镜面反射路径首次续追命中不透明表面后，可查询上一帧的最终漫反射矩。两帧相机需要位于同一维度且同处空气或水中。用该命中点的物体运动和上一帧相机做投影，再按历史帧戳、几何法线和深度平面校验双线性采样。有效覆盖不足一半时回退到继续追踪。[L1 读取](../shaders/denoiser/history/screen_diffuse_cache.glsl)

命中后按当前材质和出射方向计算漫反射出射光，累加一次。选中漫反射时在采样下一跳方向前终止。满足复用条件的漫反射路径以 1/16 的概率绕过 L1 和 L2，用实追结果刷新历史。体素 L2 默认从第二个顶点起接管符合条件的漫反射，也可接管足够粗糙的镜面反射。缓存未命中时继续追踪。光影包的 **稀疏辐射率缓存** 菜单提供 **屏幕空间 L1** 开关，默认开启。[路径接入](../shaders/lib/rt/raytrace/path_trace.glsl)

镜面 L1 使用首次续追命中材质自身的 GGX α，即感知粗糙度的平方。`RADIANCE_CACHE_SCREEN_SPECULAR_THRESHOLD` 默认 0.50，调到 0 仅关闭镜面复用。总开关仍为 `RADIANCE_CACHE_SCREEN_L1`。镜面复用与 EON 无关，理想镜面和透明界面始终跳过。反射路径每个像素每 16 帧绕过一次镜面 L1，以便更新互反射历史。

镜面历史 N1 提供上一视角、几何法线、材质签名和感知粗糙度。N3 提供过滤后的 VNDF 加权入射光矩。读取最近的有效投影像素，校验帧号、深度平面、材质、法线、粗糙度和视角重叠。宽分布按旧视角的半球概率还原环境亮度，再计算当前视角的 GGX 响应。集中高光按入射主方向修正两次 VNDF 的密度比。历史缺少旧着色法线，法线贴图偏转过大时放弃复用。命中的分量按积分值累加一次，跳过对应的 L2 和太阳采样。[镜面复用](../shaders/denoiser/history/screen_specular_cache.glsl)与[半球积分测试](../tools/audit_screen_specular_cache.py)

空气中的反射路径在漫反射 L1 未命中时按瓦片提交 L2 请求。水中路径跳过 L2，按实际光线路程计算水体吸收。

## 验证入口

```powershell
python -B tools/audit_shader_pipeline.py --label current
python -B tools/audit_shader_pipeline.py --label eon_off -D EON_ENABLED=0
python -B tools/audit_moment_split.py --background
python -B tools/audit_screen_diffuse_cache.py --background
python -B tools/audit_radiance_cache_9dof.py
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
| `lib/buffers/radiance_cache/{moments,storage,allocator,sampling}.glsl` | 矩投影、缓存 ABI/查找、单写者分配、带校验的采样 |
| `post/resolve_refraction.glsl` | PSR 屏幕端点复用、当前像素回退和环境解码 |
| `denoiser/debug/` | 按当前 `DEBUG_VIEW` 生成并显示诊断数据 |
| `lib/post_processing/gaussian_blur.glsl` | 横纵向共享的对称高斯核；适配器指定轴和图像 |
| `lib/post_processing/exposure_response.glsl` | 曝光标定、瞳孔模型、适应响应 |
| `lib/post_processing/tonemap_coefficients.glsl` | 显示映射固定系数，独立于求值代码 |

六级空间滤波和 4×4 探针的模型、统计传播及缓冲生命周期见[矩降噪器的数学架构](../shaders/denoiser/ARCHITECTURE.md)。自动曝光另由一个 128 线程工作组计算，仅线程 0 发布 FrameData。
