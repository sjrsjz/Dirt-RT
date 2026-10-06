# 单路统一降噪器：2026-09-14

当前实现保留 2-in/1-out 的六级主降噪链，并在它之前增加单独的 NRD
`g_Special8` 1/1/2 门控滤波。门控信号来自本帧 Raw RT；其 `V_mc` 由重投影后的时域原始矩估计，
没有额外的每像素 SSBO、协方差纹理或第二条六级光照流。

主结果降噪器与门控降噪器拥有独立的 pass、累加器、tap、大小核调度和相关
系数文件；两者只共享不含相关模型的几何与方差加权基础操作。两个光照域分别
通过薄适配器调用这两套统一实现。

## 数据流和时域语义

1. 重投影阶段只恢复更新前的原始历史 `(m,q,N_eff)` 和滤波历史 `H`。
2. 方差准备用 `beta=1/(1+N_eff)` 把一个独立的本帧样本加入原始矩：
   `m'=(1-beta)m+beta*x`，`q'=(1-beta)q+beta*x²`。Kish 更新与同一 beta
   配对，严格得到 `N_eff'=N_eff+1`；这里没有固定 `gamma=0.01`。
3. `V_mc` 从 `(m',q',N_eff')` 的偏中心矩除以 `1-1/N_eff'` 得到。
   先在每个像素上完成闭包求值和有限样本修正，再由 7x7 几何核平均已知的
   观测方差。供体要求 `N_eff'>1`，单个零样本不能作为已知零方差供体。
   只有邻域缺少足够权重的已知供体时，才池化原始矩及 Kish 计数作为起步代理；
   此时仍依赖局部平稳假设，空间信号变化可能进入方差估计。
4. 方差准备把本帧 Raw RT 与 `sqrt(V_mc)` 写入门控流。三级门控都使用
   NRD `g_Special8`，采用 12.6/12.6/25.2 像素（1/1/2）的半径分布；它以
   `N_eff=1` 的观测方差做光照拒绝，并传播滤波后当前估计器方差 `V_G`。
5. 门控末端比较滤波当前估计器 `C_G` 和重投影滤波历史 `H`。在二者独立的
   明确假设下使用 `V_delta=V_G+V_H`，连续响应为
   `alpha=beta+(1-beta)*lambda*d²/(V_delta+lambda*d²)`；没有 t 检验或硬阈值。
6. 同一个 alpha 提交原始均值、二阶矩和 Kish 计数。提交结果以
   `V_est=V_mc/N_eff` 进入最终六级 2-in/1-out 降噪链，最终输出直接发布为
   下一帧滤波历史。响应尺度为零时，响应函数精确返回基础 beta（包含有效的
   重投影几何下限）。

该门控方差模型仍依赖当前/历史独立以及局部平稳的假设；合成 GPU 检查验证
资源契约、边界和代数不变量，实际动态拖影、闪烁与画质仍需在游戏中验收。

2026-10-06：修正空间方差准备的求值顺序。每个像素在时间上完全不变的
两表面反例，旧实现先混合一、二阶矩，会把空间均值差计入 MC 噪声，Prepared
方差可达约 8000，随后向 Filtered 传播。改为先估计每像素方差后池化，五个
确定性反例在实际 GPU 的 50–60 全部级上均保持严格零方差；真实非零噪声与
无历史的空间代理仍保留。共享内存及历史布局没有增加。
复现：`python -B tools/audit_variance_edges.py --require-zero`。

2026-10-06：门控基础半径从 25.2 缩到 12.6 像素，整帧共用的 Weyl 旋转改为
逐像素、逐帧、分阶段的整数哈希随机旋转，角度覆盖四重对称核的 `[0, π/2)`。
通过实际 GPU 生成的取整采样坐标展开三级核，均匀单位噪声的递归相关系数
重新拟合为 `(0, 0.01352586, 0.02282708)`。64 帧、每帧 16 个中心参与拟合；
另一组 32 帧的均值方差预测比为 `(1, 0.997654, 1.000650)`。完整核的平均 RMS
半径约为 20.74 像素。这些结果只对应无几何/光照拒绝的均匀输入，不代表实际
几何边缘的闪烁已被消除。

复现：`python -B tools/estimate_gate_pass_correlations.py`，产物位于
`temp/gate_random_half_20261006/overlap.json`。

## GPU 验证

`python tools/audit_single_stream_denoiser.py` 在 RTX 4060 Laptop 上执行了
真实生产着色器，检查通过：

- 所有 12 个空域入口的已链接资源都是两份纹理输入和一份图像输出。
- 1×1、17×19、37×23 的边缘工作组、无效几何、未知 sigma、恒定非零色度。
- 两个空域适配器在相同输入上的输出一致。
- 响应有界、随距离单调变化、未知方差回退、遮挡重置和短历史起步。
- 时域、方差准备、全部空域级和 resolve 连续执行后，输出光照、持久化
  降噪历史与最终空域信号一致；sigma 正确保留，无效像素清理原始历史。
- 调试视图 23/25/36/38 不改变渲染缓冲区。

`python tools/audit_shader_pipeline.py --label single_stream_20260914`
对全部 82 个入口的编译和 SPIR-V 校验通过。

结果：`temp/single_stream_20260914/validation.json`、
`temp/pipeline_audit/single_stream_20260914/report.json`。

## 1080p 合成计时

同一台 RTX 4060 Laptop、1920×1080、coherent 合成输入。
对照源码为 `temp/denoiser_cost_20260914/baseline_shaders`。
AB/BA 交替提交 40 组 GPU 查询，查询提交完后再回读。
使用 Iris 的 0x2028 可见性屏障和 READ_WRITE 图像绑定。
以下均不是游戏内 pass 计时。

| 连续六级空域链 | 双路 | 单路 | 耗时下降 |
| --- | ---: | ---: | ---: |
| 漫反射 | 8.329 ms | 6.177 ms | 25.8% |
| 反射 | 8.325 ms | 6.109 ms | 26.6% |

单独冻结每级输入、每次查询重复四次 dispatch 的漫反射结果：

| Pass | 步长 | 双路 | 单路 |
| --- | ---: | ---: | ---: |
| composite51 | 1 | 0.908 ms | 0.673 ms |
| composite52 | 2 | 0.892 ms | 0.742 ms |
| composite53 | 4 | 0.913 ms | 0.768 ms |
| composite54 | 8 | 1.799 ms | 1.293 ms |
| composite55 | 16 | 2.003 ms | 1.375 ms |
| composite56 | 32 | 1.942 ms | 1.391 ms |

单独 dispatch 的缓存驻留条件不同，不能把这一列相加当作连续链的结果。
原始采样记录保存在 `temp/single_stream_20260914/chain_1080p.json` 和
`temp/single_stream_20260914/passes_1080p.json`。

复现连续链：

```powershell
python -X utf8 tools/benchmark_spatial_chain.py --baseline-dir temp/denoiser_cost_20260914/baseline_shaders --candidate-dir shaders --steps 6 --width 1920 --height 1080 --trials 40 --output temp/single_stream_20260914/chain_1080p.json
```

Radeon GPU Analyzer 的 gfx1100 离线结果另存于
`temp/single_stream_20260914/rga/report.json`。这些是 AMD 目标的静态编译结果，
不能充当 NVIDIA 实机物理寄存器、溢出或占用率测量。
