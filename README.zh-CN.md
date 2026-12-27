# Dirt RT

[English](README.md) | 简体中文

Dirt RT 是 Minecraft Java 版的实时路径追踪光影包，需要 Vulkanite 和支持 Vulkan 硬件光线追踪的显卡。

![Dirt RT 材质与反射](image/README/1784211234505.png)

[室外光照](image/README/1784211218150.png) · [室内光照](image/README/1784211225727.png)

## 主要特性

- 太阳、天空和发光方块的多次弹射光照。
- 光滑表面的反射、水与玻璃的折射，以及体积雾。
- LabPBR 材质和地形视差遮蔽映射，26.3 开发版还支持实体 PBR 贴图。
- 漫反射与镜面独立降噪，并快速响应光照变化。

## 下载与安装

| Minecraft | 光影包 | Vulkanite |
| --- | --- | --- |
| 26.2 | [Modrinth 发布版](https://modrinth.com/shader/dirt-rt/versions) | [26.2-v0.0.6-lut 发布版](https://github.com/sjrsjz/vulkanite-modified/releases/tag/26.2-v0.0.6-lut) |
| 26.3 | [开发分支 ZIP](https://github.com/sjrsjz/Dirt-RT/archive/refs/heads/radiance-cache-dev.zip) | [26.3 环境与构建说明](https://github.com/sjrsjz/vulkanite-modified/tree/26.3-vulkan#runtime) |

1. 安装与你的 Minecraft 版本匹配的 Fabric Loader、Fabric API、Iris、Sodium 和 Vulkanite。26.3 使用 Java 25 和 Fabric Loader 0.20.1 或以上，并以 `--graphicsBackend vulkan` 启动游戏。
2. 将 Modrinth 下载的 ZIP 或解压后的开发版目录放入 `shaderpacks`。解压时让 `shaders/` 位于光影包目录的第一层。
3. 在 Iris 光影包菜单中启用 Dirt RT。

LabPBR 资源包可以提供法线、粗糙度、金属和发光贴图。缺失的贴图使用默认材质值。

## 光影设置

在 26.3 开发版中，**矩降噪器**提供反射细节和光响应设置，**镜面角向拒绝强度**默认为 `0.25`。地形光源采样位于**光线追踪**，实体 LabPBR 位于**材质**。[降噪器使用说明](shaders/denoiser/README.md)

开发版默认启用 **地形发光面采样（LightBVH）** 和 **实体 LabPBR**，分别需要 Vulkanite `0.0.8-vulkan.2` 和 `0.0.8-vulkan.3` 或兼容构建。使用更早的构建时，关闭对应选项。

## 技术文档

[渲染管线](doc/shader_architecture.md) · [降噪器设计](shaders/denoiser/ARCHITECTURE.md) · [直接光采样与路径引导](doc/denoised_path_guiding.md)

## 许可证

Dirt RT 使用 [GNU General Public License v3.0](LICENSE)。项目内单独标注来源或许可证的资源继续遵循各自声明。
