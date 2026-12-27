# Dirt RT

English | [简体中文](README.zh-CN.md)

Dirt RT is a real-time path-tracing shader pack for Minecraft Java Edition. It uses Vulkanite and a GPU with Vulkan hardware ray tracing support.

![Dirt RT materials and reflections](image/README/1784211234505.png)

[Outdoor lighting](image/README/1784211218150.png) · [Interior lighting](image/README/1784211225727.png)

## Features

- Multi-bounce illumination from the sun, sky, and emissive terrain.
- Glossy reflections, water and glass refraction, and volumetric fog.
- LabPBR materials with parallax occlusion mapping on terrain and entity texture support in the 26.3 build.
- Separate diffuse and specular denoising with fast response to lighting changes.

## Download and install

| Minecraft | Shader pack | Vulkanite |
| --- | --- | --- |
| 26.2 | [Published build on Modrinth](https://modrinth.com/shader/dirt-rt/versions) | [26.2-v0.0.6-lut release](https://github.com/sjrsjz/vulkanite-modified/releases/tag/26.2-v0.0.6-lut) |
| 26.3 | [Development branch ZIP](https://github.com/sjrsjz/Dirt-RT/archive/refs/heads/radiance-cache-dev.zip) | [26.3 setup and build instructions](https://github.com/sjrsjz/vulkanite-modified/tree/26.3-vulkan#runtime) |

1. Install Fabric Loader, Fabric API, Iris, Sodium, and Vulkanite for your Minecraft version. For 26.3, use Java 25 with Fabric Loader 0.20.1 or later and launch with `--graphicsBackend vulkan`.
2. Place the Modrinth ZIP or the extracted development pack in `shaderpacks`. The extracted pack should contain `shaders/` directly inside its folder.
3. Select Dirt RT in Iris's shader pack menu.

Use a LabPBR resource pack for textured normals, roughness, metals, and emission. Dirt RT uses default material values for missing maps.

## Shader settings

In the 26.3 development build, **Moment Denoiser** controls reflection detail and light response. **Specular Direction Rejection** defaults to `0.25`. Terrain light sampling is under **Ray Tracing**, and **Entity LabPBR** is under **Material**. [Denoiser settings](shaders/denoiser/README.md)

The development build enables **Terrain Light BVH** and **Entity LabPBR** by default. They require Vulkanite `0.0.8-vulkan.2` and `0.0.8-vulkan.3` respectively, or compatible builds. Turn off the corresponding option on earlier builds.

## Documentation

[Rendering pipeline](doc/shader_architecture.md) · [Denoiser design](shaders/denoiser/ARCHITECTURE.md) · [Light sampling and path guiding](doc/denoised_path_guiding.md)

## License

Dirt RT is released under the [GNU General Public License v3.0](LICENSE). Assets carrying their own source or license notice remain subject to that notice.
