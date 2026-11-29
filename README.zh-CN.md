# TexAlloc-GS 独立研究代码

[英文说明](README.md) | [复现指南](docs/REPRODUCING.md) |
[发布准备清单](docs/RELEASE.md) | [第三方代码与许可](docs/THIRD_PARTY.md)

多场景入口 `scripts/run_benchmark.py` 默认只打印命令，添加 `--execute` 才顺序训练。
`scripts/collect_results.py` 汇总实际完成的实验，缺失值不会用论文数值补齐。
`scripts/package_release.py` 按明确清单打包，排除本机编译产物、数据、模型和缓存。
`requirements-tested.txt` 记录实际核对的 Python 依赖版本。

**Joint Texture Analysis for Allocating Additional Gaussian Subdivisions**

本目录只保留当前完整方法：对真实图和完整渲染图进行联合纹理分析，在原生分裂准入集合内排序并分配额外细分，结合纹理选轴、矩初始化和临时 RGB 重加权。训练、重载渲染、评价、配额准备和核数绘图均有独立入口。

目录包含 `train.py`、`render.py`、`metrics.py`、`texalloc/` 方法模块、`configs/` 参数与13景配额、`submodules/` 完整 CUDA 源码、`scripts/` 构建工具、`tests/` 机制测试、`docs/` 协议说明和上游许可。已移除早期联合控制器、融合、寿命剪枝、辅助增密以及 RandomAlloc／GT-only／RGBAlloc 等对照分支。底层公共渲染器保留兼容接口，但这些接口没有接入已移除的算法。

## 环境与编译

已验证环境为 Linux／Windows 内置 WSL2 Ubuntu、Python 3.10、PyTorch 2.1.2、torchvision 0.16.2、CUDA 11.8，以及兼容的 C++ 编译器。当前实际测试显卡为 RTX 4080。

```bash
conda env create -f environment.yml
conda activate texalloc-gs
pip install -r requirements.txt
export CUDA_HOME=/path/to/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.9
bash scripts/build_extensions.sh
bash scripts/run.sh tests/test_math.py
```

三个 CUDA 扩展从本目录源码编译到 `.runtime/site-packages`，不会覆盖其他实验环境。可用 `TEXALLOC_PYTHON` 指定已有兼容 Python。RTX 3090 对应架构8.6，需要自行选择匹配的构建；该架构不包含在当前4080冒烟验证范围内。

## 训练与评价

输入为已准备好的 COLMAP 场景，至少包含 `images/` 和 `sparse/0/`。比较实验必须统一输入分辨率和训练／测试划分，详见 [数据说明](docs/DATA.md)。

```bash
bash scripts/run.sh train.py -s datasets/counter -m outputs/counter --scene-name counter --seed 2
bash scripts/run.sh metrics.py --renders outputs/counter/test/ours_30000
bash scripts/run.sh scripts/plot_population.py -m outputs/counter
```

当前预设为30k、batch=2、全部SfM点加1,536个bbox表面点、训练／测试mult均为0.5；1k至14.5k每500步增密，18k／21k／24k／27k进行原生只剪枝。后续仍优化opacity、尺度和旋转，尺度／旋转学习率调度保持开启。这是当前论文方法，不能与早期20k＋10k的SAD研究版本混用。完整参数见 [方法与训练协议](docs/METHOD_AND_PROTOCOL.md)。

最终模型为无损FP32的 `model.pt.gz`，可加 `--save-ply` 导出PLY。已有结果目录禁止覆盖；每100步保存核数，逐次保存额外配额的请求量、执行量、缺额、选核与父子关系。

## 新场景的参考配额

13景冻结配额已包含在 `configs/quotas/`。新场景需先完成同方法、关闭额外细分的参考运行，取得各轮原生分裂父核数量，再按 `floor(父核数/20)` 生成配额：

```bash
bash scripts/run.sh train.py -s datasets/new_scene -m outputs/reference --reference-quota-output configs/quotas/new_scene.json
bash scripts/run.sh train.py -s datasets/new_scene -m outputs/new_scene --quota-file configs/quotas/new_scene.json
```

参考运行仍保留纹理选轴、矩初始化和RGB重加权，是当前完整方法所需的准备过程，需要额外耗时。配额控制额外父核数量，不固定最终核数；候选不足时记录缺额，不放宽门控、不跨轮借额。

## 冒烟与独立推理

```bash
bash scripts/run.sh train.py -s datasets/counter -m outputs/smoke --scene-name counter --stop-at 1600 --limit-test-views 2 --save-ply
bash scripts/run.sh metrics.py --renders outputs/smoke/test/ours_1600
bash scripts/run.sh render.py -s datasets/counter -m outputs/smoke -o outputs/reloaded --limit-views 2
```

`--stop-at` 只提前停止原30k流程，不缩放学习率或增密日程；限制测试视角只用于检查代码，不构成正式指标。纹理缓存可从训练图即时建立；也可用 `--texture-cache` 读取像素身份一致的已有缓存。训练不依赖旧研究工程中的Python代码。

验证范围见 [VALIDATION](docs/VALIDATION.md)：包含机制测试、同输入公式／优化器／CUDA对照、完整30k日程核查和真实场景短训练。独立CUDA训练轨迹不保证逐位一致，1600步冒烟也不等同于完整30k质量复现。

上游贡献和许可保存在 [NOTICE](NOTICE.md)、`LICENSE.md` 与 `third_party/licenses/`，不能将整个混合来源目录直接改标为MIT许可。
