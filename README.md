# Flamewatch

监控场景火情识别（算法 1）的完整工程仓库：**推理代码 + 训练代码 + 提交包组装**。
一个 clone 同时支持三种用途：本机开发、GPU 服务器训练、CI 组装提交包。

## 目录职责（判定规则）

| 目录 | 谁运行 | 进提交包 | 判定 |
| --- | --- | --- | --- |
| `src/inference/` | 组委会复跑 + 我们 | `01-代码/inference/` | 会被提交包执行的推理代码 |
| `src/vendor/` | 上面两者共同依赖 | `01-代码/vendor/` | 上游 DINOv2/DINOv3 的逐字节子集 |
| `src/training/` | 只有我们（GPU） | **不进** | 要训练集、会写权重，import `src/inference` 而不是复制 |
| `src/scripts/submit/` | 对方 + 我们 | `03-运行说明/` | 自测与运行审计脚本 |
| `src/scripts/dev/` | 只有我们 | **不进** | 打包、依赖导出等内部工具 |
| `config/` | 推理与训练都读 | `02-权重/` | 冻结的融合参数与 SigLIP 结构配置 |
| `dist/` | 打包输入 | 见下 | 交付物落地区（权重、200 张图、签字件） |
| `data/` `runs/` `out/` | 训练与打包 | **不进 Git** | 训练输入、训练过程、打包输出 |

一句话：**会被组委会执行 → `src/inference`；要 GPU 且改权重 → `src/training`；只读校验/组装 → `src/scripts`。**

## 结构

```text
src/inference/      单图入口 infer_single.py、目录入口 infer_directory.py 及其依赖
src/vendor/         DINOv2(15) / DINOv3(27)，来源与提交见 docs/vendor.md
src/training/       finals_*（r3 版）+ finalize_weights.py + _paths.py，见其 README.md
src/scripts/submit/ selftest.py / offline_exec.py / network_guard.py / check_runtime.py
src/scripts/dev/    package_submission.py / export_requirements.py
config/             fusion.json（阈值、7 个系数、bias）+ siglip/{config,preprocessor_config}.json
docs/               submission.md（提交包 README 模板）、datasets.md、vendor.md、licenses、templates
dist/               weights/（忽略）、selftest/（忽略）、metadata/、承诺书.pdf、信息核对表.xlsx
data/ runs/ out/    忽略目录：训练输入、训练过程、打包输出
tests/              包结构映射 + 预测 JSON 合同（纯 stdlib，不装 torch）
```

## 环境

Python 3.12 + [uv](https://docs.astral.sh/uv/)。推理需要一块支持原生 BF16 的 NVIDIA GPU（CUDA 12.8 驱动）。

```bash
uv sync                    # 推理依赖
uv sync --extra train      # 训练/校准（多 scipy）
```

`uv.lock` 是依赖的唯一事实源（torch 走 PyTorch cu128 索引）。
提交包不发布 lock，而是发布 `requirements.txt`：由
`python src/scripts/dev/export_requirements.py` 从 lock 导出并剥掉 `+cu128` 本地版本号
（PyPI 的 `torch==2.8.0` 本身就是 CUDA 12.8 构建），这样评测机 `pip install -r` 即可。
改依赖后必须重新导出，CI 会用 `--check` 拦住漂移。

## 推理

```bash
# 仓库布局：配置读 config/，权重读 dist/weights/
uv run python src/inference/infer_single.py    --input img.jpg --root . --output /tmp/s.json
uv run python src/inference/infer_directory.py --input some/dir --output /tmp/d.json
```

输出 `{"predictions": {"a.jpg": 1, "b.png": 0}}`（UTF-8，整数 1=火情 / 0=安全）。
`src/inference/predictor.py` 自动判断布局：仓库 `src/inference` + `src/vendor` + `config/` + `dist/weights/`，
或提交包 `01-代码/inference` + `01-代码/vendor` + `02-权重/`。可用
`FLAMEWATCH_CONFIG_DIR` / `FLAMEWATCH_WEIGHTS_DIR` 覆盖。

Docker（权重不进镜像，挂载提供）：

```bash
docker build -t flamewatch:final .
docker run --rm --gpus all -v "$PWD/dist/weights:/app/weights:ro" \
  -v "$PWD/images:/input:ro" -v "$PWD/out:/output" \
  flamewatch:final src/inference/infer_directory.py --input /input --output /output/p.json
```

## 训练

见 [`src/training/README.md`](src/training/README.md)：数据放 `data/`，过程写 `runs/<时间戳>/`，
定稿由 `finalize_weights.py` 提升到 `dist/weights/` 并写 `MANIFEST.json`。
训练代码是 r3（提交版）那一轮：`finals_fit.py --recipe r3` 与 `finals_crossfit.py`。

## 组装提交包

```bash
uv run python src/scripts/dev/package_submission.py --output out/submission --archive out/pkg.zip
# 正式发布：要求权重与签字件齐全
uv run --with pypdf==6.1.1 python src/scripts/dev/package_submission.py \
  --output out/final --archive "out/算法挑战赛_<队>_<队长>_决赛材料.zip" \
  --require-weights --require-forms --require-selftest
```

映射关系写死在 `package_submission.py` 的常量里，`tests/test_package_layout.py` 与 CI 校验同一份表：

| 仓库 | 包内 |
| --- | --- |
| `src/inference/**` | `01-代码/inference/**` |
| `src/vendor/**` | `01-代码/vendor/**` |
| `config/{fusion.json,siglip/*}` | `02-权重/{fusion.json,siglip/*}` |
| `dist/weights/**`（7 张量 + MANIFEST） | `02-权重/**` |
| `dist/metadata/*`（3 个）+ `requirements.txt` + 脚本 + 许可 + Dockerfile | `03-运行说明/` |
| `dist/selftest/**` | `04-自测数据与结果/**` |
| `dist/承诺书.pdf` | `05-承诺书/承诺书.pdf`（缺失则空目录 + warning） |
| `dist/信息核对表.xlsx` | `06-信息核对表/信息核对表.xlsx`（同上） |

打包会拒绝：六目录不符、`01-代码` 缺失入口、`02-权重` 权重不全、`MANIFEST.json` 与权重或
`config/` 哈希不符、`dist/` 下出现第二个 PDF/XLSX。缺权重/缺签字件/缺自测图默认只 warning
（`--require-weights` / `--require-forms` / `--require-selftest` 才失败）。

## 数据与权重的摆放

全部放在仓库内的忽略目录，一个 clone 就够，不需要仓库外再建目录树：

```bash
data/dataset/{images,labels,rows.json,sites.json}
data/external/{0_nofire,1_fire,external_rows.json}
data/backbones/{dinov2_vitb14_pretrain.pth,dinov3_vitl16.pth,siglip/model.safetensors}
data/init/yolo26m.pt
dist/weights/     # 7 个张量 + MANIFEST.json
dist/selftest/    # 200 张图 + image_manifest.sha256 + results/
```

细节、恢复命令、以及"提交版权重是哪些哈希"见 [`docs/datasets.md`](docs/datasets.md)。

⚠️ 它们都被 `.gitignore` 忽略，清理工作区时务必排除，否则会一起删掉：

```bash
git clean -xdf -e data -e runs -e dist -e out
```

## CI

`.github/workflows/release.yml`：`verify`（lock 校验、编译、依赖导出漂移、两个测试、纯推理静态审计）
→ `package`（组装结构包、`sha256sum -c` 自校验、入口 `--help` 冒烟、上传 artifact）
→ `publish`（仅 tag；缺权重则 warning 且不冒充可交付包）。

CI **不训练、不跑 200 张复跑**（GitHub 托管 runner 没有 GPU）。正式提交包在带 GPU、带权重的机器上组装。

## 文档

- [`docs/submission.md`](docs/submission.md) —— 提交包 `03-运行说明/README.md` 的模板（含 4 个占位符）
- [`docs/datasets.md`](docs/datasets.md) —— 数据/权重位置、恢复命令、提交版权重的身份
- [`docs/vendor.md`](docs/vendor.md) —— vendor 的上游提交、文件清单、许可证
