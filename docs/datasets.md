# 训练数据、权重与自测图放在哪

仓库只跟踪代码。所有大件都在仓库内的忽略目录里（`git check-ignore` 能确认），
因此服务器上只需要一个 clone。

## 目录约定

```text
data/                             # 训练输入（忽略）
├── dataset/
│   ├── images/                   1,100 张官方训练图（864 有火 / 236 无火）
│   ├── labels/                   YOLO 标注
│   ├── rows.json                 训练行清单，sha256 f3be1c822c0a29c8a4857727f1953adaa42d620f04626d31dbf5d7422907ab7d
│   └── sites.json                5 折划分（按摄像头近似分组），绑定 rows.json 的哈希
├── external/
│   ├── 0_nofire/ 1_fire/         外部公开图（ONFIRE / VisiFire）
│   └── external_rows.json        外部行清单（role = train / exam）
├── backbones/                    公开预训练权重
│   ├── dinov2_vitb14_pretrain.pth
│   ├── dinov3_vitl16.pth
│   └── siglip/model.safetensors
└── init/yolo26m.pt               YOLO 初始化权重，sha256 401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7

runs/<时间戳>/                    # 训练过程（忽略）：weights/、detector/、*.log、calibration.json
dist/weights/                     # 冻结后的 7 个张量 + MANIFEST.json（忽略）
dist/selftest/                    # 200 张自测图 + image_manifest.sha256 + results/（忽略）
```

`rows.json` 与 `yolo26m.pt` 的哈希被训练脚本硬编码校验，不能替换、也不能重建：
`rows.json` 是「哪些图属于哪一折、哪 141 张用于定阈值、哪 79 张只在冻结后打开一次」的唯一权威记录。

## 初赛测试集（第六轮起）

组委会公布了初赛测试集 5,313 张图的整图标签（719 张有火、4,594 张无火，没有框），并允许用于训练。
第六轮的位置不在 `data/` 下：图片和标签在 `/root/autodl-tmp/flamewatch-testA/{images,labels.json}`，
`finals_testset_rows.py` 写出的行清单在 `/root/autodl-tmp/flamewatch-r6/testset_rows.json`
（sha256 `6e86dd1a173604abb85a3df7a138abcf91140a8cb04e0d254bde81ac67852f79`）。清单里无火图是 `role=train`
（无框、不加灰度副本），有火图是 `role=exam`（只在留出折上打分，不参与任何拟合），每张图带 `fold` 字段。

## 从旧训练实例恢复（AutoDL 上的历史目录）

```bash
A=/root/autodl-tmp
mkdir -p data/{dataset,external,backbones,init} dist/weights

cp -a  $A/flamewatch-finals-cloud-equivalent-v2/dataset/.   data/dataset/
cp -a  $A/flamewatch-finals-r1/run/sites.json               data/dataset/sites.json
cp -a  $A/flamewatch-finals-r1/external/.                   data/external/
cp -al $A/flamewatch-finals-r3/package/02-权重/{dinov2_vitb14_pretrain.pth,dinov3_vitl16.pth,siglip} data/backbones/
cp -al $A/flamewatch-finals-r3/package/02-权重/{siglip_heads.pt,vitl_heads.pt,fire_yolo.pt,rechecker.pt} dist/weights/
cp -al $A/flamewatch-finals-cloud-equivalent-v2/init/yolo26m.pt            data/init/
cp -al $A/flamewatch-finals-r1/run/official200-replay-v1/package/04-自测数据与结果/images            dist/selftest/
cp -al $A/flamewatch-finals-r1/run/official200-replay-v1/package/04-自测数据与结果/results           dist/selftest/
cp -al $A/flamewatch-finals-r1/run/official200-replay-v1/package/04-自测数据与结果/image_manifest.sha256 dist/selftest/
```

`cp -al` 是硬链接：同一文件系统内不占第二份空间，且删掉仓库里的链接不影响原件。

## 上一提交版的权重身份（已核对）

`flamewatch-finals-r3/package/02-权重/` 的 7 个张量与 3 个配置，与旧提交包清单 `dist/metadata/legacy-SHA256SUMS` **完全一致**：

| 文件 | sha256 |
| --- | --- |
| `dinov2_vitb14_pretrain.pth` | `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73` |
| `dinov3_vitl16.pth` | `8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035` |
| `siglip/model.safetensors` | `2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8` |
| `siglip_heads.pt` | `a9784d871392a143e15165df8056e63c985ab801ba1113d1c74d6555bfd5a554` |
| `vitl_heads.pt` | `c47a9bb6bc0278a12a8671a93828e4df300c8f4c390540986102bf729924991d` |
| `fire_yolo.pt` | `ba8b6445e0c40399ce98c2378739b65ba898e958a17355aa471da663818316e1` |
| `rechecker.pt` | `b3957e1287058028d2b20db9027f139f7257539f57dc760a4688851367e04600` |

注意：提交版的 `vitl_heads.pt` 是**裁剪过**的 3.72 MB 版本（第三轮去掉了不再使用的 1024 尺度分类头）；
早期轮次的同名文件是 4.25 MB，哈希不同，不要互相替换。

## 当前版的权重身份

当前版（第九轮 N9）在 N6 上只换 `vitl_heads.pt`（LoRA 尾部及其头重训，large/global 头同 N6）和 9 个分数的
`config/fusion.json`；`siglip_heads.pt`、`rechecker.pt` 同 N6，`fire_yolo.pt` 与 3 个公开骨干同上表。

| 文件 | sha256 |
| --- | --- |
| `vitl_heads.pt` | `cece065c37b5d88f9d870ad7c16416165dcf012d8262862ee81f616ba482592d` |
| `siglip_heads.pt` | `006c809ea2514f06599731bcc2ff6d5360d6199fff93971d2633cd732035ab7a` |
| `rechecker.pt` | `7ef3a08181109c393e436babadf9dfeada6377e2d3eb319be7dba9181337b9d8` |
| `config/fusion.json` | `11b0fc9a75bb625505ab0f6d90f76fd93d12793720136379f34bcacf861bf27d` |

恢复：把 `/root/autodl-tmp/flamewatch-r7/final/R9/weights/` 里的这 3 个张量复制到 `dist/weights/`，再运行
`finalize_weights.py --to dist/weights --force` 重写 `MANIFEST.json`。N6 的 `vitl_heads.pt`（`aee09b81…`）与 7 个分数的
`config/fusion.json`（`1b8915e5…`）在 `/root/autodl-tmp/flamewatch-r6/package/02-权重/` 和 Git 历史里，需配合当时 7 个分数的推理代码使用。第五轮 T4 的 `vitl_heads.pt`（`2a6cc020…`）在
`runs/lora-tiles/final/weights/`，它的 `config/fusion.json`（`54041024…`）在 Git 历史里。

## 不进 Git 的原因

- 权重合计约 2.42 GB，超过代码托管平台的单文件上限；
- 1,100 张训练图与外部公开图的许可不允许再分发；
- 200 张自测图属于提交材料，只随提交包发布，不进入源码历史。
