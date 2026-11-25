# 训练与校准（永不进入提交包）

`finals_*.py` 来自主仓库 `tools/finals_*.py`，只改了路径参数；第五、六轮另加了单分支重训和初赛测试集的脚本与选项
（见下文），原有选项的训练逻辑不变。脚本都 **import** `src/inference`（不是复制副本），所以训练用的推理代码与被提交的
永远是同一份。

## 需要的输入（全部在仓库内的忽略目录里，不进 Git）

```
data/
├── dataset/
│   ├── images/            1,100 张官方训练图
│   ├── labels/            YOLO 标注
│   ├── rows.json          finals_prepare_rows.py 的产物，sha256 f3be1c82…（三个脚本都会校验）
│   └── sites.json         finals_sites.py 的产物：按摄像头分组的 5 折
├── external/              ONFIRE/VisiFire 公开图 + external_rows.json
├── backbones/             dinov2_vitb14_pretrain.pth、dinov3_vitl16.pth、siglip/model.safetensors
└── init/yolo26m.pt        YOLO 初始化权重，sha256 401cea9a…（finals_fit.py 校验）
```

`rows.json` 不能重建（哈希被硬编码），必须从原训练机拷回。

## 一次完整训练（AutoDL 单卡，RTX PRO 6000 96 GB 约 22 分钟）

```bash
cd /root/flamewatch
uv sync --extra train                     # scipy 只在训练时需要

RUN=/root/flamewatch/runs/$(date +%Y%m%d-%H%M)
mkdir -p "$RUN/weights"
cp -al data/backbones/. "$RUN/weights/"   # 硬链接三个公开骨干，不占空间

# 5 折划分（只在需要新的划分时跑；已有 data/dataset/sites.json 就跳过）
uv run python src/training/finals_sites.py \
    --dataset data/dataset --out data/dataset/sites.json

# 三个分支：finals_fit.py 拒绝覆盖已存在的文件，所以每次都用新目录
uv run python src/training/finals_fit.py siglip   --dataset data/dataset --weights "$RUN/weights"
uv run python src/training/finals_fit.py vitl     --dataset data/dataset --weights "$RUN/weights"
uv run python src/training/finals_fit.py detector --dataset data/dataset --weights "$RUN/weights" \
    --init-yolo data/init/yolo26m.pt --run "$RUN/detector"

# 融合系数 + 阈值（写出 $RUN/weights/fusion.json，并把结论写进回执）
uv run python src/training/finals_calibrate.py --dataset data/dataset \
    --weights "$RUN/weights" --receipt "$RUN/calibration.json"

# 冻结：拷到 dist/weights 并写 MANIFEST.json（绑定 commit / config / rows 哈希）
uv run python src/training/finalize_weights.py --from "$RUN/weights" --to dist/weights --tag v1
```

## 交叉拟合（换方案时才需要）

`finals_crossfit.py` 三个子命令：`score`（给某一折打分）、`fuse`（选方案并写 fusion.json）、
`evaluate`（把冻结的融合用到考卷分数上）。`score` 需要 `--weights`；不再需要 `--package`。

## 单分支重训（第五轮的 LoRA）

不重跑整套 `finals_fit.py`，只重训一个分支，再用它的外折分数替换已有外折表里的对应列。

| 脚本 | 作用 |
| --- | --- |
| `fit_lora.py` | 保留已有 large/global 头，只重训 LoRA 尾部及其头；默认 4 轮、加 4×3 细分小块 |
| `score_fold.py` | 只给选定分支（vitl/siglip/detector）在某一留出折上打分 |
| `compare_fusion.py` | `compare`：比较各组分数的嵌套交叉验证结果（可对基线做按画面组配对重抽样）；`freeze`：写出选定组的 `fusion.json` |

```bash
# 每折 K：用该折上一版的 vitl_heads.pt 作起点，训练后只给 vitl 分支打分
uv run python src/training/fit_lora.py --dataset data/dataset --weights "$RUN/folds/$K" \
    --select fold --sites data/dataset/sites.json --fold $K --heads-from <该折上一版 vitl_heads.pt>
uv run python src/training/score_fold.py --dataset data/dataset --sites data/dataset/sites.json \
    --weights "$RUN/folds/$K" --fold $K --branches vitl --out "$RUN/oof/oof-$K.json"
# spec.json：{"基线": {"c1920": 旧外折目录, ...}, "新": {..., "lora": "$RUN/oof", ...}}
uv run python src/training/compare_fusion.py compare spec.json --baseline 基线
uv run python src/training/compare_fusion.py freeze spec.json --variant 新 \
    --fusion "$RUN/fusion.json" --receipt "$RUN/fusion-receipt.json"   # 确认后再复制到 config/
# 全量
uv run python src/training/fit_lora.py --dataset data/dataset --weights "$RUN/weights" --select all \
    --heads-from dist/weights/vitl_heads.pt
```

第五轮版本（T4）：准确率 96.09%、F1 0.9749；第三轮 95.27%、0.9693（同一套 5 折的嵌套估计）。

## 加入初赛测试集无火图（第六轮）

组委会公布了初赛测试集 5,313 张图的整图标签并允许用于训练。第六轮只用其中 4,594 张无火图训练；719 张有火图没有框，
不进任何拟合，只在留出折上打分。采用规则在训练前写定（实例上的 `/root/autodl-tmp/flamewatch-r6/RULE.md`）。

| 脚本 | 作用 |
| --- | --- |
| `finals_testset_rows.py` | 把测试图写成外部行：无火图 `role=train`（无框、不加灰度副本），有火图 `role=exam`；按官方的画面相似度分组，与官方图相似度达到 0.5 的测试图跟随该官方图的折，其余按相似度 0.4 分组后分到 5 折 |
| `finals_fit.py vitl --heads-only` | 只训 large/global 头，写 `vitl_large_global.pt` |
| `fit_lora.py --extra-rows` | LoRA 每轮另加外部无火窗口：起始模型得分最高的 `--extra-hard` 个窗口每轮都用，另随机抽 `--extra-random` 个 |
| `score_fold.py --extra-rows` | 留出折上同时给该折的外部行打分（键为 `testA:images/…`） |
| `merge_vitl_heads.py` | 合并 `--heads-only` 的 large/global 头与 `fit_lora.py` 的 LoRA 尾部及头 |
| `fuse_external.py` | `compare`：在官方行和测试无火行上拟合融合与阈值的嵌套估计，报告官方图与 5,313 张测试图，并与冻结方案（逐图 CSV）做按测试画面组的配对重抽样；`freeze`：写 `fusion.json` |

外部行带 `fold` 字段时，`finals_fit.py` 和 `fit_lora.py` 在 `--select fold --fold K` 下去掉第 K 折的外部行。每折 K（`all` 为全量）：

```bash
EXTRA="--extra-rows $ROWS --extra-data $TESTA"; SEL="--select fold --sites data/dataset/sites.json --fold $K"
python src/training/finals_fit.py vitl --dataset data/dataset --weights $F/heads $SEL --recipe r3 --mine-from $PREV $EXTRA --heads-only
python src/training/fit_lora.py --dataset data/dataset --weights $F/lora $SEL --heads-from $PREV/vitl_heads.pt --epochs 4 --tiles 4 $EXTRA
python src/training/finals_fit.py siglip --dataset data/dataset --weights $F/siglip $SEL --recipe r3 --mine-from $PREV $EXTRA
python src/training/finals_fit.py detector --dataset data/dataset --weights $F/det $SEL --recipe r3 --yolo-from $PREV/fire_yolo.pt $EXTRA
python src/training/merge_vitl_heads.py --heads $F/heads/vitl_large_global.pt --lora $F/lora/vitl_heads.pt --out $F/weights/vitl_heads.pt
python src/training/score_fold.py --dataset data/dataset --sites data/dataset/sites.json --weights $F/weights --fold $K \
    --branches vitl,siglip,detector $EXTRA --out oof/N6/oof-$K.json
# 五折都打完分后
python src/training/fuse_external.py compare --dataset data/dataset --sites data/dataset/sites.json --rows $ROWS --oof oof/N6 \
    --baselines per_image.csv --baseline T4 --baseline-official-recall 0.9652777777777778 --report compare.json --rows-out nested_rows.csv
python src/training/fuse_external.py freeze --dataset data/dataset --sites data/dataset/sites.json --rows $ROWS --oof oof/N6 \
    --rule youden --fusion fusion.json --receipt freeze.json
```

`$PREV` 是同一批官方图上的上一版权重（第 K 折用第二轮的第 K 折，全量用第五轮的交付权重）；`$F/weights` 里另需链接公开骨干、
`siglip_heads.pt`、`fire_yolo.pt` 和 `rechecker.pt`。RTX PRO 6000 上 24 个训练任务并行共 152.6 分钟，五折打分 18.6 分钟。

结果（嵌套估计）：初赛测试集 F1 0.8119（第五轮 0.7034），召回率 72.3%，误报率 0.91%；按测试画面组重抽样，
F1 差的 95% 区间为 +0.034 至 +0.214。官方图召回率 97.9%，误报率从 5.5% 升到 25.9%：融合和阈值主要由测试无火图决定，
官方无火图的误报多来自测试集没有的 20250526_firesmoke 和 raw_fire_relabel_dp 两类。

## 细分小块分数与小块难负例（第七至十轮，当前版 N9）

推理在 ViT-L 分支上另算两个分数：整图切成 4×3 和 6×4 两组相互重叠的细分小块（`image_views.tiles`），经加了 LoRA 的后 8 层，
每组取最高分（`lora_tile`、`lora_tile6x4`），融合共 9 个分数。N9 只在 N6 上重训 LoRA：外部无火图的候选除角窗外加入 4×3 小块。

```bash
python src/training/fit_lora.py --dataset data/dataset --weights $F/lora $SEL --heads-from $PREV/vitl_heads.pt --epochs 4 --tiles 4 \
    $EXTRA --extra-tiles --extra-hard 2000 --extra-random 1000
python src/training/merge_vitl_heads.py --heads <N6 该折的 heads/vitl_large_global.pt> --lora $F/lora/vitl_heads.pt --out $F/weights/vitl_heads.pt
python src/training/score_fold.py ... --branches vitl $EXTRA --out oof/L9/oof-$K.json   # vitl 现给 6 个分数
# 与 N6 的 siglip/detector 外折分数合并成 9 个分数的外折表后，同上用 fuse_external.py compare / freeze
```

`$F/weights` 里除新 `vitl_heads.pt` 外都链接 N6 同折的文件。嵌套估计（官方图与测试无火图拟合，测试有火图只打分）：

| 方案 | 测试集 F1 | 测试召回 | 测试误报 | 官方召回 | 官方误报 |
| --- | --- | --- | --- | --- | --- |
| N6 | 0.8119 | 72.3% | 42 | 97.9% | 61 |
| N6 + 4×3 小块分数 | 0.8346 | 75.1% | 35 | 98.8% | 58 |
| N6 + 两组小块分数 | 0.8395 | 74.6% | 22 | 98.7% | 34 |
| **N9**：LoRA 用 4×3 小块难负例重训 + 两组小块分数 | **0.8607** | 77.3% | 17 | 99.5% | 54 |
| 难负例 3,000/1,500、训练另加 6×4 小块（`--tile-grids 4x3,6x4`） | 0.8339 | 72.6% | 11 | 98.7% | 45 |

N9 对 N6 的 F1 差按测试画面组重抽样，2.5% 分位为 +0.023，满足第六轮写定的采用规则。单图推理约 0.8 秒（N6 约 0.4 秒），
PyTorch 显存峰值不变。`fuse_external.py` 的 `FEATURES` 已是 9 个分数，旧的 7 分数外折表需配合 Git 历史里的版本。

## 自测（必须在冻结之后）

```bash
uv run python src/scripts/dev/package_submission.py --output out/submission --require-weights
uv run python src/scripts/submit/selftest.py --package out/submission
cp out/submission/04-自测数据与结果/results/* dist/selftest/results/   # 结果回填，下次打包自带
```

自测会拉 200 次单图进程 + 1 次目录进程，必须与提交包是同一份代码和权重。

## 路径参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--code` | `src/inference` | 推理代码位置 |
| `--weights` | `dist/weights` | 权重读写位置 |
| `--config` | `config/` | 冻结 JSON 配置 |
| `--package` | 无 | 兼容别名：给了就推导成 `<pkg>/01-代码/inference`、`<pkg>/02-权重` |

要在已提交的决赛包上复核，直接 `--package /path/to/pkg`。
