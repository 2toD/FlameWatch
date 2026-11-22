# 训练与校准（永不进入提交包）

这七个脚本来自主仓库 `tools/finals_*.py`，只改了路径参数，训练逻辑一行未动。
它们 **import** `src/inference`（不是复制副本），所以训练用的推理代码与被提交的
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

## 单分支重训（当前版的 LoRA）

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

当前版：准确率 96.09%、F1 0.9749；上一版 95.27%、0.9693（同一套 5 折的嵌套估计）。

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
