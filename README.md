# Flamewatch

监控场景火情识别（算法 1）。当前模型 N9 对每张图独立推理，融合 DINOv3（含细分小块）、SigLIP 和经 DINOv2 复核的 YOLO26m 检测结果。

![FlameWatch v5 火情复核界面操作实录](docs/figures/FlameWatch-v5-demo-fixed.gif)

## 运行推理

使用 Linux x86_64、Python 3.12 和 [uv](https://docs.astral.sh/uv/)。NVIDIA 显卡需原生支持 BF16，驱动需支持 CUDA 12.8。
Git 不含模型权重。按[权重清单](docs/datasets.md)将 N9 权重和 `MANIFEST.json` 放入 `dist/weights/`，与仓库中的 `config/` 配套使用。

在仓库根目录运行：

```bash
uv sync
uv run python src/inference/infer_single.py --input img.jpg --root . --output /tmp/s.json
uv run python src/inference/infer_directory.py --input some/dir --output /tmp/d.json
```

目录入口递归读取 JPG、JPEG、PNG。两个入口都输出 UTF-8 JSON，例如 `{"predictions":{"img.jpg":1}}`。键为图片的相对路径，`1` 表示有火，`0` 表示安全。

### 可视化界面

本地 WebUI 先在原图上画出 YOLO 检测、经 DINOv2 复核的候选框，九路特征算完后再给出判定，并显示热力图、火点、融合贡献、多视角评分和各分支耗时。判定规则、权重和 `config/` 与上面的推理入口相同；`src/webui/` 不进决赛包。

```bash
uv sync --extra webui
uv run python src/webui/serve.py                         # http://127.0.0.1:7860
uv run python src/webui/serve.py --device cpu --port 8080
```

`--device auto` 依次选择支持 BF16 的 CUDA、macOS 14 及以上的 Apple GPU（MPS）和 CPU。MPS 和 CPU 的浮点误差可能让紧贴阈值的图片得到不同结论，复现决赛结果请用 CUDA。权重目录与配置目录的查找方式同上，也可用 `--weights`、`--config` 指定。示例库默认读取 `dist/selftest/images/`，参考标签取自 `dist/selftest/results/directory_predictions.json`；用 `--examples`、`--reference` 可换成其他目录和标签文件。

`POST /api/analyze`（multipart 字段 `file`）和 `POST /api/examples/{name}/analyze` 返回完整 JSON 报告。加 `?stream=true` 后按行返回 NDJSON：先是带原图尺寸和候选框的 `preview`，再是带完整报告的 `result`；只有 `result` 含判火结论。接口文档在 `/api/docs`。

## 决赛打包

按[部署与自测说明](docs/submission.md)在 GPU 上断网复跑：200 次单图和 1 次整目录的结果须逐图一致。将自测图、清单和结果放入 `dist/selftest/`，另备 `dist/承诺书.pdf`（全队签字，单页）和 `dist/信息核对表.xlsx`。打包时替换示例中的队名和队长姓名：

```bash
uv run --with pypdf==6.1.1 python src/scripts/dev/package_submission.py \
  --output out/final --archive "out/算法挑战赛_<队>_<队长>_决赛材料.zip" \
  --require-weights --require-forms --require-selftest
```

## 决赛优化时间线

- 11/19（第 1 轮）：用 1,100 张官方图建立按画面分组的五折基线。
- 11/20（第 2 至 4 轮）：R2n 加入难负例，R3p 将推理精简到 7 个信号。第 4 轮加入外部图后官方误报增多，沿用 R3p。
- 11/22（第 5 轮）：T4 用细分图块重训 LoRA。
- 11/23（第 6 轮）：N6 加入初赛 testA 的 4,594 张无火图，重训分类头、LoRA 和复核器。
- 11/24–25（第 7 至 10 轮）：推理加入 4×3 和 6×4 细分小块分数；N9 用 testA 无火图的细分小块作难负例重训 LoRA，testA 嵌套 F1 从 0.8119 升到 0.8607。

## 关于 SigLIP 分支的取舍

SigLIP（B/16）本身是面向通用图文语义对齐预训练的双塔模型，推理时会将输入画面压缩至固定分辨率，并不擅长定位监控场景中像素占比极小的远距离火点，本系统也未使用其文本塔能力，同时还会引入额外的编码器显存与推理耗时开销；从纯火情识别的架构设计来看，SigLIP 并非理想选型。

但在 5 折按摄像头分组交叉验证中，将其角窗与整图分类头输出（`siglip_crop`、`siglip_whole`）作为辅助特征并入线性融合层后，测试集指标仍有微小正向提升。因此决赛冻结版 N9 出于竞赛指标收益保留了该分支（直接沿用 N6 冻结权重，未再重训）；若面向生产环境精简部署，建议优先移除 SigLIP 分支，仅保留 DINOv3 多尺度局部感知与经 DINOv2 复核的 YOLO26m 检测主线。

训练和校准见[训练说明](src/training/README.md)；第三方代码来源与许可见 [docs/vendor.md](docs/vendor.md)。
