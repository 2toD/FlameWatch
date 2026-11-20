# 第三方源码来源

`src/vendor/` 是上游仓库的**逐字节子集**（未做任何修改），只保留推理用到的模块。

| 库 | 上游 | 提交 | 文件数 |
| --- | --- | --- | --- |
| DINOv2 | https://github.com/facebookresearch/dinov2 | `7764ea0f912e53c92e82eb78a2a1631e92725fc8`（2026-06-03） | 15 |
| DINOv3 | https://github.com/facebookresearch/dinov3 | `6876159a11b4df116f30f667f8c9888617df0751`（2026-07-15） | 27 |

校验方式：checkout 对应的上游提交，与下表文件逐个做 LF 归一的 sha256 比较，全部相同（本轮已核）。

许可证随提交包发布：DINOv2 为 Apache-2.0（`docs/licenses/Apache-2.0.txt`，对应上游 `LICENSE`）；
DINOv3 为 DINOv3 License Agreement（`docs/licenses/DINOv3.md`，与上游 `LICENSE.md` 逐字节相同）。

推理只用到两条入口：`dinov2.hub.backbones.dinov2_vitb14` 与 `dinov3.hub.backbones.dinov3_vitl16`，
其余为它们的传递依赖；`src/training` 复用同一份 vendor，不再复制第二份。

上游的其余目录（训练/评估脚本、notebook、`dinov2/layers` 之外的实验代码）没有引入。

## 文件清单

### dinov2（15 个）

```text
dinov2/__init__.py
dinov2/hub/__init__.py
dinov2/hub/backbones.py
dinov2/hub/utils.py
dinov2/layers/__init__.py
dinov2/layers/attention.py
dinov2/layers/block.py
dinov2/layers/dino_head.py
dinov2/layers/drop_path.py
dinov2/layers/layer_scale.py
dinov2/layers/mlp.py
dinov2/layers/patch_embed.py
dinov2/layers/swiglu_ffn.py
dinov2/models/__init__.py
dinov2/models/vision_transformer.py
```

### dinov3（27 个）

```text
dinov3/__init__.py
dinov3/hub/__init__.py
dinov3/hub/backbones.py
dinov3/hub/classifiers.py
dinov3/hub/depthers.py
dinov3/hub/detectors.py
dinov3/hub/dinotxt.py
dinov3/hub/segmentors.py
dinov3/hub/utils.py
dinov3/layers/__init__.py
dinov3/layers/attention.py
dinov3/layers/block.py
dinov3/layers/dino_head.py
dinov3/layers/ffn_layers.py
dinov3/layers/fp8_linear.py
dinov3/layers/layer_scale.py
dinov3/layers/patch_embed.py
dinov3/layers/rms_norm.py
dinov3/layers/rope_position_encoding.py
dinov3/models/__init__.py
dinov3/models/convnext.py
dinov3/models/vision_transformer.py
dinov3/utils/__init__.py
dinov3/utils/cluster.py
dinov3/utils/custom_callable.py
dinov3/utils/dtype.py
dinov3/utils/utils.py
```

## 更新方式

```bash
git clone --depth 1 https://github.com/facebookresearch/dinov2 /tmp/dinov2
git clone --depth 1 https://github.com/facebookresearch/dinov3 /tmp/dinov3
# 只把本文件列出的路径拷到 src/vendor/<lib>/ 下，然后重新核对文件数与哈希
```

升级上游时必须同时重跑 `src/scripts/submit/selftest.py`：vendored 代码变了，
之前的 200 张自测结果就失效了。
