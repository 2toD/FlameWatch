"""Frozen DINOv3 features at long side 1920, four corner windows, fine tiles, and a separately supervised rank-8 tail."""

import copy
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from image_views import tiles, windows
from siglip_branch import PatchHead

SIZE = 448
TILE_GRIDS = ((4, 3), (6, 4))  # fine-tile grids scored by the adapted tail, in signal order
TILE_BATCH = 12  # crops per forward pass, bounds the memory of the 24-tile grid


def pixels(image, size):
    a = np.asarray(image.resize(size, Image.Resampling.BICUBIC), dtype=np.float32) / 255
    a -= (0.485, 0.456, 0.406)
    a /= (0.229, 0.224, 0.225)
    return torch.from_numpy(a).permute(2, 0, 1)


def scaled_size(image, cap):
    scale = min(2.0, cap / max(image.size))
    return tuple(max(1, int(side * scale) // 16) * 16 for side in image.size)


class Adapter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Parameter(base.weight.new_empty(8, base.in_features))
        self.up = nn.Parameter(base.weight.new_zeros(base.out_features, 8))
        nn.init.normal_(self.down, std=0.02)

    # DINOv3 attention reads these attributes from its projection layers.
    in_features = property(lambda self: self.base.in_features)
    out_features = property(lambda self: self.base.out_features)
    weight = property(lambda self: self.base.weight)
    bias = property(lambda self: self.base.bias)

    def forward(self, x):
        return self.base(x) + 2.0 * nn.functional.linear(nn.functional.linear(x, self.down), self.up)


class ViTLBranch:
    def __init__(self, weights: Path, device, *, fitted=True):
        from dinov3.hub.backbones import dinov3_vitl16

        self.device = device
        self.model = dinov3_vitl16(pretrained=False)
        self.model.load_state_dict(torch.load(weights / 'dinov3_vitl16.pth', map_location='cpu', weights_only=True))
        self.model.requires_grad_(False).eval().to(device)
        self.tail = copy.deepcopy(self.model.blocks[16:]).eval()
        self.adapters = nn.ParameterDict()
        for i, block in enumerate(self.tail):
            for key in ('qkv', 'proj'):
                adapter = Adapter(getattr(block.attn, key))
                setattr(block.attn, key, adapter)
                for k in ('down', 'up'):
                    self.adapters[f'{i}_{key}_{k}'] = getattr(adapter, k)
        self.heads = nn.ModuleDict({name: PatchHead(width, 128) for name, width in
                                    [('large', 1024), ('global', 2048), ('lora', 1024)]}).to(device)
        if fitted:
            state = torch.load(weights / 'vitl_heads.pt', map_location='cpu', weights_only=True)
            self.heads.load_state_dict(state['heads'])
            self.adapters.load_state_dict(state['adapters'])
            self.heads.eval().requires_grad_(False)
            self.adapters.requires_grad_(False)

    def full(self, image, cap):
        size = scaled_size(image, cap)
        x = pixels(image, size).unsqueeze(0).to(self.device)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            y = self.model.forward_features(x)
        patch = y['x_norm_patchtokens'][0].float()
        whole = torch.cat((y['x_norm_clstoken'][0].float(), patch.mean(0)))
        return patch, whole, (size[0] // 16, size[1] // 16)

    def prefix(self, x):
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            tokens, hw = self.model.prepare_tokens_with_masks(x, None)
            rope = self.model.rope_embed(H=hw[0], W=hw[1])
            for block in self.model.blocks[:16]:
                tokens = block([tokens], [rope])[0]
        return tokens, rope

    def finish(self, tokens, rope, adapted):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for block in self.tail if adapted else self.model.blocks[16:]:
                tokens = block([tokens], [rope])[0]
            return self.model.norm(tokens[:, 1 + self.model.n_storage_tokens:]).float()

    @torch.inference_mode()
    def scores(self, image):
        """c1920 and global1920 from the whole image at long side 1920, zoom and lora from the corner windows, then
        lora_tile and lora_tile6x4: the adapted tail's best patch over the 4x3 and the 6x4 fine tiles."""
        patches, whole, _ = self.full(image, 1920)
        values = [self.heads['large'](patches).amax(), self.heads['global'](whole)]
        crops = torch.stack([pixels(image.crop(box), (SIZE, SIZE)) for box in windows(*image.size)]).to(self.device)
        x, rope = self.prefix(crops)
        for adapted, key in [(False, 'large'), (True, 'lora')]:
            values.append(self.heads[key](self.finish(x, rope, adapted)).amax())
        for cols, rows in TILE_GRIDS:
            boxes = tiles(*image.size, cols, rows)
            best = []
            for i in range(0, len(boxes), TILE_BATCH):
                crops = torch.stack([pixels(image.crop(b), (SIZE, SIZE)) for b in boxes[i:i + TILE_BATCH]]).to(self.device)
                x, rope = self.prefix(crops)
                best.append(self.heads['lora'](self.finish(x, rope, True)).amax())
            values.append(torch.stack(best).amax())
        return tuple(torch.stack(values).tolist())
