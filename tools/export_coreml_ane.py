#!/usr/bin/env python3
"""
PocketRT Unified Multi-Family Apple CoreML 16-Core ANE Vision Exporter.

Auto-detects `clip.projector_type` from ANY supported multimodal `mmproj` GGUF and
exports an Apple ANE-native 4D `NCHW` `[1, C, 1, S]` `Conv2d(1x1)` `.mlpackage`
(and optional compiled `.mlmodelc`) that runs directly on Apple's 16-Core Neural Engine:

  1. `minicpmv4_7` / `minicpmv4_6` / `minicpm_ocr_1_0` (openbmb/MiniCPM-V-4.7-1B)
     -> 448x448 -> [1, 64, 1024]  (27-layer SigLIP + split 2x8608 vit_merger + DownsampleMLP)
  2. `idefics3` (HuggingFaceTB/SmolVLM2-500M-Video-Instruct)
     -> 512x512 -> [1, 64, 960]   (12-layer SigLIP + 4x4 PixelShuffle + mm.model.fc)
  3. `lfm2` (LiquidAI/LFM2.5-VL-450M / 1.6B)
     -> 512x512 -> [1, 256, 1024] (12-layer SigLIP2 + 2x2 PixelUnshuffle + mm.1/mm.2)
  4. `qwen3vl_merger` (Qwen/Qwen3-VL-2B-Instruct / 4B / 8B)
     -> 448x448 -> [1, 196, 8192] (24-layer 2D-RoPE ViT + 3 DeepStack mergers packed [main|ds0|ds1|ds2])

Usage:
  python3 tools/export_coreml_ane.py \
      --mmproj /path/to/mmproj.gguf \
      --out /path/to/Vision_ANE.mlpackage \
      --quant auto \
      --compile
"""

import argparse
import math
import os
import struct
import subprocess
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GGUFReader:
    """Minimal zero-dependency GGUF v3 reader supporting F32 (0), F16 (1), and BF16 (30)."""

    def __init__(self, path: str):
        self.path = path
        self.kv: Dict[str, object] = {}
        self.tensors: Dict[str, Tuple[Tuple[int, ...], int, int]] = {}
        self.data_offset = 0
        self._parse_header()

    def _parse_header(self) -> None:
        with open(self.path, "rb") as f:
            magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
            if magic != b"GGUF":
                raise ValueError(f"Invalid GGUF magic: {magic!r}")

            def rstr() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", errors="replace")

            def rval(t: int):
                if t == 0:
                    return struct.unpack("<B", f.read(1))[0]
                if t == 1:
                    return struct.unpack("<b", f.read(1))[0]
                if t == 2:
                    return struct.unpack("<H", f.read(2))[0]
                if t == 3:
                    return struct.unpack("<h", f.read(2))[0]
                if t == 4:
                    return struct.unpack("<I", f.read(4))[0]
                if t == 5:
                    return struct.unpack("<i", f.read(4))[0]
                if t == 6:
                    return struct.unpack("<f", f.read(4))[0]
                if t == 7:
                    return struct.unpack("<?", f.read(1))[0]
                if t == 8:
                    return rstr()
                if t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    return [rval(et) for _ in range(cnt)]
                if t == 10:
                    return struct.unpack("<Q", f.read(8))[0]
                if t == 11:
                    return struct.unpack("<q", f.read(8))[0]
                if t == 12:
                    return struct.unpack("<d", f.read(8))[0]
                raise ValueError(f"Unsupported GGUF metadata type: {t}")

            for _ in range(n_kv):
                k = rstr()
                vt = struct.unpack("<I", f.read(4))[0]
                self.kv[k] = rval(vt)

            for _ in range(n_tensors):
                name = rstr()
                ndim = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
                ttype, off = struct.unpack("<IQ", f.read(12))
                self.tensors[name] = (dims, ttype, off)

            align = int(self.kv.get("general.alignment", 32))
            pos = f.tell()
            self.data_offset = (pos + align - 1) // align * align

    def has_tensor(self, name: str) -> bool:
        return name in self.tensors

    def load_tensor(self, name: str) -> torch.Tensor:
        dims, ttype, off = self.tensors[name]
        numel = 1
        for d in dims:
            numel *= d
        pt_shape = tuple(reversed(dims))
        with open(self.path, "rb") as f:
            f.seek(self.data_offset + off)
            if ttype == 0:
                raw = np.frombuffer(f.read(numel * 4), dtype=np.float32).copy()
                return torch.from_numpy(raw).reshape(pt_shape)
            if ttype == 1:
                raw = np.frombuffer(f.read(numel * 2), dtype=np.float16).copy()
                return torch.from_numpy(raw).to(torch.float32).reshape(pt_shape)
            if ttype == 30:
                u16 = np.frombuffer(f.read(numel * 2), dtype=np.uint16).copy()
                u32 = u16.astype(np.uint32) << 16
                return torch.from_numpy(u32.view(np.float32)).reshape(pt_shape)
            raise ValueError(f"Unsupported tensor type {ttype} for {name}")


class LayerNormCHW(nn.Module):
    """ANE-native channel-first LayerNorm on [B, C, 1, S] (avoids 3D transposes)."""

    def __init__(self, c: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, c, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        xc = x - mean
        var = (xc * xc).mean(dim=1, keepdim=True)
        return xc * torch.rsqrt(var + self.eps) * self.weight + self.bias


class SigLIPBlockANE(nn.Module):
    """ANE-native 4D [1, C, 1, S] ViT block using fused QKV Conv2d(1x1) + 4D attention."""

    def __init__(self, hidden: int, ffn: int, n_heads: int, eps: float):
        super().__init__()
        self.hidden = hidden
        self.nh = n_heads
        self.hd = hidden // n_heads
        self.scale = 1.0 / math.sqrt(self.hd)
        self.ln1 = LayerNormCHW(hidden, eps)
        self.qkv = nn.Conv2d(hidden, hidden * 3, 1)
        self.o = nn.Conv2d(hidden, hidden, 1)
        self.ln2 = LayerNormCHW(hidden, eps)
        self.fc1 = nn.Conv2d(hidden, ffn, 1)
        self.fc2 = nn.Conv2d(ffn, hidden, 1)

    def load_from_gguf(self, gguf: GGUFReader, prefix: str) -> None:
        c = self.hidden
        self.ln1.weight.data.copy_(gguf.load_tensor(prefix + "ln1.weight").view(1, c, 1, 1))
        self.ln1.bias.data.copy_(gguf.load_tensor(prefix + "ln1.bias").view(1, c, 1, 1))
        if gguf.has_tensor(prefix + "attn_qkv.weight"):
            self.qkv.weight.data.copy_(gguf.load_tensor(prefix + "attn_qkv.weight").view(c * 3, c, 1, 1))
            self.qkv.bias.data.copy_(gguf.load_tensor(prefix + "attn_qkv.bias"))
        else:
            wq = gguf.load_tensor(prefix + "attn_q.weight")
            wk = gguf.load_tensor(prefix + "attn_k.weight")
            wv = gguf.load_tensor(prefix + "attn_v.weight")
            bq = gguf.load_tensor(prefix + "attn_q.bias")
            bk = gguf.load_tensor(prefix + "attn_k.bias")
            bv = gguf.load_tensor(prefix + "attn_v.bias")
            self.qkv.weight.data.copy_(torch.cat([wq, wk, wv], dim=0).view(c * 3, c, 1, 1))
            self.qkv.bias.data.copy_(torch.cat([bq, bk, bv], dim=0))
        self.o.weight.data.copy_(gguf.load_tensor(prefix + "attn_out.weight").view(c, c, 1, 1))
        self.o.bias.data.copy_(gguf.load_tensor(prefix + "attn_out.bias"))
        self.ln2.weight.data.copy_(gguf.load_tensor(prefix + "ln2.weight").view(1, c, 1, 1))
        self.ln2.bias.data.copy_(gguf.load_tensor(prefix + "ln2.bias").view(1, c, 1, 1))
        # Auto-detect legacy swapped ffn_up/ffn_down (e.g. SmolVLM2 idefics3)
        f_up_w = gguf.load_tensor(prefix + "ffn_up.weight")
        f_up_b = gguf.load_tensor(prefix + "ffn_up.bias")
        f_dn_w = gguf.load_tensor(prefix + "ffn_down.weight")
        f_dn_b = gguf.load_tensor(prefix + "ffn_down.bias")
        if f_up_w.shape[1] != c and f_dn_w.shape[1] == c:
            f_up_w, f_dn_w = f_dn_w, f_up_w
            f_up_b, f_dn_b = f_dn_b, f_up_b
        self.fc1.weight.data.copy_(f_up_w.view(-1, c, 1, 1))
        self.fc1.bias.data.copy_(f_up_b)
        self.fc2.weight.data.copy_(f_dn_w.view(c, -1, 1, 1))
        self.fc2.bias.data.copy_(f_dn_b)

    def forward(self, x: torch.Tensor, cos_rope: torch.Tensor = None, sin_rope: torch.Tensor = None) -> torch.Tensor:
        s = x.shape[3]
        h = self.ln1(x)
        q, k, v = torch.chunk(self.qkv(h), 3, dim=1)
        q = q.view(1, self.nh, self.hd, s)
        k = k.view(1, self.nh, self.hd, s)
        v = v.view(1, self.nh, self.hd, s)
        if cos_rope is not None and sin_rope is not None:
            half = self.hd // 2
            q0, q1 = q[:, :, :half, :], q[:, :, half:, :]
            k0, k1 = k[:, :, :half, :], k[:, :, half:, :]
            q = torch.cat([q0 * cos_rope - q1 * sin_rope, q0 * sin_rope + q1 * cos_rope], dim=2)
            k = torch.cat([k0 * cos_rope - k1 * sin_rope, k0 * sin_rope + k1 * cos_rope], dim=2)
        q = q.transpose(2, 3)  # [1, H, S, D]
        v = v.transpose(2, 3)  # [1, H, S, D]
        attn = F.softmax(torch.matmul(q * self.scale, k), dim=-1)
        out = torch.matmul(attn, v).transpose(2, 3).contiguous().view(1, self.hidden, 1, s)
        x = x + self.o(out)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))
        return x


class MiniCPMV47ViTANE(nn.Module):
    """Exact 448x448 4D-NCHW Apple ANE MiniCPM-V-4.7 SigLIP + Intra-ViT Merger + DownsampleMLP."""

    def __init__(self, gguf: GGUFReader, image_size: int = 0):
        super().__init__()
        self.img_size = image_size if image_size > 0 else int(gguf.kv.get("clip.vision.image_size", 448))
        self.patch_size = int(gguf.kv.get("clip.vision.patch_size", 14))
        self.pos_side = self.img_size // self.patch_size
        self.hidden = int(gguf.kv.get("clip.vision.embedding_length", 1152))
        self.ffn = int(gguf.kv.get("clip.vision.feed_forward_length", 4304))
        self.n_layers = int(gguf.kv.get("clip.vision.block_count", 27))
        self.n_heads = int(gguf.kv.get("clip.vision.attention.head_count", 16))
        self.hd = self.hidden // self.n_heads
        self.scale = 1.0 / math.sqrt(self.hd)
        self.eps = float(gguf.kv.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
        self.out_dim = int(gguf.kv.get("clip.vision.projection_dim", 1024))
        wa_idx = gguf.kv.get("clip.vision.wa_layer_indexes", [6])
        self.insert_lid = int(wa_idx[0]) if wa_idx else 6
        c = self.hidden
        c4 = c * 4

        self.patch_conv = nn.Conv2d(3, c, kernel_size=self.patch_size, stride=self.patch_size)
        self.patch_conv.weight.data.copy_(gguf.load_tensor("v.patch_embd.weight"))
        self.patch_conv.bias.data.copy_(gguf.load_tensor("v.patch_embd.bias"))

        pos_tbl = gguf.load_tensor("v.position_embd.weight")
        side = int(round(math.sqrt(pos_tbl.shape[0])))
        pos_ids = [
            min(side - 1, int(math.floor(side * py / self.pos_side))) * side
            + min(side - 1, int(math.floor(side * px / self.pos_side)))
            for py in range(self.pos_side) for px in range(self.pos_side)
        ]
        self.register_buffer("pos_embd_4d", pos_tbl[pos_ids].transpose(0, 1).unsqueeze(0).unsqueeze(2).contiguous())

        self.blocks = nn.ModuleList()
        for l in range(self.n_layers):
            blk = SigLIPBlockANE(c, self.ffn, self.n_heads, self.eps)
            blk.load_from_gguf(gguf, f"v.blk.{l}.")
            self.blocks.append(blk)

        self.vm_ln1 = LayerNormCHW(c, self.eps)
        self.vm_ln1.weight.data.copy_(gguf.load_tensor("v.vit_merger.ln1.weight").view(1, c, 1, 1))
        self.vm_ln1.bias.data.copy_(gguf.load_tensor("v.vit_merger.ln1.bias").view(1, c, 1, 1))
        self.vm_qkv = nn.Conv2d(c, c * 3, 1)
        self.vm_qkv.weight.data.copy_(torch.cat([
            gguf.load_tensor("v.vit_merger.attn_q.weight"),
            gguf.load_tensor("v.vit_merger.attn_k.weight"),
            gguf.load_tensor("v.vit_merger.attn_v.weight"),
        ], dim=0).view(c * 3, c, 1, 1))
        self.vm_qkv.bias.data.copy_(torch.cat([
            gguf.load_tensor("v.vit_merger.attn_q.bias"),
            gguf.load_tensor("v.vit_merger.attn_k.bias"),
            gguf.load_tensor("v.vit_merger.attn_v.bias"),
        ], dim=0))
        self.vm_o = nn.Conv2d(c, c, 1)
        self.vm_o.weight.data.copy_(gguf.load_tensor("v.vit_merger.attn_out.weight").view(c, c, 1, 1))
        self.vm_o.bias.data.copy_(gguf.load_tensor("v.vit_merger.attn_out.bias"))

        self.vm_ds_ln = LayerNormCHW(c4, self.eps)
        self.vm_ds_ln.weight.data.copy_(gguf.load_tensor("v.vit_merger.ds_ln.weight").view(1, c4, 1, 1))
        self.vm_ds_ln.bias.data.copy_(gguf.load_tensor("v.vit_merger.ds_ln.bias").view(1, c4, 1, 1))

        ds_up_w = gguf.load_tensor("v.vit_merger.ds_ffn_up.weight")
        ds_up_b = gguf.load_tensor("v.vit_merger.ds_ffn_up.bias")
        ds_dn_w = gguf.load_tensor("v.vit_merger.ds_ffn_down.weight")
        ds_dn_b = gguf.load_tensor("v.vit_merger.ds_ffn_down.bias")
        m0 = ds_up_w.shape[0] // 2
        m1 = ds_up_w.shape[0] - m0

        self.vm_ds_up0 = nn.Conv2d(c4, m0, 1)
        self.vm_ds_up1 = nn.Conv2d(c4, m1, 1)
        self.vm_ds_dn0 = nn.Conv2d(m0, c, 1)
        self.vm_ds_dn1 = nn.Conv2d(m1, c, 1, bias=False)
        self.vm_ds_up0.weight.data.copy_(ds_up_w[:m0].view(m0, c4, 1, 1))
        self.vm_ds_up0.bias.data.copy_(ds_up_b[:m0])
        self.vm_ds_up1.weight.data.copy_(ds_up_w[m0:].view(m1, c4, 1, 1))
        self.vm_ds_up1.bias.data.copy_(ds_up_b[m0:])
        self.vm_ds_dn0.weight.data.copy_(ds_dn_w[:, :m0].view(c, m0, 1, 1))
        self.vm_ds_dn0.bias.data.copy_(ds_dn_b)
        self.vm_ds_dn1.weight.data.copy_(ds_dn_w[:, m0:].view(c, m1, 1, 1))

        self.post_ln = LayerNormCHW(c, self.eps)
        self.post_ln.weight.data.copy_(gguf.load_tensor("v.post_ln.weight").view(1, c, 1, 1))
        self.post_ln.bias.data.copy_(gguf.load_tensor("v.post_ln.bias").view(1, c, 1, 1))

        self.mm_norm = LayerNormCHW(c4, self.eps)
        self.mm_norm.weight.data.copy_(gguf.load_tensor("mm.input_norm.weight").view(1, c4, 1, 1))
        self.mm_norm.bias.data.copy_(gguf.load_tensor("mm.input_norm.bias").view(1, c4, 1, 1))
        mm_up_w = gguf.load_tensor("mm.up.weight")
        up_o = mm_up_w.shape[0]
        self.mm_up = nn.Conv2d(c4, up_o, 1)
        self.mm_up.weight.data.copy_(mm_up_w.view(up_o, c4, 1, 1))
        self.mm_up.bias.data.copy_(gguf.load_tensor("mm.up.bias"))
        self.mm_down = nn.Conv2d(up_o, self.out_dim, 1)
        self.mm_down.weight.data.copy_(gguf.load_tensor("mm.down.weight").view(self.out_dim, up_o, 1, 1))
        self.mm_down.bias.data.copy_(gguf.load_tensor("mm.down.bias"))

    def forward(self, chw_rgb: torch.Tensor) -> torch.Tensor:
        c = self.hidden
        hs = self.pos_side // 2
        n_win = hs * hs
        n_pos = self.pos_side * self.pos_side

        x = self.patch_conv(chw_rgb).view(1, c, 1, n_pos) + self.pos_embd_4d
        for l in range(self.insert_lid + 1):
            x = self.blocks[l](x)

        h = self.vm_ln1(x).view(c, hs, 2, hs, 2).permute(1, 3, 0, 2, 4).contiguous().view(n_win, c, 1, 4)
        q, k, v = torch.chunk(self.vm_qkv(h), 3, dim=1)
        q = q.view(n_win, self.n_heads, self.hd, 4).transpose(2, 3)
        k = k.view(n_win, self.n_heads, self.hd, 4)
        v = v.view(n_win, self.n_heads, self.hd, 4).transpose(2, 3)
        attn = F.softmax(torch.matmul(q * self.scale, k), dim=-1)
        wout = torch.matmul(attn, v).transpose(2, 3).contiguous().view(n_win, c, 1, 4)
        wout = self.vm_o(wout).view(hs, hs, c, 2, 2).permute(2, 0, 3, 1, 4).contiguous().view(1, c, 1, n_pos)
        x = x + wout

        xw = x.view(c, hs, 2, hs, 2)
        mean_res = xw.mean(dim=(2, 4)).view(1, c, 1, n_win)
        cat = xw.permute(2, 4, 0, 1, 3).contiguous().view(1, c * 4, 1, n_win)
        cat = self.vm_ds_ln(cat)
        x = (mean_res
             + self.vm_ds_dn0(F.gelu(self.vm_ds_up0(cat), approximate="tanh"))
             + self.vm_ds_dn1(F.gelu(self.vm_ds_up1(cat), approximate="tanh")))

        for l in range(self.insert_lid + 1, self.n_layers):
            x = self.blocks[l](x)

        x = self.post_ln(x)
        os_ = hs // 2
        x2 = x.view(c, os_, 2, os_, 2).permute(2, 4, 0, 1, 3).contiguous().view(1, c * 4, 1, os_ * os_)
        out = self.mm_down(F.gelu(self.mm_up(self.mm_norm(x2)), approximate="none"))
        return out.squeeze(2).transpose(1, 2).contiguous()


class SigLIPProjectorViTANE(nn.Module):
    """4D-NCHW Apple ANE exporter for SmolVLM2 (`idefics3`) and LiquidAI LFM2.5-VL (`lfm2`)."""

    def __init__(self, gguf: GGUFReader, proj_type: str, image_size: int = 0):
        super().__init__()
        self.proj_type = proj_type
        default_sz = 512 if proj_type in ("idefics3", "lfm2") else int(gguf.kv.get("clip.vision.image_size", 512))
        self.img_size = image_size if image_size > 0 else default_sz
        self.patch_size = int(gguf.kv.get("clip.vision.patch_size", 16))
        self.pos_side = self.img_size // self.patch_size
        self.hidden = int(gguf.kv.get("clip.vision.embedding_length", 768))
        self.ffn = int(gguf.kv.get("clip.vision.feed_forward_length", 3072))
        self.n_layers = int(gguf.kv.get("clip.vision.block_count", 12))
        self.n_heads = int(gguf.kv.get("clip.vision.attention.head_count", 12))
        self.eps = float(gguf.kv.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
        self.merge = int(gguf.kv.get("clip.vision.projector.scale_factor", 4 if proj_type == "idefics3" else 2))
        self.out_dim = int(gguf.kv.get("clip.vision.projection_dim", 960))
        c = self.hidden

        self.patch_conv = nn.Conv2d(3, c, kernel_size=self.patch_size, stride=self.patch_size)
        self.patch_conv.weight.data.copy_(gguf.load_tensor("v.patch_embd.weight"))
        self.patch_conv.bias.data.copy_(gguf.load_tensor("v.patch_embd.bias"))

        pos_tbl = gguf.load_tensor("v.position_embd.weight")  # [src_side^2, C]
        src_side = int(round(math.sqrt(pos_tbl.shape[0])))
        pos_grid = pos_tbl.view(src_side, src_side, c).permute(2, 0, 1).unsqueeze(0)  # [1, C, S0, S0]
        if src_side != self.pos_side:
            pos_grid = F.interpolate(pos_grid, size=(self.pos_side, self.pos_side), mode="bilinear", align_corners=False)
        self.register_buffer("pos_embd_4d", pos_grid.reshape(1, c, 1, self.pos_side * self.pos_side).contiguous())

        self.blocks = nn.ModuleList()
        for l in range(self.n_layers):
            blk = SigLIPBlockANE(c, self.ffn, self.n_heads, self.eps)
            blk.load_from_gguf(gguf, f"v.blk.{l}.")
            self.blocks.append(blk)

        self.post_ln = LayerNormCHW(c, self.eps)
        self.post_ln.weight.data.copy_(gguf.load_tensor("v.post_ln.weight").view(1, c, 1, 1))
        self.post_ln.bias.data.copy_(gguf.load_tensor("v.post_ln.bias").view(1, c, 1, 1))

        merged_c = c * self.merge * self.merge
        self.mm_fc = None
        self.mm_norm = None
        self.mm_1 = None
        self.mm_2 = None
        if proj_type == "idefics3":
            self.mm_fc = nn.Conv2d(merged_c, self.out_dim, 1, bias=False)
            self.mm_fc.weight.data.copy_(gguf.load_tensor("mm.model.fc.weight").view(self.out_dim, merged_c, 1, 1))
        else:
            if gguf.has_tensor("mm.input_norm.weight"):
                self.mm_norm = LayerNormCHW(merged_c, 1e-5)
                self.mm_norm.weight.data.copy_(gguf.load_tensor("mm.input_norm.weight").view(1, merged_c, 1, 1))
                if gguf.has_tensor("mm.input_norm.bias"):
                    self.mm_norm.bias.data.copy_(gguf.load_tensor("mm.input_norm.bias").view(1, merged_c, 1, 1))
            w1 = gguf.load_tensor("mm.1.weight")
            mid_c = w1.shape[0]
            self.mm_1 = nn.Conv2d(merged_c, mid_c, 1)
            self.mm_1.weight.data.copy_(w1.view(mid_c, merged_c, 1, 1))
            self.mm_1.bias.data.copy_(gguf.load_tensor("mm.1.bias"))
            self.mm_2 = nn.Conv2d(mid_c, self.out_dim, 1)
            self.mm_2.weight.data.copy_(gguf.load_tensor("mm.2.weight").view(self.out_dim, mid_c, 1, 1))
            self.mm_2.bias.data.copy_(gguf.load_tensor("mm.2.bias"))

    def forward(self, chw_rgb: torch.Tensor) -> torch.Tensor:
        c = self.hidden
        m = self.merge
        gs = self.pos_side // m
        n_pos = self.pos_side * self.pos_side

        x = self.patch_conv(chw_rgb).view(1, c, 1, n_pos) + self.pos_embd_4d
        for blk in self.blocks:
            x = blk(x)
        x = self.post_ln(x)

        # Rank-5 patch_merge_permute_rowmajor -> [1, C*m*m, 1, gs*gs]
        merged = x.view(c, gs, m, gs, m).permute(2, 4, 0, 1, 3).contiguous().view(1, c * m * m, 1, gs * gs)
        if self.mm_fc is not None:
            out = self.mm_fc(merged)
        else:
            if self.mm_norm is not None:
                merged = self.mm_norm(merged)
            out = self.mm_2(F.gelu(self.mm_1(merged), approximate="tanh"))
        return out.squeeze(2).transpose(1, 2).contiguous()


class Qwen3VLViTANE(nn.Module):
    """
    4D-NCHW Apple ANE exporter for Qwen3-VL (24-layer 2D-RoPE ViT + 3 DeepStack mergers).
    Returns packed `[1, n_out, (1 + n_deepstack) * hidden_dim]` = `[main | ds0 | ds1 | ds2]`.
    """

    def __init__(self, gguf: GGUFReader, image_size: int = 448):
        super().__init__()
        self.img_size = image_size if image_size > 0 else 448
        self.patch_size = int(gguf.kv.get("clip.vision.patch_size", 16))
        self.merge = int(gguf.kv.get("clip.vision.spatial_merge_size", 2))
        self.pos_side = self.img_size // self.patch_size  # 28
        self.out_side = self.pos_side // self.merge       # 14
        self.hidden = int(gguf.kv.get("clip.vision.embedding_length", 1024))
        self.ffn = int(gguf.kv.get("clip.vision.feed_forward_length", 4096))
        self.n_layers = int(gguf.kv.get("clip.vision.block_count", 24))
        self.n_heads = int(gguf.kv.get("clip.vision.attention.head_count", 16))
        self.hd = self.hidden // self.n_heads
        self.eps = float(gguf.kv.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
        self.out_dim = int(gguf.kv.get("clip.vision.projection_dim", 2048))
        c = self.hidden
        c4 = c * self.merge * self.merge

        # Pre-sum temporal patch conv pair (w0 + w1) for still images
        w0 = gguf.load_tensor("v.patch_embd.weight")
        if gguf.has_tensor("v.patch_embd.weight.1"):
            w0 = w0 + gguf.load_tensor("v.patch_embd.weight.1")
        self.patch_conv = nn.Conv2d(3, c, kernel_size=self.patch_size, stride=self.patch_size)
        self.patch_conv.weight.data.copy_(w0)
        self.patch_conv.bias.data.copy_(gguf.load_tensor("v.patch_embd.bias"))

        # Bilinear align_corners=True resized pos_embd, pre-reordered into 2x2 window-major (ty, tx, dy, dx)
        pos_tbl = gguf.load_tensor("v.position_embd.weight")
        src_side = int(round(math.sqrt(pos_tbl.shape[0])))
        pos_grid = pos_tbl.view(src_side, src_side, c).permute(2, 0, 1).unsqueeze(0)
        pos_rs = F.interpolate(pos_grid, size=(self.pos_side, self.pos_side), mode="bilinear", align_corners=True)
        pos_win = (pos_rs.view(c, self.out_side, self.merge, self.out_side, self.merge)
                   .permute(0, 1, 3, 2, 4).contiguous().view(1, c, 1, self.pos_side * self.pos_side))
        self.register_buffer("pos_embd_4d", pos_win)

        # Precompute 2D Vision RoPE cos/sin [1, 1, hd/2, n_pos] for 2x2 window-major positions
        half = self.hd // 2
        quarter = self.hd // 4
        inv_freq = 10000.0 ** (-2.0 * torch.arange(quarter, dtype=torch.float32) / float(half))
        ys, xs = [], []
        for ty in range(self.out_side):
            for tx in range(self.out_side):
                for dy in range(self.merge):
                    for dx in range(self.merge):
                        ys.append(float(ty * self.merge + dy))
                        xs.append(float(tx * self.merge + dx))
        py = torch.tensor(ys, dtype=torch.float32).unsqueeze(0)  # [1, S]
        px = torch.tensor(xs, dtype=torch.float32).unsqueeze(0)
        angles = torch.cat([inv_freq.unsqueeze(1) * py, inv_freq.unsqueeze(1) * px], dim=0)  # [hd/2, S]
        self.register_buffer("cos_rope", torch.cos(angles).view(1, 1, half, -1).contiguous())
        self.register_buffer("sin_rope", torch.sin(angles).view(1, 1, half, -1).contiguous())

        self.blocks = nn.ModuleList()
        self.ds_layer_ids: List[int] = []
        self.ds_norms = nn.ModuleList()
        self.ds_fc1s = nn.ModuleList()
        self.ds_fc2s = nn.ModuleList()
        for l in range(self.n_layers):
            blk = SigLIPBlockANE(c, self.ffn, self.n_heads, self.eps)
            blk.load_from_gguf(gguf, f"v.blk.{l}.")
            self.blocks.append(blk)
            dsp = f"v.deepstack.{l}."
            if gguf.has_tensor(dsp + "norm.weight"):
                self.ds_layer_ids.append(l)
                dn = LayerNormCHW(c4, self.eps)
                dn.weight.data.copy_(gguf.load_tensor(dsp + "norm.weight").view(1, c4, 1, 1))
                dn.bias.data.copy_(gguf.load_tensor(dsp + "norm.bias").view(1, c4, 1, 1))
                w1 = gguf.load_tensor(dsp + "fc1.weight")
                fc1 = nn.Conv2d(c4, w1.shape[0], 1)
                fc1.weight.data.copy_(w1.view(w1.shape[0], c4, 1, 1))
                fc1.bias.data.copy_(gguf.load_tensor(dsp + "fc1.bias"))
                w2 = gguf.load_tensor(dsp + "fc2.weight")
                fc2 = nn.Conv2d(w1.shape[0], self.out_dim, 1)
                fc2.weight.data.copy_(w2.view(self.out_dim, w1.shape[0], 1, 1))
                fc2.bias.data.copy_(gguf.load_tensor(dsp + "fc2.bias"))
                self.ds_norms.append(dn)
                self.ds_fc1s.append(fc1)
                self.ds_fc2s.append(fc2)

        self.post_ln = LayerNormCHW(c, self.eps)
        self.post_ln.weight.data.copy_(gguf.load_tensor("v.post_ln.weight").view(1, c, 1, 1))
        self.post_ln.bias.data.copy_(gguf.load_tensor("v.post_ln.bias").view(1, c, 1, 1))
        w0m = gguf.load_tensor("mm.0.weight")
        self.mm_0 = nn.Conv2d(c4, w0m.shape[0], 1)
        self.mm_0.weight.data.copy_(w0m.view(w0m.shape[0], c4, 1, 1))
        self.mm_0.bias.data.copy_(gguf.load_tensor("mm.0.bias"))
        self.mm_2 = nn.Conv2d(w0m.shape[0], self.out_dim, 1)
        self.mm_2.weight.data.copy_(gguf.load_tensor("mm.2.weight").view(self.out_dim, w0m.shape[0], 1, 1))
        self.mm_2.bias.data.copy_(gguf.load_tensor("mm.2.bias"))

    def forward(self, chw_rgb: torch.Tensor) -> torch.Tensor:
        c = self.hidden
        m = self.merge
        os_ = self.out_side
        n_out = os_ * os_
        n_pos = self.pos_side * self.pos_side

        x = self.patch_conv(chw_rgb)  # [1, C, 28, 28]
        x = x.view(c, os_, m, os_, m).permute(0, 1, 3, 2, 4).contiguous().view(1, c, 1, n_pos) + self.pos_embd_4d

        ds_outs = []
        ds_cursor = 0
        for l, blk in enumerate(self.blocks):
            x = blk(x, self.cos_rope, self.sin_rope)
            if ds_cursor < len(self.ds_layer_ids) and l == self.ds_layer_ids[ds_cursor]:
                grouped = x.view(c, n_out, m * m).permute(2, 0, 1).contiguous().view(1, c * m * m, 1, n_out)
                h = self.ds_norms[ds_cursor](grouped)
                h = self.ds_fc2s[ds_cursor](F.gelu(self.ds_fc1s[ds_cursor](h), approximate="tanh"))
                ds_outs.append(h)
                ds_cursor += 1

        x = self.post_ln(x)
        grouped = x.view(c, n_out, m * m).permute(2, 0, 1).contiguous().view(1, c * m * m, 1, n_out)
        main_out = self.mm_2(F.gelu(self.mm_0(grouped), approximate="tanh"))  # [1, 2048, 1, 196]
        packed = torch.cat([main_out] + ds_outs, dim=1) if ds_outs else main_out  # [1, 8192, 1, 196]
        return packed.squeeze(2).transpose(1, 2).contiguous()  # [1, 196, 8192]


def build_ane_model(gguf: GGUFReader, image_size: int = 0) -> Tuple[nn.Module, str]:
    proj = str(gguf.kv.get("clip.projector_type", ""))
    if proj in ("minicpmv4_7", "minicpmv4_6", "minicpm_ocr_1_0"):
        return MiniCPMV47ViTANE(gguf, image_size), proj
    if proj in ("idefics3", "lfm2"):
        return SigLIPProjectorViTANE(gguf, proj, image_size), proj
    if proj == "qwen3vl_merger":
        return Qwen3VLViTANE(gguf, image_size if image_size > 0 else 448), proj
    raise ValueError(f"Unsupported clip.projector_type for CoreML ANE export: {proj!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmproj", required=True, help="Path to external mmproj GGUF (MiniCPM-V-4.7 / SmolVLM2 / LFM2.5-VL / Qwen3-VL)")
    ap.add_argument("--out", required=True, help="Output .mlpackage path")
    ap.add_argument("--image-size", type=int, default=0, help="Override fixed square tile size (0 = architecture default)")
    ap.add_argument("--quant", choices=["auto", "lut8", "fp16", "int8_blk32", "lut6"], default="auto",
                    help="Weight compression (auto: fp16 for <120M ViTs, lut8 for large 400M-550M ViTs)")
    ap.add_argument("--compile", action="store_true", help="Run xcrun coremlcompiler to emit .mlmodelc")
    args = ap.parse_args()

    import coremltools as ct
    import coremltools.optimize.coreml as cto

    t0 = time.time()
    print(f"[1/4] Loading GGUF vision weights from {args.mmproj} ...")
    gguf = GGUFReader(args.mmproj)
    model, proj = build_ane_model(gguf, args.image_size)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    quant = args.quant
    if quant == "auto":
        quant = "fp16" if n_params < 150_000_000 else "lut8"

    torch.manual_seed(42)
    sample = torch.randn(1, 3, model.img_size, model.img_size, dtype=torch.float32) * 0.5
    with torch.no_grad():
        ref_out = model(sample).numpy()
    print(f"      Detected projector={proj} ({n_params/1e6:.1f}M params, {model.img_size}x{model.img_size}, quant={quant}) "
          f"in {time.time() - t0:.1f}s | out={ref_out.shape} max_abs={np.abs(ref_out).max():.3f}")

    target = ct.target.iOS18 if quant == "int8_blk32" else ct.target.iOS16
    print(f"[2/4] Tracing & converting to CoreML MLProgram (target={target}, 4D NCHW ANE FP16 compute) ...")
    with torch.no_grad():
        if hasattr(torch.jit, "trace"):
            exported = torch.jit.trace(model, sample)
        else:
            exported = torch.export.export(model, (sample,)).run_decompositions({})

    mlmodel = ct.convert(
        exported,
        inputs=[ct.TensorType(name="chw_rgb", shape=sample.shape, dtype=np.float16)],
        outputs=[ct.TensorType(name="visual_embeds", dtype=np.float16)],
        minimum_deployment_target=target,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )

    if quant == "lut8":
        print("[3/4] Applying iOS 16+ ANE 8-bit k-means LUT weight palettization (cos>0.998) ...")
        op_cfg = cto.OpPalettizerConfig(mode="kmeans", nbits=8, weight_threshold=2048)
        mlmodel = cto.palettize_weights(mlmodel, config=cto.OptimizationConfig(global_config=op_cfg))
    elif quant == "lut6":
        print("[3/4] Applying iOS 16+ ANE 6-bit k-means LUT weight palettization ...")
        op_cfg = cto.OpPalettizerConfig(mode="kmeans", nbits=6, weight_threshold=2048)
        mlmodel = cto.palettize_weights(mlmodel, config=cto.OptimizationConfig(global_config=op_cfg))
    elif quant == "int8_blk32":
        print("[3/4] Applying iOS 18+ ANE per-block (bs=32) INT8 weight compression ...")
        op_cfg = cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_block", block_size=32, weight_threshold=2048
        )
        mlmodel = cto.linear_quantize_weights(mlmodel, config=cto.OptimizationConfig(global_config=op_cfg))
    else:
        print("[3/4] Keeping native FP16 ANE weights (small ViT <150M params) ...")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    mlmodel.save(args.out)
    print(f"      Saved {args.out}")

    inp = {"chw_rgb": sample.numpy().astype(np.float16)}
    t1 = time.time()
    _ = mlmodel.predict(inp)
    t2 = time.time()
    pred2 = mlmodel.predict(inp)["visual_embeds"].astype(np.float32)
    t3 = time.time()

    a, b = ref_out.ravel(), pred2.ravel()
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    max_diff = float(np.max(np.abs(a - b)))
    print(f"[4/4] Host CoreML 16-Core ANE Verification: cos={cos:.6f} | max_diff={max_diff:.4f} | "
          f"cold={(t2-t1)*1000:.1f} ms | warm={(t3-t2)*1000:.1f} ms")

    if args.compile:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        cmd = ["xcrun", "coremlcompiler", "compile", args.out, out_dir]
        print(f"      Compiling .mlmodelc via: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        mlmodelc = os.path.splitext(args.out)[0] + ".mlmodelc"
        print(f"      Compiled bundle ready: {mlmodelc}")


if __name__ == "__main__":
    main()
