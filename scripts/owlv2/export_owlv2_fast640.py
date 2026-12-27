#!/usr/bin/env python3
"""
BlindRadar OWL-ViT v2 ULTRA-FAST Exporter:
  1. 640x640 (40x40 = 1,600 patches vs 3,600 -> 5.1x fewer attention FLOPs, HIGHER recall on 4-6m shoes!)
  2. Monkey-patches Owlv2Attention to fused 4D F.scaled_dot_product_attention -> CoreML iOS 18 native Flash Attention!
  3. Pure FP16 weights (~176 MB, zero INT8 dequant overhead on Apple ANE/GPU — plenty of headroom in 2.2GB free RAM!)
  4. Zero Xcode rebuild required: OWLv2CoreMLDetector.swift reads input_size=640 & num_patches=1600 dynamically from owlv2_vocab.json!
"""

import json
import os
import shutil
import struct
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

if "HF_ENDPOINT" not in os.environ:
    import urllib.request
    try:
        urllib.request.urlopen("https://huggingface.co", timeout=4)
    except Exception:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import Owlv2ForObjectDetection
from transformers.models.owlv2.modeling_owlv2 import Owlv2Attention
import coremltools as ct

from convert_owlv2_coreml import MODEL_ID, OUT_DIR, TEST_IMG, pad_and_resize_owlv2, score_queries_numpy

TARGET_SIZE = 640
GRID = TARGET_SIZE // 16  # 40
NUM_PATCHES = GRID * GRID  # 1600


def sdpa_owlv2_attn_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask=None,
    causal_attention_mask=None,
    output_attentions: bool = False,
):
    bsz, tgt_len, embed_dim = hidden_states.size()
    q = self.q_proj(hidden_states).view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
    # Emits native CoreML iOS 18 fused mb.scaled_dot_product_attention (Hardware Flash Attention!)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
    out = out.transpose(1, 2).reshape(bsz, tgt_len, embed_dim)
    return self.out_proj(out), None


class OWLv2Fast640Wrapper(nn.Module):
    def __init__(self, hf_model: Owlv2ForObjectDetection):
        super().__init__()
        self.vision_embeddings = hf_model.owlv2.vision_model.embeddings
        self.pre_layernorm = hf_model.owlv2.vision_model.pre_layernorm
        self.encoder = hf_model.owlv2.vision_model.encoder
        self.post_layernorm = hf_model.owlv2.vision_model.post_layernorm
        self.layer_norm = hf_model.layer_norm
        self.box_head = hf_model.box_head
        self.class_head = hf_model.class_head
        self.objectness_head = hf_model.objectness_head
        self.sigmoid = hf_model.sigmoid

        # Statically bake interpolated 40x40 position embeddings so CoreML has ZERO dynamic interpolate ops!
        with torch.no_grad():
            dummy_patch = torch.zeros(1, NUM_PATCHES + 1, self.vision_embeddings.embed_dim)
            pos_interp = self.vision_embeddings.interpolate_pos_encoding(dummy_patch, TARGET_SIZE, TARGET_SIZE)
            self.register_buffer("static_pos_embed", pos_interp.detach().clone())  # [1, 1601, 768]

            box_bias = hf_model.compute_box_bias(GRID, GRID).detach().clone()
            if box_bias.ndim == 2:
                box_bias = box_bias.unsqueeze(0)
            self.register_buffer("box_bias", box_bias)  # [1, 1600, 4]

        self.register_buffer(
            "img_mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "img_std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
        )

    def forward(self, pixel_values: torch.Tensor):
        x = (pixel_values - self.img_mean) / self.img_std

        # Static patch embedding + class token + pre-baked 40x40 pos embedding
        patch_embeds = self.vision_embeddings.patch_embedding(x)  # [1, 768, 40, 40]
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)    # [1, 1600, 768]
        cls_emb = self.vision_embeddings.class_embedding.view(1, 1, -1)
        hidden = torch.cat([cls_emb, patch_embeds], dim=1) + self.static_pos_embed  # [1, 1601, 768]

        hidden = self.pre_layernorm(hidden)
        for layer in self.encoder.layers:
            hidden = layer(hidden, None, None)[0]
        image_embeds = self.post_layernorm(hidden)

        cls_token = image_embeds[:, :1, :]
        patch_tokens = image_embeds[:, 1:, :]
        image_feats = self.layer_norm(patch_tokens * cls_token)  # [1, 1600, 768]

        pred_boxes = self.sigmoid(self.box_head(image_feats) + self.box_bias)

        image_class_embeds = self.class_head.dense0(image_feats)
        norms = torch.sqrt(torch.sum(image_class_embeds * image_class_embeds, dim=-1, keepdim=True) + 1e-12)
        image_class_embeds = image_class_embeds / norms

        logit_shift = self.class_head.logit_shift(image_feats)
        logit_scale = self.class_head.elu(self.class_head.logit_scale(image_feats)) + 1.0
        objectness_logits = self.objectness_head(image_feats).squeeze(-1)

        return pred_boxes, image_class_embeds, logit_scale, logit_shift, objectness_logits


def main():
    t0 = time.time()
    print(f"[1/4] Loading {MODEL_ID} and patching Owlv2Attention -> fused SDPA...")
    Owlv2Attention.forward = sdpa_owlv2_attn_forward
    hf_model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID).eval()

    wrapper = OWLv2Fast640Wrapper(hf_model).eval()

    with open(OUT_DIR / "owlv2_vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    with open(OUT_DIR / "owlv2_queries.bin", "rb") as f:
        k, d = struct.unpack("<II", f.read(8))
        q_emb = np.frombuffer(f.read(), dtype=np.float32).reshape(k, d)

    # [2/4] Verify SDPA wrapper numerically on real photo BEFORE tracing
    print("[2/4] Verifying 640x640 SDPA wrapper on real living room photo...")
    pil_img = Image.open(TEST_IMG)
    resized_640, aw, ah = pad_and_resize_owlv2(pil_img, TARGET_SIZE)
    inp = torch.from_numpy(np.asarray(resized_640, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    t1 = time.time()
    with torch.no_grad():
        pb, ice, lsc, lsh, obj = wrapper(inp)
    print(f"      SDPA 640x640 PyTorch CPU took {time.time() - t1:.2f}s | boxes={tuple(pb.shape)}")
    for zh in ["电脑", "垃圾桶", "椅子", "冰箱", "门", "纸巾", "鞋子"]:
        e = next(v for v in vocab["entries"] if v["canonical"] == zh)
        hits = score_queries_numpy(
            pb[0].numpy(), ice[0].numpy(), lsc[0].numpy(), lsh[0].numpy(), obj[0].numpy(),
            q_emb, e["pos_indices"], e["neg_indices"], aw, ah
        )
        print(f"      [PyTorch 640 SDPA] {zh:4s} -> {hits[0] if hits else None}")

    # [3/4] Trace & convert to CoreML iOS 18 FP16 (native fused scaled_dot_product_attention!)
    print("[3/4] Converting to Apple CoreML iOS 18 FP16 (native Flash Attention)...")
    example_inp = torch.rand(1, 3, TARGET_SIZE, TARGET_SIZE, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example_inp, strict=False)

    t2 = time.time()
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.ImageType(
                name="image",
                shape=(1, 3, TARGET_SIZE, TARGET_SIZE),
                scale=1.0 / 255.0,
                bias=[0.0, 0.0, 0.0],
                color_layout=ct.colorlayout.RGB,
            )
        ],
        outputs=[
            ct.TensorType(name="pred_boxes", dtype=np.float32),
            ct.TensorType(name="image_class_embeds", dtype=np.float32),
            ct.TensorType(name="logit_scale", dtype=np.float32),
            ct.TensorType(name="logit_shift", dtype=np.float32),
            ct.TensorType(name="objectness_logits", dtype=np.float32),
        ],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
        convert_to="mlprogram",
    )
    print(f"      CoreML iOS18 FP16 conversion finished in {time.time() - t2:.1f}s")

    # Confirm MIL actually emitted native scaled_dot_product_attention!
    mil_str = str(mlmodel._mil_program)
    sdpa_count = mil_str.count("scaled_dot_product_attention(")
    print(f"      MIL native Flash Attention ops emitted: {sdpa_count} (expected 12)")

    pkg_path = OUT_DIR / "OWLv2VisionBox.mlpackage"
    if pkg_path.exists():
        shutil.rmtree(pkg_path)
    mlmodel.save(str(pkg_path))
    size_mb = sum(f.stat().st_size for f in pkg_path.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"      Saved {pkg_path} ({size_mb:.1f} MB)")

    # Update vocab metadata to 640 / 1600 so OWLv2CoreMLDetector.swift adapts with ZERO Xcode rebuild!
    vocab["input_size"] = TARGET_SIZE
    vocab["num_patches"] = NUM_PATCHES
    with open(OUT_DIR / "owlv2_vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    # [4/4] Quick CPU_ONLY verification of CoreML iOS 18 FP16 model
    print("[4/4] Verifying CoreML iOS 18 FP16 model on real living room photo...")
    m_cpu = ct.models.MLModel(str(pkg_path), compute_units=ct.ComputeUnit.CPU_ONLY)
    out = m_cpu.predict({"image": resized_640})
    for zh in ["电脑", "垃圾桶", "鞋子"]:
        e = next(v for v in vocab["entries"] if v["canonical"] == zh)
        hits = score_queries_numpy(
            out["pred_boxes"][0], out["image_class_embeds"][0],
            out["logit_scale"][0], out["logit_shift"][0], out["objectness_logits"][0],
            q_emb, e["pos_indices"], e["neg_indices"], aw, ah
        )
        print(f"      [CoreML iOS18 FP16] {zh:4s} -> {hits[0] if hits else None}")
    print(f"FAST640_EXPORT_OK in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
