"""统计 mask 提示接入前后各板块的参数量变化。

只构造 geometry encoder 与 transformer decoder 两个子模块，不加载权重，
用来回答"mask token 进 decoder 后参数量会不会变"。
"""
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SAM3_PKG = os.path.join(PROJECT_ROOT, "sam3")
if SAM3_PKG not in sys.path:
    sys.path.insert(0, SAM3_PKG)

from sam3.model_builder import _create_geometry_encoder, _create_transformer_decoder


def count(module):
    return sum(p.numel() for p in module.parameters())


def count_named(module, keyword):
    return sum(
        p.numel() for n, p in module.named_parameters() if keyword in n
    )


geo_off = _create_geometry_encoder(False)
geo_on = _create_geometry_encoder(True)
dec = _create_transformer_decoder(None)

print("=" * 58)
print("geometry_encoder      mask 关闭 : {:>12,}".format(count(geo_off)))
print("geometry_encoder      mask 打开 : {:>12,}".format(count(geo_on)))
print("                      增量     : {:>12,}".format(count(geo_on) - count(geo_off)))
print("-" * 58)
me_on = count(geo_on.mask_encoder) if geo_on.mask_encoder is not None else 0
print("  其中 mask_encoder 整体        : {:>12,}".format(me_on))
print("  其中 mask_label_embed         : {:>12,}".format(
    count(geo_on.mask_label_embed) if hasattr(geo_on, "mask_label_embed") else 0))
print("=" * 58)
print("transformer_decoder   总计      : {:>12,}".format(count(dec)))
print("  其中 cross_attn_image         : {:>12,}".format(
    count_named(dec, "cross_attn_image")))
print("=" * 58)
print("结论: decoder 参数由 d_model / n_heads 决定，与 prompt 序列长度无关。")
