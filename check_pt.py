import torch
from collections import defaultdict

path = r'D:\Desktop\SAM3-I\checkpoints\checkpoint.pt'

# 这份 checkpoint 含 scaler/adapter_config 等对象，必须 weights_only=False（只加载可信文件）
ckpt = torch.load(path, map_location='cpu', weights_only=False)

print(type(ckpt))
if isinstance(ckpt, dict):
    print("Keys:", list(ckpt.keys()))

# 1) 顶层各 key 的类型
print("\n===== 顶层结构 =====")
for k, v in ckpt.items():
    extra = f"len={len(v)}" if hasattr(v, '__len__') and not isinstance(v, str) else repr(v)[:60]
    print(f"{k:24s} {type(v).__name__:10s} {extra}")

# 2) 钻到 model 里看每个 Tensor
sd = ckpt['model']
print(f"\n===== model: 共 {len(sd)} 项 =====")
for name, t in sd.items():
    if torch.is_tensor(t):
        print(f"参数名: {name:60s} | 形状: {str(tuple(t.shape)):22s} | 类型: {t.dtype}")
    else:
        print(f"[非Tensor] {name}: {type(t).__name__} = {repr(t)[:60]}")

# 3) 按模块前缀汇总参数量
print("\n===== 按模块前缀汇总 =====")
agg = defaultdict(int)
for n, t in sd.items():
    if torch.is_tensor(t):
        agg[n.split('.')[0]] += t.numel()
for k, v in sorted(agg.items(), key=lambda x: -x[1]):
    print(f"{k:30s} {v:,}")
print("total:", sum(agg.values()))

# 4) 其他常用 key 顺带看一眼
print("\n===== 其他信息 =====")
for k in ('epoch', 'loss', 'steps', 'time_elapsed',
          'best_meter_values', 'adapter_config', 'model_has_adapter',
          'strict_freeze', 'frozen_params_count', 'trainable_params_count',
          'inst_stage'):
    if k in ckpt:
        print(f"{k}: {ckpt[k]}")

# optimizer 里也有 Tensor
if 'optimizer' in ckpt:
    opt = ckpt['optimizer']
    print("\n===== optimizer =====")
    print("keys:", list(opt.keys()))
    for g in opt.get('param_groups', [])[:1]:
        print({k: g[k] for k in ('lr', 'weight_decay', 'betas') if k in g})
    for pid, st in list(opt.get('state', {}).items())[:3]:
        print("param_id", pid, {k: (tuple(v.shape) if torch.is_tensor(v) else v)
                                for k, v in st.items()})

# scaler
if 'scaler' in ckpt:
    print("\nscaler:", ckpt['scaler'])
    import torch
print("=== SCRIPT V2 ===")   # 如果没看到这行，就是没跑到新代码
ckpt = torch.load(r'D:\Desktop\SAM3-I\checkpoints\checkpoint.pt',
                  map_location='cpu', weights_only=False)
print("顶层 keys:", list(ckpt.keys()))
print("model 类型:", type(ckpt['model']), "长度:", len(ckpt['model']))
name, t = next(iter(ckpt['model'].items()))
print("第一项:", name, type(t), getattr(t, 'shape', None))