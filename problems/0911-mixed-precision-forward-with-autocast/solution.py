import torch

def forward_bf16(model, x):
    # TODO: run model(x) inside torch.amp.autocast with dtype=bfloat16; return float32 output
    with torch.amp.autocast(device_type="cuda"):
        out = model(x)

    return out.to(dtype=torch.float32)
