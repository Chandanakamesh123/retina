"""RETFound ViT-L + LoRA, multi-label head, focal loss.

Download the RETFound weights from the official release yourself and set
`model.retfound_checkpoint` in configs/default.yaml. Checkpoint key names can
differ between releases: adapt the state-dict handling below if needed.
"""


def focal_loss(logits, targets, gamma=2.0, alpha=0.25):
    import torch
    import torch.nn.functional as F
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = targets * p + (1 - targets) * (1 - p)
    a = targets * alpha + (1 - targets) * (1 - alpha)
    return (a * (1 - pt) ** gamma * bce).mean()


def build_model(num_labels, checkpoint=None, r=8, lora_alpha=16,
                backbone="vit_large_patch16_224"):
    import torch
    import timm
    from peft import LoraConfig, get_peft_model

    model = timm.create_model(backbone, pretrained=False, num_classes=num_labels,
                              global_pool="avg")
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu")
        state = state.get("model", state)
        state = {k: v for k, v in state.items() if not k.startswith("head")}
        print(model.load_state_dict(state, strict=False))
    cfg = LoraConfig(r=r, lora_alpha=lora_alpha, target_modules=["qkv"],
                     lora_dropout=0.05, modules_to_save=["head"])
    return get_peft_model(model, cfg)
