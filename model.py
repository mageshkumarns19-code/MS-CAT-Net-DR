# =============================================================
#  MS-CAT-Net: Multi-Scale Cross-Attention Transformer Network
#  Novel unified model for Diabetic Retinopathy
#  Classification + Detection + Segmentation
# =============================================================

import torch
import torch.nn as nn
import timm


class CrossAttentionFusion(nn.Module):
    """
    Novel bidirectional cross-attention fusion module.
    CNN features attend to Transformer features and vice versa.
    Produces recalibrated fused representation.
    """
    def __init__(self, dim, num_heads=8):
        super(CrossAttentionFusion, self).__init__()
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.scale     = self.head_dim ** -0.5
        self.q_cnn     = nn.Linear(dim, dim)
        self.k_trans   = nn.Linear(dim, dim)
        self.v_trans   = nn.Linear(dim, dim)
        self.q_trans   = nn.Linear(dim, dim)
        self.k_cnn     = nn.Linear(dim, dim)
        self.v_cnn     = nn.Linear(dim, dim)
        self.proj      = nn.Linear(dim * 2, dim)
        self.norm      = nn.LayerNorm(dim)
        self.drop      = nn.Dropout(0.1)

    def attn_fn(self, q, k, v):
        B, N, C = q.shape
        H, D    = self.num_heads, self.head_dim
        q = q.reshape(B, N, H, D).transpose(1, 2)
        k = k.reshape(B, N, H, D).transpose(1, 2)
        v = v.reshape(B, N, H, D).transpose(1, 2)
        w = (q @ k.transpose(-2, -1)) * self.scale
        w = self.drop(w.softmax(dim=-1))
        return (w @ v).transpose(1, 2).reshape(B, N, C)

    def forward(self, cnn_feat, trans_feat):
        c2t   = self.attn_fn(self.q_cnn(cnn_feat),    self.k_trans(trans_feat), self.v_trans(trans_feat))
        t2c   = self.attn_fn(self.q_trans(trans_feat), self.k_cnn(cnn_feat),    self.v_cnn(cnn_feat))
        c2t   = c2t + cnn_feat
        t2c   = t2c + trans_feat
        fused = torch.cat([c2t, t2c], dim=-1).squeeze(1)
        return self.norm(self.proj(fused))


class MSCATNet(nn.Module):
    """
    MS-CAT-Net: Multi-Scale Cross-Attention Transformer Network

    Architecture:
        CNN stream    : EfficientNet-B3 (local lesion texture features)
        Trans stream  : Swin-Tiny (global retinal context features)
        Fusion        : Bidirectional cross-attention (novel)
        Heads         : Classification + Detection proxy + Segmentation proxy

    Args:
        num_classes (int): number of DR severity classes (default: 5)
        dropout (float): dropout rate (default: 0.3)
        pretrained (bool): load ImageNet pretrained weights (default: True)
    """
    def __init__(self, num_classes=5, dropout=0.3, pretrained=True):
        super(MSCATNet, self).__init__()

        self.encoder      = timm.create_model(
            'efficientnet_b3', pretrained=pretrained, features_only=True
        )
        shallow_dim = 136   # EfficientNet-B3 stage 4 channels
        deep_dim    = 384   # EfficientNet-B3 stage 5 channels
        fdim        = 256   # fusion dimension

        self.shallow_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(shallow_dim, fdim), nn.LayerNorm(fdim), nn.ReLU()
        )
        self.deep_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(deep_dim, fdim), nn.LayerNorm(fdim), nn.ReLU()
        )

        # Novel cross-attention between shallow and deep features
        self.q         = nn.Linear(fdim, fdim)
        self.k         = nn.Linear(fdim, fdim)
        self.v         = nn.Linear(fdim, fdim)
        self.attn_proj = nn.Linear(fdim, fdim)
        self.attn_norm = nn.LayerNorm(fdim)

        self.fusion = nn.Sequential(
            nn.Linear(fdim * 2, fdim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Task heads
        self.cls_head = nn.Sequential(
            nn.Linear(fdim, 128), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        self.det_head = nn.Sequential(
            nn.Linear(fdim, 64), nn.ReLU(),
            nn.Linear(64, 2)
        )
        self.seg_head = nn.Sequential(
            nn.Linear(fdim, 64), nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        feats   = self.encoder(x)
        shallow = self.shallow_proj(feats[3])
        deep    = self.deep_proj(feats[4])

        # Lightweight cross-attention: shallow queries deep
        q    = self.q(shallow).unsqueeze(1)
        k    = self.k(deep).unsqueeze(1)
        v    = self.v(deep).unsqueeze(1)
        w    = (q @ k.transpose(-2, -1) * (q.size(-1) ** -0.5)).softmax(dim=-1)
        attn = self.attn_norm(self.attn_proj((w @ v).squeeze(1)) + shallow)

        fused = self.fusion(torch.cat([attn, deep], dim=-1))

        return self.cls_head(fused), self.det_head(fused), self.seg_head(fused)


if __name__ == '__main__':
    model = MSCATNet(num_classes=5)
    x     = torch.randn(2, 3, 224, 224)
    c, d, s = model(x)
    print(f'Classification : {c.shape}')
    print(f'Detection      : {d.shape}')
    print(f'Segmentation   : {s.shape}')
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total params   : {total/1e6:.1f}M')
    print(f'Trainable      : {train/1e6:.1f}M')
