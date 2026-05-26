"""
ADAPT
core modules
released by Guo Lab.
2026.5.25
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.checkpoint import checkpoint
from torch.distributions.normal import Normal

class ADAPT(nn.Module):
    def __init__(self,
                 in_channels=1,
                 enc_channels=32,
                 dec_channels=16,
                 window_size=(8,8,1),
                 use_checkpoint=False,
                 use_rpb=True,
                 use_bidirection=True
                 ):
        super().__init__()
        self.use_checkpoint = use_checkpoint

        self.encoder = ADBEnc(in_channels=in_channels,
                 patch_size=4,
                 enc_channels=enc_channels,
                 window_size=window_size,
                 mlp_ratio=4.,
                 num_blocks_of_layers=(2,2,2,2),
                 num_heads_list=(2,4,8,16),
                 use_checkpoint=use_checkpoint
        )
        self.decoder = PFMDec(enc_channels=enc_channels, 
                               dec_channels=dec_channels,
                               use_checkpoint=use_checkpoint,
                               use_rpb=use_rpb,
                               window_size=window_size,
                               use_bidirection=use_bidirection
                               )

    def forward(self, img_fix, img_mov):
        x_fix = self.encoder(img_fix)
        x_mov = self.encoder(img_mov)

        if self.use_checkpoint and x_fix[0].requires_grad:
            flow = checkpoint(self.decoder, *x_fix, *x_mov, use_reentrant=False)
        else:
            flow = self.decoder(*x_fix, *x_mov)

        return flow


class ADBEnc(nn.Module):
    def __init__(self,
                 in_channels=1,
                 patch_size=4,
                 enc_channels=32,
                 window_size=(8,8,1),
                 mlp_ratio=4.,
                 num_blocks_of_layers=(2,2,4,2),
                 num_heads_list=(4,4,8,8),
                 use_checkpoint=False
                 ):
        super().__init__()

        self.use_checkpoint = use_checkpoint

        s = patch_size
        k = 2*s-1
        p = k//2
        # 20250614 密集连接 封装DFE-Trans
        self.layer0 = Conv_block(in_channels=in_channels, out_channels=enc_channels//4)
        self.down1 = nn.Sequential(nn.AvgPool3d(kernel_size=3, stride=2, padding=1),
                                  nn.Conv3d(in_channels=enc_channels//4, out_channels=enc_channels//2, kernel_size=3, stride=1, padding=1),
                                  nn.InstanceNorm3d(enc_channels//2),
                                  nn.LeakyReLU(0.2)
                                  )
        self.down2 = nn.Sequential(nn.AvgPool3d(kernel_size=3, stride=2, padding=1),
                                  nn.Conv3d(in_channels=enc_channels//2, out_channels=enc_channels, kernel_size=3, stride=1, padding=1),
                                  nn.InstanceNorm3d(enc_channels),
                                  nn.LeakyReLU(0.2)
                                  )
        self.down3 = nn.Sequential(nn.AvgPool3d(kernel_size=3, stride=2, padding=1),
                                  nn.Conv3d(in_channels=enc_channels, out_channels=enc_channels*2, kernel_size=3, stride=1, padding=1),
                                  nn.InstanceNorm3d(enc_channels*2),
                                  nn.LeakyReLU(0.2)
                                  )
        self.down4 = nn.Sequential(nn.AvgPool3d(kernel_size=2, stride=2, padding=0),
                                  nn.Conv3d(in_channels=enc_channels*2, out_channels=enc_channels*4, kernel_size=3, stride=1, padding=1),
                                  nn.InstanceNorm3d(enc_channels*4),
                                  nn.LeakyReLU(0.2)
                                  )
        self.conv1 = nn.Conv3d(in_channels=enc_channels*2, out_channels=enc_channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv3d(in_channels=enc_channels*4, out_channels=enc_channels*2, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv3d(in_channels=enc_channels*8, out_channels=enc_channels*4, kernel_size=3, stride=1, padding=1)
        self.ssh_extractor1 = SSHExt_block(in_channels=enc_channels//4,
                                                              out_channels=enc_channels,
                                                              k=k,
                                                              s=s,
                                                              p=p,
                                                              num_blocks=num_blocks_of_layers[0],
                                                              num_heads=num_heads_list[0],
                                                              window_size=window_size,
                                                              mlp_ratio=mlp_ratio
                                                              )
        self.ssh_extractor2 = SSHExt_block(in_channels=enc_channels//2,
                                                              out_channels=enc_channels*2,
                                                              k=k,
                                                              s=s,
                                                              p=p,
                                                              num_blocks=num_blocks_of_layers[1],
                                                              num_heads=num_heads_list[1],
                                                              window_size=window_size,
                                                              mlp_ratio=mlp_ratio
                                                              )
        self.ssh_extractor3 = SSHExt_block(in_channels=enc_channels,
                                                              out_channels=enc_channels*4,
                                                              k=k,
                                                              s=s,
                                                              p=p,
                                                              num_blocks=num_blocks_of_layers[2],
                                                              num_heads=num_heads_list[2],
                                                              window_size=window_size,
                                                              mlp_ratio=mlp_ratio
                                                              )

    def forward(self, fin):
        # 输入fin=[B,1,H,W,D] 输出f0=[B,8,H,W,D]
        f1 = self.layer0(fin)
        # 输入f0=[B,16,H,W,D] 输出f1=[B,C/2,H/2,W/2,D/2]
        f2 = self.down1(f1)
        # 输入f0=[B,16,H,W,D] 输出f2=[B,C=64,H/4,W/4,D/4]
        f3_1 = self.ssh_extractor1(f1)
        f3_2 = self.down2(f2)
        f3 = self.conv1(torch.cat([f3_1, f3_2], dim=1))
        # 输入f1=[B,32,H/2,W/2,D/2] 输出f3=[B,2C,H/8,W/8,D/8]
        f4_2 = self.ssh_extractor2(f2)
        f4_3 = self.down3(f3)
        f4 = self.conv2(torch.cat([f4_2, f4_3], dim=1))
        # 输入f2=[B,C,H/4,W/4,D/4] 输出f4=[B,4C,H/16,W/16,D/16]
        f5_3 = self.ssh_extractor3(f3)
        f5_4 = self.down4(f4)
        f5 = self.conv3(torch.cat([f5_3, f5_4], dim=1))

        enc_features = [f1, f2, f3, f4, f5]
        return enc_features
    
class SSHExt_block(nn.Sequential):
    def __init__(self,
                 in_channels=8,
                 out_channels=32,
                 k=7,
                 s=4,
                 p=3,
                 num_blocks=2,
                 num_heads=2,
                 window_size=[8,8,2],
                 mlp_ratio=4.):
        
        patchconv = nn.Conv3d(in_channels=in_channels, out_channels=out_channels, kernel_size=k, stride=s, padding=p)
        norm1 = nn.InstanceNorm3d(out_channels)
        conv = nn.Conv3d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
        norm2 = nn.InstanceNorm3d(out_channels)
        leakyrelu = nn.LeakyReLU(0.2)

        transformer = Transformer(dim=out_channels, num_blocks=num_blocks, num_heads=num_heads, window_size=window_size, mlp_ratio=mlp_ratio)

        super(SSHExt_block, self).__init__(patchconv, norm1, conv, norm2, leakyrelu, transformer)


class PFMDec(nn.Module):
    def __init__(self,
                 enc_channels=32,
                 dec_channels=16,
                 num_heads_list=[1,1,2,4,8],
                 use_checkpoint=False,
                 use_rpb=True,
                 window_size=[8,8,1],
                 use_bidirection=True
                 ):
        super().__init__()
         # backdim
        self.backdim1 = Conv_block(in_channels=enc_channels//4*2+dec_channels, out_channels=dec_channels, use_checkpoint=use_checkpoint)
        self.backdim2 = Conv_block(in_channels=enc_channels//2*2+dec_channels*2, out_channels=dec_channels*2, use_checkpoint=use_checkpoint)
        self.backdim3 = Conv_block(in_channels=enc_channels*2+dec_channels*4, out_channels=dec_channels*4, use_checkpoint=use_checkpoint)
        self.backdim4 = Conv_block(in_channels=enc_channels*2*2+dec_channels*8, out_channels=dec_channels*8, use_checkpoint=use_checkpoint)
        self.backdim5 = Conv_block(in_channels=enc_channels*4*2, out_channels=dec_channels*16, use_checkpoint=use_checkpoint)

        self.upfeat1 = PatchExpanding_block(embed_dim=dec_channels*2)
        self.upfeat2 = PatchExpanding_block(embed_dim=dec_channels*4)
        self.upfeat3 = PatchExpanding_block(embed_dim=dec_channels*8)
        self.upfeat4 = PatchExpanding_block(embed_dim=dec_channels*16)

        self.fmixer1 = FMTrans(channel=enc_channels//4, num_heads=num_heads_list[0], use_rpb=use_rpb, window_size=window_size, use_bidirection=use_bidirection)
        self.fmixer2 = FMTrans(channel=enc_channels//2, num_heads=num_heads_list[1], use_rpb=use_rpb, window_size=window_size, use_bidirection=use_bidirection)
        self.fmixer3 = FMTrans(channel=enc_channels, num_heads=num_heads_list[2], use_rpb=use_rpb, window_size=window_size, use_bidirection=use_bidirection)
        self.fmixer4 = FMTrans(channel=enc_channels*2, num_heads=num_heads_list[3], use_rpb=use_rpb, window_size=window_size, use_bidirection=use_bidirection)
        self.fmixer5 = FMTrans(channel=enc_channels*4, num_heads=num_heads_list[4], use_rpb=use_rpb, window_size=window_size, use_bidirection=use_bidirection)

        self.upflow = ResizeTransformer_block(resize_factor=2, mode='trilinear')
        self.stn = SpatialTransformer_block(mode='bilinear')

    def forward(self, *fea):
        # 计算上采样需要的尺寸
        feature_shape = [torch.tensor(fea[i].shape)[2:].tolist() for i in range(len(fea)//2)]
        
        fea_fix_1, fea_fix_2, fea_fix_3, fea_fix_4, fea_fix_5, \
        fea_mov_1, fea_mov_2, fea_mov_3, fea_mov_4, fea_mov_5 = fea

        # Stage 1
        fea_mix_5 = torch.cat([fea_fix_5, fea_mov_5], dim=1)
        fea_mix_5 = self.backdim5(fea_mix_5)

        fea_mix_4 = self.upfeat4(fea_mix_5)
        flow5 = self.fmixer5(fea_fix_5, fea_mov_5, fea_mix_5) 

        # Stage 2
        flow5 = self.upflow(flow5)
        fea_mov_4 = self.stn(fea_mov_4, flow5)
        fea_mix_4 = torch.cat([fea_fix_4, fea_mix_4, fea_mov_4], dim=1)
        fea_mix_4 = self.backdim4(fea_mix_4)

        fea_mix_3 = self.upfeat3(fea_mix_4)
        flow4 = self.fmixer4(fea_fix_4, fea_mov_4, fea_mix_4)
        flow4 = self.stn(flow5, flow4) + flow4

        # Stage 3
        flow4 = self.upflow(flow4)
        fea_mov_3 = self.stn(fea_mov_3, flow4)
        fea_mix_3 = torch.cat([fea_fix_3, fea_mix_3, fea_mov_3], dim=1)
        fea_mix_3 = self.backdim3(fea_mix_3)

        fea_mix_2 = self.upfeat2(fea_mix_3)
        flow3 = self.fmixer3(fea_fix_3, fea_mov_3, fea_mix_3)
        flow3 = self.stn(flow4, flow3) + flow3

        # Stage 4
        flow3 = self.upflow(flow3)
        fea_mov_2 = self.stn(fea_mov_2, flow3)
        fea_mix_2 = torch.cat([fea_fix_2, fea_mix_2, fea_mov_2], dim=1)
        fea_mix_2 = self.backdim2(fea_mix_2)

        fea_mix_1 = self.upfeat1(fea_mix_2)
        flow2 = self.fmixer2(fea_fix_2, fea_mov_2, fea_mix_2)
        flow2 = self.stn(flow3, flow2) + flow2

        # Stage 5
        flow2 = self.upflow(flow2)
        fea_mov_1 = self.stn(fea_mov_1, flow2)
        fea_mix_1 = torch.cat([fea_fix_1, fea_mix_1, fea_mov_1], dim=1)
        fea_mix_1 = self.backdim1(fea_mix_1)

        flow1 = self.fmixer1(fea_fix_1, fea_mov_1, fea_mix_1)
        flow1 = self.stn(flow2, flow1) + flow1

        return flow1
    
class FMTrans(nn.Module):
    def __init__(self, 
                 channel=128, 
                 num_heads=16, 
                 use_rpb=True,
                 use_bidirection=True,
                 window_size=[8,8,1],
                 ):
        super().__init__()

        self.norm1 = nn.LayerNorm(channel)
        
        self.proj1 = nn.Linear(channel, channel)
        self.proj1.weight = nn.Parameter(Normal(0, 1e-5).sample(self.proj1.weight.shape))
        self.proj1.bias = nn.Parameter(torch.zeros(self.proj1.bias.shape))

        self.proj2 = nn.Linear(channel, channel)
        self.proj2.weight = nn.Parameter(Normal(0, 1e-5).sample(self.proj2.weight.shape))
        self.proj2.bias = nn.Parameter(torch.zeros(self.proj2.bias.shape))

        self.conv = nn.Conv3d(in_channels=2*channel, out_channels=num_heads*3, kernel_size=3, stride=1, padding='same')
        self.conv.weight = nn.Parameter(Normal(0, 1e-5).sample(self.conv.weight.shape))
        self.conv.bias = nn.Parameter(torch.zeros(self.conv.bias.shape))

        self.wmca = WindowBasedCrossAttention(channel=channel, num_heads=num_heads, use_rpb=use_rpb, window_size=window_size)
        self.wmca_shift = WindowBasedCrossAttention(channel=channel, num_heads=num_heads, use_rpb=use_rpb, window_size=window_size, if_shift=True)

        self.use_bidirection = use_bidirection
        if use_bidirection:
            self.wmca2 = WindowBasedCrossAttention(channel=channel, num_heads=num_heads, use_rpb=use_rpb, window_size=window_size)
            self.wmca_shift2 = WindowBasedCrossAttention(channel=channel, num_heads=num_heads, use_rpb=use_rpb, window_size=window_size, if_shift=True)
            self.num_heads = num_heads * 2
        else:
            self.num_heads = num_heads
        self.norm = nn.LayerNorm(self.num_heads*3)
        self.mlp = Mlp(in_features=self.num_heads*3,out_features=self.num_heads)


    def forward(self, fea_fix, fea_mov, fea_mix):
        B,C,H,W,D = fea_fix.shape
        L = H*W*D

        Q = self.proj1(self.norm1(fea_fix.flatten(2).permute(0,2,1)))   # [B,L,C]
        K = self.proj1(self.norm1(fea_mov.flatten(2).permute(0,2,1)))

        V = self.conv(fea_mix).flatten(2).permute(0,2,1)    # [B,L,3nh]
        
        # W-MCA
        x = self.wmca(Q, K, V, H, W, D) # [B,L,3nh]
        x = self.wmca_shift(Q, K, x, H, W, D)   # [B,L,3nh]
        x = x.reshape(B, L, -1, 3).permute(0,2,1,3) # [B,nh,L,3]
        
        # bi-directional projection
        if self.use_bidirection:
            x_bi = self.wmca2(Q, K, V, H, W, D) # [B,L,3nh]
            x_bi = self.wmca_shift2(Q, K, x_bi, H, W, D)    # [B,L,3nh]
            x_bi = x_bi.reshape(B, L, -1, 3).permute(0,2,1,3)    # [B,nh,L,3]
            x = torch.cat([x, x_bi], dim=1)     # [B,Nh=2nh,L,3]

        # Component-wise Weighting Summation
        x = x.permute(0,2,1,3).reshape(B,L,-1)  # [B,Nh,L,3]->[B,L,Nh*3]
        w = F.softmax(self.mlp(self.norm(x)), dim=-1)  # [B,L,Nh]
        x = x.reshape(B,L,self.num_heads,3)
        flow = torch.sum(x * w.unsqueeze(-1), dim=2).reshape(B,H,W,D,3).permute(0,4,1,2,3)  # [B,3,H,W,D]

        return flow
    
class WindowBasedCrossAttention(nn.Module):
    def __init__(self,
                 channel=128,
                 num_heads=16,
                 use_rpb=True,
                 window_size=[4,3,2],
                 if_shift=False,
                 ):
        super().__init__()
        self.num_heads = num_heads
        self.window_size = window_size
        self.if_shift = if_shift
        self.head_dim = channel // num_heads
        self.qk_scale = self.head_dim ** -0.5

        # relative position bias
        self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1) * (2 * window_size[2] - 1), num_heads))  # 2*win0-1 * 2*win1-1 * 2*win2-1, nh
        coords_h = torch.arange(window_size[0])
        coords_w = torch.arange(window_size[1])
        coords_d = torch.arange(window_size[2])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w, coords_d], indexing="ij"))  # 3, Wh, Ww, Wt
        coords_flatten = torch.flatten(coords, 1)  # 3, Wh*Ww*Wt
        self.use_rpb = use_rpb
        if use_rpb:
            relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 3, Wh*Ww*Wt, Wh*Ww*Wt
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww*Wt, Wh*Ww*Wt, 3
            relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
            relative_coords[:, :, 1] += self.window_size[1] - 1
            relative_coords[:, :, 2] += self.window_size[2] - 1
            relative_coords[:, :, 0] *= (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1)
            relative_coords[:, :, 1] *= 2 * self.window_size[2] - 1
            relative_position_index = relative_coords.sum(-1)  # Wh*Ww*Wt, Wh*Ww*Wt
            # self.register_buffer("relative_position_index", relative_position_index)
            self.relative_position_index = relative_position_index
        
        if self.if_shift:
            self.shift_size = [win//2 for win in self.window_size]
        
    def windowing(self, token, H, W, D):
        B, L, C = token.shape
        # padding token=[B,L,C]->[B,Hp*Wp*Dp,C]
        pad_H1 = pad_W1 = pad_D1 = 0
        pad_H2 = (self.window_size[0] - H % self.window_size[0]) % self.window_size[0]
        pad_W2 = (self.window_size[1] - W % self.window_size[1]) % self.window_size[1]
        pad_D2 = (self.window_size[2] - D % self.window_size[2]) % self.window_size[2]

        token = F.pad(token.view(B,H,W,D,C), (0, 0, pad_D1, pad_D2, pad_W1, pad_W2, pad_H1, pad_H2))
        _, Hp, Wp, Dp, _ = token.shape
        
        # shifted window
        if self.if_shift:
            token = torch.roll(token, shifts=(-self.shift_size[0], -self.shift_size[1], -self.shift_size[2]), dims=(1, 2, 3))

        # window partition [B,Hp*Wp*Dp,C]->[B,nh,nW,win3,dim]
        nW = [[Hp, Wp, Dp][i] // self.window_size[i] for i in range(3)]
        token = token.reshape(B, nW[0], self.window_size[0], nW[1], self.window_size[1], nW[2], self.window_size[2], C)
        windows = token.permute(0,1,3,5,2,4,6,7).reshape(B,np.prod(nW),self.window_size[0],self.window_size[1],self.window_size[2],C).reshape(B,np.prod(nW),np.prod(self.window_size),C)   # [B,nW,win3,C]
        windows = windows.reshape(B,np.prod(nW),np.prod(self.window_size),self.num_heads,C//self.num_heads).permute(0,3,1,2,4)   # [B,nh,nW,win3,dim]
        return  windows, Hp, Wp, Dp

    def generate_attention_mask(self, Hp, Wp, Dp, device):
        img_mask = torch.zeros((1, Hp, Wp, Dp, 1)).to(device)

        h_slices = (slice(0, -self.window_size[0]),
                    slice(-self.window_size[0], -self.shift_size[0]),
                    slice(-self.shift_size[0], None))
        w_slices = (slice(0, -self.window_size[1]),
                    slice(-self.window_size[1], -self.shift_size[1]),
                    slice(-self.shift_size[1], None))
        t_slices = (slice(0, -self.window_size[2]),
                    slice(-self.window_size[2], -self.shift_size[2]),
                    slice(-self.shift_size[2], None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                for t in t_slices:
                    img_mask[:, h, w, t, :] = cnt
                    cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)  # nW, window_size, window_size, 1
        mask_windows = mask_windows.view(-1, np.prod(self.window_size)) # [nW,win3]
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)   # [nW,win3,win3]
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        return attn_mask

    def reverse_windowing(self, windows, Hp, Wp, Dp):
        B, nh, _, _, dim = windows.shape
        C = nh * dim
        # window reversed [B,nh,nW,win3,dim]->[B,Hp,Wp,Dp,C]
        nW = [[Hp, Wp, Dp][i] // self.window_size[i] for i in range(3)]
        windows = windows.permute(0,2,3,1,4).reshape(B,np.prod(nW),np.prod(self.window_size),C)
        windows = windows.reshape(B,np.prod(nW),self.window_size[0],self.window_size[1],self.window_size[2],C).reshape(B,nW[0],nW[1],nW[2],self.window_size[0],self.window_size[1],self.window_size[2],C)
        token = windows.permute(0,1,4,2,5,3,6,7).reshape(B,Hp,Wp,Dp,C)  # [B,Hp,Wp,Dp,C]
        
        # shifted window
        if self.if_shift:
            token = torch.roll(token, shifts=(self.shift_size[0], self.shift_size[1], self.shift_size[2]), dims=(1, 2, 3))

        return token
    
    def forward(self, Q, K, V, H, W, D):
        B, L, C = Q.shape
        
        # windowing [B,L,C]->[B,nh,nW,win3,dim]
        Q, Hp, Wp, Dp = self.windowing(Q, H, W, D)
        K, _, _, _ = self.windowing(K, H, W, D)
        V, _, _, _ = self.windowing(V, H, W, D)

        # attention mask
        if self.if_shift:
            attn_mask = self.generate_attention_mask(Hp, Wp, Dp, Q.device)

        # attention
        attn = (Q @ K.transpose(-2,-1)) * self.qk_scale # [B,nh,nW,win3,win3]
        if self.use_rpb:
            relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1] * self.window_size[2],
                self.window_size[0] * self.window_size[1] * self.window_size[2], -1)  # [win3,win3,nh]
            relative_position_bias = relative_position_bias.permute(2, 0, 1).unsqueeze(1).unsqueeze(0).contiguous()  # [1,nh,1,win3,win3]
            attn = attn + relative_position_bias
        
        if self.if_shift:
            attn += attn_mask.unsqueeze(0).unsqueeze(0)

        x = F.softmax(attn,dim=-1) @ V  # [B,nh,nW,win3,3]

        # reverse windowing [B,nh,nW,win3,3]->[B,Hp,Wp,Dp,3nh]
        x = self.reverse_windowing(x, Hp, Wp, Dp)
        if Hp>H or Wp>W or Dp>D:
            x = x[:,:H,:W,:D,:].contiguous()
        x = x.flatten(1,3)  # [B,L,3nh]
        return x