"""Inference-only conversion. Retain V/O biases and all downstream layers."""
from copy import deepcopy
import torch
from torch import nn
from experiments import Variant,feature

class Gather(nn.Module):
    def __init__(self,attn):
        super().__init__()
        d=attn.embed_dim
        self.value=nn.Linear(d,d,device=attn.in_proj_weight.device,dtype=attn.in_proj_weight.dtype)
        with torch.no_grad():
            self.value.weight.copy_(attn.in_proj_weight[2*d:])
            self.value.bias.copy_(attn.in_proj_bias[2*d:])
        self.output=deepcopy(attn.out_proj)
    def forward(self,s,g):
        return self.output(self.value(s))[g]

class Direct(nn.Module):
    def __init__(self,model):
        super().__init__()
        if model.use_char_self_attn or not model.use_sent_self_attn or not model.use_mask or model.fusion_type!='concat':
            raise ValueError('Expected the final C configuration')
        for k in ('sent_backbone','sent_self_attn','sent_head','char_backbone','fuse','char_head'):
            setattr(self,k,deepcopy(getattr(model,k)))
        self.gather=Gather(model.char_cross_attn)
        self.eval()
    def forward(self,b):
        if self.training: raise RuntimeError('Conversion supports evaluation only')
        x=self.sent_backbone(feature(b,'sentence')).unsqueeze(0)
        s=self.sent_self_attn(x,x,x)[0][0]
        c=self.char_backbone(feature(b,'char'))
        p=self.gather(s,b['char_to_sentence_idx'])
        return dict(sent_scores=self.sent_head(s).flatten(),
                    char_scores=self.char_head(self.fuse(torch.cat([c,p],1))).flatten())
