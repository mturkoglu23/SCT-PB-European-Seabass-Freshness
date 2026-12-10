"""Selective class-pair transport of dual-image-classifier probabilities."""
import math
import torch
from torch import nn

MODES=['sct_full','sct_shared','sct_ungated','sct_pair_bias','scalar_mix','logit_bias','dirichlet']


def pair_information(e,c):
    p=(e+c)/2
    top=p.topk(2,dim=1).indices.sort(1).values
    i,j=top[:,0],top[:,1];row=torch.arange(len(p),device=p.device)
    mass=p[row,i]+p[row,j]
    r=p[row,i]/mass.clamp_min(1e-12)
    re=e[row,i]/(e[row,i]+e[row,j]).clamp_min(1e-12)
    rc=c[row,i]/(c[row,i]+c[row,j]).clamp_min(1e-12)
    def logit(x):return x.clamp(1e-8,1-1e-8).log()-(-x.clamp(1e-8,1-1e-8)).log1p()
    contrast=(logit(re)-logit(rc)).clamp(-4,4)/4
    he=-(e*e.clamp_min(1e-12).log()).sum(1)
    hc=-(c*c.clamp_min(1e-12).log()).sum(1)
    features=torch.stack([contrast,contrast*(hc-he)/math.log(4)],dim=1)
    gate=(e.argmax(1)!=c.argmax(1)).to(e.dtype)*(re-rc).abs()*4*r*(1-r)
    return p,i,j,mass,r,features,gate


class SelectiveTransport(nn.Module):
    def __init__(self,mode='sct_full'):
        super().__init__()
        if mode not in MODES:raise ValueError(mode)
        self.mode=mode
        pairs=torch.zeros(4,4,dtype=torch.long)
        k=0
        for i in range(4):
            for j in range(i+1,4):pairs[i,j]=pairs[j,i]=k;k+=1
        self.register_buffer('pair_lookup',pairs)
        self.register_buffer('support',torch.zeros(6))
        if mode.startswith('sct_'):
            self.shared=nn.Parameter(torch.zeros(2));self.pair=nn.Parameter(torch.zeros(6,3))
        elif mode=='scalar_mix':self.mix=nn.Parameter(torch.zeros(1))
        elif mode=='logit_bias':self.bias=nn.Parameter(torch.zeros(4))
        elif mode=='dirichlet':
            self.matrix_delta=nn.Parameter(torch.zeros(4,4));self.bias=nn.Parameter(torch.zeros(4))

    @torch.no_grad()
    def configure(self,e,c):
        if not self.mode.startswith('sct_'):return
        _,i,j,_,_,_,gate=pair_information(e,c)
        ids=self.pair_lookup[i,j]
        active=torch.ones_like(gate,dtype=torch.bool) if self.mode=='sct_ungated' else gate>0
        counts=torch.bincount(ids[active],minlength=6).to(self.support)
        self.support.copy_(counts/(counts+8))

    def forward(self,e,c,details=False):
        p=(e+c)/2
        if self.mode=='scalar_mix':
            w=.5+.5*self.mix.tanh();q=w*e+(1-w)*c
            return (q,dict(weight=w)) if details else q
        if self.mode=='logit_bias':
            q=(p.clamp_min(1e-12).log()+self.bias-self.bias.mean()).softmax(1)
            return (q,{}) if details else q
        if self.mode=='dirichlet':
            logp=p.clamp_min(1e-12).log()
            q=(logp+logp@self.matrix_delta.T+self.bias).softmax(1)
            return (q,{}) if details else q
        p,i,j,mass,r,features,gate=pair_information(e,c)
        ids=self.pair_lookup[i,j];local=self.pair[ids]
        shared=(features*self.shared).sum(1)
        specific=local[:,0]+(features*local[:,1:]).sum(1)
        if self.mode=='sct_shared':specific=torch.zeros_like(specific)
        if self.mode=='sct_pair_bias':
            specific=local[:,0];shared=torch.zeros_like(shared)
        if self.mode=='sct_ungated':gate=torch.ones_like(gate)
        delta=2*gate*(shared+self.support[ids]*specific).tanh()
        logodds=r.clamp(1e-8,1-1e-8).log()-(-r.clamp(1e-8,1-1e-8)).log1p()
        new_r=(logodds+delta).sigmoid()
        # Exact identity on inactive examples, including saturated probabilities.
        new_r=torch.where(gate>0,new_r,r)
        q=p.scatter(1,i[:,None],(mass*new_r)[:,None])
        q=q.scatter(1,j[:,None],(mass*(1-new_r))[:,None])
        return (q,dict(pair=torch.stack([i,j],1),gate=gate,delta=delta)) if details else q

    def regularizer(self):return torch.cat([p.flatten() for p in self.parameters()]).square().mean()

    @property
    def effective_parameters(self):
        return dict(sct_full=20,sct_shared=2,sct_ungated=20,sct_pair_bias=6,scalar_mix=1,logit_bias=3,dirichlet=19)[self.mode]


class SCTImageModel(nn.Module):
    """Frozen image encoders followed by a learned selective decision module."""
    def __init__(self,efficient,convnext,transport):
        super().__init__();self.efficient=efficient;self.convnext=convnext;self.transport=transport
        for p in self.efficient.parameters():p.requires_grad=False
        for p in self.convnext.parameters():p.requires_grad=False

    @torch.no_grad()
    def forward(self,images,details=False):
        e,c=images
        pe=self.efficient(e).softmax(1);pc=self.convnext(c).softmax(1)
        return self.transport(pe,pc,details=details)
