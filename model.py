import math
from sched import scheduler
from turtle import forward
import torch 
from torch import nn 
from pytorch_lightning import LightningModule
from typing_extensions import Callable, Tuple, Dict 
from dataclasses import dataclass
import hydra 
from omegaconf.omegaconf import DictConfig
import einops
from copy import deepcopy

class DummyModel(nn.Module):
    def __init__(self, input_dim) -> None:
        super().__init__()

        self.layer1 = nn.Sequential(nn.Linear(input_dim, input_dim),
                                    nn.ReLU(),
                                    nn.Linear(input_dim, 1))
    def forward(self, x):

        return self.layer1(x)

class MultiHeadAttention(nn.Module):

    def __init__(self, cfg, scale = 0.02) -> None:
        super().__init__()

        self.cfg = cfg 
        assert self.cfg.d_in == self.cfg.d_model, "GPT2 requires d_model == d_in"
        attention_params =  torch.randn(self.cfg.d_in, self.cfg.d_model) * scale
        out_params = torch.randn(self.cfg.d_model, self.cfg.d_in) * scale
        self.Wq = nn.Parameter(attention_params, requires_grad=True)
        self.Wk = nn.Parameter(deepcopy(attention_params), requires_grad= True)
        self.Wv = nn.Parameter(deepcopy(attention_params), requires_grad= True)
        self.Wo = nn.Parameter(out_params, requires_grad=True)

    def self_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor):
        """Compute batched casual attention using q, k, v for all n_heads. 

           Input: q, k (batch, n_heads, seq_len, d_k)
                  v   (batch, n_heads, seq_len, d_v)
           Return: attn (batch, n_heads, seq_len, d_v) 
        """
        dk = k.shape[-1]
        k_t = einops.rearrange(k, "b h t d -> b h d t")

        score = torch.einsum("bhqd,bhdk->bhqk", q, k_t) / math.sqrt(dk)
        mask = mask.to(dtype=score.dtype)
        score = score + mask 

        score = score - torch.amax(score, -1, keepdim=True)

        norm_scores = self.softmax(score)

        attn = torch.einsum("bhqk,bhkd->bhqd", norm_scores, v)

        b, h, t, d = attn.shape
        attn = attn.reshape(b, t, -1)  

        return  attn 

    def softmax(self, x: torch.Tensor):
        """Compute softmax normalisation on x.

            Input: x (batch, n_heads, seq_len, seq_len)
            Return: softmax(x) -> (batch, n_heads, seq_len, seq_len)
        """

        out = torch.exp(x) / torch.sum(torch.exp(x), dim=-1, keepdim=True)
        
        return out 

    def forward(self, h: torch.Tensor):
        """Compute multi head attention on input h
            Input h (batch, seq, d_model)
           h -> linear -> q, k, v -> self_attention (b, t, d_model)
        """

        q = torch.einsum("btd,dq->btq", h, self.Wq)
        k = torch.einsum("btd,dk->btk", h, self.Wk)
        v = torch.einsum("btd,dv->btv", h, self.Wv)

        #reshape to add head dim 
        b,t,d = q.shape
        q = q.reshape(b, t,  self.cfg.n_heads, -1).transpose(1,2)
        k = k.reshape(b,t, self.cfg.n_heads, -1).transpose(1,2)
        v = v.reshape(b, t, self.cfg.n_heads, -1).transpose(1,2)

        # mask = torch.triu(torch.ones(t,t), diagonal=1) * -float("inf")
        # mask[torch.isnan(mask)] = 0 
        # mask = mask.reshape(1,1,t,t)
        mask = torch.triu(torch.full((t, t), float("-inf"), device=h.device), diagonal=1)
        mask = mask.view(1, 1, t, t)
        attn = self.self_attention(q, k, v, mask)

        out = torch.einsum("btd,do->bto", attn, self.Wo)

        return out 


class FFN(nn.Module):

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        n_layers = cfg.n_layers 
        input_dim = cfg.input_dim 
        hidden_dim = cfg.hidden_dim 
        
        layers = nn.ModuleList()
        for _ in range(n_layers):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.GELU())
        
        layers.append(nn.Linear(hidden_dim, input_dim)) #final outpput layer to d_model

        self.ffn = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor):
        """ Compute  Linear Transformation on output of LayerNorm
            Input x (batch, seq_len, d_v * n_heads)
            Return out (batch, seq_len, d_v * n_heads)
        """
        
        return self.ffn(x)

class MyLayerNorm(nn.Module):

    def __init__(self, input_shape: torch.Size) -> None:

        """"
        Computes Layer norm on a given input. Inputs an unormalised hidden matrix of shape input shape (batch_size, n_neurons) and performs layer norm 
        """
        super().__init__()
        self.gain = nn.Parameter(torch.ones(input_shape[-1]), requires_grad=True)
        self.bias = nn.Parameter(torch.zeros(input_shape[-1]), requires_grad=True)
    
    def forward(self, x: torch.Tensor):
        """Compute LayerNorm.
            Input x ->  unnormalised hidden states (batch, n_neurons)
            Returns layer_norm  ()
        """

        mean = torch.mean(x, dim=-1, keepdim=True)
        var = torch.var(x, unbiased=False, dim =-1, keepdim=True)

        norm = (x - mean) / torch.sqrt(var + 1e-5)

        out = (self.gain * norm) + self.bias 

        return out



@dataclass
class TransformerDecoderConfig:
    d_model: int 
    d_in: int
    seq_len: int 
    n_layers: int 
    n_heads: int 
    vocab_size: int
    ffn_params: DictConfig
    position_embed: str = "sinusoid"
    layernorm: str = "torch"


class TransformerLayer(nn.Module):

    def __init__(self,cfg: TransformerDecoderConfig, param_scale = 0.02, dropout=0.1) -> None:
        super().__init__()

        # self.cfg = TransformerDecoderConfig(**cfg)
        self.cfg = cfg
        self.attn_block = MultiHeadAttention(cfg)
        attn_output_shape = (self.cfg.seq_len, self.cfg.d_model)
        self.layernorm1 = MyLayerNorm(attn_output_shape) if self.cfg.layernorm == "custom" else torch.nn.LayerNorm(attn_output_shape[-1])
        self.layernorm2 = deepcopy(self.layernorm1)
        self.ffn = FFN(self.cfg.ffn_params)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, layer:int):
        """Forward pass through a single layer

        """

        residual = h

        h = self.layernorm1(h)

        attn = self.dropout1(self.attn_block(h))

        h = residual + attn

        residual = h 

        h = self.layernorm2(h)

        h = self.dropout2(self.ffn(h))

        out = residual + h 

        return out 

class TransformerDecoder(nn.Module):

    def __init__(self, config, param_scale= 0.02) -> None:
        super().__init__()
        self.cfg = TransformerDecoderConfig(**config)
        
        #instantiate components
        self.input_embedding = nn.Embedding(self.cfg.vocab_size, self.cfg.d_in)
        self.input_dropout = nn.Dropout(0.1)
        self.positional_embedding = nn.Embedding(self.cfg.seq_len, self.cfg.d_model)

        self.layers = nn.ModuleList([TransformerLayer(self.cfg)  for _ in range(self.cfg.n_layers)]) 
        out_params = torch.randn(self.cfg.d_model, self.cfg.vocab_size) * param_scale
        self.output_proj = nn.Parameter(out_params, requires_grad=True)

    def position_encoding(self, seq_len: int, d: int):
        """Compute positional encodings for a given sequence length (seq_len) and dimensionality (d)
           Only sinusoidal encodings are supported for now. 

           Return pos_enc: torch.Tensor (1, seq_len, d)
        """

        if self.cfg.position_embed == "sinusoid":
            pos = torch.arange(seq_len).reshape(seq_len,1)
            idx = torch.arange(d).reshape(1,d)

            angles = pos / torch.pow(1000, 2*idx /d)
            angles[:,0::2] = torch.sin(angles[:,0::2])
            angles[:,1::2] = torch.cos(angles[:,1::2])
            pos_embed = angles.unsqueeze(0)

        elif self.cfg.position_embed == "learned":
            
            pos = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
            pos_embed = self.positional_embedding(pos)
 
        else: 
            raise NotImplementedError(f"{self.cfg.position_embed} type is not supported")

        return pos_embed 

    def forward(self, x: torch.Tensor):
        """Forward pass through the full decoder. 
           Input x (batch, seq).

           Return y_hat (batch, seq, vocab_size) , representing unnormalized logits 

        """
        embeds = self.input_embedding(x)
        _, seq, d_in = embeds.shape 

        pos_enc = self.position_encoding(seq, d_in).to(embeds.device)

        h = embeds + pos_enc
        h = self.input_dropout(h)
 
        for i, layer in enumerate(self.layers): 
            h = layer(h, i)
        
        y_hat = torch.einsum("btd,dv->btv",h, self.output_proj)


        return y_hat



            

