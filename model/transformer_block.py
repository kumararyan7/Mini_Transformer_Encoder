import torch
import torch.nn as nn 
from .multihead_attention import MultiHeadAttention

class TransformerBlock(nn.Module):
    def __init__(self,embed_size,heads,dropout =0.1,forward_expansion =4):
        super(TransformerBlock,self).__init__()
        self.attention = MultiHeadAttention(embed_size,heads)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size,forward_expansion * embed_size),
            nn.ReLU(),
            nn.Linear(forward_expansion * embed_size,embed_size)

        )
        self.dropout = nn.Dropout(dropout)
    
    def forward (self,value,key,query):
        attention = self.attention(value,key,query)
        x = self.dropout(self.norm1(attention + query))
        forward = self.feed_forward(x)
        out = self.dropout(self.norm2(forward + x))
        return out