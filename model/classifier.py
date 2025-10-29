import torch
import torch.nn as nn
from .positional_encoding import PositionalEncoding
from .transformer_block import TransformerBlock

class MiniTransformerClassifier(nn.Module):
    def __init__(self,vocab_size=10,embed_size =32, heads= 4):
        super(MiniTransformerClassifier,self).__init__()
        self.embed = nn.Embedding(vocab_size,embed_size)
        self.pos_encoding = PositionalEncoding(embed_size)
        self.transformer = TransformerBlock(embed_size,heads)
        self.fc = nn.Linear(embed_size,1)

    def forward(self,x):
        out = self.embed(x)
        out = self.pos_encoding(out)
        out = self.transformer(out, out, out )
        out = out.mean (dim = 1)
        return torch.sigmoid(self.fc(out))
    
