import torch
import torch.nn as nn 
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size,heads):
        super(MultiHeadAttention,self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size //heads
        assert self.head_dim * heads == embed_size, "Embedding size must be divisible by heads"

        self.query = nn.Linear(embed_size,embed_size)
        self.key = nn.Linear(embed_size,embed_size)
        self.value = nn.Linear(embed_size,embed_size)
        self.fc_out = nn.Linear(embed_size,embed_size)

    def forward(self, values, keys, query):
        N = query.shape[0]
        value_len, key_len, query_len = values.shape[1], keys.shape[1], query.shape[1]

        Q = self.query(query)
        K = self.key(keys)
        V = self.value(values)

        # Split into heads
        Q = Q.view(N, query_len, self.heads, self.head_dim).transpose(1, 2)
        K = K.view(N, key_len, self.heads, self.head_dim).transpose(1, 2)
        V = V.view(N, value_len, self.heads, self.head_dim).transpose(1, 2)

        energy = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention = torch.softmax(energy, dim=-1)
        out = torch.matmul(attention, V)

        out = out.transpose(1, 2).contiguous().view(N, query_len, self.embed_size)
        return self.fc_out(out)
