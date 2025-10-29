import torch 
import random

def generate_data (batch_size,seq_len):
    data = []
    labels = []
    for _ in range (batch_size):
        seq = torch.randint(0,10,(seq_len,))
        label = torch.tensor([1.0]) if all (seq[i] <= seq[i+1] for i in range(seq_len-1)) else torch.tensor([0.0])
        data.append(seq)
        labels.append(label)
    return torch.stack(data), torch.stack(labels)