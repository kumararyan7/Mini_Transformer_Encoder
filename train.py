import torch
import torch.nn as nn
import torch.optim as optim
from model.classifier import MiniTransformerClassifier
from data import generate_data

# Hyperparameters
embed_size = 32
heads = 4
seq_len = 10
batch_size = 64
epochs = 30

# Initialize model, optimizer, and loss function
model = MiniTransformerClassifier()
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.BCELoss()

# Training loop
for epoch in range(epochs):
    x, y = generate_data(batch_size, seq_len)
    optimizer.zero_grad()
    preds = model(x).squeeze()  
    loss = loss_fn(preds, y.squeeze())
    loss.backward()
    optimizer.step()
    if epoch % 5 == 0:
        print(f"Epoch {epoch} | Loss: {loss.item():.4f}")

print("✅ Training Completed!")
