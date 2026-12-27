from turtle import forward
import torchvision
import glob
import numpy as np
from random import shuffle
import torch
import time
from torch import nn
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader, random_split
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
import torch.nn as nn
import torch.nn.functional as F


from metrics import AverageMeter
from training import evaluation_reg, train_one_epoch, evaluation, train_one_epoch_reg
from dataset import hardataset
from models import CNNLSTM, RNNModel, CNNModel, CNNLSTM, RNNModelReg, CNNLSTMReg
from learning_steps import forward_path, backward_path, find_lr, small_grid

X = pd.read_csv("Data/Tamrin/X.csv")
y = pd.read_csv("Data/Tamrin/y.csv")

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size = 0.1, random_state = 42)
x_train, x_valid, y_train, y_valid = train_test_split(x_train, y_train, test_size = 0.12, random_state = 42)
# print(x_train.shape, x_test.shape, x_valid.shape)
# print(y_train.shape, y_test.shape, y_valid.shape)

x_train_t = torch.FloatTensor(x_train.values.copy())
x_valid_t = torch.FloatTensor(x_valid.values.copy())
x_test_t = torch.FloatTensor(x_test.values.copy())
y_train_t = torch.FloatTensor(y_train.values.copy())
y_valid_t = torch.FloatTensor(y_valid.values.copy())
y_test_t = torch.FloatTensor(y_test.values.copy())
# print(x_train_t.shape, x_test_t.shape, x_valid_t.shape)
# print(y_train_t.shape, y_test_t.shape, y_valid_t.shape)

x_min = torch.min(x_train_t, 0).values
y_min = torch.min(y_train_t, 0).values

x_max = torch.max(x_train_t, 0).values
y_max = torch.max(y_train_t, 0).values

x_train_norm = ((x_train_t - x_min) / (x_max - x_min)).unsqueeze(-1)
y_train_norm = (y_train_t - y_min) / (y_max - y_min)

x_valid_norm = ((x_valid_t - x_min) / (x_max - x_min)).unsqueeze(-1)
y_valid_norm = (y_valid_t - y_min) / (y_max - y_min)

x_test_norm = ((x_test_t - x_min) / (x_max - x_min)).unsqueeze(-1)
y_test_norm = (y_test_t - y_min) / (y_max - y_min)

# print(x_test_norm.shape)


train_dataset = TensorDataset(x_train_norm, y_train_norm)
valid_dataset = TensorDataset(x_valid_norm, y_valid_norm)
test_dataset = TensorDataset(x_test_norm, y_test_norm)

train_loader = DataLoader(train_dataset, batch_size = 32, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size = 16, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size = 16, shuffle=False)




x_b, y_b = next(iter(train_loader))
# print(x_b.shape, y_b.shape)
# plt.plot(x_b[0])
# plt.show()


# device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
device = torch.device('cpu')
print(f"********************************** device: {device}")


# forward path *********************************************************************************
# forward_model = CNNLSTMReg(1, 16, 4, 1, False).to(device)
# # forward_model = RNNModelReg(nn.RNN, 1, 32, 1, False).to(device)
# forward_loss_fn = nn.L1Loss()
# forward_path(forward_model, forward_loss_fn, x_b, y_b, device)



#backward path *********************************************************************************
# backward_model = CNNModel([32, 32], [5, 5], 6).to(device)
# backward_model = RNNModelReg(nn.RNN, 1, 32, 1, False).to(device)
# backward_model = CNNLSTMReg(1, 16, 4, 1, False).to(device)
# backward_loss_fn = nn.L1Loss()
# backward_optimizer = torch.optim.Adam(backward_model.parameters())
# backward_path(train_dataset, mini_data_num=100, mini_data_BS=10, model=backward_model, 
#               loss_fn=backward_loss_fn, optimizer=backward_optimizer, num_epoch=500, device=device)




# #train more *********************************************************************************

# main_model = RNNModelReg(nn.RNN, 1, 32, 1, False).to(device)
main_model = CNNLSTMReg(1, 16, 4, 1, False).to(device)
# lr = 0.1
# wd = 1e-4
optimizer = torch.optim.Adam(main_model.parameters())
loss_fn = nn.L1Loss()

num_epoch = 200

loss_train_hist = []
loss_valid_hist = []
mae_train_hist = []
mae_valid_hist = []

best_valid_loss = torch.inf

for epoch in range(num_epoch):
    print(f"Epoch: {epoch}")
    main_model, loss_train, mae_train = train_one_epoch_reg(main_model, train_loader, loss_fn, optimizer, device)
    loss_valid, mae_valid = evaluation_reg(main_model, valid_loader, loss_fn, device)

    loss_train_hist.append(loss_train)
    loss_valid_hist.append(loss_valid)
    mae_train_hist.append(mae_train)
    mae_valid_hist.append(mae_valid)

    print(f"Train Loss: {loss_train:.4}, Train mae: {mae_train:.4}")
    print(f"Valid Loss: {loss_valid:.4}, Valid mae: {mae_valid:.4}")

    if loss_valid < best_valid_loss:
        torch.save(main_model, "Saved_Model/model_tamrin_CNNLSTMReg.pth")
        best_valid_loss = loss_valid
        print("best model saved!")

    print()



plt.subplot(1, 2, 1)
plt.plot(range(num_epoch), loss_train_hist, 'r', label="train loss")
plt.plot(range(num_epoch), loss_valid_hist, 'b', label="valid loss")
plt.title("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(range(num_epoch), mae_train_hist, 'r', label="train mae")
plt.plot(range(num_epoch), mae_valid_hist, 'b', label='valid mae')
plt.title("Accuracy")
plt.legend()

plt.savefig('Saved_Model/loss_and_mae_tamrin_CNNLSTMReg.png')  
plt.show()

trained_model = torch.load("Saved_Model/model_tamrin_CNNLSTMReg.pth")


y_pred_hist = []
y_batch_hist = []
with torch.no_grad():
    for x_batch, y_batch in test_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)

                y_pred = trained_model(x_batch)

                y_pred_hist.append(y_pred)
                y_batch_hist.append(y_batch)


# print(y_pred_hist, y_batch_hist)

y_pred_total = torch.cat(y_pred_hist)
y_batch_total = torch.cat(y_batch_hist)

mae_last_two = torch.mean(torch.abs(y_pred_total - y_batch_total)).item()

print(mae_last_two)
