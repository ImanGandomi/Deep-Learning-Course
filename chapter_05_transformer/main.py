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
from training import train_one_epoch, evaluation
from dataset import hardataset
from models import CNNLSTM, RNNModel, CNNModel, CNNLSTM, TransformerModel
from learning_steps import forward_path, backward_path, find_lr, small_grid


x_train, y_train = hardataset("train")
x_test, y_test= hardataset("test")
# print(x_train.shape, y_train.shape)

train_dataset = TensorDataset(x_train, y_train)
valid_dataset = TensorDataset(x_test, y_test)

train_loader = DataLoader(train_dataset, batch_size = 256, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size = 256, shuffle=False)

x_b, y_b = next(iter(train_loader))
# print(x_b.shape, y_b.shape)
# plt.plot(x_b[0])
# plt.show()

device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
# device = torch.device('cpu')
print(f"********************************** device: {device}")







# forward path *********************************************************************************
# forward_model = TransformerModel(128, 8, 8, 256, 0.1, 'relu', 6).to(device)
# forward_loss_fn = nn.CrossEntropyLoss()
# forward_path(forward_model, forward_loss_fn, x_b.to(device), y_b.to(device), device)


#backward path *********************************************************************************
# backward_model = TransformerModel(128, 8, 8, 256, 0.1, 'relu', 6).to(device)
# backward_loss_fn = nn.CrossEntropyLoss()
# backward_optimizer = torch.optim.SGD(backward_model.parameters(), lr=0.01, momentum=0.9)
# # backward_optimizer = torch.optim.Adam(backward_model.parameters(), lr=0.0001)
# backward_path(train_dataset, mini_data_num=500, mini_data_BS=20, model=backward_model, 
#               loss_fn=backward_loss_fn, optimizer=backward_optimizer, num_epoch=100, device=device)


# find proper LR *********************************************************************************
find_lr_model = TransformerModel(128, 8, 8, 256, 0.1, 'relu', 6).to(device)
find_lr_loss_fn = nn.CrossEntropyLoss()
lr_values = [0.2, 0.5, 0.1]
find_lr(find_lr_model, find_lr_loss_fn, lr_values, train_loader, device)


    



# small grid *********************************************************************************
# wd_lr_model = RNNModel(nn.RNN, 9, 128, 1, False, 6).to(device)
# wd_lr_loss_fn = nn.CrossEntropyLoss()
# lr_values2 = [0.006, 0.007, 0.008, 0.009, 0.01]
# wd_values = [1e-4, 1e-5, 0.]
# small_grid(wd_lr_model, wd_lr_loss_fn, lr_values2, wd_values, train_loader, device)




# #train more *********************************************************************************


# main_model = TransformerModel(128, 8, 8, 256, 0.1, 'relu', 6).to(device)
# # main_model = CNNLSTM(9, 32, 128, 3, 6).to(device)
# lr = 0.1
# wd = 1e-4
# optimizer = torch.optim.SGD(main_model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
# loss_fn = nn.CrossEntropyLoss()

# num_epoch = 10

# loss_train_hist = []
# loss_valid_hist = []
# acc_train_hist = []
# acc_valid_hist = []

# best_valid_loss = torch.inf

# for epoch in range(num_epoch):
#     print(f"Epoch: {epoch}")
#     main_model, loss_train, acc_train = train_one_epoch(main_model, train_loader, loss_fn, optimizer, device)
#     loss_valid, acc_valid = evaluation(main_model, valid_loader, loss_fn, device)

#     loss_train_hist.append(loss_train)
#     loss_valid_hist.append(loss_valid)
#     acc_train_hist.append(acc_train)
#     acc_valid_hist.append(acc_valid)

#     print(f"Train Loss: {loss_train:.4}, Train acc: {acc_train:.4}")
#     print(f"Valid Loss: {loss_valid:.4}, Valid acc: {acc_valid:.4}")

#     if loss_valid < best_valid_loss:
#         torch.save(main_model, "Saved_Model/model.pth")
#         best_valid_loss = loss_valid
#         print("best model saved!")

#     print()



# plt.subplot(1, 2, 1)
# plt.plot(range(num_epoch), loss_train_hist, 'r', label="train loss")
# plt.plot(range(num_epoch), loss_valid_hist, 'b', label="valid loss")
# plt.title("Loss")
# plt.legend()

# plt.subplot(1, 2, 2)
# plt.plot(range(num_epoch), acc_train_hist, 'r', label="train acc")
# plt.plot(range(num_epoch), acc_valid_hist, 'b', label='valid acc')
# plt.title("Accuracy")
# plt.legend()

# plt.savefig('Saved_Model/loss_and_accuracy.png')  
# plt.show()

# trained_model = torch.load("Saved_Model/model.pth")