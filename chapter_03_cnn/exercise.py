from turtle import forward
import torchvision
import glob
import numpy as np
from torchvision.datasets import CIFAR10, MNIST
from torchvision import transforms as T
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
from dataset import hardataset, normalize_image, plot_images
from models import CNNLSTM, CNN_model_tamrin, CNNModel, CNNLSTM, TransformerModel, CNN_model, get_feature_maps, plot_feature_maps
from learning_steps import forward_path, backward_path, find_lr, small_grid

train_transform = T.Compose([T.ToTensor(),
                             T.Normalize(mean=(0.1307), std=(0.3081))])

test_transform = T.Compose([T.ToTensor(),
                             T.Normalize(mean=(0.1307), std=(0.3081))])

train_dataset = MNIST(root='./Data/mnist',train=True, download=False, transform = train_transform)
test_dataset = MNIST(root="./Data/mnist", train=False, download=False, transform = test_transform)


# print(torch.FloatTensor(train_dataset.data/255).mean(dim=[0, 1, 2]))
# print(torch.FloatTensor(train_dataset.data/255).std(dim=[0, 1, 2]))

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=True)

x_b, y_b = next(iter(train_loader))
print(x_b.shape, y_b.shape)
# classes = train_dataset.classes
# plot_images(x_b, y_b, classes)
# plt.show()


device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
# device = torch.device('cpu')
print(f"********************************** device: {device}")


# forward path *********************************************************************************
# forward_model = CNN_model_tamrin().to(device)
# forward_loss_fn = nn.CrossEntropyLoss()
# forward_path(forward_model, forward_loss_fn, x_b.to(device), y_b.to(device), device)



#backward path *********************************************************************************
# backward_model = CNN_model_tamrin().to(device)
# backward_loss_fn = nn.CrossEntropyLoss()
# backward_optimizer = torch.optim.SGD(backward_model.parameters(), lr=0.1)
# backward_path(train_dataset, mini_data_num=1000, mini_data_BS=20, model=backward_model, 
#               loss_fn=backward_loss_fn, optimizer=backward_optimizer, num_epoch=500, device=device)




# find proper LR *********************************************************************************
find_lr_model =CNN_model_tamrin().to(device)
find_lr_loss_fn = nn.CrossEntropyLoss()
lr_values = [0.1, 0.01, 0.001, 0.0001]
find_lr(find_lr_loss_fn, lr_values, train_loader, device)


    



# small grid *********************************************************************************
# wd_lr_model = RNNModel(nn.RNN, 9, 128, 1, False, 6).to(device)
# wd_lr_loss_fn = nn.CrossEntropyLoss()
# lr_values2 = [0.006, 0.007, 0.008, 0.009, 0.01]
# wd_values = [1e-4, 1e-5, 0.]
# small_grid(wd_lr_model, wd_lr_loss_fn, lr_values2, wd_values, train_loader, device)





# #train more *********************************************************************************

# main_model = RNNModelReg(nn.RNN, 1, 32, 1, False).to(device)
# main_model = CNNLSTMReg(1, 16, 4, 1, False).to(device)
# # lr = 0.1
# # wd = 1e-4
# optimizer = torch.optim.Adam(main_model.parameters())
# loss_fn = nn.L1Loss()

# num_epoch = 200

# loss_train_hist = []
# loss_valid_hist = []
# mae_train_hist = []
# mae_valid_hist = []

# best_valid_loss = torch.inf

# for epoch in range(num_epoch):
#     print(f"Epoch: {epoch}")
#     main_model, loss_train, mae_train = train_one_epoch_reg(main_model, train_loader, loss_fn, optimizer, device)
#     loss_valid, mae_valid = evaluation_reg(main_model, valid_loader, loss_fn, device)

#     loss_train_hist.append(loss_train)
#     loss_valid_hist.append(loss_valid)
#     mae_train_hist.append(mae_train)
#     mae_valid_hist.append(mae_valid)

#     print(f"Train Loss: {loss_train:.4}, Train mae: {mae_train:.4}")
#     print(f"Valid Loss: {loss_valid:.4}, Valid mae: {mae_valid:.4}")

#     if loss_valid < best_valid_loss:
#         torch.save(main_model, "Saved_Model/model_tamrin_CNNLSTMReg.pth")
#         best_valid_loss = loss_valid
#         print("best model saved!")

#     print()



# plt.subplot(1, 2, 1)
# plt.plot(range(num_epoch), loss_train_hist, 'r', label="train loss")
# plt.plot(range(num_epoch), loss_valid_hist, 'b', label="valid loss")
# plt.title("Loss")
# plt.legend()

# plt.subplot(1, 2, 2)
# plt.plot(range(num_epoch), mae_train_hist, 'r', label="train mae")
# plt.plot(range(num_epoch), mae_valid_hist, 'b', label='valid mae')
# plt.title("Accuracy")
# plt.legend()

# plt.savefig('Saved_Model/loss_and_mae_tamrin_CNNLSTMReg.png')  
# plt.show()

# trained_model = torch.load("Saved_Model/model_tamrin_CNNLSTMReg.pth")


# y_pred_hist = []
# y_batch_hist = []
# with torch.no_grad():
#     for x_batch, y_batch in test_loader:
#                 x_batch = x_batch.to(device)
#                 y_batch = y_batch.to(device)

#                 y_pred = trained_model(x_batch)

#                 y_pred_hist.append(y_pred)
#                 y_batch_hist.append(y_batch)


# # print(y_pred_hist, y_batch_hist)

# y_pred_total = torch.cat(y_pred_hist)
# y_batch_total = torch.cat(y_batch_hist)

# mae_last_two = torch.mean(torch.abs(y_pred_total - y_batch_total)).item()

# print(mae_last_two)
