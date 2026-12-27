from turtle import forward
import torchvision
from torchvision.datasets import CIFAR10, MNIST
from torchvision import transforms as T
from torchvision.utils import make_grid, save_image
import glob
import numpy as np
from tqdm import tqdm
from random import shuffle
import torch
import time
from torch import nn
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader, random_split, ConcatDataset
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


from metrics import AverageMeter
from training import train_one_epoch, evaluation
from dataset import hardataset, normalize_image, plot_images
from models import Discriminator, Generator, CNNModel, CNNLSTM, TransformerModel, CNN_model, get_feature_maps, plot_feature_maps
from learning_steps import forward_path, backward_path, find_lr, small_grid
import settings

train_transform = T.Compose([T.ToTensor(),
                             T.Normalize(mean=(0.5), std=(0.5))])

test_transform = T.Compose([T.ToTensor(),
                             T.Normalize(mean=(0.5), std=(0.5))])

train_dataset = MNIST(root='./Data/mnist',train=True, download=False, transform = train_transform)
test_dataset = MNIST(root="./Data/mnist", train=False, download=False, transform = test_transform)

# plt.imshow(train_dataset.data[0], cmap='gray')
# plt.show()

# print(torch.FloatTensor(train_dataset.data/255).mean(dim=[0, 1, 2]))
# print(torch.FloatTensor(train_dataset.data/255).std(dim=[0, 1, 2]))

#****************************************************************************************************************
batch_size = 100
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

x_b, y_b = next(iter(train_loader))
# classes = train_dataset.classes
# plot_images(x_b, y_b, classes)
# plt.show()


# img_grid = make_grid(x_b, 10)
# plt.imshow(img_grid.permute(1, 2, 0))
# plt.show()

#****************************************************************************************************************

device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
# device = torch.device('cpu')
print(f"********************************** device: {device}")


generator_model = Generator(n=256).to(device)
# random_x = torch.randn(100, 784)
# y_p = generator_model(random_x)
# print(y_p.shape)


discriminator_model = Discriminator().to(device)
# random_x_flatten = random_x.flatten(1)
# y_p2 = discriminator_model(random_x_flatten)
# print(y_p2.shape)


loss_fn = nn.BCELoss()

G_optimizer = torch.optim.Adam(generator_model.parameters(), lr=0.0002)
D_optimizer = torch.optim.Adam(discriminator_model.parameters(), lr=0.0002)



num_epoch = 20
loss_G_hist, loss_D_hist = [], []
best_valid_loss = torch.inf
for epoch in range(num_epoch):
    loss_D_avg = AverageMeter()
    loss_G_avg = AverageMeter()
    with tqdm(train_loader, unit="batch") as tepoch:
        for x_b, _ in tepoch:
            #discriminator   
            discriminator_model.zero_grad()

            x_real = x_b.flatten(1).to(device)
            y_real = torch.ones(batch_size, 1).to(device)

            D_output = discriminator_model(x_real)
            D_loss = loss_fn(D_output, y_real)
            

            z = torch.randn(batch_size, 100).to(device)
            y_fake = torch.zeros(batch_size, 1).to(device)
            x_fake = generator_model(z)

            G_output = discriminator_model(x_fake)
            G_loss = loss_fn(G_output, y_fake)
            

            D_loss = D_loss + G_loss

            D_loss.backward()
            D_optimizer.step()
            


            #Generator
            generator_model.zero_grad()

            z = torch.randn(batch_size, 100).to(device)
            y_real = torch.ones(batch_size, 1).to(device)

            output = discriminator_model(generator_model(z))

            G_loss = loss_fn(output, y_real)

            G_loss.backward()
            G_optimizer.step()

            loss_D_avg.update(G_loss.item())
            loss_G_avg.update(D_loss.item())

    loss_D_hist.append(loss_D_avg.avg)
    loss_G_hist.append(loss_G_avg.avg)

    if loss_G_avg.avg < best_valid_loss:
        torch.save(generator_model, "Saved_Model/generator_model.pth")
        best_valid_loss = loss_G_avg.avg
        print("best model saved!")

    with torch.no_grad():
        x_random = torch.randn(64, 100).to(device)
        outputs = generator_model(x_random)
        save_image(outputs.view(64, 1, 28, 28), f"./Data/gan-{epoch:03d}.png")


    print(f"Epoch: {epoch}, D Loss: {loss_D_avg.avg}, G Loss: {loss_G_avg.avg}")



plt.plot(range(num_epoch), loss_G_hist, 'r', label="loss_G_hist")
plt.plot(range(num_epoch), loss_D_hist, 'b', label='loss_D_hist')
plt.title("Loss")
plt.legend()

plt.savefig('Saved_Model/loss_GAN.png')  
plt.show()


# forward path *********************************************************************************
# forward_model = CNN_model().to(device)
# forward_loss_fn = nn.CrossEntropyLoss()
# forward_path(forward_model, forward_loss_fn, x_b.to(device), y_b.to(device), device)


#backward path *********************************************************************************
# backward_model = CNN_model().to(device)
# backward_loss_fn = nn.CrossEntropyLoss()
# backward_optimizer = torch.optim.SGD(backward_model.parameters(), lr=0.01, momentum=0.9)
# # backward_optimizer = torch.optim.Adam(backward_model.parameters(), lr=0.0001)
# backward_path(train_dataset, mini_data_num=1000, mini_data_BS=20, model=backward_model, 
#               loss_fn=backward_loss_fn, optimizer=backward_optimizer, num_epoch=100, device=device)


# find proper LR *********************************************************************************
# find_lr_model = CNN_model().to(device) 
# find_lr_loss_fn = nn.CrossEntropyLoss()
# lr_values = [0.1, 0.01]
# find_lr(find_lr_loss_fn, lr_values, train_loader, device)


    



# small grid *********************************************************************************
# wd_lr_model = RNNModel(nn.RNN, 9, 128, 1, False, 6).to(device)
# wd_lr_loss_fn = nn.CrossEntropyLoss()
# lr_values2 = [0.006, 0.007, 0.008, 0.009, 0.01]
# wd_values = [1e-4, 1e-5, 0.]
# small_grid(wd_lr_model, wd_lr_loss_fn, lr_values2, wd_values, train_loader, device)




# #train more *********************************************************************************

# main_model = CNN_model().to(device) 
# lr = 0.1
# wd = 1e-4
# optimizer = torch.optim.SGD(main_model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
# loss_fn = nn.CrossEntropyLoss()

# num_epoch = 5

# loss_train_hist = []
# loss_valid_hist = []
# acc_train_hist = []
# acc_valid_hist = []

# best_valid_loss = torch.inf

# for epoch in range(num_epoch):
#     print(f"Epoch: {epoch}")
#     main_model, loss_train, acc_train = train_one_epoch(main_model, train_loader, loss_fn, optimizer, device)
#     loss_valid, acc_valid = evaluation(main_model, test_loader, loss_fn, device)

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
# plt.plot(range(num_epoch), loss_train_hist.cpu().numpy(), 'r', label="train loss")
# plt.plot(range(num_epoch), loss_valid_hist.cpu().numpy(), 'b', label="valid loss")
# plt.title("Loss")
# plt.legend()

# plt.subplot(1, 2, 2)
# plt.plot(range(num_epoch), acc_train_hist.cpu().numpy(), 'r', label="train acc")
# plt.plot(range(num_epoch), acc_valid_hist.cpu().numpy(), 'b', label='valid acc')
# plt.title("Accuracy")
# plt.legend()

# plt.savefig('Saved_Model/loss_and_accuracy.png')  
# plt.show()

# trained_model = torch.load("Saved_Model/model.pth")


