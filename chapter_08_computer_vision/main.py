from turtle import forward
import torchvision
from torchvision.datasets import CIFAR10, MNIST, ImageFolder
from torchvision import transforms as T
from torchvision import models
import glob
import numpy as np
from random import shuffle
import torch
import time
from torch import nn
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader, random_split, Dataset
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


from metrics import AverageMeter
from training import train_one_epoch, evaluation
from dataset import hardataset, normalize_image, plot_images
from models import CNNLSTM, RNNModel, CNNModel, CNNLSTM, TransformerModel, CNN_model, get_feature_maps, plot_feature_maps
from learning_steps import forward_path, backward_path, find_lr, small_grid


from PIL import Image

# img = Image.open("./Data/40078.jpg")
# # gray = T.Grayscale()
# # img_gray = gray(img)
# # rc = T.RandomCrop(size=(2200, 2200))
# # img_rc = rc(img)
# # plt.imshow(img_rc)
# # plt.show()


# transform = T.Compose([T.RandomApply(T.Grayscale(3), 0.5),
#                        T.RandomHorizontalFlip(p = 0.5),
#                        T.RandomCrop((3000, 3000)),
#                        T.RandomRotation(30),
#                        T.ColorJitter(2),
#                        T.ToTensor(),
#                        T.Normalize(mean = (0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
#                        T.ToPILImage()
#                     ])

# con_image = transform(img)
# plt.imshow(con_image)
# plt.show()

train_transform = T.Compose([T.RandAugment(),
                             T.Resize((224, 224)),
                             T.ToTensor(),
                             T.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])])

test_transform = T.Compose([T.Resize((224, 224)),
                             T.ToTensor(),
                             T.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])])

dataset = ImageFolder("Data/stanford_dogs", transform = test_transform)

train_set, valid_set, test_set = random_split(dataset, (10000, 5000, len(dataset) - 15000))

train_loader = DataLoader(train_set, batch_size = 100, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size = 100)
test_loader = DataLoader(test_set, batch_size = 100)
# x, y = next(iter(train_loader))
# print(x.shape, y)



model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
print(model)

# def resnet_models(resnet, model_weights):
#     model = resnet(weights = model_weights)
#     return model


# model = resnet_models(resnet=models.resnet18, model_weights=models.ResNet18_Weights.IMAGENET1K_V1)
# print(model)

# train_transform = T.Compose([T.RandomCrop(32, padding=3),
#                              T.RandomVerticalFlip(0.5),
#                              T.ToTensor(),
#                              T.Normalize(mean=(0.4914, 0.4822, 0.4465),
#                                          std=(0.2023, 0.1994, 0.2010))])

# test_transform = T.Compose([T.ToTensor(),
#                              T.Normalize(mean=(0.4914, 0.4822, 0.4465),
#                                          std=(0.2023, 0.1994, 0.2010))])

# train_dataset = CIFAR10(root="./Data/cifar10", train=True, download=False, transform = train_transform)
# test_dataset = CIFAR10(root="./Data/cifar10", train=False, download=False, transform = test_transform)
# # print(torch.FloatTensor(train_dataset.data/255).mean(dim=[0, 1, 2]))
# # print(torch.FloatTensor(train_dataset.data/255).std(dim=[0, 1, 2]))


# train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
# test_loader = DataLoader(test_dataset, batch_size=128, shuffle=True)

# x_b, y_b = next(iter(train_loader))
# # classes = train_dataset.classes
# # plot_images(x_b, y_b, classes)
# # plt.show()


# device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
# # device = torch.device('cpu')
# print(f"********************************** device: {device}")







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


# if __name__ == "__main__":
#     # 1. بارگذاری مدل آموزش‌دیده
#     plot_model = torch.load("Saved_Model/model.pth").to(device)  # تابع مدل شما
#     # plot_model.load_state_dict(torch.load("Saved_Model/model.pth"))  # جایگزین کنید با مسیر وزن‌های آموزش‌دیده
#     plot_model.eval()  # حالت ارزیابی

#     # 2. ایجاد ورودی نمونه (32x32)
#     input_tensor = x_b[0].unsqueeze(0).to(device)  # برای تصاویر 32x32

#     # 3. جمع‌آوری فضای ویژگی
#     feature_maps = get_feature_maps(plot_model, input_tensor)

#     # 4. پلات کردن
#     plot_feature_maps(feature_maps, layer_names=[
#         "Conv1 (64)", "Conv2 (64)", "Conv3 (128)", "Conv4 (128)",
#         "Conv5 (256)", "Conv6 (256)", "Conv7 (512)", "Conv8 (512)"
#     ])