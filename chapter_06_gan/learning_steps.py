from models import RNNModel
from torch.utils.data import TensorDataset, DataLoader, random_split
from training import train_one_epoch
from models import CNNLSTM, RNNModel, CNNModel, CNNLSTM, TransformerModel, CNN_model, CNN_model_tamrin
import matplotlib.pyplot as plt
import torch
from models import CNNLSTM, RNNModel, CNNModel, CNNLSTM, TransformerModel

# forward path
def forward_path(model, loss_fn, x, y, device):
    y_p = model(x.to(device))
    loss = loss_fn(y_p, y)
    print(f"Forward Loss: {loss}")
    print(f"shape of x: {x.shape}")
    print(f"shape of y: {y.shape}")
    print(f"shape of y_p: {y_p.shape}")
    # print(y_p.shape, output.shape, hn.shape)


# backward path
def backward_path(train_dataset, mini_data_num, mini_data_BS, model, loss_fn, optimizer, num_epoch, device):
    _, mini_train_dataset = random_split(train_dataset, (len(train_dataset)-mini_data_num, mini_data_num))
    mini_train_loader = DataLoader(mini_train_dataset, mini_data_BS)
    loss_backward = []
    for epoch in range(num_epoch):
        print(f"Epoch: {epoch}")
        # if num_epoch > 75: lr = 0.001
        model, loss_train, acc_train = train_one_epoch(model, mini_train_loader, loss_fn, optimizer, device)
        loss_backward.append(loss_train)

        print(f"Train loss: {loss_train:.4}, Train acc: {acc_train:.4}")
        print()


    plt.plot(range(num_epoch), loss_backward)
    plt.show()





# find proper LR
def find_lr(loss_fn, lr_values, train_loader, device):
    for lr in lr_values:
        my_model = CNN_model_tamrin().to(device)
        # model = torch.load("model.pt")
        optimizer = torch.optim.SGD(my_model.parameters(), lr=lr, weight_decay=1e-4, momentum=0.9)
        print(f"LR: {lr}")
        for epoch in range(2):
            model, loss_train, acc_train = train_one_epoch(my_model, train_loader, loss_fn, optimizer, device)
            print(f"Train loss: {loss_train:.4}, Train acc: {acc_train:.4}")
            print()





# small grid
def small_grid(model, loss_fn, lr_values, wd_values, train_loader, device):
    save_loss_at_le_wd = []
    for lr in lr_values:
        row = []
        for wd in wd_values:
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd)
            my_model = model
            print(f"LR: {lr}, WD: {wd}")
            for epoch in range(5):
                model, loss_train, acc_train = train_one_epoch(my_model, train_loader, loss_fn, optimizer, device)
                print(f"Train loss: {loss_train:.4}, Train acc: {acc_train:.4}")
                print()

            row.append(loss_train)

        save_loss_at_le_wd.append(row)

    print("\n" + " " * 8 + "  ".join([f"wd={wd:.1e}" for wd in wd_values]))
    for i, lr in enumerate(lr_values):
        row_str = [f"{loss:.4f}" for loss in save_loss_at_le_wd[i]]
        print(f"lr={lr:.2f}  " + "  ".join(row_str))