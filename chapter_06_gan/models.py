from operator import ne
import torch.nn as nn
import torch
import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F


class Generator(nn.Module):
    def __init__(self, n=256) -> None:
        super(Generator, self).__init__()
        self.fc1 = nn.LazyLinear(n)
        self.fc2 = nn.LazyLinear(n*2)
        self.fc3 = nn.LazyLinear(n*4)
        self.fc4 = nn.LazyLinear(28*28)

    def forward(self, x):
        x = F.leaky_relu(self.fc1(x), 0.2)
        x = F.leaky_relu(self.fc2(x), 0.2)
        x = F.leaky_relu(self.fc3(x), 0.2)
        y = F.tanh(self.fc4(x))
        return y


class Discriminator(nn.Module):
    def __init__(self) -> None:
        super(Discriminator, self).__init__()
        self.fc1 = nn.LazyLinear(1024)
        self.fc2 = nn.LazyLinear(512)
        self.fc3 = nn.LazyLinear(256)
        self.fc4 = nn.LazyLinear(1)

    def forward(self, x):
        x = F.dropout(F.leaky_relu(self.fc1(x), 0.2), 0.3)
        x = F.dropout(F.leaky_relu(self.fc2(x), 0.2), 0.3)
        x = F.dropout(F.leaky_relu(self.fc3(x), 0.2), 0.3)
        y = F.sigmoid(self.fc4(x))
        return y
        

class GeneratorCon(nn.Module):
    def __init__(self, n=256) :
        super(GeneratorCon, self).__init__()
        self.fc1 = nn.LazyLinear(n)
        self.fc2 = nn.LazyLinear(n*2)
        self.fc3 = nn.LazyLinear(n*4)
        self.fc4 = nn.LazyLinear(28*28)

    def forward(self, x, y):
        y_hot = F.one_hot(y, num_classes=10).float()
        x = torch.cat((x, y_hot), dim=1)
        x = F.leaky_relu(self.fc1(x), 0.2)
        x = F.leaky_relu(self.fc2(x), 0.2)
        x = F.leaky_relu(self.fc3(x), 0.2)
        y = F.tanh(self.fc4(x))
        return y


class DiscriminatorCon(nn.Module):
    def __init__(self):
        super(DiscriminatorCon, self).__init__()
        self.fc1 = nn.LazyLinear(1024)
        self.fc2 = nn.LazyLinear(512)
        self.fc3 = nn.LazyLinear(256)
        self.fc4 = nn.LazyLinear(1)

    def forward(self, x, y):
        y_hot = F.one_hot(y, num_classes=10).float()
        x = torch.cat((x, y_hot), dim=1)
        x = F.dropout(F.leaky_relu(self.fc1(x), 0.2), 0.3)
        x = F.dropout(F.leaky_relu(self.fc2(x), 0.2), 0.3)
        x = F.dropout(F.leaky_relu(self.fc3(x), 0.2), 0.3)
        y = F.sigmoid(self.fc4(x))
        return y

def conv_bn_af(in_channel, out_channel, kernel_size=3, stride = 1):
    madule = nn.Sequential(nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, padding=1, stride=stride),
                            nn.BatchNorm2d(out_channel),
                            nn.ReLU())
    return madule


def CNN_model():
    network = nn.Sequential(conv_bn_af(3, 64),
                            conv_bn_af(64, 64),
                            nn.MaxPool2d(2, 2),  #BS*64*16*16
                            
                            conv_bn_af(64, 128),
                            conv_bn_af(128, 128),
                            nn.MaxPool2d(2, 2),  #BS*128*8*8

                            conv_bn_af(128, 256),
                            conv_bn_af(256, 256),
                            nn.MaxPool2d(2, 2),  #BS*256*4*4

                            conv_bn_af(256, 512),
                            conv_bn_af(512, 512),
                            nn.AdaptiveAvgPool2d((1, 1)),

                            nn.Flatten(),
                            nn.Linear(512, 10)
                            )
    return network



def CNN_model_tamrin():
    network = nn.Sequential(conv_bn_af(1, 32, 3, 2),        #BS*32*14*14
                            conv_bn_af(32, 32, 3, 1),       #BS*32*14*14
                            
                            conv_bn_af(32, 64, 1, 1),       #BS*64*16*16 
                            conv_bn_af(64, 64, 3, 2),       #BS*64*8*8
                            
                            conv_bn_af(64, 128, 1, 1),      #BS*128*10*10
                            conv_bn_af(128, 128, 3, 1),     #BS*128*10*10
                            conv_bn_af(128, 128, 1, 1),     #BS*128*12*12
                            conv_bn_af(128, 128, 3, 2),     #BS*128*6*6

                            conv_bn_af(128, 256, 1, 1),     #BS*256*8*8
                            conv_bn_af(256, 256, 3, 1),     #BS*256*8*8
                            conv_bn_af(256, 256, 1, 1),     #BS*256*10*10
                            conv_bn_af(256, 256, 3, 1),     #BS*256*10*10

                            conv_bn_af(256, 512, 1, 1),     #BS*512*12*12
                            conv_bn_af(512, 512, 3, 1),     #BS*512*12*12
                            conv_bn_af(512, 512, 1, 1),     #BS*512*14*14
                            conv_bn_af(512, 512, 3, 2),     #BS*512*7*7

                            conv_bn_af(512, 1024, 1, 1),    #BS*1024*9*9
                            conv_bn_af(1024, 1024, 3, 1),   #BS*1024*9*9
                            conv_bn_af(1024, 1024, 1, 1),   #BS*1024*11*11

                            nn.AdaptiveAvgPool2d(output_size=(1, 1)),

                            nn.Flatten(),
                            nn.Linear(1024, 10))

    return network


# تابع برای جمع‌آوری فضای ویژگی از لایه‌های خاص
def get_feature_maps(model, input_tensor):
    # لایه‌هایی که می‌خواهیم خروجی آن‌ها را ببینیم (مطابق با مدل شما)
    layer_indices = [0, 1, 3, 4, 6, 7, 9, 10]  # لایه‌های conv_bn_af
    feature_maps = []
    
    # تابع هُک برای ذخیره خروجی لایه
    def hook_fn(module, input, output):
        feature_maps.append(output.detach().cpu())
    
    # ثبت هُک برای لایه‌های مورد نظر
    hooks = []
    for idx in layer_indices:
        hook = model[idx].register_forward_hook(hook_fn)
        hooks.append(hook)
    
    # اجرای مدل روی ورودی
    _ = model(input_tensor)
    
    # حذف هُک‌ها
    for hook in hooks:
        hook.remove()
    
    return feature_maps


# تابع پلات کردن فقط 10 تصویر تصادفی از هر لایه
def plot_feature_maps(feature_maps, layer_names=None):
    if layer_names is None:
        layer_names = [f"Layer {i}" for i in range(len(feature_maps))]
    
    for i, fmap in enumerate(feature_maps):
        # تبدیل به شکل (H, W, C)
        fmap = fmap[0].permute(1, 2, 0).numpy()  # [H, W, C]
        num_channels = fmap.shape[2]
        
        # انتخاب 10 کانال تصادفی (اگر کانال‌ها کمتر از 10 باشند، همه را نمایش می‌دهد)
        if num_channels > 10:
            selected_indices = np.random.choice(num_channels, size=10, replace=False)
        else:
            selected_indices = np.arange(num_channels)
        
        # انتخاب کانال‌های تصادفی
        selected_fmap = fmap[:, :, selected_indices]  # [H, W, 10]
        
        # پلات کردن 10 تصویر در شبکه 2x5
        plt.figure(figsize=(15, 6))
        for j in range(10):
            plt.subplot(2, 5, j + 1)  # 2 ردیف، 5 ستون
            plt.imshow(selected_fmap[:, :, j], cmap='viridis')
            plt.axis('off')
        plt.suptitle(layer_names[i], fontsize=16)
        plt.tight_layout()
        plt.show()




class TransformerModel(nn.Module):
    def __init__(self, d_model, n_head, num_enc, d_feed, dropout, activation, num_cls):
        super().__init__()
        self.encoder = nn.Transformer(d_model, 
                                      n_head,
                                      num_enc,
                                      0,
                                      d_feed,
                                      dropout,
                                      activation,
                                      batch_first = True).encoder

        self.fc = nn.LazyLinear(num_cls)

        self.linear0 = nn.LazyLinear(d_model)
        self.bn0 = nn.LazyBatchNorm1d()

    def forward(self, x):
        x = self.bn0(self.linear0(x)).relu()
        y = self.encoder(x)
        
        y = y.mean(dim=1)
        y = self.fc(y)

        # y = self.fc(y[:, -1])
        return y


class RNNModel(nn.Module):
    def __init__(self, RNN, input_size, hidden_size, num_layers, bidirectional, num_class):
        super().__init__()
        self.rnn = RNN(input_size = input_size, 
                        hidden_size = hidden_size, 
                        num_layers = num_layers, 
                        bidirectional = bidirectional,
                        batch_first = True)
        # hidden_size = hidden_size*2 if bidirectional else hidden_size
        # self.fc = nn.Linear(hidden_size, num_class)
        self.fc = nn.LazyLinear(num_class)

    def forward(self, x):
        output, hn= self.rnn(x)
        # print(output.shape, hn.shape)
        # y = self.fc(output[:, -1])
        y = self.fc(output)
        y = y.mean(dim=1)
        return y


class RNNModelReg(nn.Module):
    def __init__(self, RNN, input_size, hidden_size, num_layers, bidirectional):
        super().__init__()
        self.rnn = RNN(input_size = input_size, 
                        hidden_size = hidden_size, 
                        num_layers = num_layers, 
                        bidirectional = bidirectional,
                        batch_first = True)
        # hidden_size = hidden_size*2 if bidirectional else hidden_size
        # self.fc = nn.Linear(hidden_size, num_class)
        self.fc = nn.LazyLinear(1)

    def forward(self, x):
        output, hn= self.rnn(x)
        # print(output.shape, hn.shape)
        y = self.fc(output[:, -1])
        # y = self.fc(output)
        # y = y.mean(dim=1)
        return y



class CNNModel(nn.Module):
    def __init__(self, input_size, kernel_size, num_class):
        super().__init__()
        self.conv1 = nn.LazyConv1d(input_size[0], kernel_size[0], padding = 1)
        self.bn1 = nn.BatchNorm1d(input_size[0])

        self.conv2 = nn.LazyConv1d(input_size[1], kernel_size[1], padding = 1)
        self.bn2 = nn.BatchNorm1d(input_size[1])

        self.poll = nn.MaxPool1d(2, 2)

        self.fc = nn.LazyLinear(num_class)

    def forward(self, x):
        x = x.permute(0, 2, 1)

        y = self.bn1(self.conv1(x)).relu()
        y = self.bn2(self.conv2(y)).relu()
        y = self.poll(y)
        y = y.flatten(1)
 
        return self.fc(y)


class CNNLSTM(nn.Module):
    def __init__(self, input_size, cnn_hidden_size, lstm_hidden_size, num_layers, num_cls):
        super().__init__()

        self.conv1 = nn.Conv1d(input_size, cnn_hidden_size, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(cnn_hidden_size)

        self.conv2 = nn.Conv1d(cnn_hidden_size, cnn_hidden_size, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(cnn_hidden_size)

        self.pool = nn.MaxPool1d(2, 2)

        self.lstm = nn.LSTM(cnn_hidden_size, lstm_hidden_size, num_layers)

        self.fc = nn.LazyLinear(num_cls)

    def forward(self, x):
        x = x.permute(0, 2, 1)

        y = self.bn1(self.conv1(x)).relu()
        y = self.bn2(self.conv2(y)).relu()
        y = self.pool(y)

        y = y.permute(0, 2, 1)

        y, _ = self.lstm(y)
        y = self.fc(y)

        return y.mean(dim=1)


class CNNLSTMReg(nn.Module):
    def __init__(self, input_size, cnn_hidden_size, lstm_hidden_size, num_layers, bidirectional):
        super().__init__()
        self.conv = nn.Conv1d(input_size, cnn_hidden_size, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(cnn_hidden_size)

        self.lstm = nn.LSTM(cnn_hidden_size, lstm_hidden_size, num_layers, 
                            bidirectional = bidirectional, batch_first = True)

        self.fc = nn.LazyLinear(1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        
        y = self.bn(self.conv(x)).relu()
        y = y.permute(0, 2, 1)
        
        output, hn = self.lstm(y)
        y = self.fc(output[:, -1])
        
        return y 