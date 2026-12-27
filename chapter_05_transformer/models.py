import torch.nn as nn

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