import glob
import torch
import numpy as np

def hardataset(phase):
    x = []
    data_dir = f"./Data/UCI HAR Dataset/{phase}/Inertial Signals/*"
    for file in glob.glob(data_dir):
        x.append(np.loadtxt(file))
    y = np.loadtxt(f"Data/UCI HAR Dataset/{phase}/y_{phase}.txt")

    x_t = torch.FloatTensor(np.array(x)).permute(1, 2, 0)
    y_t = torch.LongTensor(y) - 1

    return x_t, y_t




x_train, y_train = hardataset("train")
x_test, y_test= hardataset("test")