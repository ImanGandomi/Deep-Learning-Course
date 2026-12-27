from multiprocessing import reduction
import torch.nn.functional as F

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
        

def loss_fn_kd(student_output, labels, teacher_output, T, alpha):
    loss_1 = F.kl_div(F.log_softmax(student_output/T, dim=1),
                      F.softmax(teacher_output/T, dim=1),
                      reduction="batchmean") * (alpha * T**2)

    loss_2 = F.cross_entropy(student_output, labels)* (1 - alpha)

    return loss_1 + loss_2

