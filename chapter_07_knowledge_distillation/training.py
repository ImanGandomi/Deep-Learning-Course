from metrics import AverageMeter
from tqdm import tqdm
import torch


def train_one_epoch(model, train_loader, loss_fn, optimizer, device):
    loss_train = AverageMeter()
    corrects = 0
    total = 0
    model.train()
    with tqdm(train_loader, unit="batch") as tepoch:
        for x_batch, y_batch in tepoch:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            y_pred = model(x_batch)

            loss = loss_fn(y_pred, y_batch)

            loss.backward()
            # torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)

            optimizer.step()
            optimizer.zero_grad()

            loss_train.update(loss.item())
            corrects += torch.sum(y_pred.argmax(dim=1) == y_batch)
            total += y_batch.size(0)

            tepoch.set_postfix(loss = loss_train.avg)

        acc_train = 100 * corrects / total

    return model, loss_train.avg, acc_train

def evaluation(model, valid_loader, loss_fn, device):
    model.eval()
    loss_valid = AverageMeter()
    corrects = 0
    total = 0
    with torch.no_grad():
        for x_batch, y_batch in valid_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            y_pred = model(x_batch)

            loss = loss_fn(y_pred, y_batch)

            loss_valid.update(loss.item())
            corrects += torch.sum(y_pred.argmax(dim=1) == y_batch)
            total += y_batch.size(0)

        acc_valid = 100 * corrects / total

    return loss_valid.avg, acc_valid


def train_one_epoch_kd(student, teacher, train_loader, loss_fn, optimizer, device):
    loss_train = AverageMeter()
    corrects = 0
    total = 0
    student.train()
    with tqdm(train_loader, unit="batch") as tepoch:
        for x_batch, y_batch in tepoch:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            y_pred = student(x_batch)
            with torch.no_grad():
                y_pred_teacher = teacher(x_batch)

            loss = loss_fn(y_pred, y_batch, y_pred_teacher, T=10, alpha=0.6)

            loss.backward()
            # torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)

            optimizer.step()
            optimizer.zero_grad()

            loss_train.update(loss.item())
            corrects += torch.sum(y_pred.argmax(dim=1) == y_batch)
            total += y_batch.size(0)

            tepoch.set_postfix(loss = loss_train.avg)

        acc_train = 100 * corrects / total

    return student, loss_train.avg, acc_train



def train_one_epoch_reg(model, train_loader, loss_fn, optimizer, device):
    loss_train = AverageMeter()
    train_mae = 0
    model.train()
    with tqdm(train_loader, unit="batch") as tepoch:
        for x_batch, y_batch in tepoch:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            y_pred = model(x_batch)

            loss = loss_fn(y_pred, y_batch)

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            loss_train.update(loss.item())
            mae_batch = torch.mean(torch.abs(y_pred - y_batch)).item()
            train_mae += mae_batch

            tepoch.set_postfix(loss = loss_train.avg)

        train_mae /= len(train_loader)

    return model, loss_train.avg, train_mae

def evaluation_reg(model, valid_loader, loss_fn, device):
    model.eval()
    loss_valid = AverageMeter()
    val_mae = 0
    with torch.no_grad():
        for x_batch, y_batch in valid_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            y_pred = model(x_batch)

            loss = loss_fn(y_pred, y_batch)

            loss_valid.update(loss.item())
            mae_batch = torch.mean(torch.abs(y_pred - y_batch)).item()
            val_mae += mae_batch

        val_mae /= len(valid_loader)

    return loss_valid.avg, val_mae