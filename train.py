import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from model import DigitClassifier
from dataloader import get_dataloaders


def train(model, dataloader, optimizer, loss_fn):
    model.train()
    losses = []

    for data, target in dataloader:
        optimizer.zero_grad()
        loss = loss_fn(model(data), target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return sum(losses) / len(losses)


def evaluate(model, dataloader, loss_fn):
    model.eval()
    losses = []
    samples = 0
    correct_predictions = 0

    with torch.no_grad():
        for data, target in dataloader:
            outputs = model(data)
            loss = loss_fn(outputs, target)
            predictions = torch.argmax(outputs, dim=1)
            correct_predictions += (predictions == target).sum().item()
            samples += target.size(0)
            losses.append(loss.item())

    accuracy = correct_predictions / samples * 100

    return accuracy, sum(losses) / len(losses)


def get_predictions(model, dataloader):
    model.eval()
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for data, target in dataloader:
            outputs = model(data)
            all_predictions.extend(torch.argmax(outputs, dim=1).tolist())
            all_targets.extend(target.tolist())

    return all_targets, all_predictions


def plot_learning_curve(train_losses, val_losses):
    plt.plot(train_losses, label="train loss")
    plt.plot(val_losses, label="val loss")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()


def main():
    train_loader, val_loader, test_loader = get_dataloaders()
    torch.manual_seed(25)
    model = DigitClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.001)
    loss_fn = nn.CrossEntropyLoss()

    train_losses = []
    val_losses = []

    for epoch in range(60):
        avg_loss = train(model, train_loader, optimizer, loss_fn)
        val_acc, val_loss = evaluate(model, val_loader, loss_fn)
        train_losses.append(avg_loss)
        val_losses.append(val_loss)
        print(f"Epoch {epoch:02d} - loss: {avg_loss:.4f} - val_loss: {val_loss:.4f} - val_acc: {val_acc:.1f}%")

    test_acc, test_loss = evaluate(model, test_loader, loss_fn)
    print(f"Test - loss: {test_loss:.4f} - acc: {test_acc:.1f}%")

    targets, predictions = get_predictions(model, test_loader)
    print(confusion_matrix(targets, predictions))

    plot_learning_curve(train_losses, val_losses)

if __name__ == "__main__":
    main()