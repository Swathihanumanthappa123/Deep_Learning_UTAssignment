import torch
import torch.nn as nn
import torch.optim as optim

from homework.models import Classifier, save_model
from homework.datasets.classification_dataset import load_data

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    train_path = "classification_data/train"
    val_path = "classification_data/val"

    batch_size = 64
    lr = 1e-3
    epochs = 6

    train_loader = load_data(
        dataset_path=train_path,
        transform_pipeline="aug",
        return_dataloader=True,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = load_data(
        dataset_path=val_path,
        transform_pipeline="default",
        return_dataloader=True,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = Classifier(in_channels=3, num_classes=6).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        avg_loss = total_loss / len(train_loader)
        print(f"[Epoch {epoch+1}/{epochs}] Train Loss: {avg_loss:.4f} | Train Acc: {train_acc:.4f}")

        model.eval()
        correct, total = 0, 0
        with torch.inference_mode():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                correct += (outputs.argmax(1) == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total
        print(f"           Validation Acc: {val_acc:.4f}\n")

        scheduler.step()

    path = save_model(model)
    print(f"Model saved to: {path}")


if __name__ == "__main__":
    main()
