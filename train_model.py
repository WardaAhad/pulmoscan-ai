import os
import copy
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models

def train_model(data_dir="dataset", output_dir="model", epochs=5, batch_size=32, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training DenseNet-121 on device: {device}")

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    if not os.path.exists(train_dir):
        print(f"Training directory '{train_dir}' does not exist.")
        print("Expected layout: dataset/train/{NORMAL,PNEUMONIA} and optional dataset/val/{NORMAL,PNEUMONIA}")
        return

    # Data Transforms
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # Load Datasets
    image_datasets = {
        'train': datasets.ImageFolder(train_dir, data_transforms['train'])
    }
    if os.path.exists(val_dir):
        image_datasets['val'] = datasets.ImageFolder(val_dir, data_transforms['val'])

    num_workers = 0 if os.name == "nt" else 2
    dataloaders = {
        x: torch.utils.data.DataLoader(
            image_datasets[x],
            batch_size=batch_size,
            shuffle=(x == 'train'),
            num_workers=num_workers
        )
        for x in image_datasets.keys()
    }

    print(f"[*] Loaded {len(image_datasets['train'])} training images across classes: {image_datasets['train'].classes}")

    # Model Initialization (Transfer Learning with DenseNet-121)
    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Linear(num_ftrs, 2)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Training Loop (track best validation accuracy if val split is available)
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch+1}/{epochs} ---")

        for phase in dataloaders.keys():
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(image_datasets[phase])
            epoch_acc = running_corrects.double() / len(image_datasets[phase])

            print(f"[{phase.upper()}] Loss: {epoch_loss:.4f} | Acc: {epoch_acc * 100:.2f}%")

            if phase == 'val' and epoch_acc >= best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

    if 'val' in dataloaders:
        model.load_state_dict(best_model_wts)
        print(f"\n[*] Restored best validation weights (Val Acc: {best_acc * 100:.2f}%)")

    # Save Model Weights
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "xray_densenet121.pth")
    torch.save(model.state_dict(), save_path)
    print(f"\n[+] Training complete! DenseNet-121 weights saved to: {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PulmoScan AI DenseNet-121 Model")
    parser.add_argument("--data_dir", type=str, default="dataset", help="Path to dataset root folder")
    parser.add_argument("--output_dir", type=str, default="model", help="Path to output model directory")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    args = parser.parse_args()

    train_model(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )
