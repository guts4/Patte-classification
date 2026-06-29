import argparse
import math
import random
from pathlib import Path

import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset


class CustomDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {self.root_dir}")
        self.images = sorted(
            f.name for f in self.root_dir.iterdir()
            if f.is_file() and f.suffix.lower() == ".png"
        )

    @staticmethod
    def label_from_filename(filename):
        return 1 if Path(filename).name.upper().startswith("PR") else 0

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.root_dir / self.images[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = self.label_from_filename(self.images[idx])
        return image, label


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_densenet201(num_classes=2, pretrained=True):
    if hasattr(models, "DenseNet201_Weights"):
        weights = models.DenseNet201_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet201(weights=weights)
    else:
        model = models.densenet201(pretrained=pretrained)
    num_ftrs = model.classifier.in_features
    model.classifier = torch.nn.Linear(num_ftrs, num_classes)
    return model


def split_indices_by_class(dataset, val_ratio, seed):
    class_indices = [[] for _ in range(2)]
    for idx, filename in enumerate(dataset.images):
        label = dataset.label_from_filename(filename)
        class_indices[label].append(idx)

    train_indices, val_indices = [], []
    rng = random.Random(seed)
    for indices in class_indices:
        shuffled = indices[:]
        rng.shuffle(shuffled)
        val_count = max(1, math.ceil(len(shuffled) * val_ratio))
        val_indices.extend(shuffled[:val_count])
        train_indices.extend(shuffled[val_count:])

    return train_indices, val_indices


def train(model, train_loader, val_loader, criterion, optimizer, num_epochs, device, output_path):
    best_loss = float("inf")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        train_loss = running_loss / len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
        val_loss = val_loss / len(val_loader.dataset)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}], "
            f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), output_path)

    print(f"Finished training. Best model saved to {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train SAG or COR classification model.")
    parser.add_argument("--view", choices=["SAG", "COR"], default="SAG", help="Image view to train.")
    parser.add_argument("--data-root", type=Path, default=Path("data") / "predict_masks")
    parser.add_argument("--results-root", type=Path, default=Path("."))
    parser.add_argument("--num-runs", type=int, default=10)
    parser.add_argument("--num-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    return parser.parse_args()


def run_experiment(args):
    view = args.view
    train_path = args.data_root / view / "train"
    weight_dir = args.results_root / f"results_{view}" / "weights" / view

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Training view: {view}")

    for seed in range(1, args.num_runs + 1):
        print("\n" + "=" * 60)
        print(f"STARTING RUN WITH SEED: {seed}")
        print("=" * 60)

        set_seed(seed)

        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomHorizontalFlip(),
        ])
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        train_source = CustomDataset(root_dir=train_path, transform=train_transform)
        val_source = CustomDataset(root_dir=train_path, transform=val_transform)
        train_indices, val_indices = split_indices_by_class(train_source, args.val_ratio, seed)

        train_dataset = Subset(train_source, train_indices)
        val_dataset = Subset(val_source, val_indices)

        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
        )
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

        model = build_densenet201(pretrained=True).to(device)
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.001,
            momentum=0.9,
            weight_decay=5e-4,
        )

        output_path = weight_dir / f"best_model_seed_{seed}.pth"
        train(
            model,
            train_loader,
            val_loader,
            criterion,
            optimizer,
            num_epochs=args.num_epochs,
            device=device,
            output_path=output_path,
        )


if __name__ == "__main__":
    run_experiment(parse_args())
