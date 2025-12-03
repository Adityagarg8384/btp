# pylint: disable=too-many-locals
# pylint: disable-all

"""
Custom CNN model with training, testing, and parameter extraction functions.
Equivalent to a Keras Sequential CNN using PyTorch.
"""

import logging
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class CustomCNN(nn.Module):
    """CNN architecture equivalent to the Keras Sequential model."""
    def __init__(self, num_classes: int = 1) -> None:
        super().__init__()

        # Feature extraction layers
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=0),
            nn.ReLU(),
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 36, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(36, 64, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        self.dropout1 = nn.Dropout(p=0.25)

        self.fc1 = nn.Linear(128 * 26 * 26, 64)
        self.relu = nn.ReLU()
        self.dropout2 = nn.Dropout(p=0.25)
        self.fc2 = nn.Linear(64, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.dropout1(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

def train(net: nn.Module, trainloader: DataLoader, optimizer: torch.optim.Optimizer, epochs: int, device: str):
    """Train the CNN model (handles binary classification robustly)."""
    criterion = nn.BCEWithLogitsLoss() if net.fc2.out_features == 1 else nn.CrossEntropyLoss()

    net.train()
    net.to(device)
    logging.info("Training started")

    for epoch in range(epochs):
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, labels in trainloader:
            images = images.to(device).float()
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = net(images)  # raw logits for BCEWithLogitsLoss

            if net.fc2.out_features == 1:
                # Ensure shape (B,1) float for loss, and (B,) long for accuracy comparison
                labels_proc_loss = labels.float().unsqueeze(1)   # (B,1)
                loss = criterion(outputs, labels_proc_loss)
                preds = (torch.sigmoid(outputs).view(-1) > 0.5).long()  # (B,)
                labels_for_acc = labels.view(-1).long()
            else:
                # Multi-class case: CrossEntropy expects (B,C) and labels (B,) long
                labels_proc_loss = labels.long().squeeze()
                loss = criterion(outputs, labels_proc_loss)
                _, preds = torch.max(outputs.data, 1)
                labels_for_acc = labels_proc_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()

            running_loss += loss.item()
            running_total += labels_for_acc.size(0)
            running_correct += (preds == labels_for_acc).sum().item()

        avg_loss = running_loss / max(1, len(trainloader))
        accuracy = (running_correct / running_total) if running_total > 0 else 0.0
        logging.info(f"Epoch [{epoch + 1}/{epochs}] Loss: {avg_loss:.4f} Acc: {accuracy:.4f}")

    logging.info("Training completed")


def test(net: nn.Module, testloader: DataLoader, device: str) -> Tuple[float, float]:
    """Evaluate the CNN model."""
    criterion = nn.BCEWithLogitsLoss() if net.fc2.out_features == 1 else nn.CrossEntropyLoss()
    net.eval()
    net.to(device)
    logging.info("Testing started")

    correct, total, loss = 0, 0, 0.0

    with torch.no_grad():
        for images, labels in testloader:
            images = images.to(device).float()
            labels = labels.to(device)

            outputs = net(images)

            # Binary case: BCEWithLogitsLoss expects (B, 1) logits and float labels
            if net.fc2.out_features == 1:
                labels_proc = labels.float().unsqueeze(1).to(device)  # (B,1)
                batch_loss = criterion(outputs, labels_proc)
                predicted = (torch.sigmoid(outputs) > 0.5).long()  # (B,1)
                total += labels_proc.size(0)
                correct += (predicted == labels_proc.long()).sum().item()
            else:
                # Multi-class: CrossEntropyLoss expects outputs shape (B, C) and labels shape (B,) long
                labels_proc = labels.long().squeeze().to(device)  # (B,)
                batch_loss = criterion(outputs, labels_proc)
                _, predicted = torch.max(outputs.data, 1)
                total += labels_proc.size(0)
                correct += (predicted == labels_proc).sum().item()

            loss += batch_loss.item()

    accuracy = (correct / total) if total > 0 else 0.0
    logging.info(f"Test Loss: {loss:.3f}, Accuracy: {accuracy:.3f}")
    return loss, accuracy



def models_to_parameters(model: nn.Module):
    """Convert model weights to Flower-compatible parameters for Federated Learning."""
    from flwr.common.parameter import ndarrays_to_parameters
    ndarrays = [val.cpu().numpy() for _, val in model.state_dict().items()]
    parameters = ndarrays_to_parameters(ndarrays)
    logging.info("Extracted model parameters for federated learning")
    return parameters