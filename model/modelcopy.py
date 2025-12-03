# pylint: disable=too-many-locals
# pylint: disable-all

"""
High level support for doing this and that.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Tuple

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# class BasicBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, stride=1):
#         super(BasicBlock, self).__init__()
        
#         self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
#         self.bn1 = nn.BatchNorm2d(out_channels)
#         self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
#         self.bn2 = nn.BatchNorm2d(out_channels)
        
#         self.shortcut = nn.Sequential()
#         if stride != 1 or in_channels != out_channels:
#             self.shortcut = nn.Sequential(
#                 nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
#                 nn.BatchNorm2d(out_channels)
#             )
        
#     def forward(self, x):
#         out = F.relu(self.bn1(self.conv1(x)))
#         out = self.bn2(self.conv2(out))
#         out += self.shortcut(x)
#         return F.relu(out)

# class ImprovedCNN(nn.Module):
#     def __init__(self, num_classes):
#         super(ImprovedCNN, self).__init__()
        
#         self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
#         self.bn1 = nn.BatchNorm2d(16)
        
#         self.layer1 = BasicBlock(16, 32, stride=2)
#         self.layer2 = BasicBlock(32, 64, stride=2)
        
#         self.fc = nn.Linear(64 * 8 * 8, num_classes)
        
#     def forward(self, x):
#         out = F.relu(self.bn1(self.conv1(x)))
#         out = self.layer1(out)
#         out = self.layer2(out)
#         out = torch.flatten(out, 1)
#         out = self.fc(out)
#         return out

class ConvBlock(nn.Module):
    """Two conv layers + BN + ReLU + MaxPool"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)  # halves H and W
        )

    def forward(self, x):
        return self.block(x)

class ImprovedCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        # input: 3 x H x W (CIFAR: 3x32x32)
        self.layer1 = ConvBlock(3, 64)    # -> 64 x H/2 x W/2
        self.layer2 = ConvBlock(64, 128)  # -> 128 x H/4 x W/4
        self.layer3 = ConvBlock(128, 256) # -> 256 x H/8 x W/8

        # global pooling makes the model robust to the exact spatial size
        self.pool = nn.AdaptiveAvgPool2d((1, 1))  # -> 256 x 1 x 1
        self.dropout = nn.Dropout(p=0.5)
        self.fc = nn.Linear(256, num_classes)

        # init
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x)                  # (N, 256, 1, 1)
        x = x.view(x.size(0), -1)         # (N, 256)
        x = self.dropout(x)
        x = self.fc(x)                    # (N, num_classes)
        return x


# class SmallCNN(nn.Module):
#     def __init__(self, num_classes: int) -> None:
#         super(SmallCNN, self).__init__()

#         # MNIST is 1-channel (grayscale), input size 28x28
#         self.conv1 = nn.Conv2d(1, 8, kernel_size=3)   # -> 26x26
#         self.pool  = nn.MaxPool2d(2, 2)               # -> 13x13
#         self.conv2 = nn.Conv2d(8, 16, kernel_size=3)  # -> 11x11
#         self.pool2 = nn.MaxPool2d(2, 2)               # -> 5x5

#         # after conv/pool final feature-map: 16 channels * 5 * 5
#         self.fc1 = nn.Linear(16 * 5 * 5, 64)
#         self.fc2 = nn.Linear(64, num_classes)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         x = self.pool(F.relu(self.conv1(x)))
#         x = self.pool2(F.relu(self.conv2(x)))

#         x = x.view(x.size(0), -1)  # flatten
#         x = F.relu(self.fc1(x))
#         x = self.fc2(x)
#         return x

def train(net: nn.Module, trainloader: DataLoader, optimizer: torch.optim.Optimizer, epochs: int, device: str):
    criterion= torch.nn.CrossEntropyLoss()
    net.train()
    net.to(device)
    # gradients=[]
    print("started")
    # accumulated_gradients=None
    for epoch in range(10):
        running_loss= 0.0
        print("Starting the epoch")
        for i, (images, labels) in enumerate(trainloader, 0):
            images, labels= images.to(device).float(), labels.to(device)
            optimizer.zero_grad()
            outputs= net(images)
            loss= criterion(outputs, labels)
            loss.backward()

            # if accumulated_gradients is None:
            #     accumulated_gradients = {name: param.grad.clone() for name, param in net.named_parameters()}
            # else:
            #     for name, param in accumulated_gradients.items():
            #         if param.grad is not None:
            #             accumulated_gradients[name] += param.grad 

            optimizer.step()

            running_loss+= loss.item()

            # if i%100==99:
            #     logging.info(f"[Epoch {epoch + 1}, Batch {i + 1}] loss: {running_loss / 100:.3f}")
            #     running_loss=0.0
            
    logging.info("Finished training")
    # return accumulated_gradients

def test(net: nn.Module, testloader: DataLoader, device: str)-> Tuple[float, float]:
    logging.info("Starting evaluation")
    criterion= torch.nn.CrossEntropyLoss()
    correct, total, loss= 0, 0, 0.0
    net.eval()
    net.to(device)


    for data in testloader:
        images, labels= data[0].to(device).float(), data[1].to(device)
        outputs= net(images)
        batch_loss = criterion(outputs, labels)
        loss += batch_loss.item()
        batch_loss.backward()

       
        _, predicted= torch.max(outputs.data, 1)
        total+= labels.size(0)
        correct+= (predicted==labels).sum().item()
    
    accuracy= correct/total
    logging.info(f"Test loss: {loss:.3f}, Accuracy: {accuracy:.3f}")
    return loss, accuracy

def models_to_parameters(model: nn.Module):
    from flwr.common.parameter import ndarrays_to_parameters
    ndarrays = [val.cpu().numpy() for _, val in model.state_dict().items()]
    parameters = ndarrays_to_parameters(ndarrays)
    logging.info("Extracting parameters")
    return parameters
