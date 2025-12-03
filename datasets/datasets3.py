import logging
import os
import random
import numpy as np
from collections import defaultdict

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.transforms import ToTensor
from torchvision import transforms


def preparedatasets2(num_clients: int, batch_size: int):
    """
    Prepare train, val, and test DataLoaders from folders.
    Each client gets an IID subset of the training and validation data.
    
    Expected folder structure:
        ./train/class1, ./train/class2, ...
        ./val/class1,   ./val/class2,   ...
        ./test/class1,  ./test/class2,  ...

    Returns:
        trainloaders: [DataLoader] list for each client
        valloaders:   [DataLoader] list for each client
        testloader:   single DataLoader for testing
    """

    logging.info(f"Preparing datasets for {num_clients} clients (batch size {batch_size})")

    if not os.path.isdir("./traindata"):
        raise FileNotFoundError("Missing './train' folder.")
    if not os.path.isdir("./valdata"):
        raise FileNotFoundError("Missing './val' folder.")
    if not os.path.isdir("./testdata"):
        raise FileNotFoundError("Missing './test' folder.")

    # transform = ToTensor()  # Only convert to Tensor, no normalization or resize

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    trainset = ImageFolder(root="./traindata/train", transform=transform)
    valset = ImageFolder(root="./valdata/val", transform=transform)
    testset = ImageFolder(root="./testdata/test", transform=transform)

    logging.info(f"Train images: {len(trainset)} | Val images: {len(valset)} | Test images: {len(testset)}")

    class_to_indices = defaultdict(list)
    for idx, label in enumerate(trainset.targets):
        class_to_indices[int(label)].append(int(idx))

    # print("\n🔍 Class to index mapping (train):")
    # for class_name, label in trainset.class_to_idx.items():
    #     print(f"   → '{class_name}' is assigned label {label}")
    

    client_indices = [[] for _ in range(num_clients)]
    for class_id, indices in class_to_indices.items():
        random.shuffle(indices)
        splits = np.array_split(np.array(indices), num_clients)
        for client_id, part in enumerate(splits):
            client_indices[client_id].extend(part.tolist())

    val_class_to_indices = defaultdict(list)
    for idx, label in enumerate(valset.targets):
        val_class_to_indices[int(label)].append(int(idx))

    val_client_indices = [[] for _ in range(num_clients)]
    for class_id, indices in val_class_to_indices.items():
        random.shuffle(indices)
        splits = np.array_split(np.array(indices), num_clients)
        for client_id, part in enumerate(splits):
            val_client_indices[client_id].extend(part.tolist())

    trainloaders, valloaders = [], []

    for client_id in range(num_clients):
        train_subset = Subset(trainset, client_indices[client_id])
        val_subset = Subset(valset, val_client_indices[client_id])

        trainloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        valloader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

        trainloaders.append(trainloader)
        valloaders.append(valloader)

    testloader = DataLoader(testset, batch_size=128, shuffle=False)

    logging.info("Datasets prepared successfully (using ImageFolder + ToTensor only).")

    return trainloaders, valloaders, testloader
