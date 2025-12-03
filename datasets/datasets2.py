import logging
import torch
from torchvision.datasets import CIFAR10, MNIST
from torch.utils.data import DataLoader, Subset, random_split
from torchvision.transforms import ToTensor
import numpy as np
import random
from collections import defaultdict, Counter

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# ------------------------------- Simple CIFAR & MNIST Loader (No Transforms) ------------------------------- #

def get_cifar(datapath: str = "./data"):
    """
    Download and return the CIFAR-10 dataset WITHOUT any transformations.
    """
    logging.info("Downloading CIFAR-10 dataset (no transforms)")
    transform = ToTensor()
    trainset = CIFAR10(datapath, train=True, download=True, transform=transform)
    testset = CIFAR10(datapath, train=False, download=True, transform=transform)
    logging.info("CIFAR-10 dataset downloaded (no normalization or augmentation)")
    return trainset, testset


def get_mnist(datapath: str = "./data"):
    """
    Download and return the MNIST dataset WITHOUT any transformations.
    """
    logging.info("Downloading MNIST dataset (no transforms)")
    transform = ToTensor()
    trainset = MNIST(datapath, train=True, download=True, transform=transform)
    testset = MNIST(datapath, train=False, download=True, transform=transform)
    logging.info("MNIST dataset downloaded (no normalization or augmentation)")
    return trainset, testset


# ------------------------------- IID Data Split ------------------------------- #

def preparedatasets2(num_clients: int, batch_size: int, val_ratio: float = 0.1):
    """
    IID partitioning of CIFAR-10 dataset across num_clients (NO transforms).
    """
    logging.info(f"Preparing IID dataset for {num_clients} clients with batch size {batch_size}")
    trainset, testset = get_cifar(datapath="./data")

    # Build class -> indices
    class_to_indices = defaultdict(list)
    for idx, label in enumerate(trainset.targets):
        class_to_indices[int(label)].append(int(idx))

    # Split classes evenly across clients
    client_indices = [[] for _ in range(num_clients)]
    for class_id, indices in class_to_indices.items():
        random.shuffle(indices)
        splits = np.array_split(np.array(indices), num_clients)
        for client_id, part in enumerate(splits):
            client_indices[client_id].extend(part.tolist())

    trainloaders, valloaders = [], []
    for client_id, indices in enumerate(client_indices):
        logging.info(f"Preparing data for client {client_id} (total {len(indices)} samples)")
        random.shuffle(indices)

        num_total = len(indices)
        num_val = int(val_ratio * num_total)
        num_train = num_total - num_val

        train_idx = indices[:num_train]
        val_idx = indices[num_train:num_train + num_val]

        train_subset = Subset(trainset, train_idx)
        val_subset = Subset(trainset, val_idx)

        trainloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        valloader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

        trainloaders.append(trainloader)
        valloaders.append(valloader)

    testloader = DataLoader(testset, batch_size=128, shuffle=False)
    logging.info("Test dataset prepared (no transforms)")
    return trainloaders, valloaders, testloader


# ------------------------------- Non-IID Data Split ------------------------------- #

def preparedatasets2_non_iid(num_clients: int, batch_size: int, val_ratio: float = 0.1):
    """
    Non-IID partitioning of CIFAR-10 across clients (NO transforms).
    """
    logging.info(f"Preparing non-IID dataset for {num_clients} clients with batch size {batch_size}")
    trainset, testset = get_cifar(datapath="./data")

    # Get class indices
    class_indices = defaultdict(list)
    for idx, (_, label) in enumerate(trainset):
        class_indices[label].append(idx)

    for label in class_indices:
        random.shuffle(class_indices[label])

    client_data_indices = [[] for _ in range(num_clients)]
    for label in range(10):
        num_samples = len(class_indices[label])
        proportions = np.random.dirichlet(np.ones(num_clients))
        split_indices = (proportions * num_samples).astype(int)

        current = 0
        for cid in range(num_clients):
            client_data_indices[cid].extend(class_indices[label][current:current + split_indices[cid]])
            current += split_indices[cid]

    trainloaders, valloaders = [], []
    for cid, indices in enumerate(client_data_indices):
        num_total = len(indices)
        num_val = int(val_ratio * num_total)
        num_train = num_total - num_val

        train_subset, val_subset = random_split(
            Subset(trainset, indices), [num_train, num_val], torch.Generator().manual_seed(42)
        )
        trainloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        valloader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

        trainloaders.append(trainloader)
        valloaders.append(valloader)

    testloader = DataLoader(testset, batch_size=128, shuffle=False)
    logging.info("Test dataset prepared (no transforms)")
    return trainloaders, valloaders, testloader


if __name__ == "__main__":
    trainloaders, valloaders, testloader = preparedatasets2(5, 32)
    print("Sample batch shapes:", next(iter(trainloaders[0]))[0].shape)
