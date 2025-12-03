# pylint: disable=too-many-locals
# pylint: disable-all

"""
high level support for doing this and that.
"""
import logging
import torch
from torchvision.transforms import ToTensor, Normalize, Compose
from torchvision.datasets import CIFAR10
from torch.utils.data import random_split, DataLoader,  Subset
import random
import numpy as np
# import matplotlib.pyplot as plt
from collections import defaultdict 

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ------------------------------- Dataset Preparation ------------------------------- #

def get_cifar(datapath: str = "./data"):
    """
    Download and return the CIFAR-10 dataset.
    """
    logging.info("Downloading CIFAR-10 dataset")
    transform = Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    trainset = CIFAR10(datapath, train=True, download=True, transform=transform)
    testset = CIFAR10(datapath, train=False, download=True, transform=transform)
    logging.info("CIFAR-10 dataset downloaded")
    return trainset, testset

def pixel_manipulation(image, epsilon=1):
    """
    Perform pixel manipulation on an image by adding random noise to simulate adversarial perturbation.
    """
    image = image.numpy()  # Convert image tensor to numpy array
    noise = np.random.normal(0, epsilon, image.shape)  # Gaussian noise
    perturbed_image = image + noise  # Add noise to the image
    perturbed_image = np.clip(perturbed_image, -1, 1)  # Clip pixel values to [-1, 1]
    return torch.tensor(perturbed_image)  # Convert back to tensor

def prepare_adversarial_data(train_subset, epsilon=1, mislabel_ratio=0.6):
    """
    Apply pixel manipulation and mislabel a portion of the data.
    """
    adversarial_data = []
    num_mislabel = int(len(train_subset) * mislabel_ratio)  # Number of samples to mislabel

    for idx, (image, label) in enumerate(train_subset):
        perturbed_image = pixel_manipulation(image, epsilon)  # Apply pixel manipulation

        if idx < num_mislabel:
            # Mislabel the data (change label to a random incorrect one)
            new_label = random.choice([l for l in range(10) if l != label])  # Ensure the new label is different
            adversarial_data.append((perturbed_image, new_label))
        else:
            adversarial_data.append((perturbed_image, label))  # Keep original label

    return adversarial_data

def prepare_adversarial_test_data(testset, epsilon=1):
    """
    Apply pixel manipulation to the entire test set.
    """
    adversarial_test_data = []
    for image, label in testset:
        perturbed_image = pixel_manipulation(image, epsilon)  # Apply pixel manipulation
        adversarial_test_data.append((perturbed_image, label))  # Keep the original label

    return adversarial_test_data

def preparedatasets2(num_clients: int, batch_size: int, val_ratio: float = 0.1):
    # import matplotlib.pyplot as plt
    from collections import defaultdict, Counter
    import random
    import numpy as np
    from torch.utils.data import DataLoader, random_split, Subset
    import torch

    logging.info(f"Preparing IID dataset for {num_clients} clients with batch size {batch_size} and validation ratio {val_ratio}")

    # Load CIFAR-10 dataset
    trainset, testset = get_cifar()

    # Group data by class
    class_to_indices = defaultdict(list)
    for idx, label in enumerate(trainset.targets):
        class_to_indices[label].append(idx)

    # Equal distribution of samples for each client
    client_indices = [[] for _ in range(num_clients)]
    for class_id, indices in class_to_indices.items():
        random.shuffle(indices)  # Shuffle indices for randomness

        # Split class indices equally among clients
        num_samples_per_client = len(indices) // num_clients
        for client_id in range(num_clients):
            client_indices[client_id].extend(indices[client_id * num_samples_per_client:(client_id + 1) * num_samples_per_client])

    trainloaders = []
    valloaders = []
    class_distributions = np.zeros((num_clients, 10))  # CIFAR-10 has 10 classes

    for client_id, indices in enumerate(client_indices):
        logging.info(f"Preparing data for client {client_id}")

        # Count samples per class for visualization
        client_labels = [trainset.targets[idx] for idx in indices]
        class_counts = Counter(client_labels)
        for class_id, count in class_counts.items():
            class_distributions[client_id, class_id] = count

        # Split client's data into training and validation sets
        num_total = len(indices)
        num_val = int(val_ratio * num_total)
        num_train = num_total - num_val
        train_indices, val_indices = random_split(indices, [num_train, num_val], torch.Generator().manual_seed(2023))

        train_subset = Subset(trainset, train_indices)
        val_subset = Subset(trainset, val_indices)

        # Create DataLoaders
        trainloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
        valloader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)

        trainloaders.append(trainloader)
        valloaders.append(valloader)

        logging.info(f"Client {client_id}: {num_train} training samples, {num_val} validation samples")

    # Prepare test DataLoader
    testloader = DataLoader(testset, batch_size=128, shuffle=False)
    logging.info("Test dataset prepared")

    # Plot Data Distribution
    # fig, ax = plt.subplots(figsize=(14, 7))
    # x = np.arange(num_clients)
    # bottom = np.zeros(num_clients)  # To stack the bar segments

    # colors = plt.cm.tab10(range(10))  # Use 'tab10' colormap for 10 classes
    # for class_id in range(10):
    #     ax.bar(x, class_distributions[:, class_id], bottom=bottom, label=f"Class {class_id}", color=colors[class_id])
    #     bottom += class_distributions[:, class_id]  # Update bottom for stacking

    # ax.set_xlabel('Clients')
    # ax.set_ylabel('Number of Instances')
    # ax.set_title('IID Data Distribution Across Clients')
    # ax.set_xticks(x)
    # ax.set_xticklabels([f"{i + 1}" for i in range(num_clients)])
    # ax.legend(title="Classes", bbox_to_anchor=(1.05, 1), loc='upper left')
    # plt.tight_layout()
    # plt.show()

    return trainloaders, valloaders, testloader



import torch
import logging
from torch.utils.data import random_split, DataLoader
# import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

import torch
import logging
from torch.utils.data import random_split, DataLoader
# import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

def preparedatasets2_non_iid(num_clients: int, batch_size: int, val_ratio: float = 0.1, epsilon: float = 0.1, attack_clients_ratio: float = 0.2):
    """
    Partition the CIFAR-10 dataset among clients in a non-iid fashion, ensuring each client gets data from all classes with varying amounts,
    and applying adversarial attacks to a subset of clients. The data distribution is deterministic.
    """
    logging.info(f"Preparing non-iid dataset for {num_clients} clients with batch size {batch_size} and validation ratio {val_ratio}")
    trainset, testset = get_cifar()

    # Get class indices
    class_indices = defaultdict(list)
    for idx, (_, label) in enumerate(trainset):
        class_indices[label].append(idx)

    for label in class_indices:
        np.random.seed(2023)
        np.random.shuffle(class_indices[label])

    client_data_indices = [[] for _ in range(num_clients)]
    np.random.seed(2023)  # Set seed for deterministic proportions
    for label in range(10):  # CIFAR-10 has 10 classes
        num_samples_per_class = len(class_indices[label])
        proportions = np.random.dirichlet(np.ones(num_clients))  # Generate proportions for each client
        split_indices = (proportions * num_samples_per_class).astype(int)

        current_index = 0
        for client_id in range(num_clients):
            client_data_indices[client_id].extend(class_indices[label][current_index:current_index + split_indices[client_id]])
            current_index += split_indices[client_id]

    trainsets = [torch.utils.data.Subset(trainset, indices) for indices in client_data_indices]
    logging.info(f"Train dataset partitioned into {num_clients} subsets in a non-iid fashion")

    trainloaders = []
    valloaders = []

    for idx, subset in enumerate(trainsets):
        num_total = len(subset)
        num_val = int(val_ratio * num_total)
        num_train = num_total - num_val
        train_subset, val_subset = random_split(subset, [num_train, num_val], torch.Generator().manual_seed(2023))

        trainloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
        valloader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)

        trainloaders.append(trainloader)
        valloaders.append(valloader)
        logging.info(f"{idx}: {num_train} training samples, {num_val} validation samples")

    globaltrainloader = DataLoader(trainset, batch_size, num_workers=1)
    testloader = DataLoader(testset, batch_size=128)
    logging.info("Test dataset prepared")

    # Visualize the class distribution per client
    # class_distributions = np.zeros((10, num_clients))
    # for client_id, indices in enumerate(client_data_indices):
    #     for idx in indices:
    #         _, label = trainset[idx]
    #         class_distributions[label, client_id] += 1

    # plt.figure(figsize=(14, 7))
    # colors = plt.cm.tab10(np.linspace(0, 1, 10))
    # for class_id in range(10):
    #     plt.bar(np.arange(num_clients), class_distributions[class_id], bottom=np.sum(class_distributions[:class_id], axis=0),
    #             color=colors[class_id], label=f'Class {class_id}')

    # plt.xlabel('Clients')
    # plt.ylabel('Instances')
    # plt.title('Non-IID Data Distribution Across Clients')
    # plt.xticks(range(num_clients), [f'{i+1}' for i in range(num_clients)])
    # plt.legend(title="Classes", bbox_to_anchor=(1.05, 1), loc='upper left')
    # plt.tight_layout()
    # plt.show()

    return trainloaders, valloaders, testloader




# ------------------------------- Visualization ------------------------------- #

# def visualize_data(dataloader, num_samples=5):
#     """
#     Visualize a few samples from a dataloader.
#     """
#     for images, labels in dataloader:
#         for i in range(num_samples):
#             plt.imshow(images[i].permute(1, 2, 0))  # Convert to HWC format for RGB images
#             plt.title(f"Label: {labels[i].item()}")
#             plt.axis("off")
#             plt.show()
#         break

# ------------------------------- Model Evaluation ------------------------------- #

def evaluate_with_adversarial_test_data(model, testset, epsilon=0.1):
    """
    Evaluate the model on adversarial test data.
    """
    adversarial_test_data = prepare_adversarial_test_data(testset, epsilon)  # Prepare adversarial test data
    testloader = DataLoader(adversarial_test_data, batch_size=128)

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in testloader:
            output = model(images)
            _, predicted = torch.max(output, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    print(f'Accuracy on adversarial test set: {accuracy * 100:.2f}%')
    return accuracy

# Example usage
if __name__ == "__main__":
    # Assume you have a model and training loop elsewhere
    model = ...  # Your trained model
    testset = CIFAR10("./data", train=False, download=True, transform=Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]))  # Test dataset

    # Evaluate on adversarial test data
    preparedatasets2_non_iid(30,30)
    # evaluate_with_adversarial_test_data(model, testset, epsilon=0.1)
