import logging
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple
from flwr.common import Scalar  
import torch
import flwr as fl
import numpy as np
import torch.nn.functional as F
import concurrent.futures
from model.model import SmallCNN, train, test


BITS = 10      

def rand_k_indices(d: int, k: int, rng: Optional[np.random.Generator]=None):
    if rng is None:
        rng = np.random.default_rng()
    return np.sort(rng.choice(d, size=k, replace=False))

def top_k_indices(vec: np.ndarray, k: int):
    if k >= vec.size:
        return np.arange(vec.size)
    idx = np.argpartition(np.abs(vec), -k)[-k:]
    return np.sort(idx)

def sparsify(vec: np.ndarray, k: int, mode: str='rand', rng: Optional[np.random.Generator]=None) -> Tuple[np.ndarray, np.ndarray]:
    if mode == 'rand':
        idx = rand_k_indices(vec.size, k, rng)
    elif mode == 'topk':
        idx = top_k_indices(vec, k)
    else:
        raise ValueError("mode must be 'rand' or 'topk'")
    return idx, vec[idx].astype(np.float32)


class FlowerClient(fl.client.NumPyClient):
    def __init__(self, trainloader, valloader, num_classes) -> None:
        super().__init__()

        self.trainloader = trainloader
        self.valloader = valloader

        self.model = SmallCNN(num_classes)

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.residual = [torch.zeros_like(p.data) for p in self.model.parameters()]

        logging.info(f"FlowerClient initialized with device {self.device}")

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.Tensor(v).to(self.device) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)
        logging.info("Model parameters set")

    def get_parameters(self, config: Dict[str, Scalar]):
        logging.info("Getting model parameters")
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def fit(self, parameters,  traindata):
        local_parameters = list(parameters)

        self.set_parameters(parameters)

        lr, momentum, epochs = 0.01, 0.9, 1
        logging.info(f"Training with lr={lr}, momentum={momentum}, epochs={epochs}")

        optim = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=momentum)
        train(self.model, self.trainloader, optim, epochs, self.device)

        compressed_updates = []
        rng = np.random.default_rng()

        for i, (param, res) in enumerate(zip(self.model.parameters(), self.residual)):
            
            delta = param.data.cpu().numpy() - local_parameters[i]

            u = delta + res.cpu().numpy()

            u_flat = u.flatten()

            
            k = max(1, int(0.5 * u_flat.size))  
            idx, vals = sparsify(u_flat, k, mode='topk', rng=rng)

            scale = max(1e-12, np.max(np.abs(vals)))
            L = (1 << BITS) - 1

            u_mapped = (vals + scale) * (L / (2.0 * scale))
            flo = np.floor(u_mapped)
            prob = u_mapped - flo
            rand_noise = rng.random(size=u_mapped.shape)
            qvals = flo + (rand_noise < prob).astype(np.float32)
            qvals = np.clip(qvals, 0, L).astype(np.int64)

            recon = (qvals.astype(np.float32) * (2.0 * scale) / L) - scale

            full_recon_flat = np.zeros_like(u_flat, dtype=np.float32)
            if idx.size > 0:
                full_recon_flat[idx] = recon

            full_recon = full_recon_flat.reshape(u.shape)

            
            res_update = torch.from_numpy((u - full_recon).astype(np.float32)).to(res.device)

            res.data.copy_(res_update)

            compressed_updates.append((idx, qvals, float(scale)))

        return compressed_updates

    def evaluate(self, parameters: List[np.ndarray]):
        logging.info("Starting evaluation")
        self.set_parameters(parameters)
        loss, accuracy = test(self.model, self.valloader, self.device)
        logging.info(f"Evaluation completed with loss={loss}, accuracy={accuracy}")
        return loss, accuracy


def trainclient(trainloader, valloader, weights, num_classes):
    client = FlowerClient(trainloader, valloader, num_classes)
    client.set_parameters(weights)
    return client.fit(weights, trainloader)
