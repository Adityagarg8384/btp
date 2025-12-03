from collections import OrderedDict
from typing import Dict, List
from flwr.common import Scalar
import logging
import torch
import flwr as fl
import numpy as np
from model.model2 import MobileNetV2Custom, train, test

BITS = 5

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, trainloader, valloader, num_classes) -> None:
        super().__init__()
        self.trainloader = trainloader
        self.valloader = valloader

        self.model = MobileNetV2Custom(num_classes)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # Residual aligned with state_dict() order
        self.state_keys = list(self.model.state_dict().keys())
        self.residual = [torch.zeros_like(v).to(self.device) for v in self.model.state_dict().values()]

        logging.info(f"FlowerClient initialized with device {self.device}")

    def set_parameters(self, parameters):
        model_sd = self.model.state_dict()
        keys = list(model_sd.keys())
        new_state = OrderedDict()

        for idx, key in enumerate(keys):
            expected = model_sd[key]
            try:
                arr = parameters[idx]
            except IndexError:
                logging.warning(f"No parameter for key '{key}' (index {idx}) — keeping existing.")
                new_state[key] = expected
                continue

            arr_np = np.array(arr)
            if arr_np.size == 0:
                logging.warning(f"Empty array for key '{key}' — keeping existing.")
                new_state[key] = expected
                continue

            t = torch.from_numpy(arr_np).to(self.device)
            if t.shape != expected.shape and t.numel() == expected.numel():
                t = t.view(expected.shape)
                logging.info(f"Reshaped parameter for '{key}' to {expected.shape}.")
            elif t.shape != expected.shape:
                logging.warning(f"Shape mismatch for '{key}': expected {expected.shape}, got {arr_np.shape}. Keeping existing.")
                new_state[key] = expected
                continue

            new_state[key] = t

        self.model.load_state_dict(new_state, strict=False)
        logging.info("Model parameters set (robust loader).")

    def get_parameters(self, config: Dict[str, Scalar]):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def fit(self, parameters, traindata):
        local_parameters = list(parameters)
        self.set_parameters(parameters)

        lr, momentum, epochs = 0.01, 0.9, 5
        weight_decay = 1e-4
        optim = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        train(self.model, self.trainloader, optim, epochs, self.device)

        # Compression step aligned to state_dict order
        compressed_updates = []
        rng = np.random.default_rng()

        for i, ((key, curr_tensor), res) in enumerate(zip(self.model.state_dict().items(), self.residual)):
            curr_np = curr_tensor.detach().cpu().numpy()
            local_np = np.array(local_parameters[i])
            delta = curr_np - local_np
            u = delta + res.detach().cpu().numpy()
            u_flat = u.flatten()

            k = max(1, int(0.5 * u_flat.size))
            idx = np.argpartition(np.abs(u_flat), -k)[-k:]
            idx = np.sort(idx)
            vals = u_flat[idx].astype(np.float32)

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

            # res_update = torch.from_numpy((u - full_recon).astype(np.float32)).to(res.device)
            diff = np.array(u - full_recon, dtype=np.float32)  # ensures it's always ndarray
            res_update = torch.from_numpy(diff).to(res.device)

            res.data.copy_(res_update)
            compressed_updates.append((idx, qvals, float(scale)))

        return compressed_updates

    def evaluate(self, parameters: List[np.ndarray]):
        self.set_parameters(parameters)
        loss, accuracy = test(self.model, self.valloader, self.device)
        return loss, accuracy


def trainclient(trainloader, valloader, weights, num_classes):
    client = FlowerClient(trainloader, valloader, num_classes)
    client.set_parameters(weights)
    return client.fit(weights, trainloader)
