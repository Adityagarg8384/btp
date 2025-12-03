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
# from model.model2 import MobileNetV2Custom, train, test
from client.client1 import trainclient

BITS=10

def server_decode(packets: list, bits: int, layer_shapes: list, layer_sizes: list, layer_names: list):
    """
    Decode compressed client updates into dicts of {layer_name: torch.Tensor}.
    Each packet is a list of tuples (idx, qints, scale) for every layer.
    """
    decoded_updates = []

    for pkt in packets:  
        flat_vecs = []

        for (idx, qints, scale), shape, size in zip(pkt, layer_shapes, layer_sizes):
            full_layer = np.zeros(size, dtype=np.float32)
            if len(idx) > 0:
                L = (1 << bits) - 1
                vals = (qints.astype(np.float32) * (2.0 * scale) / L) - scale
                full_layer[idx] = vals
            flat_vecs.append(full_layer.reshape(shape))

        layer_dict = {name: torch.from_numpy(arr).float().to(torch.device("cpu"))
                      for name, arr in zip(layer_names, flat_vecs)}
        decoded_updates.append(layer_dict)

    return decoded_updates


def flatten_to_layers(flat_update, layer_shapes, layer_sizes):
    """Convert flat vector to list of layer-shaped arrays."""
    new_weights = []
    start = 0
    for shape, size in zip(layer_shapes, layer_sizes):
        new_weights.append(flat_update[start:start+size].reshape(shape))
        start += size
    return new_weights


def main(trainloaders, valloaders, num_classes, epoch):
    global_model = SmallCNN(num_classes)
    # global_model = MobileNetV2Custom(num_classes)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    global_model.to(device)

    layer_shapes = [p.shape for p in global_model.parameters()]
    layer_sizes  = [p.numel() for p in global_model.parameters()]
    layer_names = list(global_model.state_dict().keys())

    global_model_parameters = [val.cpu().numpy() for _, val in global_model.state_dict().items()]

    accuracy = []
    for iteration in range(20):
        client_updates = []

        num_clients = len(trainloaders)
        for client_idx in range(num_clients):
            compressed_update = trainclient(trainloaders[client_idx], valloaders[client_idx],
                                            global_model_parameters, num_classes)
            client_updates.append(compressed_update)

        decoded_updates = server_decode(client_updates, bits=BITS,
                                        layer_shapes=layer_shapes,
                                        layer_sizes=layer_sizes,
                                        layer_names=layer_names)

        n = len(decoded_updates)
        # avg_update = {name: torch.zeros(state[name].shape, device=device) for name in layer_names}
        avg_update = {name: torch.zeros_like(param, device=device) 
              for name, param in global_model.state_dict().items()}


        # avg_update = {name: torch.zeros_like(param) for name, param in global_model.state_dict().items()}

        for client_upd in decoded_updates:
            for name, upd_tensor in client_upd.items():
                avg_update[name] += upd_tensor.to(device)

        for name in avg_update:
            avg_update[name] = avg_update[name] / float(n)

        state = global_model.state_dict()
        new_state = OrderedDict()
        for name, param in state.items():
            new_val = (param + avg_update[name].to(param.device)).clone()
            new_state[name] = new_val

        global_model.load_state_dict(new_state, strict=True)

        global_model_parameters = [val.cpu().numpy() for _, val in global_model.state_dict().items()]

        val_loss, val_acc = test(global_model, valloaders[0], device)
        print(f"Epoch {iteration+1}/{epoch} - Validation Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}")
        accuracy.append(val_acc)

        print("Training is done for round ", iteration+1)

    print(accuracy)