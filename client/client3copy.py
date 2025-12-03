import logging
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple
from flwr.common import Scalar  
import torch
import flwr as fl
import numpy as np
import torch.nn.functional as F
import concurrent.futures
from model.model3 import CustomCNN, train, test
from datasets.datasets3 import preparedatasets2
from flask import Flask, request, jsonify

import websocket
import asyncio
import json
import threading


SERVER_URI = "ws://127.0.0.1:8000/trainclient"

app = Flask(__name__)

active_websocket = None  

BITS = 12   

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

        self.model = CustomCNN(num_classes)

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.residual = {
            name: torch.zeros_like(param, dtype=torch.float32)
            for name, param in self.model.state_dict().items()
        }

    def set_parameters(self, parameters):
        self.residual = {
            name: torch.zeros_like(param)
            for name, param in self.model.state_dict().items()
        }

        model_state = self.model.state_dict()
        new_state = OrderedDict()
        skipped = []
        # print("\n🔹 Received parameters from server:")
        # for i, entry in enumerate(parameters):
        #     if isinstance(entry, dict) and "name" in entry:
        #         print(f"{i+1:02d}. {entry['name']}")
        #     else:
        #         print(f"{i+1:02d}. ⚠️ Invalid entry type: {type(entry)}")

        # print(f"Total parameters received: {len(parameters)}\n")

        if not isinstance(parameters, (list, tuple)):
            logging.error("set_parameters: expected a list of {'name','values'} dicts, got %s", type(parameters))
            return

        for entry in parameters:
            if not isinstance(entry, dict) or "name" not in entry or "values" not in entry:
                logging.warning("Skipping malformed parameter entry: %s", type(entry))
                continue

            name = entry["name"]
            try:
                arr = np.array(entry["values"])
            except Exception as e:
                logging.warning("Failed to convert values for %s -> %s", name, e)
                skipped.append((name, "convert_err"))
                continue

            if name not in model_state:
                logging.warning("Server sent unexpected parameter name: %s (skipping)", name)
                skipped.append((name, "unexpected"))
                continue

            if arr.size == 0:
                logging.warning("Server provided empty array for %s (skipping)", name)
                skipped.append((name, "empty"))
                continue

            tensor = torch.from_numpy(arr).to(self.device)
            expected_shape = tuple(model_state[name].shape)

            if tuple(tensor.shape) != expected_shape:
                if tensor.numel() == np.prod(expected_shape):
                    try:
                        tensor = tensor.view(expected_shape)
                        logging.info("Reshaped incoming %s -> %s", name, expected_shape)
                    except Exception as e:
                        logging.warning("Reshape failed for %s: %s (skipping)", name, e)
                        skipped.append((name, "reshape_failed"))
                        continue
                else:
                    logging.warning("Shape mismatch for %s expected=%s got=%s (skipping)",
                                    name, expected_shape, tuple(tensor.shape))
                    skipped.append((name, "shape_mismatch"))
                    continue

            new_state[name] = tensor

        try:
            self.model.load_state_dict(new_state, strict=False)
            if skipped:
                logging.debug("Skipped keys examples: %s", skipped[:10])
        except Exception as e:
            logging.exception("load_state_dict failed: %s", e)
            raise
        

    def get_parameters(self):
        logging.info("Getting model parameters")

        payload = []
        for name, val in self.model.state_dict().items():
            payload.append({
                "name": name,
                "values": val.cpu().numpy().tolist()
            })

        return payload

    def fit(self, parameters,  traindata):
        local_parameters= parameters

        self.set_parameters(parameters)

        lr, momentum, epochs = 0.01, 0.9, 8
        logging.info(f"Training with lr={lr}, momentum={momentum}, epochs={epochs}")

        optim = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=momentum)
        train(self.model, self.trainloader, optim, epochs, self.device)

        compressed_updates = {}
        rng = np.random.default_rng()

        local_params_by_name = {p["name"]: np.array(p["values"]) for p in local_parameters}


        for (name, param) in self.model.state_dict().items():
            
            delta = param.data.cpu().numpy() - local_params_by_name[name]

            res = self.residual[name]

            if not isinstance(res, torch.Tensor):
                res = torch.from_numpy(res).float()  
            self.residual[name] = res
            
            u = delta + res.cpu().numpy()

            u_flat = u.flatten()

            
            k = max(1, int(0.8 * u_flat.size))  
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

            res_update = u - full_recon
            self.residual[name] = res_update
            # res_update = torch.from_numpy((u - full_recon).astype(np.float32)).to(res.device)

            # res.data.copy_(res_update)
            compressed_updates[name] = {
                "idx": idx.tolist(),
                "qvals": qvals.tolist(),
                "scale": float(scale)
            }
            # compressed_updates.append((idx, qvals, float(scale)))

        return compressed_updates

    def evaluate(self, parameters: List[np.ndarray]):
        logging.info("Starting evaluation")
        self.set_parameters(parameters)
        loss, accuracy = test(self.model, self.valloader, self.device)
        logging.info(f"Evaluation completed with loss={loss}, accuracy={accuracy}")
        return loss, accuracy

def safe_send(ws, message):
    try:
        ws.send(message)
    except Exception:
        print("⚠️ Server not reachable. Will retry later.")


def on_message(ws, message):
    global client
    try:
        data = json.loads(message)
        # print("📩 Server:", data.get("message"))
        if "weights" in data:
            weights = data["weights"]

            
            client.set_parameters(data["weights"])

            print("✅ Model parameters set from server")
        elif data.get("message") == "train":

            parameters = client.get_parameters()
            updates = client.fit(parameters, client.trainloader)

            layer_size_map = {}
            for name, tensor in client.model.state_dict().items():
                layer_size_map[name] = int(np.prod(tuple(tensor.shape)))

            keys_layer2 = [k for k in updates.keys() if "layer2" in k]
            
            # for k in keys_layer2:
            #     layer = updates[k]
            #     idx = layer.get("idx", [])
            #     qvals = layer.get("qvals", [])
            #     scale = layer.get("scale", None)
            #     expected_size = layer_size_map.get(k, None)
            # #     print(f"\n--- {k} ---")
            # #     print(" expected_size:", expected_size)
            # #     print(f"  - {k}: idx_len={len(idx)}, max_idx={(max(idx) if len(idx)>0 else 'none')}, qvals_len={len(qvals)}, scale={scale}")
            # #     # show a tiny sample of indices + qvals
            # #     print(f"      sample idx: {idx[:10]}")
            # #     print(f"      sample qvals: {qvals[:10]}")
            # # print("=============================================")

            # serialized_updates = []
            # for idx, qvals, scale in updates:
            #     serialized_updates.append({
            #         "idx": idx.tolist(),
            #         "qvals": qvals.tolist(),
            #         "scale": scale
            #     })
            # print("Updates are:", serialized_updates)
            safe_send(ws, json.dumps({"status": "ok", "message": "Sending trained updates", "updates": updates}))

            # ws.send(json.dumps({"status": "ok", "message": "Sending trained updates", "updates": serialized_updates}))
            # print("✅ Training finished and updates sent")
        else:
            print("📩 Server:", data)
    except Exception as e:
        logging.exception("Error in on_message")


def on_open(ws):
    print("Connected to server ✅")
    ws.send(json.dumps({"message": "Hello Server"}))

    # Start terminal input thread
    threading.Thread(target=listen_terminal, args=(ws,), daemon=True).start()


def listen_terminal(ws):
    while True:
        cmd = input("Enter command (train/eval/exit): ").strip()
        if cmd == "train":
            print("Starting training...")
            parameters = client.get_parameters()
            updates = client.fit(parameters, client.trainloader)

            serialized_updates = []
            for idx, qvals, scale in updates:
                serialized_updates.append({
                    "idx": idx.tolist(),
                    "qvals": qvals.tolist(),
                    "scale": scale
                })
            safe_send(ws, json.dumps({"status": "ok", "message": "Sending trained updates", "updates": serialized_updates}))

            # ws.send(json.dumps({"status": "ok", "message": "Sending trained updates", "updates": serialized_updates}))
            print("✅ Training finished and updates sent")
        elif cmd == "exit":
            ws.close()
            break


if __name__ == "__main__":
    trainloaders, validationloaders, _ = preparedatasets2(10, 10)
    client = FlowerClient(trainloaders[0], validationloaders[0], num_classes=1)

    ws = websocket.WebSocketApp(
        SERVER_URI,
        on_message=on_message,
        on_open=on_open
    )

    threading.Thread(target=listen_terminal, args=(ws,), daemon=True).start()

    while True:
        try:
            ws.run_forever()
        except KeyboardInterrupt:
            print("Exiting...")
            break
        except Exception:
            print("⚠️ Connection lost. Retrying in 5 seconds...")
            time.sleep(5)
 
    # ws.run_forever()

# def trainclient(trainloader, valloader, weights, num_classes):
#     client = FlowerClient(trainloader, valloader, num_classes)
#     client.set_parameters(weights)
#     return client.fit(weights, trainloader)
