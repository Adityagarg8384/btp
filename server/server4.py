import logging
import time
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple
from flwr.common import Scalar 
import torch
import flwr as fl
import numpy as np
import torch.nn.functional as F
import concurrent.futures
from model.model import SmallCNN, train, test
import requests
import websocket
from websocket_server import WebsocketServer
import logging
import json
from collections import OrderedDict
import threading
from datasets.datasets2 import preparedatasets2

# ----------------- CONFIG / GLOBALS -----------------
BITS = 10
clients = []

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# server safety knobs
model_lock = threading.Lock()
SERVER_LR = 0.05           # dampening factor for single-client async updates (tune 0.2-1.0)
STALENESS_DECAY = 0.99     # per-second multiplicative decay for staleness (0.95-0.999)
MIN_EFFECTIVE_WEIGHT = 1e-6

# placeholders for model & params (populated in start_server)
global_model = None
global_model_parameters = None

# will be filled in start_server
trainloaders = None
validationloaders = None
testloader = None

# ----------------- UTILS -----------------
def staleness_weight(ts: float, now: Optional[float] = None) -> float:
    if now is None:
        now = time.time()
    age = max(0.0, now - ts)
    # exponential decay per second (you can swap to other schedule)
    return STALENESS_DECAY ** age

# ----------------- ENCODING/DECODING -----------------
def server_decode(packets: list, bits: int, layer_shapes: list, layer_sizes: list, layer_names: list):
    """
    Decode one client's compressed update into a dict of {layer_name: torch.Tensor}.
    Each packet is (idx, qints, scale) for a layer.
    """
    layer_dict = {}

    for (idx, qints, scale), shape, size, name in zip(packets, layer_shapes, layer_sizes, layer_names):
        full_layer = np.zeros(size, dtype=np.float32)
        if len(idx) > 0:
            L = (1 << bits) - 1
            vals = (qints.astype(np.float32) * (2.0 * scale) / L) - scale
            full_layer[idx] = vals
        layer_dict[name] = torch.from_numpy(full_layer.reshape(shape)).float()

    return layer_dict

def flatten_to_layers(flat_update, layer_shapes, layer_sizes):
    """Convert flat vector to list of layer-shaped arrays."""
    new_weights = []
    start = 0
    for shape, size in zip(layer_shapes, layer_sizes):
        new_weights.append(flat_update[start:start+size].reshape(shape))
        start += size
    return new_weights

# ----------------- CALLBACKS -----------------
def new_client(client, server):
    print(f"New client connected: {client['id']}")
    clients.append(client)

    # Send initial global weights to client
    payload = {
        "weights": [w.tolist() for w in global_model_parameters]
    }
    server.send_message(client, json.dumps(payload))

def client_left(client, server):
    print(f"Client disconnected: {client['id']}")
    try:
        clients.remove(client)
    except ValueError:
        pass

# ----------------- APPLYING UPDATES (async-safe) -----------------
def apply_single_update(client_update: dict, num_samples: int = 1, ts: Optional[float] = None):
    """
    Apply a single client's decoded_update (dict of layer_name -> torch.Tensor) to global_model
    using SERVER_LR and staleness weighting. Uses model_lock to prevent races.
    """
    global global_model, global_model_parameters

    if ts is None:
        ts = time.time()
    eff_w = max(MIN_EFFECTIVE_WEIGHT, float(num_samples) * staleness_weight(ts))

    with model_lock:
        state = global_model.state_dict()
        new_state = OrderedDict()
        for name, param in state.items():
            upd = client_update.get(name)
            if upd is None:
                # safety: if layer missing, keep original
                new_state[name] = param.clone()
            else:
                # ensure same device as param, and apply scaled update
                new_state[name] = (param + SERVER_LR * eff_w * upd.to(param.device)).clone()

        global_model.load_state_dict(new_state, strict=True)

        # update the numpy parameters cache for broadcasting
        global_model_parameters = [val.cpu().numpy() for _, val in global_model.state_dict().items()]

# ----------------- MESSAGE HANDLING -----------------
def message_received(client, server, message):
    """
    Expected client message (JSON):
    {
      "status": "ok",
      "message": "Sending trained updates",
      "num_samples": 123,           # optional, recommended
      "timestamp": 169xxx.x,        # optional: time.time() when client computed update
      "updates": [
         {"idx": [...], "qvals": [...], "scale": ...},
         ...
      ]
    }
    """
    try:
        data = json.loads(message)
    except Exception as e:
        print("Invalid JSON from client:", e)
        return

    print("New message received from client:", data.get("message"))

    if data.get("message") != "Sending trained updates":
        # keep original minimal behavior for non-update messages
        print("Message from client:", data.get("message"))
        return

    # Prepare decode metadata from current global model
    layer_shapes = [p.shape for p in global_model.parameters()]
    layer_sizes  = [p.numel() for p in global_model.parameters()]
    layer_names = list(global_model.state_dict().keys())

    # Build compressed_updates list
    compressed_updates = []
    try:
        for updates in data["updates"]:
            idx = np.array(updates["idx"], dtype=np.int64)
            qvals = np.array(updates["qvals"], dtype=np.int64)
            scale = float(updates["scale"])
            compressed_updates.append((idx, qvals, scale))
    except Exception as e:
        print("Error parsing updates from client:", e)
        return

    print("Updates appended successfully (decoded count:", len(compressed_updates), ")")

    # Decode to layer-wise tensors
    decoded_updates = server_decode(
        compressed_updates,
        bits=BITS,
        layer_shapes=layer_shapes,
        layer_sizes=layer_sizes,
        layer_names=layer_names
    )

    # Diagnostics: L2 norm of the reconstructed update
    total_norm = 0.0
    for _, t in decoded_updates.items():
        total_norm += float(torch.norm(t).item())
    num_layers = len(decoded_updates)
    print(f"[Client update] reconstructed L2 norm={total_norm:.6f}, layers={num_layers}")

    # get num_samples and timestamp if provided
    num_samples = int(data.get("num_samples", 1))
    client_ts = float(data.get("timestamp", time.time()))

    # Apply update safely (async-safe)
    apply_single_update(decoded_updates, num_samples=num_samples, ts=client_ts)

    # Broadcast new weights to all connected clients (optional but consistent with earlier logic)
    payload = {
        "weights": [w.tolist() for w in global_model_parameters]
    }
    try:
        server.send_message_to_all(json.dumps(payload))
    except Exception as e:
        print("Failed to broadcast weights to clients:", e)

    # Optional: print server eval on one validation loader (cheap). Comment out if expensive.
    try:
        # evaluate on one validation loader to track trend (you can switch to a dedicated global_testloader)
        val_loss, val_acc = test(global_model, testloader, device=device)
        print(f"[Server eval] val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
    except Exception:
        # skip if testloader not set or test fails
        pass

# ----------------- TERMINAL ADMIN LOOP -----------------
def listen_terminal(server):
    """
    Admin console running in background thread. Started with:
    threading.Thread(target=listen_terminal, args=(server,), daemon=True).start()
    Commands:
      - test        : run test() on server.testloader (if available)
      - save        : save global_model weights to 'global_model.pth'
      - clients     : list connected client ids
      - broadcast   : send a raw message to all clients
      - exit        : shutdown server (tries graceful)
    """
    global global_model, global_model_parameters, validationloaders, testloader

    prompt = "Enter command (test/save/clients/broadcast/exit): "
    while True:
        try:
            cmd = input(prompt).strip().lower()
        except EOFError:
            # console closed
            break

        if cmd == "test":
            try:
                # use testloader (set in start_server). If not present fallback to validationloaders[0]
                loader = testloader if testloader is not None else (validationloaders[0] if validationloaders else None)
                if loader is None:
                    print("No test/validation loader available.")
                    continue
                loss_val, acc_val = test(global_model, loader, device=device)
                print(f"[Manual test] loss={loss_val:.4f}, acc={acc_val:.4f}")
            except Exception as e:
                print("Error during test:", e)

        elif cmd == "save":
            try:
                torch.save(global_model.state_dict(), "global_model.pth")
                print("Model saved to global_model.pth")
            except Exception as e:
                print("Failed to save model:", e)

        elif cmd == "clients":
            try:
                print("Connected clients (count={}):".format(len(clients)))
                print([c["id"] for c in clients])
            except Exception as e:
                print("Error listing clients:", e)

        elif cmd == "broadcast":
            msg = input("Enter broadcast message: ").strip()
            payload = {"status": "server", "message": msg}
            try:
                server.send_message_to_all(json.dumps(payload))
                print("Broadcasted.")
            except Exception as e:
                print("Broadcast failed:", e)

        elif cmd == "exit":
            print("Shutting down server...")
            # try best-effort graceful shutdown
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
            break

        else:
            print("Unknown command. Options: test | save | clients | broadcast | exit")

# ----------------- SERVER START -----------------
def start_server():
    global global_model, global_model_parameters
    global trainloaders, validationloaders, testloader

    # initialize model & data
    global_model = SmallCNN(10)
    trainloaders, validationloaders, testloader = preparedatasets2(10, 10)

    global_model_parameters = [val.cpu().numpy() for _, val in global_model.state_dict().items()]

    server = WebsocketServer(host='127.0.0.1', port=8000, loglevel=logging.INFO)
    server.set_fn_new_client(new_client)
    server.set_fn_client_left(client_left)
    server.set_fn_message_received(message_received)

    print("WebSocket server started on ws://127.0.0.1:8000")

    # admin console
    threading.Thread(target=listen_terminal, args=(server,), daemon=True).start()

    # run server (blocks)
    try:
        server.run_forever()
    except KeyboardInterrupt:
        print("KeyboardInterrupt => shutting down server")
        try:
            server.shutdown()
        except Exception:
            pass
        try:
            server.server_close()
        except Exception:
            pass

if __name__ == "__main__":
    start_server()  