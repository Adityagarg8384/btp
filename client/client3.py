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
from datasets.datasets2 import preparedatasets2
from flask import Flask, request, jsonify

import websocket
import asyncio
import json
import threading


SERVER_URI = "ws://127.0.0.1:8000/trainclient"

app = Flask(__name__)

active_websocket = None  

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

    def get_parameters(self):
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


# async def handle_client(websocket, path):

#     try:
#         logging.exception("Parameters achieved and set properly")
#         data = json.loads(message)

#         weights= data["weights"]

#         parameters = [np.array(w) for w in weights]
#         client.set_parameters(parameters)
#     except Exception as e:
#         logging.exception("Error in handle_client")
#         await websocket.send(json.dumps({"status": "error", "message": str(e)}))

# async def listen_terminal(trainloader, websocket):
    
#     global active_websocket

#     loop = asyncio.get_running_loop()

#     while True:
#         cmd= await loop.run_in_executor(None, input, "Enter command (train/eval/exit): ")
#         cmd= cmd.strip()
#         if cmd == "train":
#             print("Starting training...")

#             parameters= client.get_parameters()
#             # client= FlowerClient(trainloader, None, 10)
#             updates= client.fit(parameters, trainloader)

#             serialized_updates = []
#             for idx, qvals, scale in updates:
#                 serialized_updates.append({
#                     "idx": idx.tolist(),
#                     "qvals": qvals.tolist(),
#                     "scale": scale
#                 })

#             # await websockets.send(json.dumps({
#             #     "status": "ok",
#             #     "updates": serialized_updates
#             # }))
#             if active_websocket:   
#                 await active_websocket.send(json.dumps({
#                     "status": "ok",
#                     "updates": serialized_updates
#                 }))
#             else:
#                 print("⚠️ No active websocket connection!")

#             print("✅ Training finished and updates sent")  
        
#         elif cmd=="exit":
#             await websocket.close()
#             break

# @app.route("/trainclient", methods=["POST"])
# def trainclient_api():
#     """Receive global weights from server, run local training, return compressed updates."""

#     try:
#         data = request.get_json(force=True)
#         weights = data["weights"]   

#         parameters = [np.array(w) for w in weights]
#         print("Preparing datasets")
#         trainloaders, validationloaders, testloader = preparedatasets2(10, 10)

#         num_classes = 10
#         client = FlowerClient(trainloaders[0], validationloaders[0], num_classes)

#         updates = client.fit(parameters, trainloaders[0])

#         serialized_updates = []
#         for idx, qvals, scale in updates:
#             serialized_updates.append({
#                 "idx": idx.tolist(),
#                 "qvals": qvals.tolist(),
#                 "scale": scale
#             })

#         return jsonify({"status": "ok", "updates": serialized_updates})

#     except Exception as e:
#         logging.exception("Error in /trainclient")
#         return jsonify({"status": "error", "message": str(e)}), 500

# async def main():

#     trainloaders, validationloaders, _ = preparedatasets2(10, 10)

#     global client
#     client = FlowerClient(trainloaders[0], validationloaders[0], num_classes=10)

#     async with websockets.connect(SERVER_URI) as websocket:
#         await websocket.send(json.dumps({"message": "Hello Server"}))
#         # await asyncio.Future() 

#         async for message in websocket:
#             try:
#                 data= json.loads(message)

#                 if "weights" in data:
#                     weights= data["weights"]
#                     parameters = [np.array(w) for w in weights]
#                     client.set_parameters(parameters)
#                     print("Model parameters set from server")

#                     global active_websocket
#                     active_websocket = websocket  

#                     await listen_terminal(trainloaders[0], websocket)
#             except Exception as e:
#                 logging.exception("Error processing message from server")


# if __name__ == "__main__":
#     # Run API server on phone
#     asyncio.run(main())

    # app.run(host="0.0.0.0", port=8000)

# def listen_terminal(trainloader, ws):
#     while True:
#         cmd = input("Enter command (train/eval/exit): ").strip()
        
#         if cmd == "train":
#             print("Starting training...")

#             parameters = client.get_parameters()
#             updates = client.fit(parameters, trainloader)

#             serialized_updates = []
#             for idx, qvals, scale in updates:
#                 serialized_updates.append({
#                     "idx": idx.tolist(),
#                     "qvals": qvals.tolist(),
#                     "scale": scale
#                 })

#             if ws:   
#                 ws.send(json.dumps({
#                     "status": "ok",
                    # "message": "Sending trained updates",
#                     "updates": serialized_updates
#                 }))
#                 print("✅ Training finished and updates sent")  
#             else:
#                 print("⚠️ No active websocket connection!")

#         elif cmd == "eval":
#             parameters = client.get_parameters()
#             loss, acc = client.evaluate(parameters)
#             print(f"📊 Eval -> Loss: {loss}, Accuracy: {acc}")

#         elif cmd == "exit":
#             print("Closing connection...")
#             ws.close()
#             break

#         else:
#             print("❌ Unknown command, please enter train/eval/exit")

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
            weights = [np.array(w) for w in data["weights"]]
            client.set_parameters(weights)
            print("✅ Model parameters set from server")
        elif data.get("message") == "train":
            print("Hello world")
            parameters = client.get_parameters()
            updates = client.fit(parameters, client.trainloader)

            serialized_updates = []
            for idx, qvals, scale in updates:
                serialized_updates.append({
                    "idx": idx.tolist(),
                    "qvals": qvals.tolist(),
                    "scale": scale
                })
            # print("Updates are:", serialized_updates)
            safe_send(ws, json.dumps({"status": "ok", "message": "Sending trained updates", "updates": serialized_updates}))

            # ws.send(json.dumps({"status": "ok", "message": "Sending trained updates", "updates": serialized_updates}))
            print("✅ Training finished and updates sent")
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
    client = FlowerClient(trainloaders[0], validationloaders[0], num_classes=10)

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

def trainclient(trainloader, valloader, weights, num_classes):
    client = FlowerClient(trainloader, valloader, num_classes)
    client.set_parameters(weights)
    return client.fit(weights, trainloader)
