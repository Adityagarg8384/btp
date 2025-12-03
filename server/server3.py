import logging
import time
import json
from collections import OrderedDict
import threading
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn.functional as F
from websocket_server import WebsocketServer
from model.model import SmallCNN, train, test
from datasets.datasets2 import preparedatasets2


BITS = 10
clients = []

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# server safety knobs
model_lock = threading.Lock()
SERVER_LR = 0.1         # dampening factor for single-client async updates
STALENESS_DECAY = 0.99   # per-second multiplicative decay for staleness
MIN_EFFECTIVE_WEIGHT = 1e-6

# placeholders for model & params (populated in start_server)

# data loaders (will be filled in start_server)
trainloaders = None
validationloaders = None
testloader = None

# --- SYNCHRONIZATION GLOBALS FOR INITIAL TRAINING ---
# Stores the data received from clients during the synchronous phase
client_responses: Dict[int, Dict[str, Any]] = {} 
# Threading events used to block the synchronous training thread until a response arrives
client_events: Dict[int, threading.Event] = {}
# Flag to indicate if the server is in the initial synchronous training phase
is_initial_training_running = threading.Event()
# ----------------------------------------------------

initial_epochs = 20 # Default value for synchronous phase

# ----------------- UTILS -----------------
def staleness_weight(ts: float, now: Optional[float] = None) -> float:
    if now is None:
        now = time.time()
    age = max(0.0, now - ts)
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

# ----------------- CALLBACKS -----------------
def new_client(client, server):
    print(f"New client connected: {client['id']}")
    clients.append(client)

    # Send initial global weights to client
    if global_model_parameters is not None:
        payload = {
            "status": "server",
            "message": "initial_weights",
            "weights": [w.tolist() for w in global_model_parameters]
        }
        server.send_message(client, json.dumps(payload))
    else:
        print(f"Warning: Model not initialized when client {client['id']} connected.")


def client_left(client, server):
    print(f"Client disconnected: {client['id']}")
    try:
        clients.remove(client)
        # Clean up sync data if client leaves during initial phase
        if client['id'] in client_events:
             del client_events[client['id']]
        if client['id'] in client_responses:
             del client_responses[client['id']]
    except ValueError:
        pass

# ----------------- APPLYING UPDATES (async-safe) -----------------
def apply_single_update(client_update: dict, num_samples: int = 1, ts: Optional[float] = None):
    """
    Applies a single client's decoded update using staleness weighting (Asynchronous FL mode).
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
                new_state[name] = param.clone()
            else:
                # W_new = W_old + LR * Effective_Weight * Delta_W
                new_state[name] = (param + SERVER_LR * eff_w * upd.to(param.device)).clone()

        global_model.load_state_dict(new_state, strict=True)

        # update the numpy parameters cache for broadcasting
        global_model_parameters = [val.cpu().numpy() for _, val in global_model.state_dict().items()]

# ----------------- MESSAGE HANDLING -----------------
def message_received(client, server, message):
    """
    Handles incoming client messages.
    During initial phase, it triggers a threading event.
    After initial phase, it runs the standard AFL aggregation.
    """
    global global_model, global_model_parameters
    try:
        data = json.loads(message)
    except Exception as e:
        print("Invalid JSON from client:", e)
        return

    # print(f"New message received from client {client['id']}: {data.get('message')}")

    if data.get("message") != "Sending trained updates":
        print("Message from client:", data.get("message"))
        return

    client_id = client['id']

    # --- SYNCHRONOUS INITIAL TRAINING HANDLING ---
    if is_initial_training_running.is_set() and client_id in client_events:
        print(f"[Sync Phase] Received update from client {client_id}. Signaling thread.")
        client_responses[client_id] = data
        client_events[client_id].set()
        return
    # ---------------------------------------------
    
    # --- ASYNCHRONOUS FL (AFL) HANDLING ---
    
    # Prepare decode metadata from current global model
    layer_shapes = [p.shape for p in global_model.parameters()]
    layer_sizes = [p.numel() for p in global_model.parameters()]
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
        print("Error parsing updates from client (AFL phase):", e)
        return

    # Decode to layer-wise tensors
    decoded_updates = server_decode(
        compressed_updates,
        bits=BITS,
        layer_shapes=layer_shapes,
        layer_sizes=layer_sizes,
        layer_names=layer_names
    )

    # get num_samples and timestamp if provided
    num_samples = int(data.get("num_samples", 1))
    client_ts = float(data.get("timestamp", time.time()))

    # Apply update safely (async-safe)
    apply_single_update(decoded_updates, num_samples=num_samples, ts=client_ts)

    # Broadcast new weights to all connected clients
    payload = {
        "status": "server",
        "message": "new_weights",
        "weights": [w.tolist() for w in global_model_parameters]
    }
    try:
        server.send_message_to_all(json.dumps(payload))
    except Exception as e:
        print("Failed to broadcast weights to clients:", e)

    # Optional: print server eval
    try:
        val_loss, val_acc = test(global_model, testloader, device=device)
        print(f"[Server eval] val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
    except Exception:
        pass


# ----------------- SYNCHRONOUS TRAINING LOOP -----------------
def run_initial_centralized_training(server: WebsocketServer, epochs: int = 20):
    """
    Synchronously runs a fixed number of FL rounds (FedAvg style) by blocking
    and waiting for responses from all currently connected clients.
    """
    global global_model, global_model_parameters
    
    # 1. Flag that synchronous training is active
    is_initial_training_running.set()
    
    # Helper lists for decoding
    layer_shapes = [p.shape for p in global_model.parameters()]
    layer_sizes = [p.numel() for p in global_model.parameters()]
    layer_names = list(global_model.state_dict().keys())

    print(f"--- Starting Synchronous Initial Training for {epochs} rounds ---")
    
    for i in range(epochs):
        print(f"\n[SYNCH ROUND {i+1}/{epochs}] Preparing to request updates from {len(clients)} clients.")
        
        if not clients:
            print("No clients connected. Skipping round.")
            time.sleep(1)
            continue
            
        # 2. Reset events and setup for the current round
        current_client_updates = []
        timeout = 500.0 # Timeout for client response (adjust as needed)
        
        for client in clients:
            client_id = client['id']
            # Initialize/reset the event for this client
            client_events[client_id] = threading.Event()
            
            # Request update from client
            payload = json.dumps({"status": "server", "message": "train"})
            server.send_message(client, payload)
            
            # 3. BLOCKING CALL: Wait for the client to send its update
            print(f"Waiting for client {client_id} to respond (Timeout: {timeout}s)...")
            event_set = client_events[client_id].wait(timeout=timeout)
            
            if event_set and client_id in client_responses:
                # Successfully received response
                data = client_responses[client_id]
                
                # Extract compressed updates from the received data
                compressed_updates = []
                for updates in data.get("updates", []):
                    idx = np.array(updates["idx"], dtype=np.int64)
                    qvals = np.array(updates["qvals"], dtype=np.int64)
                    scale = float(updates["scale"])
                    compressed_updates.append((idx, qvals, scale))
                
                # Decode and append to the list for FedAvg
                decoded_update = server_decode(
                    compressed_updates, BITS, layer_shapes, layer_sizes, layer_names
                )
                current_client_updates.append(decoded_update)
                print(f"Client {client_id} update received.")
            else:
                print(f"Client {client_id} failed to respond within {timeout}s or data missing. Skipping.")
            
            # Clean up synchronization objects for this client
            client_events.pop(client_id, None)
            client_responses.pop(client_id, None)

        n = len(current_client_updates)
        if n == 0:
            print("No updates received in this round. Continuing to next epoch.")
            continue
            
        # 4. PERFORM FEDERATED AVERAGING (FedAvg)
        
        # Initialize an accumulator for the average update
        avg_update = {name: torch.zeros_like(param, device=device) 
                      for name, param in global_model.state_dict().items()}

        # Sum up all client updates
        for client_upd_dict in current_client_updates:
            for name, upd_tensor in client_upd_dict.items():
                avg_update[name] += upd_tensor.to(device)

        # Divide by the number of received updates (FedAvg)
        for name in avg_update:
            avg_update[name] = avg_update[name] / float(n)

        # 5. Apply the aggregated update to the global model
        with model_lock:
            state = global_model.state_dict()
            new_state = OrderedDict()
            for name, param in state.items():
                # Apply update: W_new = W_old + Avg_Delta_W
                if(i==0):
                    new_val = (param + avg_update[name].to(param.device)).clone()
                else:    
                    new_val = (param + SERVER_LR*avg_update[name].to(param.device)).clone()
                new_state[name] = new_val

            global_model.load_state_dict(new_state, strict=True)
            global_model_parameters = [val.cpu().numpy() for _, val in global_model.state_dict().items()]

        # 6. Broadcast new weights
        payload = {
            "status": "server",
            "message": f"global_weights_round_{i+1}",
            "weights": [w.tolist() for w in global_model_parameters]
        }
        server.send_message_to_all(json.dumps(payload))
        print(f"[SYNCH ROUND {i+1}] Aggregation successful and new model broadcasted.")
        
        # Eval
        try:
             val_loss, val_acc = test(global_model, testloader, device=device)
             print(f"[SYNCH ROUND {i+1} Eval] loss={val_loss:.4f}, acc={val_acc:.4f}")
        except Exception as e:
            print(f"Eval failed in round {i+1}: {e}")

    print("--- Synchronous Initial Training Complete. Switching to AFL Mode. ---")
    is_initial_training_running.clear()
    
def combinedmessage_handler(*args):
    """This function is no longer needed as its logic is merged into message_received."""
    pass

# ----------------- TERMINAL ADMIN LOOP -----------------
def listen_terminal(server):
    """Admin console running in background thread."""
    global global_model, global_model_parameters, validationloaders, testloader

    prompt = "Enter command (test/save/clients/broadcast/exit): "
    while True:
        try:
            cmd = input(prompt).strip().lower()
        except EOFError:
            break

        if cmd == "test":
            try:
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

    # Initial model parameters
    global_model_parameters = [val.cpu().numpy() for _, val in global_model.state_dict().items()]

    server = WebsocketServer(host='127.0.0.1', port=8000, loglevel=logging.INFO)
    server.set_fn_new_client(new_client)
    server.set_fn_client_left(client_left)
    server.set_fn_message_received(message_received)

    print("WebSocket server started on ws://127.0.0.1:8000")

    # Start admin console
    threading.Thread(target=listen_terminal, args=(server,), daemon=True).start()

    # Start the WebSocket server loop in a separate thread (it blocks)
    server_thread = threading.Thread(target=server.run_forever, daemon=True)
    server_thread.start()
    
    # Give the WebSocket server a moment to start and accept initial connections
    print("Waiting 3 seconds for initial clients to connect...")
    time.sleep(3) 

    # Start the synchronous training phase in a separate thread
    if clients:
        sync_thread = threading.Thread(target=run_initial_centralized_training, 
                                       args=(server, initial_epochs), 
                                       daemon=True)
        sync_thread.start()
    else:
        print("No clients connected after 3s. Skipping synchronous training phase and moving directly to AFL.")


    # The main thread simply waits or can do other tasks.
    try:
        # Keep the main process alive until interrupted
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("KeyboardInterrupt => shutting down server")
        # Attempt graceful shutdown of the server
        try:
            server.shutdown()
        except Exception:
            pass
        
if __name__ == "__main__":
    start_server()