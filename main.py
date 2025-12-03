# pylint: disable=too-many-locals
# pylint: disable-all

"""
high level support for doing this and that.
"""
import logging
import pickle
from pathlib import Path
from flask import Flask, jsonify, request
import flwr as fl
# from flower import generate_client_fn
# from server import get_on_fit_config, get_evaluate_fn
# from datasets.datasets import preparedatasets
from datasets.datasets import preparedatasets2, preparedatasets2_non_iid
from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.utils import instantiate
from hydra.core.hydra_config import HydraConfig
# import re
import numpy as np
from server.server2 import main
from torchvision.utils import make_grid
import torch,os


# import main from server/server
# from flower4 import train_grad
# from flower5 import train_grad
# from flower7 import train_grad
# from flower8 import train_grad
# from flower10 import train_grad


app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

history = None
save_path = None

@hydra.main(config_path="conf", config_name="base", version_base=None)
def hydra_main(cfg: DictConfig):
    # global app
    app.config['HYDRA_CFG'] = cfg
    # app.run(debug=True, port=5000)

def start_simulation():
    print("Currently in the start_simulation congrats")
    global history, save_path
    cfg = app.config['HYDRA_CFG']

    # Removed the check for POST method since it's not required anymore
    data = {}  # Since we don't have an API call, no incoming data
    print("Hello world")
    print(data)
    train = []
    # trainloaders, validationloaders, testloader = preparedatasets(10, 10)
    trainloaders, validationloaders, testloader = preparedatasets2(10, 10)

    # client_fn = generate_client_fn(trainloaders, validationloaders, 30)
    print("Client generated successfully")
    print("Generating Strategy")
    print(len(trainloaders))
    
    main(trainloaders, validationloaders, 10, 10)
    # train_grad(trainloaders, validationloaders, 30)

    
def get_history():
    global history

    if history:
        return jsonify(history)
    else:
        return jsonify({"message": "History not available"})

if __name__ == "__main__":
    hydra_main()
    # Port= 5000
    # print("Backend is running ${Port}" )
    # app.run(debug=True, port= Port)
    start_simulation()  # Directly call start_simulation() make changes to apply krum in this
