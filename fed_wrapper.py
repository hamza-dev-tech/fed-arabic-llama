# fed_wrapper.py
import flwr as fl
from llama_lens.train import train_one_round   # already in repo
from llama_lens.utils import load_client_data  # utility in repo

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid):
        self.cid = cid
        self.dataset = load_client_data(cid)   # split Arabic dataset
        self.model = None                      # will be loaded inside train_one_round

    def fit(self, parameters, config):
        new_params, metrics = train_one_round(parameters, self.dataset, local_epochs=1)
        return new_params, len(self.dataset), metrics

def client_fn(cid: str) -> FlowerClient:
    return FlowerClient(cid)

fl.simulation.start_simulation(
    client_fn=client_fn,
    num_clients=4,
    config=fl.server.ServerConfig(num_rounds=5),
    strategy=fl.server.strategy.FedAvg(),
)