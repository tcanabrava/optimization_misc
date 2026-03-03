from typing import List
from .client import Client


class Server:
    def connectToClients(self, clients: List[Client]):
        self.clients = clients

    def update_data(self):
        pass

    def update_clients(self):
        for client in self.clients:
            client.receive_dataset_from_server()


# The Linear Server doesn't uses the Client's training capabilities,
# and trains everything with it.
class LinearServer(Server):
    def run_learning_algorithm(self, turns: int):
        _ = turns
        pass


# The Linear Server doesn't uses the Client's training capabilities,
# and trains everything with it.
class ClassicFederatedServer(Server):
    pass


# The Linear Server doesn't uses the Client's training capabilities,
# and trains everything with it.
class GroupFederatedServer(Server):
    pass
