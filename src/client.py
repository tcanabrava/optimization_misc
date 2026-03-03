# Client talks to the server via "some" way.
# here the way is not really relevant as this is a simulator.
class Client:
    def __init__(self, id: int):
        self.id = id

    def receive_dataset_from_server(self):
        pass

    def train_local_dataset(self, turns: int):
        pass

    def upload_delta_to_server(self):
        pass
