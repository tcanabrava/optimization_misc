class Server:
    def connectToClient(self, client: Client):
        self.client = client


# The Linear Server doesn't uses the Client's training capabilities,
# and trains everything with it.
class LinearServer(Server):
    pass


# The Linear Server doesn't uses the Client's training capabilities,
# and trains everything with it.
class ClassicFederatedServer(Server):
    pass


# The Linear Server doesn't uses the Client's training capabilities,
# and trains everything with it.
class GroupFederatedServer(Server):
    pass
