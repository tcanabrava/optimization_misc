= Communication Efficient Learning of Deep Networks from Decentralized Data

Federated Learning: Training data distributed on the devices, and shared learning model that agregate the locally computed updates.

This reduced communication rounds by 10-100x as compared to synchronized stochastic gradient descent.

The learning task is solved by  multiple clients that train on local data, coordinated by a central server. The local data is never uploaded to the server. The only thing the server receives is an update of the current global model.

Algorithm: FederatedAveraging
    - Combines Local Stochastic Gradient Descent (SGD) on each client, with a server that performs Model Averaging.

Focus is non-convex neural network objetives.
The algorithm is applicable to any finite-sum objective of the form:

$ limits("min")_(w in RR^d) f(w) "where" f(w) =^"def" 1/n sum_(i=0)^n f i(w) $
