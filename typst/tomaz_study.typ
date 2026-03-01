// Version 0.3.1 is released but not
// on the web yet.

// Library for pseudocode.
#import "@preview/lovelace:0.3.0": *

= Communication Efficient Learning of Deep Networks from Decentralized Data

Federated Learning: Training data distributed on the devices, and shared learning model that agregate the locally computed updates.

This reduced communication rounds by 10-100x as compared to synchronized stochastic gradient descent.

The learning task is solved by  multiple clients that train on local data, coordinated by a central server. The local data is never uploaded to the server. The only thing the server receives is an update of the current global model.

Algorithm: FederatedAveraging
    - Combines Local Stochastic Gradient Descent (SGD) on each client, with a server that performs Model Averaging.

Focus is non-convex neural network objetives.
The algorithm is applicable to any finite-sum objective of the form:

$ limits("min")_(w in RR^d) f(w) "where" f(w) =^"def" 1/(n_k) sum_(i in P_k)^n f_i (w) $

K = clients where data is partitioned
$P_k$ the set of indexes of datapoints in client K
with $n_k = |P_k|$ the objective function is:

$ f(w) = sum_(k=1)^K n_k/n F_k (w) "where" F_k(w) = 1/(n_k) sum_(i in P_k) f_i (w) $

= FederatedAveraging Algorithm:

Each client calculates one step of the gradient, sends to the server the result, the server then takes an weighetd average of the models.

in mathematical formulas:

client: $g_k =  nabla F_k (w_t)$

server: $w_(t+1) <- w_t - n sum_(k=1)^K n_k/n g_k$

so: $sum_(k=1)^K n_k/n g_k = nabla f(w_t)$

== Pseudocode:

=== Server Executes:
#pseudocode-list[
  + initialize $w_0$
  + *for* each round $t = 1, 2, ...$ *do*
    + $m <- "max"(C dot K, 1)$
    + $S_t <- ("random set of" m "clients")$
    + *parallel for* each client $k in S_t$
        + $w_(t+1)^k <- "k.update"(w_t) $
    + *end*
    + $m_t <- sum_(k in S_t) n_k$
    + $w_t + 1 <- sum_(k in S_t) n_k/m_t w_(t+1)^k$
  + *end*
]

=== Client Executes:
#pseudocode-list[
  + $B <- ("split" P_k "into batches of size B")$
  + *for* each local epoch $i$ to $E$ *do*
    + *for* batch $b in B$ *do*
        + $ w <- w - n nabla cal(l) (w;b) $
    + *end*
  + *end*
  + return $w$ to server
]

== Technologies:
- Image Classification and Language Modeling
- Datasets
    - CIFAR-10
    - CIFAR-1000
    - MNIST
    - Complete Works of William Shakespeare

- Number of client nodes for testing purposes: 600~
- One server
- Avaliables in PyTorch and TensorFlow

= Model Agnostic Clustered Federated Learning

Defines Federated Learning in the same way that the paper above, but also states that because the data in different devices are vastly different, the server updates are not great, and they need to think in a different way - by clustering devices with common data, before updating the master model.

This paper defines the Federated Learning mathematically as:

Client - Stochastic Gradient Descent with mini-batches sampled from it's local data $D_i$:

$ nabla theta_i^t+1 = "SGD"_k (theta^i, D_i) - theta^t, i = 1, .., m $

Server - Agregates all the client's data and weighed averaged:

$ theta^(t+1) = theta^t + sum_(i=1)^m (|D_i|)/(|D|) Delta theta_i^(t+1) $

The Clustered Federated Learning assumes that the assumption that there is a parameter configuration $ theta^* in Theta $ that (locally) minimizes the risk in all clients doesn't exist, since it's a possibility that:

- Clients might have disagreeing conditional distributions
- The model is not expressive enough

== Assumption:
There are groups of the population that are similar enough so the Federated Learning works for them.

We can use a cosine similarity between their gradient updates to separate them in groups.

== Federated Learning in Multi-UAV

Neural Network Mode: Convolutional

Problems: Sending data where the ground station is in a place with bad quality signal between the drone-station and the drone swarm.

Drones have local training sets of data, same thing as the two other papers.

This paper feels more about the dificulties of communication between the drones than the Federated learning.
