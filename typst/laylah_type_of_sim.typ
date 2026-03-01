
A similarity metric is a mathematical function that tells you: “How similar are two things?” \
In Federated Learning (FL), the “two things” are usually:
- Two client models
- Two gradient vectors
- Two weight updates
- Two feature representations
- Two client data distributions
So mathematically: If client $i$ has update vector $g_i$ and client $j$ has update vector $g_j$,
a similarity metric computes: Sim(gi, gj) 

= Why Similarity Matters in Federated Learning
In standard FL (FedAvg): \
The global model update is a weighted average of client updates:
$
w_"global" = sum_k (n_k / n) w_k
$
Where $w_k$ is the update from client $k$, $n_k$ is the number of samples at client $k$, and $n$ is the total number of samples across all clients. \
But if some clients have very different data distributions (non-IID), their updates might conflict, leading to slower convergence or worse performance. \
By using similarity metrics, FedSim can identify which clients have similar updates and give them more weight in the aggregation, while down-weighting clients with dissimilar updates. \
= How SIM Works
1. Each client computes its local update $g_k$ based on its data.
2. The server collects all client updates and computes pairwise similarities between them using a chosen similarity metric (e.g., cosine similarity).
3. The server then computes a similarity-based weight for each client update, giving more weight to updates that are similar to others.
4. The global model is updated using a weighted average of the client updates, where the weights are based on their similarities.

= Similarity Metrics affect
- Convergence speed: More similar updates can lead to faster convergence.
- Final model performance and accuracy: By emphasizing similar updates, the global model may generalize better.
- client fairness: Similarity-based weighting can help mitigate the impact of outlier clients with very different data distributions.
-client clustering: Similarity metrics can help identify clusters of clients with similar data distributions, which can be useful for personalized federated learning.

= Different types of similarity metrics =
- Cosine similarity
- Euclidean distance
- Dot product similarity
- Mahalanobis distance

1. Cosine similarity: Measures the cosine of the angle between two vectors. It ranges from -1 (opposite) to 1 (identical). \

2. Euclidean distance: Measures the straight-line distance between two vectors. Lower values indicate more similarity. \

3. Dot product similarity: Measures the dot product of two vectors. Higher values indicate more similarity. \
4. Mahalanobis distance: Measures the distance between two vectors while considering the covariance of the data. Lower values indicate more similarity. \
5. Person correlation: Measures the linear correlation between two vectors. It ranges from -1 (perfect negative correlation) to 1 (perfect positive correlation). \
6. kl divergence: Measures how one probability distribution diverges from a second, expected probability distribution. Lower values indicate more similarity. \
