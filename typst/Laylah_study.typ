#set page(
paper : "a4",
margin: (x:1cm, y: 1cm)
)

#set text(
  font: "New Computer Modern",
  size: 20pt
)

#align(left)[
  *Paper: FedSim: similarity guided model aggregation for federated learning. *
]

#par(justify: true)[
  The paper proposes FedSim, a federated learning algorithm that uses similarity between clients to improve aggregation 
  - Using client gradients to compute similarity.
  - Conduct a comparative evaluation of FedSim, against the state-of-the-art FedAvg and FedProx to study performance and training stability using 4 real-world datasets and 6 synthetic datasets
]
= FedSim 
FedSim is a federated learning algorithm that incorporates similarity metrics to guide the aggregation of client updates. \
The similarity-guided FedSim algorithm, introduced in this paper, decomposes FL aggregation into local and global steps. Clients with similar gradients are clustered to provide local aggregations, which thereafter can be globally aggregated to ensure better coverage whilst reducing variance. \
Similarity knowledge can also be used to
discover divergent clients, therein help temper their influence on the global ag
gregation (i.e. reduce variation)

= FedAvg 
FedAvg is the standard federated learning algorithm where the global model is updated by averaging the client updates. 
At each FL round, locally optimised client models are aggregated to create a new
and improved global model at a central location and is repeated as many rounds
until model convergence or application imposed resource constraints are reached. \
However, it does not consider the similarity between client updates, which can lead to suboptimal performance when clients have non-IID data distributions.

= FedProx 
FedProx is a federated learning algorithm that introduces a proximal term to the local objective function to address the issue of heterogeneity in client data. \
It modifies the local training objective to include a term that penalizes the distance between the local model and the global model, which helps to mitigate the impact of non-IID data distributions. \
However, it does not explicitly use similarity metrics to guide the aggregation process, which can limit its effectiveness in certain scenarios.

= Method 
#image("FEDSIM.png")


#align(left)[
  *Paper 2: Measuring Data Similarity for Efficient Federated Learning:*
]

To solve redundancy and non-IID problems, they propose: Use Similarity  metrics to cluster clients. The core idea is to use statistical similarity metrics to cluster clients and improve client selection.\

They simulate  label-skewed and cluster clients using these metrics:
- Cosine similarity
- Euclidean distance
- Mean squared error
- KL divergence
- wasserstein distance
- manhattan distance
- Maximum mean discrepancy
- JENSEN-SHANNON divergence
- chebyshev distance
\
These metrics are used to measure the similarity between client data distributions, which can help to identify clusters of clients with similar data and improve the efficiency of federated learning. \ 
Purpose:\
-Group similar clients
-select dissimilar clusters per rounfd to train the global model
-reduce redundancy
-improve convergence and efficiency

= Cleints Selecton strategy 
client selection relies on the sample size and various similarity methods. As such, clients with more samples are weighted the most.  It is also mentioned that measuring client similarity enables better clustering and leads to better performance. The considered similarity refers to the representative gradient, i.e., the difference between the updated
model of a client and the global model. The authors apply only distance metrics to compute the similarity between clusters.

= The Method
The clients are grouped at the data level using their gradient as a similarity criterion. The authors used a probabilistic deep learning model to create a personalized feature extractor integrated
into each client. To estimate client similarity, the server sends the model of all other clients to each client to measure the discrepancy between the two distributions. Based on the resulting discrepancy, the server then clusters the clients.The Gradient is used as an insight to estimate the skewness of the cleint using Hoeffding's inequality.\

This work aims to compare a broad set of similarity metrics to gain in-depth insights into the FL performance under different degrees of skewness in label distributions. 

= Statistical Similarity Metrics
a) cosine function: 
$
cos_(i,j) = frac(angle.l(p_i, p_j), norm(p_i) norm(p_j)), 
quad "for" i != j
$

b) Euclidean distance:
$
D_(i,j) =
(sum_(k=1)^K (p_(i,k) - p_(j,k))^2)^(1/2),
quad "for" i != j
$

c) Manhattan distance:
$
M_(i,j) =
sum_(k=1)^K abs(p_(i,k) - p_(j,k)),
quad "for" i != j
$

d) KL divergence:

etc..

= performance Results 
we evaluate the number of required rounds in the FL process and the standard deviation of the achieved accuracy for 3 consecutive rounds, considering apredetermined accuracy threshold of 97%. 
#image("similarity-based.png")
