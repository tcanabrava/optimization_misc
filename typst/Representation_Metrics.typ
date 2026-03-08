= What are Representation Metrics?
Representational similarity metrics are statistical or computational measures used to quantify the similarity between learned representations or internal activation patterns in neural networks. These metrics allow researchers to compare representations across different models, network layers, training regimes, and datasets, and are also widely used to study correspondences between artificial neural networks and biological neural systems.


= Different types of Representational Similarity metrics
- Centered Kernel Alignment (CKA) (Linear and Radial Basis Function (RBF) kernels)
- Representational Similarity Analysis (RSA)
- Canonical Correlation Analysis (CCA) and variants like SVCCA (Singular Value) and PWCCA (Projection-Weighted)
- Procrustes analysis (orthogonal Procrustes distance, Permuted Procrustes distance)
- Soft-matching similarity metrics (e.g., cosine similarity, Euclidean distance)
- Composite/Dual Similarity (SimProx: Gaussian + Cosine)


= Centered Kernel Alignment (CKA)
CKA is a similarity metric that measures the similarity between two sets of representations by comparing their kernel matrices. It can be computed using either a linear kernel (linear CKA) or a non-linear kernel such as the Radial Basis Function (RBF) kernel (RBF CKA). 
It is widely used to identify correspondences between layers of different architectures and understand the impact of width and depth on learning. 
It can be used in federatted learning for model comparison and aduiting internal representations across clients. It can also be sued in similarity-based parameter pruning. 
Unlike older metrics, it reliably identifies that architecturally identical layers learn similar things.

*The formula for CKA is:*
$ op("CKA")(X, Y) = (op("HSIC")(X, Y)) / sqrt(op("HSIC")(X, X) * op("HSIC")(Y, Y)) $
where HSIC is the Hilbert-Schmidt Independence Criterion, which measures the dependence between two sets of representations.

*Justification for CKA:*
- CKS is invariant to orthogonal transformations (meaning it doesn't care about neuron permutations) and isotropic scaling, making it robust for comparing representations across different layers and architectures.
- CKA can capture both linear and non-linear relationships between representations, depending on the choice of kernel, making it versatile for various applications.
- It passes the "sanity check" such as matching corresponding layers across different architectures and identifying correspondences between layers of different widths and depths, where other metrics like CCA fail.

= Representational Similarity Analysis (RSA)
RSA is a method that compares the representational geometry of two sets of representations by constructing representational dissimilarity matrices (RDMs) and then comparing these matrices. It is commonly used in neuroscience to compare neural representations across different brain regions or between brains and artificial neural networks. 
In federated learning, RSA can be used to compare the internal representations learned by different clients or to study how representations evolve during training.
It can be used to align human and machine representations, and detect syntactic and semantic feature encoding.
RSA captures the relational geometry of representations—how a model organizes the "space" between different types of images (e.g., different types of tumors).

= justification for RSA:
- RSA provides a principled way to compare internal representations across models regardless of architecture, layer size, or species.
- It has the strongest discriminative capacity for model families (d-prime of 3.95) and high classification accuracy for model pairs (ROC-AUC > 0.92)
- It effectively filters out incidental variations while preserving essential computational signatures
- By operating on RDMs indexed by stimuli rather than neurons, it is invariant to linear transformations and captures the relational structure of representations, reflecting semantic organization rather than absolute feature values. This makes RSA robust to heterogeneous data, interpretable through visualized similarity patterns, and flexible in detecting both low- and high-level representational structures.

= Canonical Correlation Analysis (CCA / PWCCA / SVCCA)
CCA is a multivariate statistical method used to find linear combinations of two sets of variables (representations) that are maximally correlated with each other. 
Given two activation matrices $L_1$ and $L_2$, CCA finds vectors $w_1$ and $w_2$ such that the correlation between $L_1 w_1$ and $L_2 w_2$ is maximized.
In deep learning, standard CCA often fails because the number of neurons (features) often exceeds the number of data points, leading to spurious correlations. 
This led to the development of:
SVCCA (Singular Value CCA): Combines Singular Value Decomposition (SVD) with CCA to prune noise and focus on the most important directions in the representation space.
PWCCA (Projection-Weighted CCA): Extends SVCCA by using a weighted mean of canonical correlations, giving more influence to the directions that are more important to the original representation.
CCA and its variants (PWCCA and SVCCA) find weights for columns in representations such that their linear combinations have maximal correlation.
SVCCA (Singular Value) and PWCCA (Projection-Weighted) are variants designed for deep learning dynamics.
 
 *Justification for CCA and its variants:*
- CCA and its variants are useful for identifying linear relationships between sets of variables, making them suitable for comparing representations across different layers or architectures.
- SVCCA and PWCCA are specifically designed to handle the high-dimensional and complex nature of deep learning representations, providing more robust and interpretable similarity measures.
- CCA can capture the shared variance between two sets of representations, while SVCCA and PWCCA can account for the importance of different components, making them effective for analyzing deep learning dynamics and understanding how representations evolve during training.
- It is invariant to all invertible linear transformations. This is useful if you assume the absolute scale of a feature doesn't matter for the final prediction.
- Quantifies similarity by identifying bases that maximize correlation between two matrices.

= Procrustes analysis
Procrustes analysis is a form of geometric shape analysis. It seeks to align two sets of representations (matrices $X$ and $Y$) by finding the optimal orthogonal transformation (rotation and reflection) that minimizes the sum of squared differences between them.
The core of the metric is the Orthogonal Procrustes Problem, which seeks an orthogonal matrix Ω where
$ 
 Ω^T Ω = I \, text(" to minimize ") \, \| X Ω - Y \|_F
$
In neural networks, since the "order" of neurons is arbitrary, Permuted Procrustes is often used. This variant adds a permutation matrix to the optimization, ensuring that neurons in Model A are matched with their most functional counterparts in Model B before calculating the distance.

= Justification for Procrustes analysis:
- Procrustes distance can be more predictive of a model's functional behavior (e.g., error patterns and classification decisions) than metrics like CKA or CCA. In medical imaging, it can help assess whether two models make similar diagnostic decisions.
- It is sensitive to the depth of learning: Procrustes can better distinguish trained features from random initialization compared to some similarity metrics.
- Unlike CCA, which allows any invertible linear transformation, Procrustes only permits orthogonal transformations, making it stricter and more interpretable.
- It is widely used for comparing artificial neural networks with biological systems, such as the human visual cortex, when functional correspondence is important.

= Soft-matching similarity metrics (e.g., cosine similarity, Euclidean distance)
Soft-matching similarity metrics perform direct comparisons between activation vectors in a high-dimensional representation space. Unlike alignment-based metrics such as Procrustes analysis, which seek an optimal transformation between representations, soft-matching metrics quantify similarity by directly measuring the closeness between corresponding vectors $x$ and $y$. 

- *Cosine Similarity:* Measures the cosine of the angle between two vectors. It is defined as:
$ cos(theta) = frac(bold(x) dot bold(y), norm(bold(x)) norm(bold(y))) $
It ranges from -1 to 1, where 1 means the vectors point in the exact same direction.

- *Euclidean Distance:* Measures the straight-line distance between two points in space:
$
d(bold(x), bold(y)) = sqrt(sum_(i=1)^n (x_i - y_i)^2)
$
It captures the absolute difference in magnitude and orientation.

= Justification for Soft-matching similarity metrics:
- Soft-matching metrics operate directly on vectors and typically require $O(n)$ operations for vectors of dimension $n$. This is significantly more efficient than matrix-based similarity methods such as Centered Kernel Alignment or Representational Similarity Analysis, which can require quadratic or higher computational complexity.
- Cosine similarity is central to contrastive self-supervised learning methods such as SimCLR and Momentum Contrast through the InfoNCE Loss objective.
- Cosine similarity is scale-invariant, focusing on vector direction rather than magnitude, making it robust to variations across heterogeneous datasets.
- Euclidean distance measures both magnitude and direction differences and is closely related to mean squared error objectives.
- Their simplicity and low computational cost make them practical for resource-constrained client devices in decentralized training.

= Composite/Dual Similarity (SimProx: Gaussian + Cosine)
SimProx is a hybrid weighting mechanism used in Federated Learning to quantify the relationship between local client updates ($w_k$) and the global model ($w_g$). Unlike single-metric approaches, SimProx computes a dual-similarity score that treats the model updates as vectors in a high-dimensional Hilbert space.

It combines two distinct geometric properties:
- *Directional Alignment (Cosine):* Measures the angular similarity to ensure local gradients are pointing toward a consistent global objective.
- *Numerical Closeness (Gaussian/RBF):* Measures the absolute spatial distance to ensure the magnitude of the update is within a stable "proximal" range.

The resulting weight $alpha_k$ for a client is typically a function of both:
$
op("SimProx")(w_g, w_k) =
op("Cosine")(w_g, w_k) *
exp(-(norm(w_g - w_k)^2) / (2 sigma^2))
$

= Justification for SimProx:
- Combines cosine similarity (direction) and Gaussian distance (magnitude) to capture both aspects of client updates.
- Gaussian component down-weights updates far from the global model.
- Reduces impact of updates from clients with unusual data distributions.
- Cosine weighting prioritizes updates aligned with global optimization, reducing gradient interference.
- The "Prox" in SimProx refers to Proximal Regularization. Using a similarity metric that includes a distance penalty is mathematically justified as it restricts the local search space. This prevents the "weight explosion" or "divergence" common when training deep models on small, localized medical datasets.
- Unlike FedAvg, SimProx weights updates by geometric consistency with the global model, not data size.

= Comparison and Performance Under Constraints
- Non-IID Data Performance: SimProx is specifically designed for non-IID challenges by weighting updates based on similarity. CKA and RSA are used to understand why models diverge under non-IID conditions

- Client Clustering/Personalization: HypCluster and IFCA use model similarity to form client clusters. FedAvg+kNN-Per uses the Euclidean distance between representations to build local k-nearest neighbor models for personalization

= Preferred Use Cases:
Use RSA or CKA for deep architecture analysis and interpretability. Use Soft-matching or RSA for maximum discriminative capacity across different model families. Use SimProx for active aggregation in a live FL pipeline to improve accuracy under heterogeneity.