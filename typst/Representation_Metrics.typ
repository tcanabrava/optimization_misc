= What are Representation Metrics?
Representational similarity metrics are statistical or computational measures used to quantify the similarity between learned representations or internal activation patterns in neural networks. These metrics allow researchers to compare representations across different models, network layers, training regimes, and datasets, and are also widely used to study correspondences between artificial neural networks and biological neural systems.


= Different types of Representational Similarity metrics
- Centered Kernel Alignment (CKA) (Linear and Radial Basis Function (RBF) kernels)
- Representational Similarity Analysis (RSA)
- Canonical Correlation Analysis (CCA) and variants like SVCCA (Singular Value) and PWCCA (Projection-Weighted)
- Procrustes analysis (orthogonal Procrustes distance, Permuted Procrustes distance)
- Linear Prediction Similarity (LPS)
- Soft-matching similarity metrics (e.g., cosine similarity, Euclidean distance)
- Nearest-Neighbor Metrics (Mutual k-nearest neighbors, Jaccard Similarity, Rank Similarity, 2nd-Order Cosine Similarity)
- Topology-based Measures (Multi-Scale Intrinsic Distance (IMD), Representation Topology Divergence (RTD))
- Composite/Dual Similarity (SimProx: Gaussian + Cosine)
- Descriptive statistics (e.g., mean, variance, skewness of activations)

= Centered Kernel Alignment (CKA)
CKA is a similarity metric that measures the similarity between two sets of representations by comparing their kernel matrices. It can be computed using either a linear kernel (linear CKA) or a non-linear kernel such as the Radial Basis Function (RBF) kernel (RBF CKA). It is widely used to identify correspondences between layers of different architectures and understand the impact of width and depth on learning. It can be used in federatted learning for model comparison and aduiting internal representations across clients. It can also be sued in similarity-based parameter pruning. 

*The formula for CKA is:*
$ op("CKA")(X, Y) = (op("HSIC")(X, Y)) / sqrt(op("HSIC")(X, X) * op("HSIC")(Y, Y)) $
where HSIC is the Hilbert-Schmidt Independence Criterion, which measures the dependence between two sets of representations.

*Justification for CKA:*
- CKS is invariant to orthogonal transformations and isotropic scaling, making it robust for comparing representations across different layers and architectures.
- CKA can capture both linear and non-linear relationships between representations, depending on the choice of kernel, making it versatile for various applications.
- It passes the "sanity check" such as matching corresponding layers across different architectures and identifying correspondences between layers of different widths and depths, where other metrics like CCA fail.

= Representational Similarity Analysis (RSA)
RSA is a method that compares the representational geometry of two sets of representations by constructing representational dissimilarity matrices (RDMs) and then comparing these matrices. It is commonly used in neuroscience to compare neural representations across different brain regions or between brains and artificial neural networks. In federated learning, RSA can be used to compare the internal representations learned by different clients or to study how representations evolve during training.