*Dataset*
 + MNIST (as of now)
 + We divide the dataset into 5 non-IID partitions, where each client receives a different subset of the data. For example, one client may receive mostly images of digits 0-4, while another client may receive mostly images of digits 5-9. This simulates a realistic scenario where clients have access to different types of data, which can lead to challenges in training a global model that performs well across all clients.
 + We also keep a subset of the data as a common test set that is available to the server. This allows us to evaluate the performance of the models on a consistent benchmark and compare the results across different clients and epochs.
*Number of clients*
 + 5 (as of now)
*Model architecture*
 + A simple convolutional neural network (CNN) architecture for this experiment. This will allow us to focus on the effects of non-IID data on the model performance without getting into the complexities of more advanced architectures.
*Similarity Metrics to Consider*
 + Representational Similarity Metrics
     - *CKA (Centered Kernel Alignment)* CKA is a similarity metric that measures the similarity between two sets of representations by comparing their kernel matrices. It can be computed using either a linear kernel (linear CKA) or a non-linear kernel such as the Radial Basis Function (RBF) kernel (RBF CKA). It is widely used to identify correspondences between layers of different architectures and understand the impact of width and depth on learning. It can be used in federatted learning for model comparison and aduiting internal representations across clients. It can also be sued in similarity-based parameter pruning. Unlike older metrics, it reliably identifies that architecturally identical layers learn similar things.
     - *Representational Similarity Analysis (RSA)* RSA is a method that compares the representational geometry of two sets of representations by constructing representational dissimilarity matrices (RDMs) and then comparing these matrices. It is commonly used in neuroscience to compare neural representations across different brain regions or between brains and artificial neural networks. In federated learning, RSA can be used to compare the internal representations learned by different clients or to study how representations evolve during training.It can be used to align human and machine representations, and detect syntactic and semantic feature encoding.RSA captures the relational geometry of representations—how a model organizes the "space" between different types of images (e.g., different types of tumors).
 + Functional Similarity Metrics
     - *Prediction disagreement* which measures differences in the final class decisions produced by the models. 
     - *Jensen–Shannon divergence* which compares the probability distributions of the model outputs, capturing differences in prediction confidence.
*WE HAVE TWO MAIN APPROACHES*
- *Non Federated learning*
    + Pass the initial model from the server to all the clients.
    + Each client trains the model on their local dataset and then sends the trained model back to the server.
    + The server then evaluates the models using different similarity metrics and we get a numerical value for each metric comapred to each model.
    + Then we go for the next epoch for each client without any aggregation and we repeat the same process for a certain number of epochs.
    + At the end we can get a table of similarity metrics for each model across different epochs and we can analyze the results to see how the models evolve over time and how the similarity metrics correlate with each other.
- *Federated learning*
    + Pass the initial model from the server to all the clients.
    + Each client trains the model on their local dataset and then sends the trained model back to the server.
    + The server then evaluates the models using different similarity metrics and we get a numerical value for each metric comapred to each model.
    + Then we perform FedAvg to aggregate all the models and get a new global model.
    + We repeat the same process for a certain number of epochs and at the end we can get a table of similarity metrics for each model across different epochs and we can analyze the results to see how the models evolve over time and how the similarity metrics correlate with each other when FedAvg is applied.
    + We also compare the results with the non-federated learning approach to see how the similarity metrics differ when aggregation is applied.
