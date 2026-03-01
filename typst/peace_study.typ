#set page(
  paper: "a4",
  margin: (x: 1.8cm, y: 1.5cm),
)
#set text(
  font: "New Computer Modern",
  size: 12pt
)
#set par(
  leading: 0.52em,
)

= Communication-Efficient Learning of Deep Networks from Decentralized Data
== (McMahan et al., AISTATS 2017)

== Problem statement

This paper tries to solve one main problem:

How can we train a machine learning model using data from many people’s phones without collecting their data?

Instead of sending everyone’s private data to a central server, the idea is to let the data remain on each person’s device. The model is trained locally, and only the model updates are sent to a central server.

The authors introduce *Federated Learning*.

Federated learning is an ML approach where models are trained across multiple servers without sharing the raw data with the central server.

== Why Is This Important?

Modern devices generate large amounts of private data such as:

- Text messages  
- Photos  
- Voice recordings  
- Keyboard typing data  

Uploading this information to a central server creates privacy risks. Federated learning reduces this risk by keeping the raw data on the device.

== Challenges

Although the idea sounds simple, there are several challenges.

=== 1. Everyone’s Data Is Different (Non-IID)

Each user has different types of data.  
One user might mostly type about sports.  
Another might discuss politics.  
Another might use a different language entirely.

Each client has its own data distribution.

$ F_k(w) \neq f(w) $

Because of this, the data distribution is different for every device. This makes training more difficult.

=== 2. Some Users Have More Data Than Others

Some people use their devices heavily and generate lots of data. Others use them less frequently.

This means their contributions to training should not be treated equally.

=== 3. There Could Be Millions of Devices

Federated learning may involve thousands or even millions of devices, not just a small group of servers in a data center.

This changes how training must be designed.

=== 4. Communication Is Expensive

Mobile devices may have:

- Slow internet  
- Limited data plans  
- Unstable connections  

Because of this, reducing communication between devices and the server is extremely important.

== The Proposal

The authors introduce an algorithm called *Federated Averaging (FedAvg)*. where:

1. The server sends the current global model to a group of devices.
2. Each device trains the model locally using its own data.
3. Each device sends its updated model back to the server.
4. The server averages all the updated models.
5. The process repeats.

The important improvement is that each device performs several training steps locally before sending updates back. This greatly reduces the number of communication rounds.

== FederatedAveraging (FedAvg) Algorithm

Instead of performing one gradient step per communication round, each client performs multiple local updates before averaging.

=== Algorithm Overview

For each communication round:

1. The server selects a fraction $C$ of clients.
2. The server sends the current global model $w_t$.
3. Each selected client performs local SGD:
   - $E$ local epochs
   - minibatch size $B$
4. Clients return updated models.
5. The server computes a weighted average:

$
w_(t+1) = sum_(k=1)^K (n_k / n) w_k
$

=== Key Hyperparameters

- $C$ : fraction of clients per round
- $E$ : number of local epochs
- $B$ : local minibatch size

Increasing $E$ increases local computation and reduces communication.

== Why Does Averaging Work?

If all devices start from the same initial model and train locally for a short time, their updated models remain relatively similar.

Because they are still close to each other, averaging them produces a meaningful global model.

However, if devices started from completely different models, averaging would not work well.

This shows that similarity between local models is important.

== What They Discovered

The authors found that:

- Their method reduces communication by 10 to 100 times compared to standard distributed training.
- The method still works even when user data is very different.
- Increasing local training improves efficiency, but only up to a point.
- If devices train too much locally, their models drift too far apart and performance can decrease.


== What Is Model Drift?

Model drift happens when each device trains extensively on its own unique data. The local models begin to move in different directions.

When the server averages these very different models, performance may drop or training may become unstable.
local training reduces cost however too much local training causes model drift
This concept is directly related to similarity in federated learning. The more similar the local models are, the better averaging works.

== The Idea of the Paper

The key insight of this paper is that they can trade computation for communication.

Instead of communicating frequently, devices perform more local computation. This reduces communication rounds while still maintaining strong model performance.


