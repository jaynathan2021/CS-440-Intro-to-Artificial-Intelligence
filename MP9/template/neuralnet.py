# neuralnet.py
# ---------------
# Licensing Information:  You are free to use or extend this projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to the University of Illinois at Urbana-Champaign
#
# Created by Justin Lizama (jlizama2@illinois.edu) on 10/29/2019
# Modified by James Soole for the Fall 2023 semester

"""
This is the main entry point for MP9. You should only modify code within this file.
The unrevised staff files will be used for all other files and classes when code is run, 
so be careful to not modify anything else.
"""

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from utils import get_dataset_from_arrays
from torch.utils.data import DataLoader


class NeuralNet(nn.Module):
    def __init__(self, lrate, loss_fn, in_size, out_size):
        """
        Initializes the layers of your neural network.

        @param lrate: learning rate for the model
        @param loss_fn: A loss function defined as follows:
            @param yhat - an (N,out_size) Tensor
            @param y - an (N,) Tensor
            @return l(x,y) an () Tensor that is the mean loss
        @param in_size: input dimension
        @param out_size: output dimension

        For Part 1 the network should have the following architecture (in terms of hidden units):
        in_size -> h -> out_size , where  1 <= h <= 256
        
        We recommend setting lrate to 0.01 for part 1.

        """
        super(NeuralNet, self).__init__()
        self.loss_fn = loss_fn
        # Went with suggested way: Kaiming He
        # Hidden layer using nn.Sequential
        # Set Max Hidden layer amount
        max_hidden = 150
        self.hidden_layer = nn.Sequential(nn.Linear(in_size, max_hidden), 
                                          nn.ReLU(), 
                                          nn.Linear(max_hidden, out_size)  )
        # Stochastic Gradient Descent Optimizer for that goes with CrossEntropyLoss
        self.optimizer = optim.SGD(self.parameters(), lr=lrate)
    

    def forward(self, x):
        """
        Performs a forward pass through your neural net (evaluates f(x)).

        @param x: an (N, in_size) Tensor
        @return y: an (N, out_size) Tensor of output from the network
        """
        # Explicitly evaluate Fw(X)
        return self.hidden_layer(x)

    def step(self, x, y):
        """
        Performs one gradient step through a batch of data x with labels y.

        @param x: an (N, in_size) Tensor
        @param y: an (N,) Tensor
        @return L: total empirical risk (mean of losses) for this batch as a float (scalar)
        """
        # Go forwards through data once
        forward_step = self.forward(x)
        loss = self.loss_fn(forward_step, y)
        # "Be sure to call zero_grad() on your optimizer in order to clear the gradient buffer."
        self.optimizer.zero_grad()
        loss.backward()
        # Update optimizer
        self.optimizer.step()

        return loss.item()



def fit(train_set,train_labels,dev_set,epochs,batch_size=100):
    """ 
    Make NeuralNet object 'net'. Use net.step() to train a neural net
    and net(x) to evaluate the neural net.

    @param train_set: an (N, in_size) Tensor
    @param train_labels: an (N,) Tensor
    @param dev_set: an (M,) Tensor
    @param epochs: an int, the number of epochs of training
    @param batch_size: size of each batch to train on. (default 100)

    This method *must* work for arbitrary M and N.

    The model's performance could be sensitive to the choice of learning rate.
    We recommend trying different values in case your first choice does not seem to work well.

    @return losses: list of floats containing the total loss at the beginning and after each epoch.
        Ensure that len(losses) == epochs.
    @return yhats: an (M,) NumPy array of binary labels for dev_set
    @return net: a NeuralNet object
    """
    
    # Data Standardization X:=(X−μ)/σ
    # Training data standardizat
    train_set_mean = torch.mean(train_set)
    train_set_std = torch.std(train_set)
    training_data_set = (train_set - train_set_mean) / train_set_std 
    # Developement data stand
    dev_set_mean = torch.mean(dev_set)
    dev_set_std = torch.std(dev_set)
    training_dev_set = (dev_set - dev_set_mean) / dev_set_std 

    # Setting args for Neural Net
    lr = 0.01
    loss_fn = nn.CrossEntropyLoss()
    in_size = training_data_set.shape[1] 
    out_size = len(torch.unique(train_labels))
    # Declarate & Init Neural Net Object
    net = NeuralNet(0.01, loss_fn, in_size, out_size)

    # Loading data into training & development sets
    data = get_dataset_from_arrays(training_data_set, train_labels)
    loaded_training_set = DataLoader(data, batch_size=batch_size, shuffle=False)

    # Construct list of losses
    losses = []
    # Iterate through each epoch and the find corresponding loss
    for epoch in range(epochs):
        for batch in loaded_training_set:
            # Perform gradient update
            # *Averaging done for us
            data = batch.get('features')
            class_label = batch.get('labels')
            # Needed to add this check at one point
            if data is not None and class_label is not None:
                losses.append(net.step(data, class_label))
    
    # Construct array with labels
    yhats = net(training_dev_set).max(dim=1).indices.detach().cpu().numpy() 
    
    return losses, yhats, net
