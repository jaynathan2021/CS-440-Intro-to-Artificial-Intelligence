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
This is the main entry point for MP10. You should only modify code within this file.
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
         # tensorflow_2 > pytorch    >:)
        super(NeuralNet, self).__init__()
        self.loss_fn = loss_fn
        
        # set up convolving layers
        self.clayer1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.clayer2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        # set up batch norm layers
        self.blayer1 = nn.BatchNorm2d(32)
        self.blayer2 = nn.BatchNorm2d(64) # ----> 64 gives me the best accuracy for 2 convolution layers
        # set up final layer (31x31 pixel image * 64 chanels --> for each layer)
        self.flayer = nn.Linear(31 * 31 * 64, out_size)

        # optimizer obj
        self.optimizer = optim.SGD(self.parameters(), lr=lrate)
        
    def forward(self, x):
        """
        Performs a forward pass through your neural net (evaluates f(x)).

        @param x: an (N, in_size) Tensor
        @return y: an (N, out_size) Tensor of output from the network
        """
        # reshape data for autograder: input (N, 2883) ---> (N, 3, 31, 31)
        x = x.view(-1, 3, 31 ,31)

        # batch normalizin layer 1
        x = self.blayer1(self.clayer1(x))
        # changing activation function to LeakyReLU 
        x = F.leaky_relu(x)
        # batch normalizin layer 2
        x = self.blayer2(self.clayer2(x))
        # changing activation function to LeakyReLU
        x = F.leaky_relu(x)
        
        # flatten the tensor to 1d for final layer
        x = x.flatten(start_dim=1)

        # return final layer
        return self.flayer(x)

    def step(self, x, y):
        """
        Performs one gradient step through a batch of data x with labels y.

        @param x: an (N, in_size) Tensor
        @param y: an (N,) Tensor
        @return L: total empirical risk (mean of losses) for this batch as a float (scalar)
        """
        # skip gradients? <--- sets grad to 0
        self.optimizer.zero_grad()
        # set pred labels
        y_labels = self.forward(x)
        
        # set loss
        loss = self.loss_fn(y_labels, y)

        # backprop --> go through dataset backwards
        loss.backward()

        # update weights in optimize obj (Seq stuff)
        self.optimizer.step()
        # loss during run
        return loss.item()


def fit(train_set,train_labels,dev_set,epochs,batch_size=100):
    """ 
    Make NeuralNet object 'net'. Use net.step() to train a neural net
    and net(x) to evaluate the neural net.

    @param train_set: an (N, in_size) Tensor
    @param train_labels: an (N,) Tensor <----- has all pos labels?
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
    # stand train & dev sets (data standardization for training)
    train_set = (train_set - train_set.mean(dim=0))/train_set.std(dim=0)
    dev_set = (dev_set - dev_set.mean(dim=0))/dev_set.std(dim=0)

    # initialize size
    in_size = train_set.shape[1]
    out_size = len(torch.unique(train_labels))

    # initialize NeuralNet
    net = NeuralNet(lrate=0.01, in_size=in_size, out_size=out_size, loss_fn=nn.CrossEntropyLoss())
    
    # feed data-loader
    train_data = get_dataset_from_arrays(train_set, train_labels)
    # shuffle = false, for autograder
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=False)

    # training:
    # total loss @ beginning of each epoch
    losses = []
    # epoch -> going through dataset forward & back once
    for epoch in range(epochs):
        # step through data in current batch
        loss_list = list(map(lambda batch: net.step(batch['features'], batch['labels']), train_loader))
        # avg the losses for the current epoch
        average_loss = sum(loss_list) / len(train_loader)
        # update losses list
        losses.append(average_loss)

    # development:
    # tracking gradients? <--- do we need to track grad for val data (imma just skip it for now)
    with torch.no_grad():
        # pred output from dev set
        yhats = net(dev_set)
        # get predicted class label & separate then move to cpu ---> as numpy array
        yhats = yhats.argmax(dim=1).detach().cpu().numpy()

    return losses, yhats, net