 def forward(self, x):
        """
        Performs a forward pass through your neural net (evaluates f(x)).

        @param x: an (N, in_size) Tensor
        @return y: an (N, out_size) Tensor of output from the network
        """
        # raise NotImplementedError("You need to write this part!")
        return self.neural_network(x)

    def step(self, x, y):
        """
        Performs one gradient step through a batch of data x with labels y.

        @param x: an (N, in_size) Tensor
        @param y: an (N,) Tensor
        @return L: total empirical risk (mean of losses) for this batch as a float (scalar)
        """
        # raise NotImplementedError("You need to write this part!")
        yhat = self.forward(x)
        loss = self.loss_fn(yhat, y)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

def standardize_data(data):
        mean = torch.mean(data)
        std = torch.std(data)
        return (data - mean) / std
    
    loss_fn = nn.CrossEntropyLoss()
    learning_rate = 0.01
    losses, yhats = [], []
    
    net = NeuralNet(learning_rate, loss_fn, len(train_set[0]), 4)
    
    stan_train = standardize_data(train_set)
    stan_dev = standardize_data(dev_set)
    
    dataset = get_dataset_from_arrays(stan_train, train_labels)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    losses = []
    for epoch in range(epochs):
        total_loss = 0
        for instance in dataloader:
            x, y = instance['features'], instance['labels']
            loss = net.step(x, y)
            total_loss += loss
        losses.append(total_loss)
    yhats = np.argmax(net(stan_dev).detach().numpy(), axis=1)
    return losses, yhats, net