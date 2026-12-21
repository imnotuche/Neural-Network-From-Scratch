class LRDecay():

    #lr: learning rate
    #rate: rate of decay
    def __init__(self, lr, rate = 0.001):
        self._learning_rate = lr
        self._decay_rate = rate
        self._iteration = 1

    def forward(self):

        #on first iteration, return the initial learning rate
        if self._iteration == 1:
            return self._learning_rate

        #apply the decay formula
        self.lr = self._learning_rate/(1+(self._decay_rate*self._iteration))
        self._iteration += 1 #increment iteration number
        return self.lr