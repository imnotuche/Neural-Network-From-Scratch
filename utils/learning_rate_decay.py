class LRDecay():

    def __init__(
        self, 
        lr : float, #learning rate
        rate : float = 0.001 #rate of decay
    ):
        self._learning_rate = lr
        self._decay_rate = rate
        self._iteration = 0 #iteration counter

    #this function returns the current iteration number
    #it was created for tests
    def get_iteration_number(self) -> int:
        return self._iteration

    def forward(self) -> float:

        #on first iteration, return the initial learning rate
        if self._iteration == 0:
            self._iteration += 1 #increment iteration number
            return self._learning_rate

        #apply the decay formula
        self.lr = self._learning_rate/(1+(self._decay_rate*self._iteration))
        self._iteration += 1 #increment iteration number
        return self.lr