import pytest

from utils.learning_rate_decay import LRDecay


@pytest.fixture
def lr_decay() -> LRDecay:
    return LRDecay(lr=0.1, rate=0.01)


#verify that the first call returns the initial learning rate without decay
def test_initial_learning_rate(lr_decay: LRDecay):
    assert lr_decay.forward() == 0.1


#verify that the learning rate follows the inverse-time decay formula
def test_learning_rate_decay(lr_decay: LRDecay):
    lr_decay.forward() #first iteration

    expected_lr: float = 0.1 / (1 + (0.01 * 2))

    assert lr_decay.forward() == pytest.approx(expected_lr)


#verify that the learning rate progressively decreases with each iteration
def test_learning_rate_decreases(lr_decay: LRDecay):
    lr1: float = lr_decay.forward()
    lr2: float = lr_decay.forward()
    lr3: float = lr_decay.forward()

    assert lr1 > lr2 > lr3


#verify that the iteration counter increments after each forward call
def test_iteration_count(lr_decay: LRDecay):
    lr_decay.forward()
    assert lr_decay.get_iteration_number() == 2

    lr_decay.forward()
    assert lr_decay.get_iteration_number() == 3


#verify that a zero decay rate keeps the learning rate constant
def test_zero_decay_rate():
    decay: LRDecay = LRDecay(lr=0.1, rate=0)

    lr1: float = decay.forward()
    lr2: float = decay.forward()
    lr3: float = decay.forward()

    assert lr1 == lr2 == lr3 == 0.1