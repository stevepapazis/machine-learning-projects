from typing import List, Tuple, Callable, NamedTuple, Optional, Any
from abc import ABC, abstractmethod

from pathlib import Path

import numpy as np
from numpy.typing import NDArray




IntArray   = NDArray[np.int_]
FloatArray = NDArray[np.float64]


def _as_column_batch(array: FloatArray) -> FloatArray:
    if array.ndim == 1:
        return array.reshape(-1, 1)

    if array.ndim != 2:
        raise ValueError("Expected either a 1D or 2D array")

    return array


class ActivationFunction(NamedTuple):
    """
    A structure that holds an activation (transfer) function of a layer and its derivative.
    The derivative should be computed using the functional values (the outputs of the layer).
    The input should be given as columns (input_size x batch).
    """
    name: str
    function:   Callable[[FloatArray], FloatArray]
    derivative: Callable[[FloatArray, FloatArray], FloatArray]

def _identity(x: FloatArray) -> FloatArray:
    return x
def _d_identity(x: FloatArray, identity_x: FloatArray) -> FloatArray:
    return np.ones_like(identity_x)
identity = ActivationFunction("identity", _identity, _d_identity)

def _sigmoid(x: FloatArray) -> FloatArray:
    return 1 / (1 + np.exp(-x))
def _d_sigmoid(x: FloatArray, sigmoid_x: FloatArray) -> FloatArray:
    return sigmoid_x * (1 - sigmoid_x)
sigmoid = ActivationFunction("sigmoid", _sigmoid, _d_sigmoid)

def _relu(x: FloatArray) -> FloatArray:
    return np.maximum(x, 0)
def _d_relu(x: FloatArray, relu_x: FloatArray) -> FloatArray:
    return (relu_x > 0).astype(float)
relu = ActivationFunction("relu", _relu, _d_relu)

def _leaky_relu(x: FloatArray) -> FloatArray:
    return np.maximum(x, 0.01 * x)
def _d_leaky_relu(x: FloatArray, leaky_relu_x: FloatArray) -> FloatArray:
    return np.where(leaky_relu_x > 0, 1.0, 0.01)
leaky_relu = ActivationFunction("leaky_relu", _leaky_relu, _d_leaky_relu)

def _tanh(x: FloatArray) -> FloatArray:
    return np.tanh(x)
def _d_tanh(x: FloatArray, tanh_x: FloatArray) -> FloatArray:
    return 1 - tanh_x**2
tanh = ActivationFunction("tanh", _tanh, _d_tanh)

def softmax(x: FloatArray) -> FloatArray:
    exps = np.exp(x - x.max(axis=0, keepdims=True))
    return exps / (exps.sum(axis=0, keepdims=True))

ACTIVATIONS = { activation.name: activation  for activation in (identity, sigmoid, relu, leaky_relu, tanh) }

RNG = np.random.default_rng()



class LayerInterface(ABC):
    def __init__(self, *, input_size: int, output_size: int) -> None:
        self.input_size = input_size
        self.output_size = output_size
        self.is_training = False

    @abstractmethod
    def output(self, input_: FloatArray) -> FloatArray:
        ...

    @abstractmethod
    def backpropagate(self, input_: FloatArray, output: FloatArray, delta: FloatArray) -> FloatArray:
        ...

    @abstractmethod
    def update_weights(self, learning_rate: float) -> None:
        ...


class Layer(LayerInterface):
    """A class representing a dense/fully connected layer of the network"""

    def __init__(self, *, size: int, input_size: int, activation: ActivationFunction) -> None:
        """Requires the size of the layer, the input size (output size of the previous layer) and the activation function"""
        super().__init__(input_size=input_size, output_size=size)

        u = (6 / (self.input_size + self.output_size))**.5
        self.weights = RNG.uniform(-u, u, size=(size, input_size))  # the weights of the layer
        self.biases  = np.zeros((size, 1))                          # the biases of the layer
        self.activation = activation                                # the activation function of the layer
        self.weights_derivative = np.zeros_like(self.weights)       # the partial derivative of the loss function with respect to the weights of the layer
        self.biases_derivative  = np.zeros_like(self.biases)        # the partial derivative of the loss function with respect to the biases of the layer

    def output(self, input_: FloatArray) -> FloatArray:
        """Given an input array (as columns: input_size x batch), compute the output of the layer"""
        input_ = _as_column_batch(input_)
        return self.activation.function(self.biases + self.weights @ input_)

    def backpropagate(self, input_: FloatArray, output: FloatArray, delta: FloatArray) -> FloatArray:
        """
        Backpropagate the error (delta) of the layer backwards
        Requires the input of the layer, the activated output of the layer and the error (delta) of the next layer.
        Returns the error (delta) of the current layer.
        """
        input_  = _as_column_batch(input_)
        output = _as_column_batch(output)
        delta  = _as_column_batch(delta)

        delta = delta * self.activation.derivative(input_, output)

        self.weights_derivative += delta @ input_.T
        self.biases_derivative  += delta.sum(axis=1, keepdims=True)

        return self.weights.T @ delta

    def update_weights(self, learning_rate: float) -> None:
        """Updates the weights and the biases of the layer using the partial derivatives that have accumulated so far"""
        self.weights -= learning_rate * self.weights_derivative
        self.biases  -= learning_rate * self.biases_derivative

        self.weights_derivative.fill(0)
        self.biases_derivative.fill(0)


class DropoutLayer(LayerInterface):
    def __init__(self, *, size: int, dropout_probability: float) -> None:
        super().__init__(input_size=size, output_size=size)
        if not 0 <= dropout_probability < 1:
            raise ValueError("Dropout probability must be between 0 amd 1")
        self.dropout = dropout_probability
        self.mask = np.ones(size)

    def output(self, input_: FloatArray) -> FloatArray:
        random_mask = RNG.binomial(n=1, p=1-self.dropout, size=input_.shape) / (1-self.dropout)

        self.mask = np.where(self.is_training, random_mask, 1.0)

        return input_ * self.mask

    def backpropagate(self, input_: FloatArray, output: FloatArray, delta: FloatArray) -> FloatArray:
        return delta * self.mask

    def update_weights(self, learning_rate: float) -> None:
        pass


class MLPClassifier:
    """
    A multilayer perceptron classifier

    All vector inputs should be provided as columns
    """

    def __init__(
        self,
        *,
        input_size: int,
        output_size: int,
        architecture: List[Tuple[int, ActivationFunction]],
        dropout: Optional[float] = None,
    ) -> None:
        """Requires the input dimension of the feature vectors, the output dimension of the network and the architecture of the network"""

        self._is_training = False
        self.input_size  = input_size
        self.output_size = input_size # will update when more layers are added
        self.layers: List[LayerInterface] = []
        self.dropout = dropout
        self.total_epochs = 0

        for (size, activation) in architecture:
            self.append_layer(size, activation, add_dropout=not (dropout is None))

        self.append_layer(output_size, identity, add_dropout=False)

    def append_layer(self, size: int, activation: ActivationFunction, add_dropout: bool) -> None:
        """Add a layer to the network with a specified number of neurons and a specified activation function"""
        layer = Layer(size=size, input_size=self.output_size, activation=activation)
        self.layers.append(layer)
        self.output_size = layer.output_size

        if add_dropout:
            dropout_layer = DropoutLayer(size=layer.output_size, dropout_probability=self.dropout)
            self.layers.append(dropout_layer)

    def predict_logits(self, inputs: FloatArray) -> FloatArray:
        """Return the raw, unnormalized scores for each category."""
        return self.forward_pass(inputs)[-1]

    def predict_probabilities(self, inputs: FloatArray) -> FloatArray:
        """Return the predicted class probabilities using softmax."""
        return softmax(self.predict_logits(inputs))

    def forward_pass(self, inputs: FloatArray) -> List[FloatArray]:
        """Return a list of all the layer outputs"""
        inputs = _as_column_batch(inputs)
        outputs = [inputs]
        for layer in self.layers:
            outputs.append(layer.output(outputs[-1]))
        return outputs

    def backpropagate(self, outputs: List[FloatArray], delta: FloatArray) -> None:
        """Execute the backpropagation algorithm that computes the weight corrections for each layer"""
        for i in range(len(self.layers)-1, -1, -1):
            layer = self.layers[i]
            input_ = outputs[i]
            output = outputs[i+1]
            delta = layer.backpropagate(input_, output, delta)

    def update_weights(self, learning_rate: float) -> None:
        """Update the weights of the network with the corrections learned so far"""
        for layer in self.layers:
            layer.update_weights(learning_rate)

    @property
    def is_training(self) -> bool:
        return self._is_training

    @is_training.setter
    def is_training(self, value: bool) -> None:
        self._is_training = value
        for layer in self.layers:
            layer.is_training = value

    def save(self, path: Path) -> None:
        data: dict[str, Any] = {
            "input_size": self.input_size,
            "total_epochs": self.total_epochs,
        }

        if self.dropout:
            data["dropout"] = self.dropout

        i = 0
        for layer in self.layers:
            if isinstance(layer, Layer):
                data[f"weights_{i}"] = layer.weights
                data[f"biases_{i}"] = layer.biases
                data[f"activation_{i}"] = layer.activation.name
                i += 1

        data["num_layers"] = i

        np.savez_compressed(path, **data)

    @classmethod
    def load(cls, path: Path) -> MLPClassifier:
        with np.load(path, allow_pickle=False) as data:
            architecture = []
            num_layers = int(data["num_layers"])

            for i in range(num_layers - 1):
                activation_name = str(data[f"activation_{i}"])
                activation = ACTIVATIONS[activation_name]
                architecture.append((
                    data[f"weights_{i}"].shape[0],
                    activation,
                ))

            model = cls(
                input_size=int(data["input_size"]),
                output_size=int(data[f"weights_{num_layers - 1}"].shape[0]),
                architecture=architecture,
                dropout=float(data["dropout"]) if "dropout" in data else None
            )

            model.total_epochs = data["total_epochs"]

            i = 0
            for layer in model.layers:
                if isinstance(layer, Layer):
                    layer.weights = data[f"weights_{i}"].copy()
                    layer.biases  = data[f"biases_{i}"].copy()
                    i += 1

            return model


class OneHotEncoder:
    """A class that encodes the categorical values 0, ..., n-1 using one-hot encoding"""
    def __init__(self, number_of_categories: int) -> None:
        self.categories = np.eye(number_of_categories)

    def encode(self, labels: IntArray) -> FloatArray:
        """Create vector representations for the labels"""
        return self.categories[:,labels]

    def decode(self, encoded_vectors: FloatArray) -> IntArray:
        """Transform the vector representations to labels"""
        return encoded_vectors.argmax(axis=0)


class LossInterface(ABC):
    @abstractmethod
    def predict(
        self,
        predictions: FloatArray,
        targets: FloatArray,
    ) -> float:
        ...

    @abstractmethod
    def backpropagate(
        self,
        predictions: FloatArray,
        targets: FloatArray,
    ) -> FloatArray:
        ...


class SoftmaxCrossEntropy(LossInterface):
    def predict(self, logits: FloatArray, targets: FloatArray) -> float:
        shifted = logits - np.max(logits, axis=0, keepdims=True)
        log_probs = shifted - np.log(
            np.sum(np.exp(shifted), axis=0, keepdims=True)
        )
        return -np.mean(np.sum(targets * log_probs, axis=0))

    def backpropagate(self, logits: FloatArray, targets: FloatArray) -> FloatArray:
        return (softmax(logits) - targets) / targets.shape[1]


class Trainer:
    def __init__(
        self,
        model: MLPClassifier,
        loss: LossInterface,
        inputs: FloatArray,
        targets: FloatArray
    ) -> None:
        if inputs.ndim != 2 or targets.ndim != 2:
            raise ValueError("Inputs and targets must be 2D arrays")

        if inputs.shape[0] != model.input_size:
            raise ValueError("Invalid input dimension")

        if targets.shape[0] != model.output_size:
            raise ValueError("Invalid target dimension")

        if inputs.shape[1] != targets.shape[1]:
            raise ValueError("Inputs and targets must contain the same number of samples")

        if inputs.shape[1] == 0:
            raise ValueError("Training data cannot be empty")

        self.model = model
        self.loss = loss
        self.inputs = inputs
        self.targets = targets

    def train(
        self,
        *,
        epochs: int,
        learning_rate: float = 1e-4,
        batch_size: int = 32,
        callback: Callable[[int], None] | None = None
    ) -> None:
        """
        Train the network using stochastic gradient descent with mini
        batches and a constant learning rate over the number of epochs
        """

        n_samples = self.inputs.shape[1]
        self.model.is_training = True

        try:
            for epoch in range(epochs):
                indices = RNG.permutation(n_samples)
                inputs = self.inputs[:, indices]
                targets = self.targets[:, indices]

                for start in range(0, n_samples, batch_size):
                    end = start + batch_size

                    batch = inputs[:, start:end]
                    batch_targets = targets[:, start:end]

                    batch_outputs = self.model.forward_pass(batch)
                    batch_logits = batch_outputs[-1]
                    batch_delta = self.loss.backpropagate(batch_logits, batch_targets)

                    self.model.backpropagate(batch_outputs, batch_delta)
                    self.model.update_weights(learning_rate)

                if callback is not None:
                    callback(epoch+1)
        finally:
            self.model.is_training = False

        self.model.total_epochs += epochs



def train_test_split(array: FloatArray, split_point: float) -> Tuple[FloatArray, FloatArray]:
    """
    Split an array into a training and test set.

    The split point should be a float between 0 and 1.
    """
    split_index = int(split_point * array.shape[1])
    return (array[:, :split_index], array[:, split_index:])


class StandardScaler:
    def __init__(self, train_data: FloatArray, epsilon: float = 1e-8) -> None:
        self.epsilon = epsilon
        self.mean = train_data.mean(axis=1, keepdims=True)
        self.std = train_data.std(axis=1, keepdims=True)
        self.std = np.where(self.std < self.epsilon, 1.0, self.std) # avoid division by zero

    def scale(self, data: FloatArray) -> FloatArray:
        data = _as_column_batch(data)
        return (data - self.mean) / self.std
