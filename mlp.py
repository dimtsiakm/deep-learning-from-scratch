"""
Educational Deep Learning from Scratch
======================================
Demonstrates how neural networks learn using backpropagation with two optimizers:
- SGD (Stochastic Gradient Descent)
- Adam (Adaptive Moment Estimation)

Architecture:  MLP (Multi-Layer Perceptron)
Dataset: XOR problem (classic non-linear problem)
"""

import numpy as np

# ============================================
#  NEURAL NETWORK
# ============================================

class Neuron:
    """Single neuron with weights and bias"""
    
    def __init__(self, input_size, seed=None):
        if seed is not None:
            np.random.seed(seed)
        # Initialize weights with proper scaling to prevent vanishing gradients
        # Using a simple scaling factor based on input size
        scale = 1.0 / np.sqrt(input_size)
        self.weights = np.random.randn(input_size) * scale
        self.bias = 0.0
    
    def forward(self, x):
        """Forward pass: compute weighted sum z = w·x + b"""
        return np.dot(x, self.weights) + self.bias
    
    def __call__(self, x):
        """Allow calling the neuron directly"""
        return self.forward(x)

class Linear:
    """Linear Layer composed of individual neurons: y = xW + b"""
    
    def __init__(self, input_size, output_size, seed=42):
        np.random.seed(seed)
        self.input_size = input_size
        self.output_size = output_size
        
        # Create neurons
        self.neurons = [Neuron(input_size, seed=seed+i) for i in range(output_size)]
        
    def forward(self, x):
        """Forward pass using composed neurons"""
        # Use individual neurons (educational approach)
        outputs = np.array([neuron.forward(x) for neuron in self.neurons])
        return outputs
        
        # Alternative: Use matrix form (more efficient)
        # return x @ self.W + self.b

class MLP:
    """
    Multi-Layer Perceptron composed of Linear layers (which are composed of Neurons)
    
    Example: layers=[2, 5, 3, 2] creates:
        - 2 inputs
        - Hidden layer 1: 5 neurons
        - Hidden layer 2: 3 neurons
        - 2 outputs
    """
    
    def __init__(self, layers, seed=42):
        """
        Args:
            layers: List of layer sizes [input_size, hidden1, hidden2, ..., output_size]
            seed: Random seed for reproducibility
        """
        np.random.seed(seed)
        self.layers = layers
        self.num_layers = len(layers)
        
        # Create Linear layers (each composed of Neurons)
        self.linear_layers = []
        for i in range(len(layers) - 1):
            layer = Linear(layers[i], layers[i+1], seed=seed+i)
            self.linear_layers.append(layer)
        
    
    def sigmoid(self, z):
        """σ(z) = 1 / (1 + e^(-z))"""
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))  # clip for numerical stability
    
    def sigmoid_derivative(self, z):
        """σ'(z) = σ(z) * (1 - σ(z))"""
        s = self.sigmoid(z)
        return s * (1 - s)
    
    def forward(self, x):
        """
        Forward propagation through all layers
        Returns: output and cache (for backprop)
        """
        activations = [x]  # List to store activations a^l for each layer
        zs = []  # List to store pre-activation values z^l
        
        a = x
        for layer in self.linear_layers:
            z = layer.forward(a)  # Linear transformation using composed neurons
            zs.append(z)
            a = self.sigmoid(z)  # Non-linear activation
            activations.append(a)
        
        cache = {'activations': activations, 'zs': zs}
        return a, cache
    
    def compute_loss(self, y_pred, y_true):
        """Mean Squared Error: L = (1/2) * ||ŷ - y||²"""
        return 0.5 * np.mean((y_pred - y_true)**2)
    
    def backward(self, cache, y_true):
        """
        Backpropagation: compute gradients ∇L for all weights and biases
        
        Key equations:
            δ^L = (a^L - y) ⊙ σ'(z^L)              [output layer error]
            δ^l = (W^(l+1)^T @ δ^(l+1)) ⊙ σ'(z^l)  [backpropagate error]
            ∂L/∂W^l = a^(l-1) ⊗ δ^l               [weight gradient]
            ∂L/∂b^l = δ^l                          [bias gradient]
        """
        activations = cache['activations']
        zs = cache['zs']
        
        # Initialize gradient lists - one for each Linear layer
        dW = [np.zeros((layer.input_size, layer.output_size)) for layer in self.linear_layers]
        db = [np.zeros(layer.output_size) for layer in self.linear_layers]
        
        # Output layer error: δ^L = (a^L - y) ⊙ σ'(z^L)
        delta = (activations[-1] - y_true) * self.sigmoid_derivative(zs[-1])
        
        # Gradients for output layer
        dW[-1] = np.outer(activations[-2], delta)
        db[-1] = delta
        
        # Build weight matrix from neurons for backpropagation
        # Backpropagate through hidden layers
        for l in range(2, self.num_layers):
            # Get weight matrix from neurons of layer l+1
            layer_next = self.linear_layers[-l+1]
            W_next = np.column_stack([neuron.weights for neuron in layer_next.neurons])
            
            # Backpropagate error: δ^l = (W @ δ^(l+1)) ⊙ σ'(z^l)
            # For single sample: W shape (n_in, n_out), delta shape (n_out,) -> W @ delta gives (n_in,)
            delta = (W_next @ delta) * self.sigmoid_derivative(zs[-l])
            
            # Gradients: ∂L/∂W^l = a^(l-1) ⊗ δ^l
            dW[-l] = np.outer(activations[-l-1], delta)
            db[-l] = delta
        
        return {'dW': dW, 'db': db}
    
    def get_flat_gradients(self, grads):
        """Flatten all gradients into a single vector (for monitoring)"""
        flat_dW = np.concatenate([dW.flatten() for dW in grads['dW']])
        flat_db = np.concatenate([db.flatten() for db in grads['db']])
        return np.concatenate([flat_dW, flat_db])

# ============================================
# OPTIMIZER
# ============================================

class SGD:
    """
    Stochastic Gradient Descent optimizer
    Update rule: θ ← θ - α * ∇L
    """
    
    def __init__(self, learning_rate=0.01):
        self.lr = learning_rate
        self.name = "SGD"
    
    def update(self, network, gradients):
        """Update network parameters using gradient descent"""
        for i, layer in enumerate(network.linear_layers):
            # Update each neuron's weights and bias in this layer
            for j, neuron in enumerate(layer.neurons):
                # Update weights: w ← w - α * ∇w
                neuron.weights -= self.lr * gradients['dW'][i][:, j]
                # Update bias: b ← b - α * ∇b
                neuron.bias -= self.lr * gradients['db'][i][j]

if __name__ == "__main__":
    # Example usage: Create MLP and perform forward/backward pass on XOR data
    # XOR dataset
    X = np.array([[0, 0],
                  [0, 1],
                  [1, 0],
                  [1, 1]])
    Y = np.array([[0], [1], [1], [0]])
    
    # Create MLP with 2 inputs, 4 hidden neurons, and 1 output
    mlp = MLP(layers=[2, 4, 1], seed=42)
    
    # Create optimizer with higher learning rate
    optimizer = SGD(learning_rate=1.0)
    
    # Training loop
    print("Training XOR Problem with SGD\n")
    print("="*60)
    
    epochs = 1000
    for epoch in range(epochs):
        total_loss = 0
        
        # Process one sample at a time (Neuron and Linear work on single samples)
        for i, (x, y) in enumerate(zip(X, Y)):
            # Forward pass for single sample
            y_pred, cache = mlp.forward(x)
            loss = mlp.compute_loss(y_pred, y)
            total_loss += loss
            
            # Backward pass
            grads = mlp.backward(cache, y)
            
            # Update weights using gradient descent
            optimizer.update(mlp, grads)
        
        # Print progress every 100 epochs
        avg_loss = total_loss / len(X)
        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:4d} | Avg Loss: {avg_loss:.6f}")
    
    print("="*60)
    print("\nFinal Results:\n")
    for i, (x, y) in enumerate(zip(X, Y)):
        y_pred, _ = mlp.forward(x)
        print(f"Input: {x} | Target: {y[0]} | Prediction: {y_pred[0]:.4f}")

