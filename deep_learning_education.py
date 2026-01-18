"""
Educational Deep Learning from Scratch
======================================
Demonstrates how neural networks learn using backpropagation with two optimizers:
- SGD (Stochastic Gradient Descent)
- Adam (Adaptive Moment Estimation)

Architecture: Flexible MLP (Multi-Layer Perceptron)
Dataset: XOR problem (classic non-linear problem)
"""

import numpy as np
import matplotlib.pyplot as plt

# ============================================
# FLEXIBLE NEURAL NETWORK
# ============================================

class FlexibleMLP:
    """
    Multi-Layer Perceptron with arbitrary architecture
    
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
        
        # Initialize weights using Xavier initialization: W ~ N(0, 2/(n_in + n_out))
        # This prevents vanishing/exploding gradients
        self.weights = []
        self.biases = []
        
        for i in range(len(layers) - 1):
            # Xavier/Glorot initialization
            limit = np.sqrt(6 / (layers[i] + layers[i+1]))
            W = np.random.uniform(-limit, limit, (layers[i], layers[i+1]))
            b = np.zeros(layers[i+1])
            
            self.weights.append(W)
            self.biases.append(b)
    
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
        for W, b in zip(self.weights, self.biases):
            z = a @ W + b  # Linear transformation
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
        
        # Initialize gradient lists
        dW = [np.zeros_like(W) for W in self.weights]
        db = [np.zeros_like(b) for b in self.biases]
        
        # Output layer error: δ^L = (a^L - y) ⊙ σ'(z^L)
        delta = (activations[-1] - y_true) * self.sigmoid_derivative(zs[-1])
        
        # Gradients for output layer
        dW[-1] = np.outer(activations[-2], delta)
        db[-1] = delta
        
        # Backpropagate through hidden layers
        for l in range(2, self.num_layers):
            # Backpropagate error: δ^l = (W^(l+1)^T @ δ^(l+1)) ⊙ σ'(z^l)
            delta = (self.weights[-l+1] @ delta) * self.sigmoid_derivative(zs[-l])
            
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
# OPTIMIZERS
# ============================================

class SGD:
    """
    Stochastic Gradient Descent
    Update rule: θ ← θ - α * ∇L
    
    Simple but effective. Learning rate α is constant.
    """
    
    def __init__(self, learning_rate=0.1):
        self.lr = learning_rate
        self.name = "SGD"
    
    def update(self, network, gradients):
        """Update network parameters using gradient descent"""
        for i in range(len(network.weights)):
            network.weights[i] -= self.lr * gradients['dW'][i]
            network.biases[i] -= self.lr * gradients['db'][i]


class Adam:
    """
    Adam: Adaptive Moment Estimation
    
    Combines two ideas:
    1. Momentum: Keep moving average of gradients (like a ball rolling downhill)
    2. Adaptive learning rates: Scale learning rate per parameter based on gradient history
    
    Update rules:
        m_t = β₁ * m_(t-1) + (1 - β₁) * ∇L        [momentum: 1st moment]
        v_t = β₂ * v_(t-1) + (1 - β₂) * ∇L²       [adaptive: 2nd moment]
        m̂_t = m_t / (1 - β₁^t)                     [bias correction]
        v̂_t = v_t / (1 - β₂^t)                     [bias correction]
        θ ← θ - α * m̂_t / (√v̂_t + ε)              [parameter update]
    
    Typically converges faster than SGD!
    """
    
    def __init__(self, learning_rate=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = learning_rate
        self.beta1 = beta1  # Momentum decay
        self.beta2 = beta2  # RMSprop decay
        self.epsilon = epsilon  # Numerical stability
        self.name = "Adam"
        
        # Initialize moment estimates (will be set on first update)
        self.m_W = None  # 1st moment (momentum)
        self.m_b = None
        self.v_W = None  # 2nd moment (adaptive)
        self.v_b = None
        self.t = 0  # Time step
    
    def update(self, network, gradients):
        """Update network parameters using Adam optimizer"""
        self.t += 1
        
        # Initialize moments on first call
        if self.m_W is None:
            self.m_W = [np.zeros_like(W) for W in network.weights]
            self.m_b = [np.zeros_like(b) for b in network.biases]
            self.v_W = [np.zeros_like(W) for W in network.weights]
            self.v_b = [np.zeros_like(b) for b in network.biases]
        
        # Update each parameter
        for i in range(len(network.weights)):
            # Update biased 1st moment: m_t = β₁ * m_(t-1) + (1 - β₁) * ∇L
            self.m_W[i] = self.beta1 * self.m_W[i] + (1 - self.beta1) * gradients['dW'][i]
            self.m_b[i] = self.beta1 * self.m_b[i] + (1 - self.beta1) * gradients['db'][i]
            
            # Update biased 2nd moment: v_t = β₂ * v_(t-1) + (1 - β₂) * ∇L²
            self.v_W[i] = self.beta2 * self.v_W[i] + (1 - self.beta2) * gradients['dW'][i]**2
            self.v_b[i] = self.beta2 * self.v_b[i] + (1 - self.beta2) * gradients['db'][i]**2
            
            # Bias correction: m̂ = m / (1 - β^t)
            m_W_hat = self.m_W[i] / (1 - self.beta1**self.t)
            m_b_hat = self.m_b[i] / (1 - self.beta1**self.t)
            v_W_hat = self.v_W[i] / (1 - self.beta2**self.t)
            v_b_hat = self.v_b[i] / (1 - self.beta2**self.t)
            
            # Update parameters: θ ← θ - α * m̂ / (√v̂ + ε)
            network.weights[i] -= self.lr * m_W_hat / (np.sqrt(v_W_hat) + self.epsilon)
            network.biases[i] -= self.lr * m_b_hat / (np.sqrt(v_b_hat) + self.epsilon)


# ============================================
# TRAINING FUNCTION
# ============================================

def train(network, optimizer, X, Y, epochs=1000, verbose_every=100):
    """
    Train network until convergence
    
    Args:
        network: FlexibleMLP instance
        optimizer: SGD or Adam instance
        X: Input data (N x input_dim)
        Y: Target data (N x output_dim)
        epochs: Maximum training iterations
        verbose_every: Print progress every N epochs
    
    Returns:
        loss_history: List of losses per epoch
    """
    loss_history = []
    
    for epoch in range(epochs):
        # Accumulate loss and gradients over all samples
        total_loss = 0
        total_grads = None
        
        for x, y in zip(X, Y):
            # Forward pass
            output, cache = network.forward(x)
            
            # Compute loss
            loss = network.compute_loss(output, y)
            total_loss += loss
            
            # Backward pass
            grads = network.backward(cache, y)
            
            # Accumulate gradients
            if total_grads is None:
                total_grads = grads
            else:
                for i in range(len(grads['dW'])):
                    total_grads['dW'][i] += grads['dW'][i]
                    total_grads['db'][i] += grads['db'][i]
        
        # Average loss over samples
        avg_loss = total_loss / len(X)
        loss_history.append(avg_loss)
        
        # Average gradients
        for i in range(len(total_grads['dW'])):
            total_grads['dW'][i] /= len(X)
            total_grads['db'][i] /= len(X)
        
        # Update parameters
        optimizer.update(network, total_grads)
        
        # Print progress
        if (epoch + 1) % verbose_every == 0 or epoch == 0:
            grad_norm = np.linalg.norm(network.get_flat_gradients(total_grads))
            print(f"[{optimizer.name}] Epoch {epoch+1:4d} | Loss: {avg_loss:.6f} | |∇L|: {grad_norm:.4f}")
    
    return loss_history


# ============================================
# MAIN: SIDE-BY-SIDE COMPARISON
# ============================================

if __name__ == "__main__":
    print("="*70)
    print("EDUCATIONAL DEEP LEARNING: SGD vs Adam Comparison")
    print("="*70)
    
    # ============================================
    # XOR PROBLEM: Classic non-linear dataset
    # ============================================
    print("\nDataset: XOR Problem")
    print("Inputs:  [0,0] → 0  |  [0,1] → 1  |  [1,0] → 1  |  [1,1] → 0")
    print("-" * 70)
    
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    
    Y = np.array([
        [0],
        [1],
        [1],
        [0]
    ])
    
    # ============================================
    # NETWORK ARCHITECTURE
    # ============================================
    architecture = [2, 5, 3, 1]  # 2 inputs → 5 hidden → 3 hidden → 1 output
    print(f"\nArchitecture: {architecture}")
    print(f"  - Input layer: {architecture[0]} neurons")
    for i, neurons in enumerate(architecture[1:-1], 1):
        print(f"  - Hidden layer {i}: {neurons} neurons")
    print(f"  - Output layer: {architecture[-1]} neuron(s)")
    print("-" * 70)
    
    # ============================================
    # TRAIN WITH SGD
    # ============================================
    print("\n[1/2] Training with SGD...")
    print("-" * 70)
    network_sgd = FlexibleMLP(architecture, seed=42)
    optimizer_sgd = SGD(learning_rate=1.0)  # Higher LR for SGD
    loss_sgd = train(network_sgd, optimizer_sgd, X, Y, epochs=2000, verbose_every=250)
    
    # ============================================
    # TRAIN WITH ADAM
    # ============================================
    print("\n[2/2] Training with Adam...")
    print("-" * 70)
    network_adam = FlexibleMLP(architecture, seed=42)  # Same initialization
    optimizer_adam = Adam(learning_rate=0.1)  # Lower LR for Adam (it adapts)
    loss_adam = train(network_adam, optimizer_adam, X, Y, epochs=2000, verbose_every=250)
    
    # ============================================
    # RESULTS COMPARISON
    # ============================================
    print("\n" + "="*70)
    print("TRAINING COMPLETE: Results Comparison")
    print("="*70)
    
    print("\nFinal Predictions vs Targets:")
    print("-" * 70)
    print(f"{'Input':<10} {'Target':<10} {'SGD Pred':<15} {'Adam Pred':<15}")
    print("-" * 70)
    
    for x, y in zip(X, Y):
        pred_sgd, _ = network_sgd.forward(x)
        pred_adam, _ = network_adam.forward(x)
        print(f"{str(x):<10} {y[0]:<10.1f} {pred_sgd[0]:<15.4f} {pred_adam[0]:<15.4f}")
    
    print("\nFinal Loss:")
    print(f"  SGD:  {loss_sgd[-1]:.6f}")
    print(f"  Adam: {loss_adam[-1]:.6f}")
    
    # ============================================
    # VISUALIZATION
    # ============================================
    print("\nGenerating comparison plot...")
    
    plt.figure(figsize=(12, 5))
    
    # Plot 1: Loss curves
    plt.subplot(1, 2, 1)
    plt.plot(loss_sgd, label='SGD', linewidth=2, alpha=0.8)
    plt.plot(loss_adam, label='Adam', linewidth=2, alpha=0.8)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title('Training Loss Comparison', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Log scale to see convergence better
    
    # Plot 2: Final predictions
    plt.subplot(1, 2, 2)
    inputs = ['[0,0]', '[0,1]', '[1,0]', '[1,1]']
    targets = Y.flatten()
    preds_sgd = np.array([network_sgd.forward(x)[0][0] for x in X])
    preds_adam = np.array([network_adam.forward(x)[0][0] for x in X])
    
    x_pos = np.arange(len(inputs))
    width = 0.25
    
    plt.bar(x_pos - width, targets, width, label='Target', alpha=0.8)
    plt.bar(x_pos, preds_sgd, width, label='SGD', alpha=0.8)
    plt.bar(x_pos + width, preds_adam, width, label='Adam', alpha=0.8)
    
    plt.xlabel('Input', fontsize=12)
    plt.ylabel('Output', fontsize=12)
    plt.title('Final Predictions vs Target', fontsize=14, fontweight='bold')
    plt.xticks(x_pos, inputs)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('c:\\Users\\dimat\\Desktop\\training_comparison.png', dpi=150, bbox_inches='tight')
    print("Plot saved: training_comparison.png")
    plt.show()
    
    # ============================================
    # KEY INSIGHTS
    # ============================================
    print("\n" + "="*70)
    print("KEY INSIGHTS")
    print("="*70)
    print("""
1. **Convergence Speed**: Adam typically converges faster due to adaptive learning
   rates. Notice how it reaches low loss earlier than SGD.

2. **Learning Rate**: SGD needs careful tuning of α (learning rate). Adam adapts
   automatically, making it more robust.

3. **Momentum Effect**: Adam's momentum (β₁) helps escape local minima and smooth
   out noisy gradients.

4. **Second Moment**: Adam's v_t (β₂) gives larger steps to parameters with small
   gradients and smaller steps to those with large gradients.

5. **XOR Problem**: This is a classic non-linear problem that requires at least one
   hidden layer. Linear models (no hidden layers) cannot solve it!
    """)
    
    print("="*70)
    print("Experiment: Try changing the architecture or learning rates!")
    print("="*70)
