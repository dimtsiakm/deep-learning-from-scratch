import numpy as np

class SimpleMLP:
    """
    Simple MLP: 2 inputs -> 3 hidden -> 2 outputs
    Educational implementation with detailed step-by-step output
    """
    
    def __init__(self):
        # Initialize weights and biases (same as our example)
        # W1: input to hidden (2x3)
        self.W1 = np.array([
            [0.5, 0.3, 0.2],  # x1 connections
            [0.4, 0.6, 0.1]   # x2 connections
        ])
        
        # b1: hidden layer biases (3,)
        self.b1 = np.array([0.1, 0.2, 0.3])
        
        # W2: hidden to output (3x2)
        self.W2 = np.array([
            [0.7, 0.4],  # h1 connections
            [0.5, 0.8],  # h2 connections
            [0.3, 0.6]   # h3 connections
        ])
        
        # b2: output layer biases (2,)
        self.b2 = np.array([0.1, 0.2])
        
    def sigmoid(self, z):
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-z))
    
    def sigmoid_derivative(self, z):
        """Derivative of sigmoid: σ'(z) = σ(z) * (1 - σ(z))"""
        s = self.sigmoid(z)
        return s * (1 - s)
    
    def forward(self, x, verbose=True):
        """
        Forward pass
        x: input array [x1, x2]
        Returns: output, and intermediate values for backprop
        """
        if verbose:
            print("="*60)
            print("FORWARD PASS")
            print("="*60)
            print(f"Input: x = {x}")
        
        # Hidden layer
        z1 = self.W1.T @ x + self.b1  # (3,) = (3,2) @ (2,) + (3,)
        h = self.sigmoid(z1)
        
        if verbose:
            print(f"\nHidden layer pre-activation: z¹ = {z1}")
            print(f"Hidden layer activation: h = {h}")
        
        # Output layer
        z2 = self.W2.T @ h + self.b2  # (2,) = (2,3) @ (3,) + (2,)
        o = self.sigmoid(z2)
        
        if verbose:
            print(f"\nOutput layer pre-activation: z² = {z2}")
            print(f"Output layer activation: o = {o}")
        
        # Store for backprop
        cache = {
            'x': x, 'z1': z1, 'h': h, 'z2': z2, 'o': o
        }
        
        return o, cache
    
    def compute_loss(self, y_pred, y_true, verbose=True):
        """Mean Squared Error loss"""
        loss = 0.5 * np.sum((y_pred - y_true)**2)
        
        if verbose:
            print(f"\nTarget: y = {y_true}")
            print(f"Loss: L = 0.5 * Σ(ŷ - y)² = {loss:.4f}")
        
        return loss
    
    def backward(self, cache, y_true, verbose=True):
        """
        Backward pass - backpropagation
        Returns: gradients for all parameters
        """
        x = cache['x']
        z1 = cache['z1']
        h = cache['h']
        z2 = cache['z2']
        o = cache['o']
        
        if verbose:
            print("\n" + "="*60)
            print("BACKWARD PASS")
            print("="*60)
        
        # ============================================
        # OUTPUT LAYER GRADIENTS
        # ============================================
        
        # Error at output: δ² = (o - y) ⊙ σ'(z²)
        dL_do = o - y_true  # ∂L/∂o
        delta2 = dL_do * self.sigmoid_derivative(z2)
        
        if verbose:
            print(f"\n1. Output layer error term:")
            print(f"   ∂L/∂o = (o - y) = {dL_do}")
            print(f"   σ'(z²) = {self.sigmoid_derivative(z2)}")
            print(f"   δ² = ∂L/∂o ⊙ σ'(z²) = {delta2}")
        
        # Gradients for W2 and b2
        dL_dW2 = np.outer(h, delta2)  # (3,2) = outer(3,) and (2,)
        dL_db2 = delta2
        
        if verbose:
            print(f"\n2. Output layer weight gradients:")
            print(f"   ∂L/∂W² = h ⊗ δ² =")
            print(f"{dL_dW2}")
            print(f"   ∂L/∂b² = δ² = {dL_db2}")
        
        # ============================================
        # HIDDEN LAYER GRADIENTS (Backpropagation!)
        # ============================================
        
        # Backpropagate error: δ¹ = (W² @ δ²) ⊙ σ'(z¹)
        delta1 = (self.W2 @ delta2) * self.sigmoid_derivative(z1)
        
        if verbose:
            print(f"\n3. Backpropagated error to hidden layer:")
            print(f"   W² @ δ² = {self.W2 @ delta2}")
            print(f"   σ'(z¹) = {self.sigmoid_derivative(z1)}")
            print(f"   δ¹ = (W² @ δ²) ⊙ σ'(z¹) = {delta1}")
        
        # Gradients for W1 and b1
        dL_dW1 = np.outer(x, delta1)  # (2,3) = outer(2,) and (3,)
        dL_db1 = delta1
        
        if verbose:
            print(f"\n4. Hidden layer weight gradients:")
            print(f"   ∂L/∂W¹ = x ⊗ δ¹ =")
            print(f"{dL_dW1}")
            print(f"   ∂L/∂b¹ = δ¹ = {dL_db1}")
        
        gradients = {
            'dW1': dL_dW1, 'db1': dL_db1,
            'dW2': dL_dW2, 'db2': dL_db2
        }
        
        return gradients
    
    def update_parameters(self, gradients, learning_rate=0.1, verbose=True):
        """Gradient descent update"""
        if verbose:
            print("\n" + "="*60)
            print(f"PARAMETER UPDATE (learning rate α = {learning_rate})")
            print("="*60)
        
        # Update rule: θ ← θ - α * ∂L/∂θ
        self.W1 -= learning_rate * gradients['dW1']
        self.b1 -= learning_rate * gradients['db1']
        self.W2 -= learning_rate * gradients['dW2']
        self.b2 -= learning_rate * gradients['db2']
        
        if verbose:
            print(f"\nUpdated W¹:\n{self.W1}")
            print(f"\nUpdated b¹: {self.b1}")
            print(f"\nUpdated W²:\n{self.W2}")
            print(f"\nUpdated b²: {self.b2}")
    
    def train_step(self, x, y, learning_rate=0.1):
        """One complete training step: forward + backward + update"""
        # Forward pass
        output, cache = self.forward(x, verbose=True)
        
        # Compute loss
        loss = self.compute_loss(output, y, verbose=True)
        
        # Backward pass
        gradients = self.backward(cache, y, verbose=True)
        
        # Update parameters
        self.update_parameters(gradients, learning_rate, verbose=True)
        
        return loss


# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("SIMPLE MLP: ONE TRAINING STEP DEMONSTRATION")
    print("Architecture: 2 inputs -> 3 hidden -> 2 outputs")
    print("="*60)
    
    # Initialize network
    mlp = SimpleMLP()
    
    # Training data (from our example)
    x = np.array([5.0, 3.0])  # inputs
    y = np.array([1.0, 3.0])  # targets
    
    # Perform one training step
    loss = mlp.train_step(x, y, learning_rate=0.1)
    
    print("\n" + "="*60)
    print("TRAINING STEP COMPLETE!")
    print("="*60)
    print(f"Final loss: {loss:.4f}")
    
    # Optional: Show what happens after training step
    print("\n" + "="*60)
    print("TESTING WITH UPDATED WEIGHTS")
    print("="*60)
    output_after, _ = mlp.forward(x, verbose=True)
    loss_after = mlp.compute_loss(output_after, y, verbose=True)
    
    print(f"\nLoss before update: {loss:.4f}")
    print(f"Loss after update: {loss_after:.4f}")
    print(f"Improvement: {loss - loss_after:.4f}")