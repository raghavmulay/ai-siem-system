"""
ml/models/dnn_model.py
----------------------
Deep Neural Network (DNN) model for KDD Cup 1999 network intrusion detection.

Architecture:
    Input (41 features)
        → Linear(41, 128)
        → ReLU
        → BatchNorm1d(128)
        → Dropout(0.3)
        → Linear(128, 64)
        → ReLU
        → BatchNorm1d(64)
        → Dropout(0.2)
        → Linear(64, 32)
        → ReLU
        → Linear(32, 22)  # Output logits
"""

import torch
import torch.nn as nn


class DNN(nn.Module):
    """
    Deep Neural Network for KDD Cup 1999 classification.
    
    Architecture:
        Input(41) → H1(128) → H2(64) → H3(32) → Output(22)
        
    Where each hidden layer has:
        - Linear transformation
        - ReLU activation
        - Batch normalization
        - Dropout (except last hidden layer)
    """
    
    def __init__(self, input_dim: int = 41, output_dim: int = 22, dropout_rates: dict = None):
        """
        Initialize DNN model.
        
        Args:
            input_dim: Number of input features (default: 41 for KDD)
            output_dim: Number of output classes (default: 22 for KDD)
            dropout_rates: Dict with keys 'hidden_1', 'hidden_2', 'hidden_3'
                          Default: {0.3, 0.2, 0.0}
        """
        super(DNN, self).__init__()
        
        # Default dropout rates
        self.dropout_rates = dropout_rates or {
            "hidden_1": 0.3,
            "hidden_2": 0.2,
            "hidden_3": 0.0,
        }
        
        # Input to hidden layer 1
        self.fc1 = nn.Linear(input_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.dropout1 = nn.Dropout(self.dropout_rates["hidden_1"])
        
        # Hidden layer 2
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.dropout2 = nn.Dropout(self.dropout_rates["hidden_2"])
        
        # Hidden layer 3
        self.fc3 = nn.Linear(64, 32)
        self.bn3 = nn.BatchNorm1d(32)
        # No dropout after fc3 (as per approved architecture)
        
        # Output layer (logits, no softmax)
        self.fc_out = nn.Linear(32, output_dim)
        
        # ReLU activation
        self.relu = nn.ReLU()
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Kaiming He initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Output logits tensor of shape (batch_size, output_dim)
        """
        # Layer 1
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout1(x)
        
        # Layer 2
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout2(x)
        
        # Layer 3
        x = self.fc3(x)
        x = self.bn3(x)
        x = self.relu(x)
        # No dropout here
        
        # Output layer
        x = self.fc_out(x)
        
        return x
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get prediction probabilities.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Probability distribution of shape (batch_size, output_dim)
        """
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = torch.softmax(logits, dim=1)
        return probabilities
    
    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_architecture_str(self) -> str:
        """Get string representation of architecture."""
        return (
            "DNN Architecture:\n"
            "  Input(41) → Linear(41→128) → BN → ReLU → Dropout(0.3) →\n"
            "  Linear(128→64) → BN → ReLU → Dropout(0.2) →\n"
            "  Linear(64→32) → BN → ReLU →\n"
            "  Linear(32→22) → Output\n"
            f"  Total parameters: {self.count_parameters():,}"
        )


def create_dnn_model(input_dim: int = 41, output_dim: int = 22) -> DNN:
    """
    Factory function to create a new DNN model.
    
    Args:
        input_dim: Number of input features
        output_dim: Number of output classes
        
    Returns:
        Initialized DNN model
    """
    return DNN(input_dim=input_dim, output_dim=output_dim)


def load_dnn_model(checkpoint_path: str, device: torch.device = None) -> DNN:
    """
    Load a trained DNN model from checkpoint.
    
    Args:
        checkpoint_path: Path to saved model (.pth)
        device: torch.device (cpu or cuda)
        
    Returns:
        Loaded DNN model in evaluation mode
    """
    if device is None:
        device = torch.device("cpu")
    
    model = DNN()
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    return model


def save_dnn_model(model: DNN, checkpoint_path: str):
    """
    Save DNN model checkpoint.
    
    Args:
        model: DNN model to save
        checkpoint_path: Path to save checkpoint (.pth)
    """
    torch.save(model.state_dict(), checkpoint_path)
