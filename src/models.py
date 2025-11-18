import torch
import torch.nn as nn

class BaselineLSTM(nn.Module):
    """
    A standard Sequence-to-One LSTM model.
    
    Rationale for Baseline:
    As argued in the project proposal, this model represents the 
    "structurally-agnostic" approach. It treats the human skeleton 
    not as a graph of connected joints, but as a flat vector of 
    coordinates. It learns temporal patterns (how coordinates change 
    over time) but ignores the spatial kinematic chain.
    """
    def __init__(self, input_size=132, hidden_size=128, num_layers=2, num_classes=2, dropout=0.5):
        """
        Args:
            input_size (int): Number of features per frame. 
                              Default 132 (33 keypoints * 4 values [x,y,z,vis]).
            hidden_size (int): Number of features in the LSTM hidden state.
            num_layers (int): Number of stacked LSTM layers.
            num_classes (int): Number of output classes (2 for Valid/Invalid).
            dropout (float): Dropout probability for regularization.
        """
        super(BaselineLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # The LSTM layer
        # batch_first=True means input shape is (batch, seq, feature)
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers, 
            batch_first=True, 
            dropout=dropout if num_layers > 1 else 0
        )
        
        # The classification head
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, 33, 4)
        """
        # 1. Flatten the Spatial Dimension
        # The LSTM cannot understand "33 keypoints". It just wants a vector.
        # We merge the last two dimensions: (33, 4) -> (132)
        # Input x: (batch, seq, 33, 4) -> (batch, seq, 132)
        batch_size, seq_len, num_nodes, num_features = x.shape
        x_flat = x.reshape(batch_size, seq_len, num_nodes * num_features)
        
        # 2. Forward pass through LSTM
        # out: containing the output features (h_t) from the last layer of the LSTM, for each t.
        # h_n, c_n: containing the final hidden state for each element in the sequence.
        # We initialize h0 and c0 to zeros implicitly by not providing them.
        lstm_out, (h_n, c_n) = self.lstm(x_flat)
        
        # 3. Global Temporal Pooling (Many-to-One)
        # We typically take the output of the *last* time step to represent the whole squat.
        # lstm_out shape: (batch, seq, hidden_size)
        # We take the last slice: (batch, hidden_size)
        last_time_step = lstm_out[:, -1, :]
        
        # 4. Classification
        out = self.fc(last_time_step)
        
        return out


# --- Test Block ---
if __name__ == "__main__":
    """
    Run 'python src/models.py' to verify the model architecture.
    """
    print("Testing BaselineLSTM model...")
    
    # 1. Create dummy input (Batch=32, Frames=100, Nodes=33, Feats=4)
    dummy_input = torch.randn(32, 100, 33, 4)
    print(f"Input shape: {dummy_input.shape}")
    
    # 2. Initialize Model
    model = BaselineLSTM(input_size=33*4, num_classes=2)
    print(model)
    
    # 3. Forward Pass
    try:
        output = model(dummy_input)
        print(f"\nOutput shape: {output.shape} (Should be )")
        print("Test Passed: Forward pass successful.")
    except Exception as e:
        print(f"Test Failed: {e}")