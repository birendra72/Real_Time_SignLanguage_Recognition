"""
Test suite for model architecture
"""

import pytest
import torch
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.mobilenet_lstm import MobileNetLSTM, create_model


def test_model_creation():
    """Test model can be created with default parameters"""
    model = MobileNetLSTM()
    assert model is not None
    assert model.num_classes == 26


def test_model_forward_single_frame():
    """Test forward pass with single frame"""
    model = MobileNetLSTM(num_classes=26)
    model.eval()
    
    batch_size = 4
    input_tensor = torch.randn(batch_size, 3, 224, 224)
    
    with torch.no_grad():
        output = model(input_tensor, sequence_length=1)
    
    assert output.shape == (batch_size, 26)


def test_model_forward_sequence():
    """Test forward pass with sequence input"""
    model = MobileNetLSTM(num_classes=26)
    model.eval()
    
    batch_size = 4
    seq_len = 5
    input_tensor = torch.randn(batch_size, seq_len, 3, 224, 224)
    
    with torch.no_grad():
        output = model(input_tensor)
    
    assert output.shape == (batch_size, 26)


def test_model_from_config():
    """Test model creation from configuration"""
    config = {
        'num_classes': 26,
        'lstm_hidden_size': 128,
        'lstm_num_layers': 2,
        'dropout': 0.3,
        'pretrained': True
    }
    
    model = create_model(config)
    assert model is not None
    assert model.num_classes == 26


def test_model_parameters():
    """Test model has parameters"""
    model = MobileNetLSTM()
    params = sum(p.numel() for p in model.parameters())
    assert params > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
