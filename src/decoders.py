
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU
from torch_geometric.nn import GATConv

class SequentialDecoder(nn.Module):
    """
    Sequential decoder for patient visit embeddings.
    Supports multiple sequence models: GRU, LSTM, Transformer.
    Works for both mortality and readmission tasks.
    Transformer attention is causal by default; causal=False retains padding masking.
    """
    def __init__(self, input_dim, hidden_dim=128, num_layers=1, decoder_type='GRU', seq_len=None, nhead=4,
                 num_classes=2, causal=True):
        super().__init__()
        self.decoder_type = decoder_type.upper()
        self.seq_len = seq_len  # required for transformer positional encoding
        self.hidden_dim = hidden_dim
        self.causal = causal

        if self.decoder_type == 'GRU':
            self.rnn = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, 
                              num_layers=num_layers, batch_first=True)
        elif self.decoder_type == 'LSTM':
            self.rnn = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, 
                               num_layers=num_layers, batch_first=True)
        elif self.decoder_type == 'TRANSFORMER':
            if seq_len is None:
                raise ValueError("seq_len must be provided for Transformer decoder")
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=input_dim, nhead=nhead, dim_feedforward=hidden_dim, batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        else:
            raise ValueError(f"Unsupported decoder_type: {decoder_type}")

        # Output layer
        if num_classes > 2:
            print('multiclass')
            self.fc = nn.Linear(hidden_dim if decoder_type != 'TRANSFORMER' else input_dim, num_classes)
        else:
            print('binaryclass')
            self.fc = nn.Linear(hidden_dim if decoder_type != 'TRANSFORMER' else input_dim, 1)

    def forward(self, node_emb_seq, mask_seq=None):
        """
        node_emb_seq: [batch_size, seq_len, node_emb_dim]
        mask_seq: [batch_size, seq_len] -> boolean mask for valid steps
        """
        if self.decoder_type in ['GRU', 'LSTM']:
            lengths = mask_seq.sum(dim=1).cpu() if mask_seq is not None else None
            packed = nn.utils.rnn.pack_padded_sequence(
                node_emb_seq, lengths, batch_first=True, enforce_sorted=False
            ) if lengths is not None else node_emb_seq
            packed_out, _ = self.rnn(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=node_emb_seq.size(1)
            ) if lengths is not None else packed_out
        elif self.decoder_type == 'TRANSFORMER':
            # Mask transformer for padded positions
            if mask_seq is not None:
                # Transformer expects True for positions to mask
                src_key_padding_mask = ~mask_seq.bool()
            else:
                src_key_padding_mask = None

            causal_mask = None
            if self.causal:
                seq_len = node_emb_seq.size(1)
                causal_mask = torch.triu(
                    torch.ones(
                        seq_len, seq_len,
                        dtype=torch.bool,
                        device=node_emb_seq.device,
                    ),
                    diagonal=1,
                )

            out = self.transformer(
                node_emb_seq,
                mask=causal_mask,
                src_key_padding_mask=src_key_padding_mask,
            )
        else:
            raise ValueError(f"Unsupported decoder_type: {self.decoder_type}")

        logits = self.fc(out).squeeze(-1)
        return logits  # [batch_size, seq_len]


class LinearDecoder(nn.Module):
    """Single linear projection — strong baseline for rich embeddings"""
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.linear = nn.Linear(in_channels, num_classes)

    def forward(self, x):
        return self.linear(x)


class ResidualMLPDecoder(nn.Module):
    """Deeper MLP with residual connections"""
    def __init__(self, in_channels, num_classes, hidden_channels=256, 
                 num_layers=4, dropout=0.3):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(in_channels, hidden_channels)])
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_channels, hidden_channels))
        self.layers.append(nn.Linear(hidden_channels, num_classes))
        self.dropout = dropout

    def forward(self, x):
        identity = x
        for i, layer in enumerate(self.layers[:-1]):
            x = F.relu(layer(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
            if i > 0 and x.shape[-1] == identity.shape[-1]:
                x = x + identity
                identity = x
        return self.layers[-1](x)


class Conv1DDecoder(nn.Module):
    """1D convolution treating embedding as a sequence"""
    def __init__(self, in_channels, num_classes, hidden_channels=256, 
                 kernel_size=3, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(1, hidden_channels, kernel_size=kernel_size, padding=kernel_size//2)
        self.conv2 = nn.Conv1d(hidden_channels, hidden_channels, kernel_size=kernel_size, padding=kernel_size//2)
        self.fc = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(self, x):
        x = x.unsqueeze(1)  # [N, 1, in_channels]
        x = F.relu(self.conv1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x))
        x = x.mean(dim=-1)  # global average pool
        return self.fc(x)


class TransformerDecoder(nn.Module):
    """Small Transformer treating embedding as single token"""
    def __init__(self, in_channels, num_classes, hidden_channels=256, 
                 num_heads=8, num_layers=2, dropout=0.3):
        super().__init__()
        self.proj = nn.Linear(in_channels, hidden_channels)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_channels, nhead=num_heads, dim_feedforward=hidden_channels*4,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(hidden_channels, num_classes)

    def forward(self, x):
        x = self.proj(x).unsqueeze(1)  # [N, 1, hidden]
        x = self.transformer(x)
        x = x.squeeze(1)
        return self.fc(x)



class MLPDecoder(nn.Module):
    """MLP decoder for multi-label diagnosis code prediction"""
    def __init__(self, in_channels, hidden_channels=256, 
                 num_classes=9, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, num_classes)
        )

    def forward(self, x):
        return self.net(x)
    
# Optional TabNet (requires pip install pytorch-tabnet)
try:
    from pytorch_tabnet.tab_model import TabNet
 
    class TabNetDecoder(nn.Module):
        """TabNet-style decoder with sequential attention"""
        def __init__(self, in_channels, num_classes, 
                    hidden_channels=256, n_steps=3, dropout=0.3):
            super().__init__()
            if TabNet is None:
                raise ImportError("TabNet requires pytorch-tabnet: pip install pytorch-tabnet")
            self.tabnet = TabNet(
                input_dim=in_channels,
                output_dim=num_classes,
                n_d=hidden_channels//2,
                n_a=hidden_channels//2,
                n_steps=n_steps,
                gamma=1.3,
                cat_idxs=[],
                cat_dims=[],
                cat_emb_dim=1,
                n_independent=2,
                n_shared=2,
                epsilon=1e-15,
                virtual_batch_size=128,
                momentum=0.3,
                mask_type='sparsemax'
            )

        def forward(self, x):
            logits, _ = self.tabnet(x)  # ignore mask loss
            return logits
        
except ImportError:
    TabNet = None   
    

class MinimalKANLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x)

class KANDecoder(nn.Module):
    def __init__(self, in_channels, num_classes, hidden_channels=128):
        super().__init__()
        self.layers = nn.Sequential(
            MinimalKANLayer(in_channels, hidden_channels),
            nn.ReLU(),
            MinimalKANLayer(hidden_channels, num_classes)
        )

    def forward(self, x):
        return self.layers(x)
    

class GATDecoder(nn.Module):
    """
    Graph Attention Network decoder operating on visit-level graph.
    Requires visit_edge_index during forward pass.
    """
    def __init__(self, in_channels, num_classes,
                 hidden_channels=128,
                 heads=4,
                 dropout=0.3):
        super().__init__()

        self.gat1 = GATConv(
            in_channels,
            hidden_channels // heads,
            heads=heads,
            concat=True,
            dropout=dropout
        )

        self.gat2 = GATConv(
            hidden_channels,
            hidden_channels,
            heads=1,
            concat=False,
            dropout=dropout
        )

        self.classifier = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.elu(self.gat1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.gat2(x, edge_index))
        return self.classifier(x)    
