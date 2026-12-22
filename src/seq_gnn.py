
from torch import nn

try:
    from encoders import *
    from decoders import *
except:
    from .encoders import *
    from .decoders import *



class SequentialPredictor(nn.Module):
    """
    Full predictor: encoder + decoder.
    Supports multiple graph convolution types via MultiEncoder and
    multiple sequence models (GRU, LSTM, Transformer) via SequentialDecoder.
    Can be used for both mortality and readmission tasks.
    """
    def __init__(self,
                 node_in_dim,
                 encoder_hidden=512,
                 encoder_out=256,
                 encoder_layers=3,
                 conv_type='GCN',
                 decoder_type='GRU',
                 decoder_hidden=128,
                 decoder_layers=1,
                 dropout=0.2,
                 heads=4,
                 num_edge_types=None,
                 seq_len=None,
                 nhead=4,
                num_classes=2,
                time_feature_dim=4):
        super().__init__()

        self.time_feature_dim = time_feature_dim

        # Encoder: GCN, GAT, GIN, etc.
        self.encoder = MultiEncoder(
            in_channels=node_in_dim,
            hidden_channels=encoder_hidden,
            out_channels=encoder_out,
            num_layers=encoder_layers,
            conv_type=conv_type,
            dropout=dropout,
            heads=heads,
            num_edge_types=num_edge_types
        )

        # Decoder: GRU, LSTM, Transformer
        self.decoder = SequentialDecoder(
            input_dim=encoder_out  + self.time_feature_dim,
            hidden_dim=decoder_hidden,
            num_layers=decoder_layers,
            decoder_type=decoder_type,
            seq_len=seq_len,
            nhead=nhead,
            num_classes=num_classes
        )

    def forward(self, x, edge_index, seq_node_tensor, seq_mask_tensor, 
                time_deltas=None, edge_type=None,edge_weight=None):
        # Encode node embeddings

        node_emb = self.encoder(x, 
                                edge_index, 
                                edge_type=edge_type,
                                edge_weight=edge_weight)

        # Gather embeddings for sequential patient visits
        # [batch, seq_len, node_emb_dim]      
        batch_emb_seq = node_emb[seq_node_tensor]    

        # Compute time features
        if time_deltas is not None:            

            # delta_norm with log normalization: [batch, seq_len, 1]      
            time_deltas_norm = torch.log(time_deltas + 1.0).unsqueeze(-1)       
            time_deltas_norm = time_deltas_norm.repeat(1, 1, self.time_feature_dim)
            batch_emb_seq = torch.cat([batch_emb_seq, 
                                       time_deltas_norm], dim=-1) 
        
        # Decode sequences
        logits_seq = self.decoder(batch_emb_seq, seq_mask_tensor)

        return logits_seq

class PHKG_DiagnosisPredictor(nn.Module):
    def __init__(self, in_channels, num_classes,
                 encoder_layers=3, conv_type='GCN',
                 decoder_type='mlp', decoder_kwargs=None):
        super().__init__()
        self.encoder = MultiEncoder(
            in_channels=in_channels,
            hidden_channels=512,
            out_channels=256,
            num_layers=encoder_layers,      # ← pass here
            conv_type=conv_type,
            dropout=0.2,
            edge_type_map={0: 'med', 1: 'lab', 2: 'proc'}
        )

        decoder_kwargs = decoder_kwargs or {}
        dt = decoder_type.lower()

        if dt == 'mlp':
            self.decoder = MLPDecoder(256, num_classes, **decoder_kwargs)
        elif dt == 'linear':
            self.decoder = LinearDecoder(256, num_classes)
        elif dt == 'residual_mlp':
            self.decoder = ResidualMLPDecoder(256, num_classes, **decoder_kwargs)
        elif dt == 'conv1d':
            self.decoder = Conv1DDecoder(256, num_classes, **decoder_kwargs)
        elif dt == 'transformer':
            self.decoder = TransformerDecoder(256, num_classes, **decoder_kwargs)
        elif dt == 'kan':
            self.decoder = KANDecoder(256, num_classes, **decoder_kwargs)
        elif dt == 'tabnet':
            self.decoder = TabNetDecoder(256, num_classes, **decoder_kwargs)
        elif dt == 'gat':
            self.decoder = GATDecoder(256, num_classes, **decoder_kwargs)
        else:
            raise ValueError(f"Unknown decoder_type: {decoder_type}")

    def forward(self, x, edge_index_encoder, edge_type=None,node_type=None):
        node_emb = self.encoder(x, edge_index_encoder, edge_type=edge_type)

        # read out visit embeddings         
        visit_emb = node_emb[node_type == 0]

        return self.decoder(visit_emb)
    
