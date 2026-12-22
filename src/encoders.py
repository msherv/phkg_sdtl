
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU
from torch_geometric.nn import (
    GCNConv, SAGEConv, GATConv, GATv2Conv,
    GINConv, RGCNConv
)
from torch_geometric.nn.norm import BatchNorm

class MultiEncoder(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers,
        conv_type='GCN',
        dropout=0.2,
        heads=4,
        num_edge_types=None
    ):
        super().__init__()

        self.conv_type = conv_type.upper()
        self.dropout = dropout
        self.heads = heads

        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        current_in = in_channels

        if self.conv_type == 'GIN':
            for i in range(num_layers):
                current_out = hidden_channels if i < num_layers - 1 else out_channels

                mlp = Sequential(
                    Linear(current_in, 2 * current_out),
                    BatchNorm(2 * current_out),
                    ReLU(),
                    Linear(2 * current_out, current_out),
                )

                conv = GINConv(mlp, train_eps=True)

                self.convs.append(conv)
                self.batch_norms.append(BatchNorm(current_out))

                current_in = current_out

        else:
            for i in range(num_layers):

                is_last = (i == num_layers - 1)
                current_out = out_channels if is_last else hidden_channels

                # ---- GCN ----
                if self.conv_type == 'GCN':
                    conv = GCNConv(current_in, current_out)

                # ---- GraphSAGE ----
                elif self.conv_type == 'SAGE':
                    conv = SAGEConv(current_in, current_out)

                # ---- GAT ----
                elif self.conv_type == 'GAT':

                    if is_last:
                        # Final layer: no concat to keep exact out_channels
                        conv = GATConv(
                            current_in,
                            current_out,
                            heads=1,
                            concat=False,
                            dropout=dropout
                        )
                    else:
                        # Hidden layers: concat heads
                        head_dim = hidden_channels // heads
                        conv = GATConv(
                            current_in,
                            head_dim,
                            heads=heads,
                            concat=True,
                            dropout=dropout
                        )
                        current_out = head_dim * heads

                # ---- GATv2 ----
                elif self.conv_type == 'GATV2':

                    if is_last:
                        conv = GATv2Conv(
                            current_in,
                            current_out,
                            heads=1,
                            concat=False
                        )
                    else:
                        head_dim = hidden_channels // heads
                        conv = GATv2Conv(
                            current_in,
                            head_dim,
                            heads=heads,
                            concat=True
                        )
                        current_out = head_dim * heads

                # ---- RGCN ----
                elif self.conv_type == 'RGCN':
                    if num_edge_types is None:
                        raise ValueError("edge_type_map required for RGCN")

                    self.num_relations = num_edge_types

                    conv = RGCNConv(
                        current_in,
                        current_out,
                        num_relations=self.num_relations
                    )

                else:
                    raise ValueError(f"Unsupported conv_type: {conv_type}")

                self.convs.append(conv)
                current_in = current_out

    def forward(self, x, edge_index, edge_type=None, edge_weight=None):

        if self.conv_type == 'GIN':
            for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
                x = conv(x, edge_index)
                x = bn(x)
                if i < len(self.convs) - 1:
                    x = F.relu(x)
                    x = F.dropout(x, p=self.dropout, training=self.training)
            return x

        for i, conv in enumerate(self.convs):

            if self.conv_type == 'RGCN':
                if edge_type is None:
                    raise ValueError("edge_type required for RGCN")
                x = conv(x, edge_index, edge_type)
            elif self.conv_type in ['GCN','SAGE']:            
                x = conv(x, edge_index, edge_weight=edge_weight)
            else:
                # GAT/GATv2/others
                x = conv(x, edge_index)


            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        return x