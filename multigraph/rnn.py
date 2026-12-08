import torch
import torch.nn as nn
from multigraph.nnutils import *
from multigraph.nnutils import index_select_ND, index_scatter


class DirectedGatedMPNN(nn.Module):
    def __init__( self, input_size, hidden_size, depth, dropout=0.0, ffn_ratio=2 ):
        super(DirectedGatedMPNN, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.depth = depth

        self.W_input = nn.Linear( input_size, hidden_size )

        self.W_gate_x = nn.Linear( hidden_size, hidden_size, bias=True )

        self.W_gate_h = nn.Linear( hidden_size, hidden_size, bias=False )

        self.W_value = nn.Linear( hidden_size, hidden_size, bias=False )

        self.update_mlp = nn.Sequential( nn.Linear( hidden_size * 3, hidden_size ), nn.SiLU(), nn.Dropout(dropout), nn.Linear( hidden_size, hidden_size ) )

        self.norm1 = nn.LayerNorm(hidden_size)


        ffn_hidden = hidden_size * ffn_ratio

        self.ffn = nn.Sequential( nn.Linear( hidden_size, ffn_hidden ), nn.SiLU(), nn.Dropout(dropout), nn.Linear( ffn_hidden, hidden_size ) )

        self.norm2 = nn.LayerNorm(hidden_size)

        self.dropout = nn.Dropout(dropout)


    def get_init_state(self, fmess, init_state=None):
        h = torch.zeros( len(fmess), self.hidden_size, device=fmess.device )

        if init_state is not None:
            h = torch.cat( (h, init_state), dim=0 )

        return h


    def get_hidden_state(self, h):
        return h


    def message_update( self, x, h_current, h_nei, nei_mask ):

        gate_x = self.W_gate_x(x).unsqueeze(1)

        gate_h = self.W_gate_h(h_nei)

        gate = torch.sigmoid( gate_x + gate_h )

        gate = gate * nei_mask


        value = self.W_value(h_nei)

        value = value * nei_mask


        nei_message = ( gate * value ).sum(dim=1)

        update_input = torch.cat( [ x, h_current, nei_message ], dim=-1 )

        delta_h = self.update_mlp( update_input )

        h_new = self.norm1( h_current + self.dropout(delta_h) )


        ffn_out = self.ffn(h_new)

        h_new = self.norm2( h_new + self.dropout(ffn_out) )

        return h_new

    def forward(self, fmess, bgraph):

        x = self.W_input(fmess)

        h = torch.zeros( fmess.size(0), self.hidden_size, device=fmess.device )

        message_mask = torch.ones( h.size(0), 1, device=h.device )

        message_mask[0, 0] = 0

        nei_mask = ( bgraph != 0 ).unsqueeze(-1).to(fmess.dtype)


        for _ in range(self.depth):

            # [M, K, hidden]
            h_nei = index_select_ND( h, 0, bgraph )

            h = self.message_update( x=x, h_current=h, h_nei=h_nei, nei_mask=nei_mask )

            # Keep padding message exactly zero
            h = h * message_mask

        return h


    def sparse_forward( self, h, fmess, submess, bgraph ):

        mask = h.new_ones( h.size(0) ).scatter_( 0, submess, 0 )

        h = h * mask.unsqueeze(1)


        # Input features correspond only to submess
        x = self.W_input(fmess)

        nei_mask = ( bgraph != 0 ).unsqueeze(-1).to(fmess.dtype)


        for _ in range(self.depth):

            # bgraph stores GLOBAL message IDs
            h_nei = index_select_ND( h, 0, bgraph )

            # Current states for the subset being updated
            h_current = h.index_select( 0, submess )

            sub_h = self.message_update( x=x, h_current=h_current, h_nei=h_nei, nei_mask=nei_mask )

            # Write subset states back into global buffer
            h = index_scatter( sub_h, h, submess )

        # Padding state must always remain zero
        h[0] = 0

        return h
