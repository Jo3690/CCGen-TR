import torch
import torch.nn as nn
import rdkit.Chem as Chem
import torch.nn.functional as F
from multigraph.nnutils import *
from multigraph.mol_graph import MolGraph
from multigraph.rnn import DirectedGatedMPNN

class MPNEncoder(nn.Module):

    def __init__(self, mpn_type, input_size, node_fdim, hidden_size, depth, dropout):
        super(MPNEncoder, self).__init__()
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.depth = depth
        self.W_o = nn.Sequential( nn.Linear(node_fdim + hidden_size, hidden_size), nn.ReLU(), nn.Dropout(dropout) )
        self.node_aggregator = PNALiteAggregator( hidden_size=hidden_size, dropout=dropout )   
        if mpn_type == 'DGMPNN':
            self.rnn = DirectedGatedMPNN( input_size=input_size, hidden_size=hidden_size, depth=depth, dropout=dropout )
        else:
            raise ValueError('unsupported rnn cell type ' + mpn_type)

    def forward(self, fnode, fmess, agraph, bgraph):
        h = self.rnn(fmess, bgraph)
        h = self.rnn.get_hidden_state(h)
        nei_message = self.node_aggregator( h, agraph )
        node_hiddens = torch.cat([fnode, nei_message], dim=1)
        node_hiddens = self.W_o(node_hiddens)

        mask = torch.ones(node_hiddens.size(0), 1, device=fnode.device)
        mask[0, 0] = 0
        return node_hiddens * mask, h

class MultiMPNEncoder(nn.Module):

    def __init__(self, vocab, avocab, rnn_type, embed_size, hidden_size, depthT, depthG, dropout):
        super(MultiMPNEncoder, self).__init__()
        self.vocab = vocab
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.atom_size = atom_size = avocab.size()
        self.bond_size = bond_size = len(MolGraph.BOND_LIST) + MolGraph.MAX_POS

        self.E_c = nn.Sequential( nn.Embedding(vocab.size()[0], embed_size), nn.Dropout(dropout) )
        self.E_i = nn.Sequential( nn.Embedding(vocab.size()[1], embed_size), nn.Dropout(dropout) )
        self.connectivity_to_substructure = ConnectivitySubstructureFusion( substructure_embed_size=embed_size, hidden_size=hidden_size, dropout=dropout, ffn_ratio=2 )
        self.W_i = nn.Sequential( nn.Linear(embed_size + hidden_size, hidden_size), nn.ReLU(), nn.Dropout(dropout) )
        self.atom_to_connectivity = ConnectivityGatedPool( atom_hidden_size=hidden_size, connectivity_embed_size=embed_size, dropout=dropout )
        self.E_a = torch.eye(atom_size).cuda()
        self.E_b = torch.eye( len(MolGraph.BOND_LIST) ).cuda()
        self.E_apos = torch.eye( MolGraph.MAX_POS ).cuda()
        self.E_pos = torch.eye( MolGraph.MAX_POS ).cuda()

        self.W_root = nn.Sequential( nn.Linear(hidden_size * 2, hidden_size), nn.Tanh() )
        self.tree_encoder = MPNEncoder(rnn_type, hidden_size + MolGraph.MAX_POS, hidden_size, hidden_size, depthT, dropout)
        self.inter_encoder = MPNEncoder(rnn_type, hidden_size + MolGraph.MAX_POS, hidden_size, hidden_size, depthT, dropout)
        self.graph_encoder = MPNEncoder(rnn_type, atom_size + bond_size, atom_size, hidden_size, depthG, dropout)
        # =============================================================
        # Global molecular architecture encoder
        # =============================================================

        self.architecture_encoder = GlobalArchitectureEncoder( hidden_size=hidden_size, num_heads=5, num_layers=2, max_distance=6, dropout=dropout, ffn_ratio=2 )



    def tie_embedding(self, other):
        self.E_c, self.E_i = other.E_c, other.E_i
        self.E_a, self.E_b = other.E_a, other.E_b
    
    def embed_inter(self, tree_tensors, hatom):
        fnode, fmess, agraph, bgraph, cgraph, _ = tree_tensors
        finput = self.E_i(fnode[:, 1])
        atom_context = self.atom_to_connectivity( hatom=hatom, cgraph=cgraph, connectivity_emb=finput )
        
        
        #mnode = index_select_ND(hatom, 0, cgraph).sum(dim=1)
        mnode = self.W_i( torch.cat([finput, atom_context], dim=-1) )

        hmess = mnode.index_select(index=fmess[:, 0], dim=0)
        pos_vecs = self.E_pos.index_select(0, fmess[:, 2])
        hmess = torch.cat( [hmess, pos_vecs], dim=-1 ) 
        return mnode, hmess, agraph, bgraph

    def embed_tree(self, tree_tensors, minter):
        fnode, fmess, agraph, bgraph, cgraph, _ = tree_tensors
        finput = self.E_c(fnode[:, 0])
        mnode = ( self.connectivity_to_substructure( substructure_emb=finput, connectivity_hidden=minter ) )

        hmess = mnode.index_select(index=fmess[:, 0], dim=0)
        pos_vecs = self.E_pos.index_select(0, fmess[:, 2])
        hmess = torch.cat( [hmess, pos_vecs], dim=-1 ) 
        return mnode, hmess, agraph, bgraph
    
    def embed_graph(self, graph_tensors):
        fnode, fmess, agraph, bgraph, _ = graph_tensors
        mnode = self.E_a.index_select(index=fnode, dim=0)
        fmess1 = mnode.index_select(index=fmess[:, 0], dim=0)
        fmess2 = self.E_b.index_select(index=fmess[:, 2], dim=0)
        fpos = self.E_apos.index_select(index=fmess[:, 3], dim=0)
        hmess = torch.cat([fmess1, fmess2, fpos], dim=-1)
        return mnode, hmess, agraph, bgraph

    def embed_root(self, hmess, tree_tensors, roots):
        roots = tree_tensors[2].new_tensor(roots) 
        fnode = tree_tensors[0].index_select(0, roots)
        agraph = tree_tensors[2].index_select(0, roots)

        nei_message = index_select_ND(hmess, 0, agraph)
        nei_message = nei_message.sum(dim=1)
        node_hiddens = torch.cat([fnode, nei_message], dim=1)
        return self.W_root(node_hiddens)

    def forward(self, tree_tensors, graph_tensors):
        tensors = self.embed_graph(graph_tensors)
        hatom,_ = self.graph_encoder(*tensors)

        tensors = self.embed_inter(tree_tensors, hatom)
        minter,_ = self.inter_encoder(*tensors)

        tensors = self.embed_tree(tree_tensors, minter)
        mnode,hmess = self.tree_encoder(*tensors)
        tree_scope = tree_tensors[-1]
        tree_fmess = tree_tensors[1]
        arch_vecs, global_tree_vecs =    self.architecture_encoder( substructure_hiddens=mnode, tree_fmess = tree_fmess, scope=tree_scope )
                                              
        
        #hroot = self.embed_root(hmess, tensors, [st for st,le in tree_tensors[-1]])

        return arch_vecs, mnode, minter, hatom

class IncMPNEncoder(MPNEncoder):

    def __init__(self, rnn_type, input_size, node_fdim, hidden_size, depth, dropout):
        super(IncMPNEncoder, self).__init__(rnn_type, input_size, node_fdim, hidden_size, depth, dropout)

    def forward(self, tensors, h, num_nodes, subset):
        fnode, fmess, agraph, bgraph = tensors
        subnode, submess = subset

        if len(submess) > 0: 
            h = self.rnn.sparse_forward(h, fmess, submess, bgraph)

        nei_message = self.node_aggregator( self.rnn.get_hidden_state(h), agraph )
        node_hiddens = torch.cat([fnode, nei_message], dim=1)
        node_hiddens = self.W_o(node_hiddens)

        node_buf = torch.zeros(num_nodes, self.hidden_size, device=fmess.device)
        node_hiddens = index_scatter(node_hiddens, node_buf, subnode)
        return node_hiddens, h

class IncMultiMPNEncoder(MultiMPNEncoder):

    def __init__(self, vocab, avocab, rnn_type, embed_size, hidden_size, depthT, depthG, dropout):
        super(IncMultiMPNEncoder, self).__init__(vocab, avocab, rnn_type, embed_size, hidden_size, depthT, depthG, dropout)
        self.tree_encoder = IncMPNEncoder(rnn_type, hidden_size + MolGraph.MAX_POS, hidden_size, hidden_size, depthT, dropout)
        self.inter_encoder = IncMPNEncoder(rnn_type, hidden_size + MolGraph.MAX_POS, hidden_size, hidden_size, depthT, dropout)
        self.graph_encoder = IncMPNEncoder(rnn_type, self.atom_size + self.bond_size, self.atom_size, hidden_size, depthG, dropout)
        del self.W_root

    def get_sub_tensor(self, tensors, subset):
        subnode, submess = subset
        fnode, fmess, agraph, bgraph = tensors[:4]
        fnode, fmess = fnode.index_select(0, subnode), fmess.index_select(0, submess)
        agraph, bgraph = agraph.index_select(0, subnode), bgraph.index_select(0, submess)

        if len(tensors) == 6:
            cgraph = tensors[4].index_select(0, subnode)
            return fnode, fmess, agraph, bgraph, cgraph, tensors[-1]
        else:
            return fnode, fmess, agraph, bgraph, tensors[-1]

    def embed_sub_tree(self, tree_tensors, hinput, subtree, is_inter_layer):
        subnode, submess = subtree
        num_nodes = tree_tensors[0].size(0)
        fnode, fmess, agraph, bgraph, cgraph, _ = self.get_sub_tensor(tree_tensors, subtree)

        if is_inter_layer:
            finput = self.E_i(fnode[:, 1])
            atom_context = self.atom_to_connectivity( hatom=hinput, cgraph=cgraph, connectivity_emb=finput )
            #hinput = index_select_ND(hinput, 0, cgraph).sum(dim=1)
            mnode = self.W_i( torch.cat([finput, atom_context], dim=-1) )
        else:
            finput = self.E_c(fnode[:, 0])
            hinput = hinput.index_select(0, subnode)
            mnode = self.connectivity_to_substructure( substructure_emb=finput, connectivity_hidden=hinput )
                    

        if len(submess) == 0:
            hmess = fmess
        else:
            node_buf = torch.zeros(num_nodes, self.hidden_size, device=fmess.device)
            node_buf = index_scatter(mnode, node_buf, subnode)
            hmess = node_buf.index_select(index=fmess[:, 0], dim=0)
            pos_vecs = self.E_pos.index_select(0, fmess[:, 2])
            hmess = torch.cat( [hmess, pos_vecs], dim=-1 ) 
        return mnode, hmess, agraph, bgraph 

    def forward(self, tree_tensors, inter_tensors, graph_tensors, mtree, minter, mgraph, subtree, subgraph):
        num_tree_nodes = tree_tensors[0].size(0)
        num_graph_nodes = graph_tensors[0].size(0)

        if len(subgraph[0]) + len(subgraph[1]) > 0:
            sub_graph_tensors = self.get_sub_tensor(graph_tensors, subgraph)[:-1]
            mgraph.node, mgraph.mess = self.graph_encoder(sub_graph_tensors, mgraph.mess, num_graph_nodes, subgraph)

        if len(subtree[0]) + len(subtree[1]) > 0:
            sub_inter_tensors = self.embed_sub_tree(inter_tensors, mgraph.node, subtree, is_inter_layer=True)
            minter.node, minter.mess = self.inter_encoder(sub_inter_tensors, minter.mess, num_tree_nodes, subtree)

            sub_tree_tensors = self.embed_sub_tree(tree_tensors, minter.node, subtree, is_inter_layer=False)
            mtree.node, mtree.mess = self.tree_encoder(sub_tree_tensors, mtree.mess, num_tree_nodes, subtree)

        return mtree, minter, mgraph

class PNALiteAggregator(nn.Module):

    def __init__( self, hidden_size, dropout=0.0 ):
        super(PNALiteAggregator, self).__init__()

        self.hidden_size = hidden_size

        self.project = nn.Sequential( nn.Linear( hidden_size * 4, hidden_size ), nn.SiLU(), nn.Dropout(dropout), nn.LayerNorm(hidden_size) )


    def forward(self, h, agraph):
        h_nei = index_select_ND( h, 0, agraph )


        mask = ( agraph != 0 ).unsqueeze(-1)

        mask_float = mask.to(h.dtype)

        degree = mask_float.sum(dim=1)

        safe_degree = degree.clamp(min=1.0)


        h_sum = ( h_nei * mask_float ).sum(dim=1)

        h_mean = h_sum / safe_degree


        neg_inf = torch.finfo(h.dtype).min

        h_for_max = h_nei.masked_fill( ~mask, neg_inf )

        h_max = h_for_max.max( dim=1 ).values

        # Nodes with no incoming messages would obtain -inf.
        # Restore them to zero.
        no_neighbor = ( degree.squeeze(-1) == 0 )

        h_max = h_max.masked_fill( no_neighbor.unsqueeze(-1), 0.0 )

        centered = ( h_nei - h_mean.unsqueeze(1) )

        variance = ( centered.pow(2) * mask_float ).sum(dim=1)

        variance = variance / safe_degree

        h_std = torch.sqrt( variance + 1e-8 )

        h_std = h_std.masked_fill( no_neighbor.unsqueeze(-1), 0.0 )
        aggregated = torch.cat( [ h_sum, h_mean, h_max, h_std ], dim=-1 )


        node_message = self.project( aggregated )


        has_neighbor = ( degree > 0 ).to(h.dtype)

        node_message = ( node_message * has_neighbor )

        return node_message
    
    
    
class ConnectivityGatedPool(nn.Module):
    def __init__( self, atom_hidden_size, connectivity_embed_size, dropout=0.0 ):
        super(ConnectivityGatedPool, self).__init__()

        self.atom_hidden_size = atom_hidden_size
        self.connectivity_embed_size = connectivity_embed_size

        self.atom_key = nn.Linear( atom_hidden_size, atom_hidden_size, bias=False )

        self.connectivity_query = nn.Linear( connectivity_embed_size, atom_hidden_size, bias=False )

        self.gate_score = nn.Sequential( nn.SiLU(), nn.Linear( atom_hidden_size, 1 ) )

        self.atom_value = nn.Linear( atom_hidden_size, atom_hidden_size, bias=False )


        self.fusion = nn.Sequential( nn.Linear( atom_hidden_size * 2, atom_hidden_size ), nn.SiLU(), nn.Dropout(dropout), nn.Linear( atom_hidden_size, atom_hidden_size ) )

        self.norm = nn.LayerNorm( atom_hidden_size )

        self.dropout = nn.Dropout( dropout )


    def forward( self, hatom, cgraph, connectivity_emb, return_gate=False ):
        atom_nei = index_select_ND( hatom, 0, cgraph )

        mask = ( cgraph != 0 ).unsqueeze(-1)

        mask_float = mask.to( hatom.dtype )

        atom_sum = ( atom_nei * mask_float ).sum(dim=1)
        atom_key = self.atom_key( atom_nei )

        connectivity_query = ( self.connectivity_query( connectivity_emb ) .unsqueeze(1) )

        gate_hidden = ( atom_key + connectivity_query )

        gate_logits = self.gate_score( gate_hidden )

        gate = torch.sigmoid( gate_logits )


        # Padding atoms must have zero gate
        gate = ( gate * mask_float )

        atom_value = self.atom_value( atom_nei )

        atom_value = ( atom_value * mask_float )
        gated_sum = ( gate * atom_value ).sum(dim=1)
        fusion_input = torch.cat( [ atom_sum, gated_sum ], dim=-1 )


        fusion_delta = self.fusion( fusion_input )

        pooled = self.norm( atom_sum + self.dropout( fusion_delta ) )

        has_atom = ( mask_float.sum(dim=1) > 0 ).to(hatom.dtype)

        pooled = ( pooled * has_atom )


        if return_gate:
            return ( pooled, gate.squeeze(-1), mask.squeeze(-1) )

        return pooled
    
    
    
class ConnectivitySubstructureFusion(nn.Module):
    def __init__( self, substructure_embed_size, hidden_size, dropout=0.0, ffn_ratio=2 ):
        super( ConnectivitySubstructureFusion, self ).__init__()

        self.hidden_size = hidden_size
        self.substructure_proj = nn.Linear( substructure_embed_size, hidden_size )

        self.connectivity_proj = nn.Linear( hidden_size, hidden_size, bias=False )
        self.gate_net = nn.Sequential( nn.Linear( hidden_size * 2, hidden_size ), nn.SiLU(), nn.Linear( hidden_size, hidden_size ) )

        self.norm1 = nn.LayerNorm( hidden_size )

        ffn_hidden = ( hidden_size * ffn_ratio )

        self.ffn = nn.Sequential( nn.Linear( hidden_size, ffn_hidden ), nn.SiLU(), nn.Dropout( dropout ), nn.Linear( ffn_hidden, hidden_size ) )


        self.norm2 = nn.LayerNorm( hidden_size )


        self.dropout = nn.Dropout( dropout )


    def forward( self, substructure_emb, connectivity_hidden, return_gate=False ):
        substructure_base = ( self.substructure_proj( substructure_emb ) )
        connectivity_value = ( self.connectivity_proj( connectivity_hidden ) )
        gate_input = torch.cat( [ substructure_base, connectivity_value ], dim=-1 )
        gate = torch.sigmoid( self.gate_net( gate_input ) )
        gated_connectivity = ( gate * connectivity_value )


        fused = self.norm1( substructure_base + self.dropout( gated_connectivity ) )

        ffn_out = self.ffn( fused )


        output = self.norm2( fused + self.dropout( ffn_out ) )


        if return_gate:

            return ( output, gate )


        return output
    
    
class GraphBiasMultiheadAttention(nn.Module):
    def __init__( self, hidden_size, num_heads, max_distance=6, dropout=0.0 ):
        super(GraphBiasMultiheadAttention, self).__init__()

        if hidden_size % num_heads != 0:
            raise ValueError( f"hidden_size ({hidden_size}) must be divisible " f"by num_heads ({num_heads})" )

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.max_distance = max_distance

        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear( hidden_size, hidden_size )

        self.k_proj = nn.Linear( hidden_size, hidden_size )

        self.v_proj = nn.Linear( hidden_size, hidden_size )

        self.out_proj = nn.Linear( hidden_size, hidden_size )


        self.distance_bias = nn.Embedding( max_distance + 1, num_heads )

        nn.init.zeros_( self.distance_bias.weight )


        self.attn_dropout = nn.Dropout( dropout )


    def forward( self, x, distance_matrix, padding_mask=None ):

        batch_size, seq_len, hidden_size = x.size()

        num_substructures = seq_len - 1

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)


        q = q.view( batch_size, seq_len, self.num_heads, self.head_dim ).transpose(1, 2)


        k = k.view( batch_size, seq_len, self.num_heads, self.head_dim ).transpose(1, 2)


        v = v.view( batch_size, seq_len, self.num_heads, self.head_dim ).transpose(1, 2)

        attn_logits = torch.matmul( q, k.transpose(-2, -1) )

        attn_logits = ( attn_logits * self.scale )

        distance_matrix = distance_matrix.clamp( min=0, max=self.max_distance )


        graph_bias = self.distance_bias( distance_matrix )

        graph_bias = graph_bias.permute( 0, 3, 1, 2 )

        full_graph_bias = torch.zeros( batch_size, self.num_heads, seq_len, seq_len, dtype=attn_logits.dtype, device=attn_logits.device )


        if num_substructures > 0:

            full_graph_bias[ :, :, 1:, 1: ] = graph_bias


        attn_logits = ( attn_logits + full_graph_bias )

        if padding_mask is not None:

            key_mask = padding_mask[ :, None, None, : ]

            attn_logits = attn_logits.masked_fill( key_mask, torch.finfo( attn_logits.dtype ).min )

        attention = F.softmax( attn_logits, dim=-1 )

        attention = self.attn_dropout( attention )


        output = torch.matmul( attention, v )
        output = output.transpose( 1, 2 ).contiguous()

        output = output.view( batch_size, seq_len, hidden_size )


        output = self.out_proj( output )

        if padding_mask is not None:

            output = output.masked_fill( padding_mask.unsqueeze(-1), 0.0 )


        return output
    
class GraphArchitectureLayer(nn.Module):
    def __init__( self, hidden_size, num_heads, max_distance=6, dropout=0.0, ffn_ratio=2 ):
        super(GraphArchitectureLayer, self).__init__()

        self.norm1 = nn.LayerNorm( hidden_size )


        self.attention = GraphBiasMultiheadAttention( hidden_size=hidden_size, num_heads=num_heads, max_distance=max_distance, dropout=dropout )


        self.norm2 = nn.LayerNorm( hidden_size )


        ffn_hidden = ( hidden_size * ffn_ratio )


        self.ffn = nn.Sequential( nn.Linear( hidden_size, ffn_hidden ), nn.GELU(), nn.Dropout( dropout ), nn.Linear( ffn_hidden, hidden_size ) )


        self.dropout = nn.Dropout( dropout )


    def forward( self, x, distance_matrix, padding_mask ):

        attn_input = self.norm1( x )


        attn_output = self.attention( x=attn_input, distance_matrix=distance_matrix, padding_mask=padding_mask )


        x = ( x + self.dropout( attn_output ) )


        # Keep padding representations exactly zero
        x = x.masked_fill( padding_mask.unsqueeze(-1), 0.0 )
        ffn_input = self.norm2( x )


        ffn_output = self.ffn( ffn_input )


        x = ( x + self.dropout( ffn_output ) )


        x = x.masked_fill( padding_mask.unsqueeze(-1), 0.0 )


        return x
    
    
class GlobalArchitectureEncoder(nn.Module):
    def __init__( self, hidden_size, num_heads=5, num_layers=2, max_distance=6, dropout=0.0, ffn_ratio=2 ):
        super(GlobalArchitectureEncoder, self).__init__()

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_distance = max_distance


        if hidden_size % num_heads != 0:
            raise ValueError( f"hidden_size ({hidden_size}) must be divisible " f"by num_heads ({num_heads})" )

        self.arch_token = nn.Parameter( torch.zeros( 1, 1, hidden_size ) )


        nn.init.normal_( self.arch_token, mean=0.0, std=0.02 )

        self.layers = nn.ModuleList([ GraphArchitectureLayer( hidden_size=hidden_size, num_heads=num_heads, max_distance=max_distance, dropout=dropout, ffn_ratio=ffn_ratio ) for _ in range(num_layers) ])

        self.final_norm = nn.LayerNorm( hidden_size )


    def build_shortest_path_matrix( self, tree_fmess, scope, num_total_nodes, max_substructures ):

        device = tree_fmess.device
        batch_size = len(scope)

        inf_distance = ( max_substructures + 1 )


        distances = torch.full( ( batch_size, max_substructures, max_substructures ), inf_distance, dtype=torch.long, device=device )


        node_to_batch = torch.full( (num_total_nodes,), -1, dtype=torch.long, device=device )


        node_to_local = torch.full( (num_total_nodes,), -1, dtype=torch.long, device=device )


        for batch_idx, (start, length) in enumerate(scope):

            if length <= 0:
                continue


            global_nodes = torch.arange( start, start + length, device=device, dtype=torch.long )


            local_nodes = torch.arange( length, device=device, dtype=torch.long )


            node_to_batch[ global_nodes ] = batch_idx


            node_to_local[ global_nodes ] = local_nodes


            distances[ batch_idx, local_nodes, local_nodes ] = 0

        src = tree_fmess[:, 0].long()
        dst = tree_fmess[:, 1].long()

        valid_edge = ( (src > 0) & (dst > 0) & (src < num_total_nodes) & (dst < num_total_nodes) )


        src = src[ valid_edge ]

        dst = dst[ valid_edge ]


        if src.numel() > 0:

            src_batch = node_to_batch[ src ]

            dst_batch = node_to_batch[ dst ]

            same_molecule = ( (src_batch >= 0) & (src_batch == dst_batch) )


            src = src[ same_molecule ]

            dst = dst[ same_molecule ]

            edge_batch = node_to_batch[ src ]


            local_src = node_to_local[ src ]

            local_dst = node_to_local[ dst ]

            distances[ edge_batch, local_src, local_dst ] = 1

            distances[ edge_batch, local_dst, local_src ] = 1

        for k in range( max_substructures ):

            via_k = ( distances[ :, :, k ].unsqueeze(-1) + distances[ :, k, : ].unsqueeze(1) )


            distances = torch.minimum( distances, via_k )

        distances = distances.clamp( max=self.max_distance )


        return distances

    def forward( self, substructure_hiddens, tree_fmess, scope ):
        if len(scope) == 0:
            raise ValueError( "GlobalArchitectureEncoder received empty scope." )


        device = substructure_hiddens.device
        dtype = substructure_hiddens.dtype

        batch_size = len(scope)

        max_substructures = max( length for _, length in scope )


        seq_len = ( max_substructures + 1 )


        transformer_input = torch.zeros( batch_size, seq_len, self.hidden_size, device=device, dtype=dtype )


        padding_mask = torch.ones( batch_size, seq_len, dtype=torch.bool, device=device )

        arch_tokens = self.arch_token.expand( batch_size, -1, -1 )


        transformer_input[ :, 0:1, : ] = arch_tokens


        padding_mask[ :, 0 ] = False

        for batch_idx, (start, length) in enumerate(scope):

            if length <= 0:
                continue


            mol_hiddens = substructure_hiddens[ start: start + length ]


            transformer_input[ batch_idx, 1: 1 + length, : ] = mol_hiddens


            padding_mask[ batch_idx, 1: 1 + length ] = False

        distance_matrix = self.build_shortest_path_matrix( tree_fmess=tree_fmess, scope=scope, num_total_nodes=substructure_hiddens.size(0), max_substructures=max_substructures )

        x = transformer_input


        for layer in self.layers:

            x = layer( x=x, distance_matrix=distance_matrix, padding_mask=padding_mask )


        x = self.final_norm( x )


        # Keep padding exactly zero
        x = x.masked_fill( padding_mask.unsqueeze(-1), 0.0 )



        arch_vecs = x[ :, 0, : ]



        contextualized_hiddens = torch.zeros_like( substructure_hiddens )


        for batch_idx, (start, length) in enumerate(scope):

            if length <= 0:
                continue


            contextualized_hiddens[ start: start + length ] = x[ batch_idx, 1: 1 + length, : ]


        # Padding node 0
        contextualized_hiddens[ 0 ] = 0


        return ( arch_vecs, contextualized_hiddens )
