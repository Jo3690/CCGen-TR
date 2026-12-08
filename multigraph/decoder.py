import torch
import torch.nn as nn
import rdkit.Chem as Chem
import torch.nn.functional as F
from multigraph.nnutils import *
from multigraph.encoder import IncMultiMPNEncoder
from multigraph.mol_graph import MolGraph
from multigraph.inc_graph import IncTree, IncGraph

class HTuple():
    def __init__(self, node=None, mess=None, vmask=None, emask=None):
        self.node, self.mess = node, mess
        self.vmask, self.emask = vmask, emask
        
class LatentConditionGate(nn.Module):
    def __init__( self, hidden_size, latent_size, dropout=0.0 ):
        super(LatentConditionGate, self).__init__()

        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.query_norm = nn.LayerNorm( hidden_size )

        self.latent_norm = nn.LayerNorm( latent_size )

        self.query_proj = nn.Linear( hidden_size, latent_size, bias=False )

        self.latent_proj = nn.Linear( latent_size, latent_size, bias=False )

        self.gate_net = nn.Sequential( nn.SiLU(), nn.Linear( latent_size, latent_size ) )


        self.value_proj = nn.Linear( latent_size, latent_size, bias=False )


        self.dropout = nn.Dropout( dropout )

        self.residual_scale = nn.Parameter( torch.tensor(0.1) )


    def forward( self, src_vecs, batch_idx, queries, return_gate=False ):

        original_size = batch_idx.size()


        if batch_idx.dim() > 1:

            flat_batch_idx = batch_idx.reshape(-1)

            flat_queries = queries.reshape( -1, queries.size(-1) )

        else:

            flat_batch_idx = batch_idx

            flat_queries = queries


        z = src_vecs.index_select( 0, flat_batch_idx )

        q = self.query_proj( self.query_norm( flat_queries ) )

        z_norm = self.latent_norm( z )


        z_gate = self.latent_proj( z_norm )

        gate_logits = self.gate_net( q + z_gate )


        gate = torch.sigmoid( gate_logits )

        value = self.value_proj( z_norm )

        conditioned_z = ( z + self.residual_scale * self.dropout( gate * value ) )


        if len(original_size) > 1:

            conditioned_z = conditioned_z.view( *original_size, self.latent_size )

            gate = gate.view( *original_size, self.latent_size )


        if return_gate:

            return conditioned_z, gate
            


        return conditioned_z

class LatentArchitectureMemory(nn.Module):

    def __init__( self, latent_size, hidden_size, num_memory_tokens=8, dropout=0.0 ):
        super(LatentArchitectureMemory, self).__init__()

        self.latent_size = latent_size
        self.hidden_size = hidden_size
        self.num_memory_tokens = num_memory_tokens



        self.memory_proj = nn.Linear( latent_size, num_memory_tokens * hidden_size )

        self.slot_embedding = nn.Parameter( torch.zeros( 1, num_memory_tokens, hidden_size ) )

        nn.init.normal_( self.slot_embedding, mean=0.0, std=0.02 )


        self.norm = nn.LayerNorm( hidden_size )

        self.dropout = nn.Dropout( dropout )


    def forward(self, z):

        batch_size = z.size(0)

        memory = self.memory_proj( z )


        memory = memory.view( batch_size, self.num_memory_tokens, self.hidden_size )


        memory = ( memory + self.slot_embedding )


        memory = self.norm( memory )


        memory = self.dropout( memory )


        return memory
    
class MultiHeadLatentCrossAttention(nn.Module):

    def __init__( self, hidden_size, latent_size, num_heads=5, dropout=0.0 ):
        super( MultiHeadLatentCrossAttention, self ).__init__()

        if hidden_size % num_heads != 0:
            raise ValueError( f"hidden_size ({hidden_size}) must be divisible " f"by num_heads ({num_heads})" )

        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.num_heads = num_heads

        self.head_dim = ( hidden_size // num_heads )

        self.scale = ( self.head_dim ** -0.5 )

        self.query_norm = nn.LayerNorm( hidden_size )

        self.memory_norm = nn.LayerNorm( hidden_size )


        self.q_proj = nn.Linear( hidden_size, hidden_size, bias=False )

        self.k_proj = nn.Linear( hidden_size, hidden_size, bias=False )

        self.v_proj = nn.Linear( hidden_size, hidden_size, bias=False )

        self.out_proj = nn.Linear( hidden_size, latent_size )


        self.attn_dropout = nn.Dropout( dropout )

        self.output_dropout = nn.Dropout( dropout )


        self.output_scale = nn.Parameter( torch.tensor(0.1) )


    def forward( self, memory, batch_idx, queries, return_attention=False ):



        original_size = tuple( batch_idx.size() )


        if batch_idx.dim() > 1:

            flat_batch_idx = ( batch_idx.reshape(-1) )

            flat_queries = queries.reshape( -1, queries.size(-1) )

        else:

            flat_batch_idx = batch_idx

            flat_queries = queries


        num_queries = flat_queries.size(0)

        if num_queries == 0:

            output_shape = ( *original_size, self.latent_size )

            empty_context = queries.new_zeros( output_shape )

            if return_attention:

                empty_attention = queries.new_zeros( *original_size, self.num_heads, memory.size(1) )

                return ( empty_context, empty_attention )

            return empty_context


        selected_memory = memory.index_select( 0, flat_batch_idx )


        num_memory_tokens = ( selected_memory.size(1) )


        # =====================================================
        # Normalize
        # =====================================================

        query_input = self.query_norm( flat_queries )

        memory_input = self.memory_norm( selected_memory )




        q = self.q_proj( query_input )

        q = q.view( num_queries, self.num_heads, self.head_dim ).unsqueeze(2)



        k = self.k_proj( memory_input )

        v = self.v_proj( memory_input )


        k = k.view( num_queries, num_memory_tokens, self.num_heads, self.head_dim ).permute( 0, 2, 1, 3 )


        v = v.view( num_queries, num_memory_tokens, self.num_heads, self.head_dim ).permute( 0, 2, 1, 3 )

        attn_logits = torch.matmul( q, k.transpose(-2, -1) )

        attn_logits = ( attn_logits * self.scale )

        attention = F.softmax( attn_logits, dim=-1 )

        attention = self.attn_dropout( attention )


        context = torch.matmul( attention, v )


        # Remove query-length dimension
        context = context.squeeze(2)

        context = context.reshape( num_queries, self.hidden_size )


        context = self.out_proj( context )


        # Small residual contribution
        context = ( self.output_scale * self.output_dropout( context ) )

        context = context.view( *original_size, self.latent_size )


        if return_attention:

            # Current shape:
            #
            # [Q,heads,1,K]
            attention = attention.squeeze(2)

            attention = attention.view( *original_size, self.num_heads, num_memory_tokens )

            return ( context, attention )


        return context
    

class MultiMPNDecoder(nn.Module):

    def __init__(self, vocab, avocab, rnn_type, embed_size, hidden_size, latent_size, depthT, depthG, dropout, attention=0):
        super(MultiMPNDecoder, self).__init__()
        self.vocab = vocab
        self.avocab = avocab
        self.hidden_size = hidden_size
        self.embed_size = embed_size
        self.latent_size = latent_size
        self.use_attention = attention
        self.itensor = torch.LongTensor([]).cuda()

        self.hmpn = IncMultiMPNEncoder(vocab, avocab, rnn_type, embed_size, hidden_size, depthT, depthG, dropout)
        self.rnn_cell = self.hmpn.tree_encoder.rnn
        self.E_assm = self.hmpn.E_i 
        self.E_order = torch.eye(MolGraph.MAX_POS).cuda()

        self.topoNN = nn.Sequential( nn.Linear(hidden_size + latent_size, hidden_size), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_size, 1) )
        self.clsNN = nn.Sequential( nn.Linear(hidden_size + latent_size, hidden_size), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_size, vocab.size()[0]) )
        self.iclsNN = nn.Sequential( nn.Linear(hidden_size + latent_size, hidden_size), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_size, vocab.size()[1]) )
        self.matchNN = nn.Sequential( nn.Linear(hidden_size + embed_size + MolGraph.MAX_POS, hidden_size), nn.ReLU(), )
        self.W_assm = nn.Linear(hidden_size, latent_size)




                # =============================================================
        # Query-conditioned task-specific latent conditioning
        #
        # One global VAE latent z is retained.
        #
        # Different decoder decisions learn different ways of using z.
        # =============================================================

        self.topo_latent_gate = LatentConditionGate( hidden_size=hidden_size, latent_size=latent_size, dropout=dropout )


        self.substructure_latent_gate = LatentConditionGate( hidden_size=hidden_size, latent_size=latent_size, dropout=dropout )


        self.connectivity_latent_gate = LatentConditionGate( hidden_size=hidden_size, latent_size=latent_size, dropout=dropout )


        self.mapping_latent_gate = LatentConditionGate( hidden_size=hidden_size, latent_size=latent_size, dropout=dropout )
        
        
        self.latent_memory = LatentArchitectureMemory( latent_size=latent_size, hidden_size=hidden_size, num_memory_tokens=8, dropout=dropout )
        self.topo_memory_attention = MultiHeadLatentCrossAttention( hidden_size=hidden_size, latent_size=latent_size, num_heads=5, dropout=dropout )


        self.substructure_memory_attention = MultiHeadLatentCrossAttention( hidden_size=hidden_size, latent_size=latent_size, num_heads=5, dropout=dropout )


        self.connectivity_memory_attention = MultiHeadLatentCrossAttention( hidden_size=hidden_size, latent_size=latent_size, num_heads=5, dropout=dropout )


        self.mapping_memory_attention = MultiHeadLatentCrossAttention( hidden_size=hidden_size, latent_size=latent_size, num_heads=5, dropout=dropout )
        
        
        
        
        if latent_size != hidden_size:
            self.W_root = nn.Linear(latent_size, hidden_size)

        if self.use_attention:
            self.A_topo = nn.Linear(hidden_size, latent_size)
            self.A_cls = nn.Linear(hidden_size, latent_size)
            self.A_assm = nn.Linear(hidden_size, latent_size)

        self.topo_loss = nn.BCEWithLogitsLoss(reduction='sum')
        self.cls_loss = nn.CrossEntropyLoss(reduction='sum')
        self.icls_loss = nn.CrossEntropyLoss(reduction='sum')
        self.assm_loss = nn.CrossEntropyLoss(reduction='sum')
        
    def apply_tree_mask(self, tensors, cur, prev):
        fnode, fmess, agraph, bgraph, cgraph, scope = tensors
        agraph = agraph * index_select_ND(cur.emask, 0, agraph)
        bgraph = bgraph * index_select_ND(cur.emask, 0, bgraph)
        cgraph = cgraph * index_select_ND(prev.vmask, 0, cgraph)
        return fnode, fmess, agraph, bgraph, cgraph, scope

    def apply_graph_mask(self, tensors, mgraph):
        fnode, fmess, agraph, bgraph, scope = tensors
        agraph = agraph * index_select_ND(mgraph.emask, 0, agraph)
        bgraph = bgraph * index_select_ND(mgraph.emask, 0, bgraph)
        return fnode, fmess, agraph, bgraph, scope

    def update_graph_mask(self, graph_batch, new_atoms, mgraph):
        new_atom_index = mgraph.vmask.new_tensor(new_atoms)
        mgraph.vmask.scatter_(0, new_atom_index, 1)

        new_atom_set = set(new_atoms)
        new_bonds = [] #new bonds are the subgraph induced by new_atoms
        for zid in new_atoms:
            for nid in graph_batch[zid]:
                if nid not in new_atom_set: continue
                new_bonds.append( graph_batch[zid][nid]['mess_idx'] )

        new_bond_index = mgraph.emask.new_tensor(new_bonds)
        if len(new_bonds) > 0:
            mgraph.emask.scatter_(0, new_bond_index, 1)
        return new_atom_index, new_bond_index

    def init_decoder_state(self, tree_batch, tree_tensors, src_root_vecs):
        batch_size = len(src_root_vecs)
        num_mess = len(tree_tensors[1])
        agraph = tree_tensors[2].clone()
        bgraph = tree_tensors[3].clone()

        for i,tup in enumerate(tree_tensors[-1]):
            root = tup[0]
            assert agraph[root,-1].item() == 0
            agraph[root,-1] = num_mess + i
            for v in tree_batch.successors(root):
                mess_idx = tree_batch[root][v]['mess_idx'] 
                assert bgraph[mess_idx,-1].item() == 0
                bgraph[mess_idx,-1] = num_mess + i

        new_tree_tensors = tree_tensors[:2] + [agraph, bgraph] + tree_tensors[4:]
        mtree = HTuple()
        mtree.mess = self.rnn_cell.get_init_state(tree_tensors[1], src_root_vecs)
        mtree.emask = torch.cat( [bgraph.new_zeros(num_mess), bgraph.new_ones(batch_size)], dim=0 )

        return mtree, new_tree_tensors

    def attention(self, src_vecs, batch_idx, queries, W_att):
        size = batch_idx.size()
        if batch_idx.dim() > 1:
            batch_idx = batch_idx.view(-1)
            queries = queries.view(-1, queries.size(-1))

        att_vecs = src_vecs.index_select(0, batch_idx)  # (Q, D)

        return att_vecs if len(size) == 1 else att_vecs.view(size[0], size[1], -1)

    def get_topo_score(self, src_tree_vecs, batch_idx, topo_vecs,memory=None):
        gate_cxt = self.topo_latent_gate( src_vecs=src_tree_vecs, batch_idx=batch_idx, queries=topo_vecs )


        # =========================================================
        # M8:
        # latent architecture memory
        # =========================================================

        if memory is None:

            memory = self.latent_memory( src_tree_vecs )


        memory_cxt = self.topo_memory_attention( memory=memory, batch_idx=batch_idx, queries=topo_vecs )


        # =========================================================
        # Combine:
        #
        # M7 stable path
        # +
        # M8 small attention residual
        #
        # memory_cxt already contains its learnable 0.1 scale.
        # =========================================================

        topo_cxt = ( gate_cxt + memory_cxt )


        topo_input = torch.cat( [ topo_vecs, topo_cxt ], dim=-1 )


        return self.topoNN( topo_input ).squeeze(-1)

    def get_cls_score( self, src_tree_vecs, batch_idx, cls_vecs, cls_labs, memory=None ):

        # =========================================================
        # Generate memory only when caller has not supplied it
        # =========================================================

        if memory is None:

            memory = self.latent_memory( src_tree_vecs )


        # =========================================================
        # Substructure direct latent gate
        # =========================================================

        sub_gate_cxt = ( self.substructure_latent_gate( src_vecs=src_tree_vecs, batch_idx=batch_idx, queries=cls_vecs ) )


        # =========================================================
        # Substructure architecture-memory read
        # =========================================================

        sub_memory_cxt = ( self.substructure_memory_attention( memory=memory, batch_idx=batch_idx, queries=cls_vecs ) )


        substructure_cxt = ( sub_gate_cxt + sub_memory_cxt )


        # =========================================================
        # Connectivity direct latent gate
        # =========================================================

        conn_gate_cxt = ( self.connectivity_latent_gate( src_vecs=src_tree_vecs, batch_idx=batch_idx, queries=cls_vecs ) )


        # =========================================================
        # Connectivity architecture-memory read
        # =========================================================

        conn_memory_cxt = ( self.connectivity_memory_attention( memory=memory, batch_idx=batch_idx, queries=cls_vecs ) )


        connectivity_cxt = ( conn_gate_cxt + conn_memory_cxt )


        # =========================================================
        # Substructure prediction
        # =========================================================

        substructure_input = torch.cat( [ cls_vecs, substructure_cxt ], dim=-1 )


        cls_scores = self.clsNN( substructure_input )


        # =========================================================
        # Connectivity-class prediction
        # =========================================================

        connectivity_input = torch.cat( [ cls_vecs, connectivity_cxt ], dim=-1 )


        if cls_labs is None:

            # inference:
            # masking is handled later by multi_topk /
            # selected Substructure class.
            icls_scores = self.iclsNN( connectivity_input )

        else:

            vocab_masks = self.vocab.get_mask( cls_labs )

            icls_scores = ( self.iclsNN( connectivity_input ) + vocab_masks )


        return cls_scores,icls_scores
    
    def get_assm_score( self, src_graph_vecs, batch_idx, assm_vecs, memory=None ):

        # =========================================================
        # Latent architecture memory
        # =========================================================

        if memory is None:

            memory = self.latent_memory( src_graph_vecs )


        # =========================================================
        # M7 direct gated latent
        # =========================================================

        gate_cxt = self.mapping_latent_gate( src_vecs=src_graph_vecs, batch_idx=batch_idx, queries=assm_vecs )


        # =========================================================
        # M8 cross-attention to latent architecture memory
        #
        # Supports:
        #
        # [Q,H]
        #
        # and:
        #
        # [Q,C,H]
        # =========================================================

        memory_cxt = ( self.mapping_memory_attention( memory=memory, batch_idx=batch_idx, queries=assm_vecs ) )


        assm_cxt = ( gate_cxt + memory_cxt )


        projected_assm = self.W_assm( assm_vecs )


        return ( projected_assm * assm_cxt ).sum(dim=-1)
        

    def forward(self, src_mol_vecs, graphs, tensors, orders):
        batch_size = len(orders)
        tree_batch, graph_batch = graphs
        tree_tensors, graph_tensors = tensors
        inter_tensors = tree_tensors

        src_root_vecs, src_tree_vecs, src_graph_vecs = src_mol_vecs
        tree_memory = self.latent_memory( src_tree_vecs )

        graph_memory = self.latent_memory( src_graph_vecs )
        init_vecs = src_root_vecs if self.latent_size == self.hidden_size else self.W_root(src_root_vecs)

        mtree, tree_tensors = self.init_decoder_state(tree_batch, tree_tensors, init_vecs)
        minter = HTuple( mess = self.rnn_cell.get_init_state(inter_tensors[1]), emask = self.itensor.new_zeros(inter_tensors[1].size(0)) )
        mgraph = HTuple( mess = self.rnn_cell.get_init_state(graph_tensors[1]), vmask = self.itensor.new_zeros(graph_tensors[0].size(0)), emask = self.itensor.new_zeros(graph_tensors[1].size(0)) )
        
        all_topo_preds, all_cls_preds, all_assm_preds = [], [], []
        new_atoms = []
        tree_scope = tree_tensors[-1]
        for i in range(batch_size):
            root = tree_batch.nodes[ tree_scope[i][0] ]
            clab, ilab = self.vocab[ root['label'] ]
            all_cls_preds.append( (init_vecs[i], i, clab, ilab) ) #cluster prediction
            new_atoms.extend(root['cluster'])

        subgraph = self.update_graph_mask(graph_batch, new_atoms, mgraph)
        graph_tensors = self.hmpn.embed_graph(graph_tensors) + (graph_tensors[-1],) #preprocess graph tensors

        maxt = max([len(x) for x in orders])
        max_cls_size = max( [len(attr) * 2 for node,attr in tree_batch.nodes(data='cluster')] )

        for t in range(maxt):
            batch_list = [i for i in range(batch_size) if t < len(orders[i])]
            assert mtree.emask[0].item() == 0 and minter.emask[0].item() == 0 and mgraph.vmask[0].item() == 0 and mgraph.emask[0].item() == 0

            subtree = [], []
            for i in batch_list:
                xid, yid, tlab = orders[i][t]
                subtree[0].append(xid)
                if yid is not None:
                    mess_idx = tree_batch[xid][yid]['mess_idx']
                    subtree[1].append(mess_idx)

            subtree = mtree.emask.new_tensor(subtree[0]), mtree.emask.new_tensor(subtree[1]) 
            mtree.emask.scatter_(0, subtree[1], 1)
            minter.emask.scatter_(0, subtree[1], 1)

            cur_tree_tensors = self.apply_tree_mask(tree_tensors, mtree, mgraph)
            cur_inter_tensors = self.apply_tree_mask(inter_tensors, minter, mgraph)
            cur_graph_tensors = self.apply_graph_mask(graph_tensors, mgraph)
            mtree, minter, mgraph = self.hmpn(cur_tree_tensors, cur_inter_tensors, cur_graph_tensors, mtree, minter, mgraph, subtree, subgraph)

            new_atoms = []
            for i in batch_list:
                xid, yid, tlab = orders[i][t]
                all_topo_preds.append( (mtree.node[xid], i, tlab) ) #topology prediction
                if yid is not None:
                    mess_idx = tree_batch[xid][yid]['mess_idx']
                    new_atoms.extend( tree_batch.nodes[yid]['cluster'] ) #NOTE: regardless of tlab = 0 or 1

                if tlab == 0: continue

                cls = tree_batch.nodes[yid]['smiles']
                clab, ilab = self.vocab[ tree_batch.nodes[yid]['label'] ]
                mess_idx = tree_batch[xid][yid]['mess_idx']
                hmess = self.rnn_cell.get_hidden_state(mtree.mess)
                all_cls_preds.append( (hmess[mess_idx], i, clab, ilab) ) #cluster prediction using message
                
                inter_label = tree_batch.nodes[yid]['inter_label']
                inter_label = [ (pos, self.vocab[(cls, icls)][1]) for pos,icls in inter_label ]
                inter_size = self.vocab.get_inter_size(ilab)

                if len(tree_batch.nodes[xid]['cluster']) > 2: #uncertainty occurs only when previous cluster is a ring
                    nth_child = tree_batch[yid][xid]['label'] #must be yid -> xid (graph order labeling is different from tree)
                    cands = tree_batch.nodes[yid]['assm_cands']
                    icls = list(zip(*inter_label))[1]
                    cand_vecs = self.enum_attach(mgraph, cands, icls, nth_child)

                    if len(cand_vecs) < max_cls_size:
                        pad_len = max_cls_size - len(cand_vecs)
                        cand_vecs = F.pad(cand_vecs, (0,0,0,pad_len))

                    batch_idx = mgraph.emask.new_tensor( [i] * max_cls_size )
                    all_assm_preds.append( (cand_vecs, batch_idx, 0) ) #the label is always the first of assm_cands

            subgraph = self.update_graph_mask(graph_batch, new_atoms, mgraph)

        topo_vecs, batch_idx, topo_labels = zip_tensors(all_topo_preds)
        topo_scores = self.get_topo_score(src_tree_vecs, batch_idx, topo_vecs,memory=tree_memory)
        topo_loss = self.topo_loss(topo_scores, topo_labels.float())
        topo_acc = get_accuracy_bin(topo_scores, topo_labels)

        cls_vecs, batch_idx, cls_labs, icls_labs = zip_tensors(all_cls_preds)
        cls_scores, icls_scores = self.get_cls_score(src_tree_vecs, batch_idx, cls_vecs, cls_labs,memory=tree_memory)
        cls_loss = self.cls_loss(cls_scores, cls_labs) + self.icls_loss(icls_scores, icls_labs)
        cls_acc = get_accuracy(cls_scores, cls_labs)
        icls_acc = get_accuracy(icls_scores, icls_labs)

        if len(all_assm_preds) > 0:
            assm_vecs, batch_idx, assm_labels = zip_tensors(all_assm_preds)
            assm_scores = self.get_assm_score(src_graph_vecs, batch_idx, assm_vecs,memory=graph_memory)
            assm_loss = self.assm_loss(assm_scores, assm_labels)
            assm_acc = get_accuracy_sym(assm_scores, assm_labels)
        else:
            assm_loss, assm_acc = 0, 1
        
        loss = (topo_loss + cls_loss + assm_loss) / batch_size
        return loss, cls_acc, icls_acc, topo_acc, assm_acc

    def enum_attach(self, mgraph, cands, icls, nth_child):
        cands = self.itensor.new_tensor(cands)
        icls_vecs = self.itensor.new_tensor(icls * len(cands))
        icls_vecs = self.E_assm( icls_vecs )

        nth_child = self.itensor.new_tensor([nth_child] * len(cands.view(-1)))
        order_vecs = self.E_order.index_select(0, nth_child)

        cand_vecs = mgraph.node.index_select(0, cands.view(-1))
        cand_vecs = torch.cat( [cand_vecs, icls_vecs, order_vecs], dim=-1 )
        cand_vecs = self.matchNN(cand_vecs)

        if len(icls) == 2:
            cand_vecs = cand_vecs.view(-1, 2, self.hidden_size).sum(dim=1)
        return cand_vecs

    def decode(self, src_mol_vecs, greedy=True, max_decode_step=200, beam=10):
        src_root_vecs, src_tree_vecs, src_graph_vecs = src_mol_vecs
        tree_memory = self.latent_memory( src_tree_vecs )

        graph_memory = self.latent_memory( src_graph_vecs )
        batch_size = len(src_root_vecs)

        tree_batch = IncTree(batch_size, node_fdim=2, edge_fdim=3)
        graph_batch = IncGraph(self.avocab, batch_size, node_fdim=self.hmpn.atom_size, edge_fdim=self.hmpn.atom_size + self.hmpn.bond_size)
        stack = [[] for i in range(batch_size)]

        init_vecs = src_root_vecs if self.latent_size == self.hidden_size else self.W_root(src_root_vecs)
        batch_idx = self.itensor.new_tensor(range(batch_size))
        cls_scores, icls_scores = self.get_cls_score(src_tree_vecs, batch_idx, init_vecs, None,memory=tree_memory)
        root_cls = cls_scores.max(dim=-1)[1]
        icls_scores = icls_scores + self.vocab.get_mask(root_cls)
        root_cls, root_icls = root_cls.tolist(), icls_scores.max(dim=-1)[1].tolist()

        super_root = tree_batch.add_node() 
        for bid in range(batch_size):
            clab, ilab = root_cls[bid], root_icls[bid]
            root_idx = tree_batch.add_node( batch_idx.new_tensor([clab, ilab]) )
            tree_batch.add_edge(super_root, root_idx) 
            stack[bid].append(root_idx)

            root_smiles = self.vocab.get_ismiles(ilab)
            new_atoms, new_bonds, attached = graph_batch.add_mol(bid, root_smiles, [], 0)
            tree_batch.register_cgraph(root_idx, new_atoms, new_bonds, attached)
        

        tree_tensors = tree_batch.get_tensors()
        graph_tensors = graph_batch.get_tensors()

        mtree = HTuple( mess = self.rnn_cell.get_init_state(tree_tensors[1]) )
        minter = HTuple( mess = self.rnn_cell.get_init_state(tree_tensors[1]) )
        mgraph = HTuple( mess = self.rnn_cell.get_init_state(graph_tensors[1]) )
        h = self.rnn_cell.get_hidden_state(mtree.mess)
        h[1 : batch_size + 1] = init_vecs #wiring root (only for tree, not inter)
        
        for t in range(max_decode_step):
            batch_list = [ bid for bid in range(batch_size) if len(stack[bid]) > 0 ]
            if len(batch_list) == 0: break

            batch_idx = batch_idx.new_tensor(batch_list)
            cur_tree_nodes = [stack[bid][-1] for bid in batch_list]
            subtree = batch_idx.new_tensor(cur_tree_nodes), batch_idx.new_tensor([])
            subgraph = batch_idx.new_tensor( tree_batch.get_cluster_nodes(cur_tree_nodes) ), batch_idx.new_tensor( tree_batch.get_cluster_edges(cur_tree_nodes) )

            mtree, minter, mgraph = self.hmpn(tree_tensors, tree_tensors, graph_tensors, mtree, minter, mgraph, subtree, subgraph)
            topo_scores = self.get_topo_score(src_tree_vecs, batch_idx, mtree.node.index_select(0, subtree[0]),memory=tree_memory)
            topo_scores = torch.sigmoid(topo_scores)
            if greedy:
                topo_preds = topo_scores.tolist()
            else:
                topo_preds = torch.bernoulli(topo_scores).tolist()

            new_mess = []
            expand_list = []
            for i,bid in enumerate(batch_list):
                if topo_preds[i] > 0.5 and tree_batch.can_expand(stack[bid][-1]):
                    expand_list.append( (len(new_mess), bid) )
                    new_node = tree_batch.add_node() #new node label is yet to be predicted
                    edge_feature = batch_idx.new_tensor( [stack[bid][-1], new_node, 0] ) #parent to child is 0
                    new_edge = tree_batch.add_edge(stack[bid][-1], new_node, edge_feature) 
                    stack[bid].append(new_node)
                    new_mess.append(new_edge)
                else:
                    child = stack[bid].pop()
                    if len(stack[bid]) > 0:
                        nth_child = tree_batch.graph.in_degree(stack[bid][-1]) #edge child -> father has not established
                        edge_feature = batch_idx.new_tensor( [child, stack[bid][-1], nth_child] )
                        new_edge = tree_batch.add_edge(child, stack[bid][-1], edge_feature)
                        new_mess.append(new_edge)

            subtree = subtree[0], batch_idx.new_tensor(new_mess)
            subgraph = [], []
            mtree, minter, mgraph = self.hmpn(tree_tensors, tree_tensors, graph_tensors, mtree, minter, mgraph, subtree, subgraph)
            cur_mess = self.rnn_cell.get_hidden_state(mtree.mess).index_select(0, subtree[1])

            if len(expand_list) > 0:
                idx_in_mess, expand_list = zip(*expand_list)
                idx_in_mess = batch_idx.new_tensor( idx_in_mess )
                expand_idx = batch_idx.new_tensor( expand_list )
                forward_mess = cur_mess.index_select(0, idx_in_mess)
                cls_scores, icls_scores = self.get_cls_score(src_tree_vecs, expand_idx, forward_mess, None,memory=tree_memory)
                scores, cls_topk, icls_topk = multi_topk(cls_scores, icls_scores, self.vocab, beam)
                if not greedy:
                    scores = torch.exp(scores) #score is output of log_softmax
                    shuf_idx = torch.multinomial(scores, beam, replacement=True).tolist()

            for i,bid in enumerate(expand_list):
                new_node, fa_node = stack[bid][-1], stack[bid][-2]
                success = False
                cls_beam = range(beam) if greedy else shuf_idx[i]
                for kk in cls_beam: #try until one is chemically valid
                    if success: break
                    clab, ilab = cls_topk[i][kk], icls_topk[i][kk]
                    node_feature = batch_idx.new_tensor( [clab, ilab] )
                    tree_batch.set_node_feature(new_node, node_feature)
                    smiles, ismiles = self.vocab.get_smiles(clab), self.vocab.get_ismiles(ilab)
                    fa_cluster, _, fa_used = tree_batch.get_cluster(fa_node)
                    inter_cands, anchor_smiles, attach_points = graph_batch.get_assm_cands(fa_cluster, fa_used, ismiles)

                    if len(inter_cands) == 0:
                        continue
                    elif len(inter_cands) == 1:
                        sorted_cands = [(inter_cands[0], 0)]
                        nth_child = 0
                    else:
                        nth_child = tree_batch.graph.in_degree(fa_node)
                        icls = [self.vocab[ (smiles,x) ][1] for x in anchor_smiles]
                        cands = inter_cands if len(attach_points) <= 2 else [ (x[0],x[-1]) for x in inter_cands ]
                        cand_vecs = self.enum_attach(mgraph, cands, icls, nth_child)

                        batch_idx = batch_idx.new_tensor( [bid] * len(inter_cands) )
                        assm_scores = self.get_assm_score(src_graph_vecs, batch_idx, cand_vecs,memory=graph_memory).tolist()
                        sorted_cands = sorted( list(zip(inter_cands, assm_scores)), key = lambda x:x[1], reverse=True )

                    for inter_label,_ in sorted_cands:
                        inter_label = list(zip(inter_label, attach_points))
                        if graph_batch.try_add_mol(bid, ismiles, inter_label):
                            new_atoms, new_bonds, attached = graph_batch.add_mol(bid, ismiles, inter_label, nth_child)
                            tree_batch.register_cgraph(new_node, new_atoms, new_bonds, attached)
                            tree_batch.update_attached(fa_node, inter_label)
                            success = True
                            break

                if not success: #force backtrack
                    child = stack[bid].pop() #pop the dummy new_node which can't be added
                    nth_child = tree_batch.graph.in_degree(stack[bid][-1]) 
                    edge_feature = batch_idx.new_tensor( [child, stack[bid][-1], nth_child] )
                    new_edge = tree_batch.add_edge(child, stack[bid][-1], edge_feature)

                    child = stack[bid].pop() 
                    if len(stack[bid]) > 0:
                        nth_child = tree_batch.graph.in_degree(stack[bid][-1]) 
                        edge_feature = batch_idx.new_tensor( [child, stack[bid][-1], nth_child] )
                        new_edge = tree_batch.add_edge(child, stack[bid][-1], edge_feature)

        return graph_batch.get_mol()
