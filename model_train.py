import torch
import torch.nn as nn
import torch.optim as optim
import rdkit
import math, random
import numpy as np
import argparse
import os
from tqdm.auto import tqdm
from multigraph import *

lg = rdkit.RDLogger.logger() 
lg.setLevel(rdkit.RDLogger.CRITICAL)

parser = argparse.ArgumentParser()
parser.add_argument('--train', required=True)
parser.add_argument('--vocab', required=True)
parser.add_argument('--atom_vocab', default=common_atom_vocab)
parser.add_argument('--save_dir', required=True)
parser.add_argument('--load_model', default=None)
parser.add_argument('--seed', type=int, default=42)

parser.add_argument('--rnn_type', type=str, default='DGMPNN')
parser.add_argument('--hidden_size', type=int, default=250)
parser.add_argument('--embed_size', type=int, default=250)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--latent_size', type=int, default=50)
parser.add_argument('--depthT', type=int, default=15) # 15
parser.add_argument('--depthG', type=int, default=15)  # 15
parser.add_argument('--diterT', type=int, default=1)
parser.add_argument('--diterG', type=int, default=3)
parser.add_argument('--dropout', type=float, default=0.0)

parser.add_argument('--beta', type=float, default=0.00)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--clip_norm', type=float, default=10.0)
parser.add_argument('--step_beta', type=float, default=0.001)
parser.add_argument('--max_beta', type=float, default=1.0)
parser.add_argument('--warmup', type=int, default=3000)
parser.add_argument('--kl_anneal_iter', type=int, default=500)

parser.add_argument('--epoch', type=int, default=20)
parser.add_argument('--anneal_rate', type=float, default=0.9)
parser.add_argument('--print_iter', type=int, default=1)

args = parser.parse_args()

torch.manual_seed(args.seed)
random.seed(args.seed)

vocab = [x.strip("\r\n ").split() for x in open(args.vocab)] 
args.vocab = PairVocab(vocab)

model = MultiVAE(args).cuda()

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_( m.weight )
        if m.bias is not None:
            nn.init.zeros_( m.bias )


    elif isinstance(m, nn.Embedding):
        nn.init.xavier_normal_( m.weight )


    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_( m.weight )
        nn.init.zeros_( m.bias )

model.apply(init_weights)

for module in model.modules():
    if hasattr( module, 'distance_bias' ):
        if isinstance( module.distance_bias, nn.Embedding ):
            nn.init.zeros_( module.distance_bias.weight )

if args.load_model:
    from_ckpt = ( 'continuing from checkpoint ' + args.load_model )
    ckpoint = torch.load( args.load_model, map_location='cuda' )
    load_result = model.load_state_dict( ckpoint["model_state_dict"], strict=False )
    print( "Missing keys:", load_result.missing_keys )
    print( "Unexpected keys:", load_result.unexpected_keys )
    optimizer = optim.Adam( model.parameters(), lr=args.lr )
    exact_model_match = ( len(load_result.missing_keys) == 0 and len(load_result.unexpected_keys) == 0 )
    if ( exact_model_match and 'optimizer_state_dict' in ckpoint ):
        optimizer.load_state_dict( ckpoint[ 'optimizer_state_dict' ] )
        print( "Optimizer state restored." )
    else:
        print( "Model architecture changed: " "using a fresh optimizer." )
    total_step = 0
    beta = args.beta
    
else:
    optimizer = optim.Adam( model.parameters(), lr=args.lr )
    total_step = 0
    beta = args.beta

from torch.optim.lr_scheduler import ReduceLROnPlateau

scheduler = ReduceLROnPlateau( optimizer, mode='max', factor=args.anneal_rate, patience=1000, threshold=1e-4, min_lr=1e-7, verbose=True )

param_norm = lambda m: math.sqrt(sum([p.norm().item() ** 2 for p in m.parameters()]))
grad_norm = lambda m: math.sqrt(sum([p.grad.norm().item() ** 2 for p in m.parameters() if p.grad is not None]))

meters = np.zeros(6)
best_avg_acc = -1
dataset = DataFolder(args.train, args.batch_size)

for epoch in range(args.epoch):
    for batch in tqdm(dataset):
        total_step += 1
        model.zero_grad()
        loss, kl_div, wacc, iacc, tacc, sacc = model(*batch, beta=beta)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
        optimizer.step()

        meters = meters + np.array([ kl_div, loss.item(), wacc.cpu().item() * 100, iacc.cpu().item() * 100, tacc.cpu().item() * 100, sacc.cpu().item() * 100 ])
        bacteria = float(np.array([ wacc.cpu().item() * 100, iacc.cpu().item() * 100, tacc.cpu().item() * 100, sacc.cpu().item() * 100]).mean())
        
        if total_step % args.print_iter == 0:
            meters /= args.print_iter
            scheduler.step(bacteria)
            meters *= 0
     
        if bacteria > best_avg_acc:
            best_avg_acc = bacteria
            if args.load_model is None:
                ckpt_path = os.path.join(args.save_dir, f"{epoch}_model.ckpt")
            else:
                ckpt_path = os.path.join(args.save_dir, f"{epoch}_model_from_load.ckpt")
            checkpoint = { 'model_state_dict': model.state_dict()}
            torch.save(checkpoint, ckpt_path)
           
            current_lr = optimizer.param_groups[0]['lr']

            lr_msg  = f"Actual LR: {current_lr:.2e}"
            
        if total_step >= args.warmup and total_step % args.kl_anneal_iter == 0:
            beta = min(args.max_beta, beta + args.step_beta)