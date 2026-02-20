import os
import sys
from pathlib import Path
import numpy as np
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

epiVIP_BASE_DIR = Path(os.environ.get("epiVIP_BASE_DIR", Path(__file__).resolve().parents[1]))
sys.path.append(str(epiVIP_BASE_DIR))

class StandardScalerLayer(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        std = np.where(std == 0, 1, std)
        # Register mean and std as buffers to avoid updating them during training
        self.register_buffer('mean', torch.tensor(mean, dtype=torch.float32))
        self.register_buffer('std', torch.tensor(std, dtype=torch.float32))
    
    def forward(self, x):
        return (x - self.mean) / self.std


class WholeCompare_v3(nn.Module):
    def __init__(self, rna_input_size, mean_rna_tpm, std_rna_tpm, mean_whole_rna, std_whole_rna, d_model=21, expanded_dim=64, nhead=4, 
                 num_encoder_layers=4, dim_feedforward=128, dropout=0.1, activation_fn='gelu', output_size=1, max_len=45):
        super().__init__()

        if activation_fn == 'gelu':
            self.activation = nn.GELU()
        elif activation_fn == 'swish':
            self.activation = nn.SiLU()
        else:
            self.activation = nn.ReLU()

        # Positional encoding initialization
        self.positional_encoding = self.create_positional_encoding(max_len, expanded_dim)

        # Expand dimensions of sequence_encoded + segment_embedding before the transformer
        self.fc_expand = nn.Sequential(
            nn.Linear(d_model, expanded_dim),
            self.activation,
            nn.LayerNorm(expanded_dim),
            nn.Linear(expanded_dim, expanded_dim),
            self.activation,
            nn.LayerNorm(expanded_dim)
        )

        # Transformer encoder with batch_first=True
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=expanded_dim, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, activation=self.activation, batch_first=True),
            num_layers=num_encoder_layers
        )

        self.tpm_scaler = StandardScalerLayer(mean_rna_tpm, std_rna_tpm)
        self.rna_scaler = StandardScalerLayer(mean_whole_rna, std_whole_rna)

        # Final output linear layer
        pep_output_dim = 48
        rna_output_dim = 32
        self.output_layer = nn.Sequential(
            nn.Linear(expanded_dim + 1 + rna_output_dim, pep_output_dim),
            self.activation,
            nn.LayerNorm(pep_output_dim),
            nn.Linear(pep_output_dim, pep_output_dim),
            self.activation,
            nn.LayerNorm(pep_output_dim),
            nn.Linear(pep_output_dim, 32),
            self.activation,
            nn.Linear(32, output_size)
        )

        self.rna_embedding = nn.Sequential(
            nn.Linear(rna_input_size, 64),
            self.activation,
            nn.LayerNorm(64), 
            nn.Dropout(dropout), 
            nn.Linear(64, rna_output_dim) 
        )


    def create_positional_encoding(self, max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        return nn.Parameter(pe, requires_grad=False)

    def forward(self, sequence_encoded, segment_embedding, rna_tpm, rna_data):
        # Normalize rna_tpm
        rna_tpm = self.tpm_scaler(rna_tpm)
        rna_data = self.rna_scaler(rna_data)

        # Embed RNA data
        rna_data = self.rna_embedding(rna_data)

        # First sequence processing
        sequence_segment_combined1 = torch.cat((sequence_encoded, segment_embedding), dim=2)
        expanded_sequence_segment1 = self.fc_expand(sequence_segment_combined1)
        expanded_sequence_segment1 += self.positional_encoding[:, :expanded_sequence_segment1.size(1)]
        transformer_output1 = self.transformer(expanded_sequence_segment1)
        transformer_output1 = transformer_output1.mean(dim=1)
        combined_input1 = torch.cat((transformer_output1, rna_tpm, rna_data), dim=1)
        output = self.output_layer(combined_input1)

        return output.squeeze()


    
class Linear_reg_pmhc(nn.Module):
    """
    Implements f(x) = beta0
                    + alpha * rna_tpm
                    + sum_i [ peptide[i] * W[i] ]
                    + sum_{i,j} [ peptide[i]*rna_data[j] * H_{(i,j)} ]
                    + sum_{i,k} [ peptide[i]*HLA[k] * U_{(i,k)} ].
    
    All of these terms are handled via ONE big nn.Linear over the expanded
    feature vector:
        [ rna_tpm | peptide_flat | outer_pep_rna | outer_pep_hla ].
    
    We do optional normalization of rna_tpm and rna_data via StandardScalerLayer.
    We assume the user has already normalized 'sequence_encoded' or does not need
    to (depending on how they encode the amino acids).
    """
    def  __init__(self, rna_input_size, mean_rna_tpm, std_rna_tpm, mean_whole_rna, std_whole_rna, pep_len=9, hla_len=34, aa_dim=20):
        super().__init__()
        self.pep_len = pep_len
        self.hla_len = hla_len
        self.aa_dim = aa_dim
        self.rna_size = rna_input_size

        # Let's define the shape sizes:
        #  - pep_flat: p = pep_len * aa_dim
        #  - hla_flat: h = hla_len * aa_dim
        p = pep_len * aa_dim
        h = hla_len * aa_dim
        r = rna_input_size  # e.g. 472
        
        # The big feature vector will be:
        #   1) rna_tpm (1 dim)
        #   2) peptide_flat (p dim)
        #   3) outer_pep_rna (p*r dim)
        #   4) outer_pep_hla (p*h dim)
        in_features = 1 + p + (p*r) + (p*h)
        
        # Single linear layer => out_features=1
        self.linear = nn.Linear(in_features, 1)

        self.tpm_scaler = StandardScalerLayer(mean_rna_tpm, std_rna_tpm)
        self.rna_scaler = StandardScalerLayer(mean_whole_rna, std_whole_rna)

    def forward(self, sequence_encoded, segment_embedding, rna_tpm, rna_data):
        """
        Args:
          sequence_encoded: (B, 45, aa_dim=20)
          segment_embedding: not used
          hla_min: not used
          rna_tpm: (B,1)
          rna_data: (B, rna_size=472)
        
        Returns:
          score: shape (B,)
        """
        B = sequence_encoded.size(0)

        # 1) Normalize RNA inputs
        # shape: rna_tpm -> (B,1), rna_data -> (B, r)
        rna_tpm = self.tpm_scaler(rna_tpm)
        rna_data = self.rna_scaler(rna_data)

        # 2) Flatten peptide => shape (B, p)
        hla = sequence_encoded[:, :self.hla_len]    # shape (B, 34)
        pep = sequence_encoded[:, self.hla_len:self.hla_len + self.pep_len]  # shape (B, 9)
        pep_flat = pep.view(B, -1)  # p = pep_len*aa_dim
        
        # 3) Flatten HLA => shape (B, h)
        hla_flat = hla.view(B, -1)  # h = hla_len*aa_dim
    
        # 4) Outer product of pep & rna_data => shape (B, p, r), then flatten => (B, p*r)
        #   outer[i,j] = pep_flat[i]*rna_data[j]
        pep_rna_outer = pep_flat.unsqueeze(2) * rna_data.unsqueeze(1)  # (B, p, r)
        pep_rna_outer_flat = pep_rna_outer.view(B, -1)                 # (B, p*r)
        
        # 5) Outer product of pep & HLA => shape (B, p, h), then flatten => (B, p*h)
        pep_hla_outer = pep_flat.unsqueeze(2) * hla_flat.unsqueeze(1)  # (B, p, h)
        pep_hla_outer_flat = pep_hla_outer.view(B, -1)                 # (B, p*h)
        
        # 6) Construct the big feature vector:
        #   [ rna_tpm | pep_flat | pep_rna_outer | pep_hla_outer ]
        # rna_tpm => (B,1)
        # pep_flat => (B,p)
        # pep_rna_outer_flat => (B,p*r)
        # pep_hla_outer_flat => (B,p*h)
        feat = torch.cat([rna_tpm, pep_flat, pep_rna_outer_flat, pep_hla_outer_flat], dim=1)
        # shape: (B, 1 + p + p*r + p*h)
        
        # 7) Pass through the linear layer => (B,1)
        out = self.linear(feat)   # (B,1)
        return out.squeeze(-1)    # (B,) as final score
