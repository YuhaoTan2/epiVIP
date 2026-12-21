"""Feature gates used by the four retrained ablation checkpoints."""
import torch
from model.models import WholeCompare_v3

VARIANTS = ('full', 'without_peptide_identity', 'without_HLA_identity',
            'without_source_expression', 'without_regulatory_expression')

class ControlledFeatureModel(WholeCompare_v3):
    def __init__(self, *args, variant='full', **kwargs):
        if variant not in VARIANTS:
            raise ValueError(variant)
        super().__init__(*args, **kwargs)
        self.variant = variant

    def forward(self, sequence_encoded, segment_embedding, rna_tpm, rna_data):
        if self.variant in ('without_peptide_identity', 'without_HLA_identity'):
            # Segment0=HLA; segment2=peptide; segment4=padding in frozen data.py.
            # Segment labels and padding preserve peptide length in every fit.
            segment = 2 if self.variant=='without_peptide_identity' else 0
            sequence_encoded = sequence_encoded.masked_fill(segment_embedding.eq(segment), 0.)
        source = self.tpm_scaler(rna_tpm)
        regulation = self.rna_embedding(self.rna_scaler(rna_data))
        if self.variant=='without_source_expression':
            source = torch.zeros_like(source)
        if self.variant=='without_regulatory_expression':
            regulation = torch.zeros_like(regulation)
        combined = torch.cat((sequence_encoded, segment_embedding), dim=2)
        expanded = self.fc_expand(combined)
        expanded = expanded + self.positional_encoding[:, :expanded.size(1)]
        sequence = self.transformer(expanded).mean(dim=1)
        return self.output_layer(torch.cat((sequence, source, regulation), dim=1)).squeeze()
