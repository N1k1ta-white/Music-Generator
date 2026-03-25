import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from mamba_ssm import Mamba2
import math


class RotaryPositionalEmbedding(nn.Module):
    """
    RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE)
    https://arxiv.org/abs/2104.09864
    """
    def __init__(self, dim, max_seq_len=2048, base=10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # RoFormer paper formula (1-indexed): θᵢ = base^(-2(i-1)/d) for i ∈ {1, 2, ..., d/2}
        # Code uses 0-indexed: θⱼ = base^(-2j/d) for j ∈ {0, 1, ..., d/2-1} where j = i-1
        # torch.arange(0, dim, 2) = [0, 2, 4, ...] represents 2j
        tita = 1.0 / (self.base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('tita', tita)

        # Precompute cos and sin matrices
        position = torch.arange(max_seq_len).unsqueeze(1)
        freqs = position * tita.unsqueeze(0)  # (max_seq_len, dim/2)
        
        # Repeat for each pair of dimensions to match full dim
        emb = torch.cat((freqs, freqs), dim=-1)  # (max_seq_len, dim)
        self.register_buffer('_cos_cached', torch.cos(emb))
        self.register_buffer('_sin_cached', torch.sin(emb))
        
        
    def rotate_half(self, x):
        x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)
    
    def apply_rotary_pos_emb(self, x, cos, sin):
        # x: (batch, seq_len, num_heads, head_dim)
        # cos, sin: (seq_len, head_dim) -> need to reshape for broadcasting
        # Add dimensions: (seq_len, head_dim) -> (1, seq_len, 1, head_dim)
        cos = cos.unsqueeze(0).unsqueeze(2)  # (1, seq_len, 1, head_dim)
        sin = sin.unsqueeze(0).unsqueeze(2)  # (1, seq_len, 1, head_dim)
        return (x * cos) + (self.rotate_half(x) * sin)
    
    def forward(self, q, k):
        """
        q: (batch, seq_len, num_heads, head_dim)
        k: (batch, seq_len, num_heads, head_dim)
        res: (rotated_q, rotated_k)
        """
        seq_len = q.shape[1]
        hidden_dim = q.shape[-1]

        if hidden_dim % 2 != 0:
            raise ValueError("RoPE requires even hidden dimension size")
        
        # Apply rotation
        q_embed = self.apply_rotary_pos_emb(q, self._cos_cached[:seq_len, :], self._sin_cached[:seq_len, :])
        k_embed = self.apply_rotary_pos_emb(k, self._cos_cached[:seq_len, :], self._sin_cached[:seq_len, :])
        
        return q_embed, k_embed

class MultiheadAttentionWithRoPE(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0, use_rope=True, max_seq_len=2048):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.use_rope = use_rope
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)

        if self.use_rope:
            self.rope = RotaryPositionalEmbedding(self.head_dim, max_seq_len=max_seq_len)
    
    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None):
        """
        query: (batch, seq_len, embed_dim)
        key: (batch, seq_len, embed_dim)
        value: (batch, seq_len, embed_dim)
        attn_mask: (seq_len, seq_len)
        key_padding_mask: (batch, seq_len)
        returns: (batch, seq_len, embed_dim), attn_weights
        """
        batch_size, seq_len, _ = query.shape
        
        # reshape to (batch, seq_len, num_heads, head_dim)
        q = self.q_proj(query).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(key).view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(value).view(batch_size, seq_len, self.num_heads, self.head_dim)
        
        if self.use_rope:
            q, k = self.rope(q, k)
        
        q = q.transpose(1, 2) # (batch, num_heads, seq_len, head_dim)
        k = k.transpose(1, 2) # (batch, num_heads, seq_len, head_dim)
        v = v.transpose(1, 2) # (batch, num_heads, seq_len, head_dim)
        
        # (batch, num_heads, seq_len, seq_len)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) 
        
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0), float('-inf'))
            else:
                scores = scores + attn_mask.unsqueeze(0).unsqueeze(0)
        
        if key_padding_mask is not None:
            scores = scores.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2),
                float('-inf')
            )
        
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        attn_output = torch.matmul(attn_weights, v) # (batch, num_heads, seq_len, head_dim)
        
        # (batch, seq_len, embed_dim)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        
        output = self.out_proj(attn_output)
        
        return output, attn_weights

class GenerationModule:    
    def generate(self, start_tokens, max_length=512, temperature=1.0, 
                 top_k=50, top_p=0.95, device='cpu', pad_token=0, eos_token=2):
        self.eval()
        
        if not torch.is_tensor(start_tokens):
            tokens = torch.tensor([start_tokens], dtype=torch.long, device=device)
        else:
            tokens = start_tokens.unsqueeze(0).to(device)
        
        with torch.no_grad():
            for _ in range(max_length - tokens.size(1)):
                logits = self.forward(tokens)
                
                next_token_logits = logits[0, -1, :] / temperature
                
                if top_k > 0:
                    indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                    next_token_logits[indices_to_remove] = float('-inf')
                
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    indices_to_remove = sorted_indices_to_remove.scatter(0, sorted_indices, sorted_indices_to_remove)
                    next_token_logits[indices_to_remove] = float('-inf')
                
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                if next_token.item() == eos_token:
                    break
                
                tokens = torch.cat([tokens, next_token.unsqueeze(0)], dim=1)
        
        return tokens[0].tolist()
    
    def _get_logits(self, seq_input, **kwargs):
        """Helper method to get logits. Can be overridden by subclasses (e.g., RNN)."""
        return self.forward(seq_input)
    
    def beam_search(self, start_tokens, max_length=512, beam_width=5, 
                    device='cpu', eos_token=2, length_penalty=1.0, **kwargs):
        self.eval()
        
        if not torch.is_tensor(start_tokens):
            start_tokens = torch.tensor(start_tokens, dtype=torch.long, device=device)
        else:
            start_tokens = start_tokens.to(device)
        
        beams = [(start_tokens, 0.0, False)]
        
        with torch.no_grad():
            for step in range(max_length - len(start_tokens)):
                all_candidates = []
                
                for seq, score, finished in beams:
                    if finished:
                        all_candidates.append((seq, score, True))
                        continue
                    
                    seq_input = seq.unsqueeze(0)
                    logits = self._get_logits(seq_input, **kwargs)
                    
                    log_probs = torch.log_softmax(logits[0, -1, :], dim=-1)
                    
                    top_log_probs, top_indices = torch.topk(log_probs, beam_width)
                    
                    for log_prob, token_idx in zip(top_log_probs, top_indices):
                        new_seq = torch.cat([seq, token_idx.unsqueeze(0)])
                        new_score = score + log_prob.item()
                        
                        is_finished = (token_idx.item() == eos_token)
                        
                        all_candidates.append((new_seq, new_score, is_finished))
                
                def get_normalized_score(candidate):
                    seq, score, finished = candidate
                    length = len(seq)
                    return score / (length ** length_penalty)
                
                all_candidates.sort(key=get_normalized_score, reverse=True)
                beams = all_candidates[:beam_width]
                
                if all(finished for _, _, finished in beams):
                    break
        
        best_seq, best_score, _ = beams[0]
        return best_seq.tolist()
    
    def beam_search_batch(self, start_tokens, max_length=512, beam_width=5, 
                          num_return_sequences=1, device='cpu', eos_token=2, 
                          length_penalty=1.0, no_repeat_ngram_size=0, **kwargs):
        self.eval()
        
        if not torch.is_tensor(start_tokens):
            start_tokens = torch.tensor(start_tokens, dtype=torch.long, device=device)
        else:
            start_tokens = start_tokens.to(device)
        
        assert num_return_sequences <= beam_width, "num_return_sequences must be <= beam_width"
        
        beams = [(start_tokens, 0.0, False)]
        completed_beams = []
        
        def get_ngrams(sequence, n):
            if n == 0 or len(sequence) < n:
                return set()
            return set(tuple(sequence[i:i+n].tolist()) for i in range(len(sequence) - n + 1))
        
        def is_blocked(sequence, next_token, n):
            if n == 0 or len(sequence) < n - 1:
                return False
            
            new_ngram = tuple(sequence[-(n-1):].tolist() + [next_token])
            existing_ngrams = get_ngrams(sequence, n)
            
            return new_ngram in existing_ngrams
        
        with torch.no_grad():
            for step in range(max_length - len(start_tokens)):
                all_candidates = []
                
                for seq, score, finished in beams:
                    if finished:
                        continue
                    
                    seq_input = seq.unsqueeze(0)
                    logits = self._get_logits(seq_input, **kwargs)
                    log_probs = torch.log_softmax(logits[0, -1, :], dim=-1)
                    
                    top_log_probs, top_indices = torch.topk(log_probs, beam_width * 2)
                    
                    for log_prob, token_idx in zip(top_log_probs, top_indices):
                        token_id = token_idx.item()
                        
                        if is_blocked(seq, token_id, no_repeat_ngram_size):
                            continue
                        
                        new_seq = torch.cat([seq, token_idx.unsqueeze(0)])
                        new_score = score + log_prob.item()
                        is_finished = (token_id == eos_token)
                        
                        if is_finished:
                            completed_beams.append((new_seq, new_score, True))
                        else:
                            all_candidates.append((new_seq, new_score, False))
                
                def get_normalized_score(candidate):
                    seq, score, _ = candidate
                    length = len(seq)
                    return score / (length ** length_penalty)
                
                all_candidates.sort(key=get_normalized_score, reverse=True)
                beams = all_candidates[:beam_width]
                
                if len(completed_beams) >= num_return_sequences:
                    break
                
                if not beams:
                    break
            
            completed_beams.extend(beams)
            
            completed_beams.sort(key=get_normalized_score, reverse=True)
            
            return [seq.tolist() for seq, _, _ in completed_beams[:num_return_sequences]]


class TransformerModel(nn.Module, GenerationModule):
    def __init__(self, input_dim, model_dim, num_heads, num_layers, output_dim, max_seq_len=2048, dropout=0.1):
        super().__init__()
        self.model_dim = model_dim
        self.embedding = nn.Embedding(input_dim, model_dim)
        
        pe = torch.zeros(max_seq_len, model_dim)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, model_dim, 2).float() * (-math.log(10000.0) / model_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_seq_len, model_dim)
        self.register_buffer('pos_encoding', pe)
        
        self.transformer_layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=model_dim, nhead=num_heads, dropout=dropout),
            num_layers=num_layers
        )
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(model_dim, output_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, src):
        """
        src: (batch, seq_len)
        returns: (batch, seq_len, output_dim)
        """
        seq_len = src.shape[1]
        embedded = self.embedding(src) * math.sqrt(self.model_dim)
        embedded = embedded + self.pos_encoding[:, :seq_len, :]
        embedded = self.dropout(embedded)
        transformed = self.transformer_layers(embedded)
        output = self.fc_out(transformed)
        return output


class TransformerEncoderLayerWithRoPE(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, max_seq_len=2048):
        super().__init__()
        self.self_attn = MultiheadAttentionWithRoPE(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            use_rope=True,
            max_seq_len=max_seq_len
        )
        
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
        self.activation = nn.ReLU()
    
    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        """
        src: (batch, seq_len, d_model)
        src_mask: (seq_len, seq_len) attention mask
        src_key_padding_mask: (batch, seq_len) padding mask
        """
        src2, _ = self.self_attn(src, src, src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        
        return src


class TransformerModelWithRoPE(nn.Module, GenerationModule):
    def __init__(self, vocab_size, d_model=512, nhead=8, num_layers=6, 
                 dim_feedforward=2048, dropout=0.1, max_seq_len=2048):
        super().__init__()
        
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # Scale embeddings
        self.embed_scale = math.sqrt(d_model)
        
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayerWithRoPE(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                max_seq_len=max_seq_len
            )
            for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(d_model, vocab_size)
        
        self._init_weights()
    
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def generate_square_subsequent_mask(self, sz, device):
        mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1).bool()
        return mask
    
    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        """
        src: (batch, seq_len)
        src_mask: (seq_len, seq_len)
        src_key_padding_mask: (batch, seq_len)
            
        returns: (batch, seq_len, vocab_size)
        """
        x = self.embedding(src) * self.embed_scale
        x = self.dropout(x)
        
        if src_mask is None:
            seq_len = src.shape[1]
            src_mask = self.generate_square_subsequent_mask(seq_len, src.device)
        
        for layer in self.encoder_layers:
            x = layer(x, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask)
        
        output = self.fc_out(x)
        
        return output
    
    def generate(self, start_tokens, max_length=512, temperature=1.0, 
                 top_k=50, top_p=0.95, device='cpu', pad_token=0, eos_token=2):
        self.eval()
        
        if not torch.is_tensor(start_tokens):
            tokens = torch.tensor([start_tokens], dtype=torch.long, device=device)
        else:
            tokens = start_tokens.unsqueeze(0).to(device)
        
        with torch.no_grad():
            for _ in range(max_length - tokens.size(1)):
                logits = self.forward(tokens)
                
                next_token_logits = logits[0, -1, :] / temperature
                
                if top_k > 0:
                    indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                    next_token_logits[indices_to_remove] = float('-inf')
                
                # Top-p filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    # Remove tokens with cumulative probability above threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = False
                    
                    indices_to_remove = sorted_indices_to_remove.scatter(0, sorted_indices, sorted_indices_to_remove)
                    next_token_logits[indices_to_remove] = float('-inf')
                
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                if next_token.item() == eos_token:
                    break

                tokens = torch.cat([tokens, next_token.unsqueeze(0)], dim=1)
        
        return tokens[0].tolist()


class RNNModel_Attention(nn.Module, GenerationModule):
    def __init__(
        self,
        vocab_size,
        embed_size,
        hidden_size,
        n_heads,
        device,
        num_layers,
        dropout,
        end_token_idx,
        start_token_idx,
        rnn_type='GRU',  # Can be 'GRU' or 'LSTM'
        use_rope=False,  # Use Rotary Position Embedding in attention
        max_seq_len=2048
    ):
        super().__init__()
        self.device = device
        self.END_IDX = end_token_idx
        self.START_IDX = start_token_idx
        self.rnn_type = rnn_type.upper()
        self.use_rope = use_rope

        self.embedding = nn.Embedding(vocab_size, embed_size)

        # Choose RNN type: GRU or LSTM
        if self.rnn_type == 'LSTM':
            self.rnn = nn.LSTM(
                embed_size,
                hidden_size,
                num_layers,
                batch_first=True,
                bidirectional=False,
                dropout=dropout
            )
        elif self.rnn_type == 'GRU':
            self.rnn = nn.GRU(
                embed_size,
                hidden_size,
                num_layers,
                batch_first=True,
                bidirectional=False,
                dropout=dropout
            )
        else:
            raise ValueError(f"rnn_type must be 'GRU' or 'LSTM', got '{rnn_type}'")

        if self.use_rope:
            self.self_attn = MultiheadAttentionWithRoPE(
                embed_dim=hidden_size,
                num_heads=n_heads,
                dropout=dropout,
                use_rope=True,
                max_seq_len=max_seq_len
            )
        else:
            self.self_attn = nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=n_heads,
                dropout=dropout,
                batch_first=True
            )

        self.embed_dropout = nn.Dropout(dropout)
        self.attn_dropout = nn.Dropout(dropout)
        self.rnn_dropout = nn.Dropout(dropout)

        self.attn_norm = nn.LayerNorm(hidden_size)

        self.decoder = nn.Linear(hidden_size, vocab_size, bias=False)

    def create_mask(self, lengths, batch_size, max_len):
        indices = torch.arange(max_len, device=self.device).unsqueeze(0).expand(batch_size, -1)
        lengths = lengths.to(indices.device)
        return indices >= lengths.unsqueeze(1)

    def forward(self, token_ids, lengths):

        token_emb = self.embed_dropout(self.embedding(token_ids)) # (B, T, E)
        x = token_emb

        lengths_prefixed = lengths
        batch_size, seq_len_p, _ = x.size()

        # pack
        packed = pack_padded_sequence(x, lengths_prefixed, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=seq_len_p) # (B, T+1, H)

        out = self.rnn_dropout(out)

        causal_mask = torch.triu(torch.ones((seq_len_p, seq_len_p), device=self.device), diagonal=1).bool()
        pad_mask = self.create_mask(lengths_prefixed, batch_size, seq_len_p) # (B, T+1)

        attn_out, _  = self.self_attn(
            query=out,
            key=out,
            value=out,
            attn_mask=causal_mask,
            key_padding_mask=pad_mask
        )
        attn_out = self.attn_dropout(attn_out)

        combined = self.attn_dropout(out + attn_out)

        logits = self.decoder(combined) # (B, T, V)

        return logits
    
    def _get_logits(self, seq_input, **kwargs):
        """Override to handle RNN-specific lengths parameter."""
        lengths = torch.tensor([seq_input.size(1)], dtype=torch.long, device='cpu')
        return self.forward(seq_input, lengths)

    def generate(self, prefix, temperature=1.0, max_length=10, device='cpu', eos_token=None, pad_token=0):
        self.eval()
        device = self.device
        if eos_token is None:
            eos_token = self.END_IDX
            
        prefix = [self.START_IDX] + prefix
        if not torch.is_tensor(prefix):
            seq = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
        else:
            seq = prefix.to(device).unsqueeze(0)

        lengths = torch.tensor([seq.size(1)], dtype=torch.long, device='cpu')
        generated = prefix.copy()

        with torch.no_grad():
            for _ in range(max_length):
                logits = self.forward(seq, lengths)
                last_logits = logits[0, -1] / temperature
                probs = torch.softmax(last_logits, dim=-1)

                next_token = torch.multinomial(probs, num_samples=1).item()
                generated.append(next_token)

                if next_token == eos_token:
                    break

                seq = torch.cat([seq, torch.tensor([[next_token]], device=device)], dim=1)
                lengths += 1
        return generated

class MambaLanguageModel(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_layers=6, d_state=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.mamba_layers = nn.ModuleList([
            Mamba2(d_model=d_model, d_state=d_state, d_conv=4, expand=2)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        self.pre_mamba_norm = nn.RMSNorm(d_model)
    
    def forward(self, x):
        x = self.embedding(x)

        for layer in self.mamba_layers:
            x_norm = self.pre_mamba_norm(x)
            x = x + layer(x_norm)
        
        x = self.norm(x)
        return self.lm_head(x)
