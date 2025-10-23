import torch
import torch.nn as nn
import math
from typing import Callable
from config import get_bert_config


class TokenEmbeddings(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, hidden_size)

    def forward(self, x):
        # (batch, seq_len) -> (batch, seq_len, hidden_size)
        return self.embedding(x) * math.sqrt(self.hidden_size)



class PositionEmbedding(nn.Module):

    def __init__(self, max_seq_len: int, hidden_size: int):
        super().__init__()
        self.position_embedding = nn.Embedding(max_seq_len, hidden_size)

    def forward(self, seq_len: int):
        # None -> (1, seq_len) -> (1, seq_len, hidden_size)
        position_ids = torch.arange(seq_len, dtype=torch.long, device=self.position_embedding.weight.device).unsqueeze(0)
        return self.position_embedding(position_ids)
    


class SegmentEmbedding(nn.Module):
    def __init__(self, hidden_size: int, type_vocab_size: int):
        super().__init__()
        self.segment_embedding = nn.Embedding(type_vocab_size, hidden_size)

    def forward(self, segment_ids):
        # (batch, seq_len) -> (batch, seq_len, hidden_size)
        return self.segment_embedding(segment_ids)
    


class BertEmbeddings(nn.Module):

    def __init__(self, 
                 vocab_size: int,
                 hidden_size: int,
                 max_seq_len: int,
                 features: int,
                 type_vocab_size: int,
                 dropout_prob: float):
        super().__init__()
        self.token_embeddings = TokenEmbeddings(hidden_size, vocab_size)
        self.position_embeddings = PositionEmbedding(max_seq_len, hidden_size)  
        self.segment_embeddings = SegmentEmbedding(hidden_size, type_vocab_size)

        self.layer_norm = nn.LayerNorm(features)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x: torch.Tensor, token_type_ids=None):
        # x: (batch, seq_len) -> (batch, seq_len, hidden_size)
        seq_len = x.shape[1]
        word_embed = self.token_embeddings(x)
        position_embed = self.position_embeddings(seq_len)

        if token_type_ids is None:
            token_type_ids = torch.zeros_like(x)
        segment_embed = self.segment_embeddings(token_type_ids)

        total_embedding = word_embed + position_embed + segment_embed
        total_embedding = self.dropout(self.layer_norm(total_embedding))
        return total_embedding



class FeedForwardNetwork(nn.Module):

    def __init__(self, hidden_size: int, intermediate_size: int, hidden_dropout_prob: float, hidden_act: Callable):
        super().__init__()
        self.linear1 = nn.Linear(hidden_size, intermediate_size)
        self.linear2 = nn.Linear(intermediate_size, hidden_size)
        self.dropout = nn.Dropout(hidden_dropout_prob)
        self.hidden_act = hidden_act

    def forward(self, x: torch.Tensor):
        x = self.linear1(x)
        x = self.hidden_act(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x



class MultiHeadAttentionBlock(nn.Module):

    def __init__(self, hidden_size: int, num_attention_heads: int, attention_dropout_probs: float):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        assert hidden_size % num_attention_heads == 0, "hidden_size should be divisible by num_attention_heads"

        self.single_hidden_size = hidden_size // num_attention_heads
        self.w_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w_v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w_o = nn.Linear(hidden_size, hidden_size, bias=False) 
        self.dropout = nn.Dropout(attention_dropout_probs)

    @staticmethod
    def attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor, dropout: nn.Dropout):
        
        single_hidden_size = query.shape[-1]
        attention_score = (query @ key.transpose(-2, -1)) / math.sqrt(single_hidden_size)
        if mask is not None:
            attention_score.masked_fill_(mask == 0, -1e9)

        attention_score = attention_score.softmax(dim=-1)
        if dropout is not None:
            attention_score = dropout(attention_score)
        return (attention_score @ value), attention_score

    def forward(self, q, k, v, mask):

        batch, seq_len, _ = q.shape

        mask = mask.unsqueeze(1).unsqueeze(2)

        query = self.w_q(q) 
        key = self.w_k(k)
        value = self.w_v(v)

        query = query.view(batch, seq_len, self.num_attention_heads, self.single_hidden_size).transpose(1, 2)
        key = key.view(batch, seq_len, self.num_attention_heads, self.single_hidden_size).transpose(1, 2)
        value = value.view(batch, seq_len, self.num_attention_heads, self.single_hidden_size).transpose(1, 2)

        x, self.attention_scores = MultiHeadAttentionBlock.attention(query, key, value, mask, self.dropout)

        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.hidden_size)

        return self.w_o(x)



class ResidualConnection(nn.Module):

    def __init__(self, features: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(features)


    def forward(self, x: torch.Tensor, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))



class EncoderBlock(nn.Module):

    def __init__(self, features: int, self_attention_block: MultiHeadAttentionBlock, feed_forward_network: FeedForwardNetwork,
                 dropout: float) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_network
        self.dropout = nn.Dropout(dropout)
        self.residual_connection = nn.ModuleList([ResidualConnection(features, dropout) for _ in range(2)])

    def forward(self, x, src_mask):
        x = self.residual_connection[0](x, lambda x: self.self_attention_block(x, x, x, src_mask))
        x = self.residual_connection[1](x, self.feed_forward_block)
        return x



class BertEncoder(nn.Module):

    def __init__(self, features: int, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = nn.LayerNorm(features)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)



class BertModel(nn.Module):
    def __init__(self,
                 vocab_size: int,
                 hidden_size: int,
                 num_hidden_layers: int,
                 num_attention_heads: int,
                 intermediate_size: int,
                 hidden_act: Callable,
                 hidden_dropout_prob: float,
                 attention_dropout_prob: float,
                 max_seq_len: int,
                 type_vocab_size: int):
        super().__init__()

        self.bert_embedding = BertEmbeddings(vocab_size, hidden_size, max_seq_len, hidden_size, type_vocab_size, hidden_dropout_prob)

        encoder_blocks = []
        for _ in range(num_hidden_layers):
            self_attention_block = MultiHeadAttentionBlock(hidden_size, num_attention_heads, attention_dropout_prob)
            feed_forward_network = FeedForwardNetwork(hidden_size, intermediate_size, hidden_dropout_prob, hidden_act)
            encoder_blocks.append(EncoderBlock(hidden_size, self_attention_block, feed_forward_network, hidden_dropout_prob))        

        self.encoder = BertEncoder(hidden_size, nn.ModuleList(encoder_blocks))


    def forward(self, x: torch.Tensor,
                attention_mask: torch.Tensor,
                token_type_ids: torch.Tensor = None):
        x = self.bert_embedding(x, token_type_ids)
        x = self.encoder(x, attention_mask)
        return x

    def get_embedding_weights(self) -> torch.nn.Parameter:
        return self.bert_embedding.token_embeddings.embedding.weight



class BertMLMHead(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int, embedding_weights: torch.nn.Parameter, act: Callable):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.act = act
        self.layer_norm = nn.LayerNorm(hidden_size)

        self.decoder = nn.Linear(hidden_size, vocab_size, bias=False)
        self.decoder.weight = embedding_weights
        self.bias = nn.Parameter(torch.zeros(vocab_size))
        self.decoder.bias = self.bias

    def forward(self, x):
        # (batch, seq_len, hidden_size) -> (batch, seq_len, hidden_size) 
        # -> (batch, seq_len, vocab_size) 
        x = self.dense(x)
        x = self.act(x)
        x = self.layer_norm(x)
        return self.decoder(x)



class BertNSPHead(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.classifier = nn.Linear(hidden_size, 2)
        self.activation = nn.Tanh()

    def forward(self, x):
        # (batch, seq_len, hidden_size) -> (batch, hidden_size)
        cls = x[:, 0]
        # (batch, hidden_size) -> (batch, 2)
        return self.classifier(self.activation(self.dense(cls)))



class BertForPreTraining(nn.Module):

    def __init__(self,
                 vocab_size: int,
                 hidden_size: int,
                 num_hidden_layers: int,
                 num_attention_heads: int,
                 intermediate_size: int,
                 hidden_act: Callable,
                 hidden_dropout_prob: float,
                 attention_dropout_prob: float,
                 max_seq_len: int,
                 type_vocab_size: int):
        super().__init__()
        self.bert_model = BertModel(vocab_size,
                                    hidden_size,
                                    num_hidden_layers,
                                    num_attention_heads,
                                    intermediate_size,
                                    hidden_act,
                                    hidden_dropout_prob,
                                    attention_dropout_prob,
                                    max_seq_len,
                                    type_vocab_size)
        self.bert_mlm_head = BertMLMHead(hidden_size, 
                                         vocab_size,
                                         self.bert_model.get_embedding_weights(),
                                         hidden_act)
        self.bert_nsp_head = BertNSPHead(hidden_size)

    def forward(self, 
                x: torch.Tensor,
                attention_mask: torch.Tensor,
                token_type_ids: torch.Tensor = None):
        x = self.bert_model(x, attention_mask, token_type_ids)
        mlm_logits = self.bert_mlm_head(x)
        nsp_logits = self.bert_nsp_head(x)
        return mlm_logits, nsp_logits



def build_bert_for_pre_training(config: dict[str, any]):

    hidden_act = nn.GELU(approximate='tanh') if config['hidden_act'] == 'gelu' else nn.ReLU()

    model = BertForPreTraining(vocab_size=config['vocab_size'],
                               hidden_size=config['hidden_size'],
                               num_hidden_layers=config['num_hidden_layers'],
                               num_attention_heads=config['num_attention_heads'],
                               intermediate_size=config['intermediate_size'],
                               hidden_act=hidden_act,
                               hidden_dropout_prob=config['hidden_dropout_prob'],
                               attention_dropout_prob=config['attention_dropout_prob'],
                               max_seq_len=config['max_seq_len'],
                               type_vocab_size=config['type_vocab_size'])
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return model
