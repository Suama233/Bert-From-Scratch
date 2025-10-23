from pathlib import Path



def get_bert_config():
    return {
        'vocab_size': 30522,
        'hidden_size': 512,
        'num_hidden_layers': 6,
        'num_attention_heads': 8,
        'intermediate_size': 2048,
        'hidden_act': 'gelu',
        'hidden_dropout_prob': 0.1,
        'attention_dropout_prob': 0.1,
        'max_seq_len': 256,
        'type_vocab_size': 2,
        'initializer_range': 0.02,
    }



def get_data_config():
    special_tokens_dict = {"CLS": '[CLS]',
                           "EOS": '[SEP]',
                           "PAD": '[PAD]',
                           "UNK": '[UNK]',
                           "MASK": '[MASK]',
                           "SEP": '[SEP]'}
    return {'folder_path': 'here is your path/resources/wikitext-2_pickle',
            'special_tokens_dict': special_tokens_dict,
            'max_seq_len': 256,
            'masked_lm_prob': 0.15,
            'max_predictions_per_seq': 20,
            'batch_size': 16}



def get_train_config():

    return {'num_epochs': 20,
            'lr': 10**-4,
            'max_seq_len': 256,
            'weight_folder': 'here is your path/model_weights',
            'preload': 'latest',
            'weight_basename': 'bert_epoch_',
            'vocab_file': 'here is your path/resources/vocab.txt'}

def get_weights_file_path(config, epoch: str):
    weight_folder = f"{config['weight_folder']}"
    weight_name = f"{config['weight_basename']}{epoch}.pt"
    return str(Path('.') / weight_folder / weight_name)

def latest_weights_file_path(config):
    weight_folder = f"{config['weight_folder']}"
    weight_name = f"{config['weight_basename']}*"
    weights_files = list(Path(weight_folder).glob(weight_name))
    if len(weights_files) == 0:
        return None
    weights_files.sort()
    return str(weights_files[-1])