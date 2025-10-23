from config import get_train_config, get_data_config, get_bert_config, latest_weights_file_path, get_weights_file_path
from model import build_bert_for_pre_training
from tokenizer import BertTokenizer
from data import DataProcessor, InputDataProcessor

import torch
import torch.nn as nn

from tqdm import tqdm

from pathlib import Path



class Trainer:
    @staticmethod
    def run_validation(model, val_dataloader, mlm_loss_fn, nsp_loss_fn, device, vocab_size):
        model.eval()
        total_mlm_loss = 0
        total_nsp_loss = 0
        total_loss = 0

        val_iterator = tqdm(val_dataloader, desc='Validating')
        with torch.no_grad():
            for batch in val_iterator:
                token_ids = batch['token_ids_tensor'].to(device)
                token_type_ids = batch['token_type_ids_tensor'].to(device)
                attention_mask = batch['attention_mask_tensor'].to(device)
                masked_label = batch['masked_label_tensor'].to(device)
                next_sentence_label = batch['next_sentence_label_tensor'].to(device)

                mlm_logits, nsp_logits = model(token_ids, attention_mask, token_type_ids)

                mlm_loss = mlm_loss_fn(mlm_logits.view(-1, vocab_size), 
                                    masked_label.view(-1))
                nsp_loss = nsp_loss_fn(nsp_logits.view(-1, 2), 
                                    next_sentence_label.view(-1))
                loss = mlm_loss + nsp_loss
                
                total_mlm_loss += mlm_loss.item()
                total_nsp_loss += nsp_loss.item()
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_dataloader)
        avg_mlm_loss = total_mlm_loss / len(val_dataloader)
        avg_nsp_loss = total_nsp_loss / len(val_dataloader)
        
        print(f"Validation Loss: {avg_loss:6.3f} | MLM: {avg_mlm_loss:6.3f} | NSP: {avg_nsp_loss:6.3f}")
        return avg_loss, avg_mlm_loss, avg_nsp_loss

    @staticmethod
    def run_test(test_docs, test_processor: InputDataProcessor):
        examples = test_processor.random_sample_batch_generate(test_docs, 3)
        test_processor.predict_sample(examples)

    @staticmethod
    def train_model(training_config, data_config, model_config):

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")

        Path(f"{training_config['weight_folder']}")
        
        tokenizer = BertTokenizer(training_config['vocab_file'])

        vocab_size = len(tokenizer.get_vocab())

        data_processor = DataProcessor(tokenizer, data_config)
        train_dataloader = data_processor.get_bert_dataloader('train')
        val_dataloader = data_processor.get_bert_dataloader('valid')
        test_docs = data_processor.get_test_examples()

        model = build_bert_for_pre_training(model_config).to(device)

        test_processor = InputDataProcessor(tokenizer, data_config, model, is_test=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=training_config['lr'], eps=1e-8)

        initial_epoch = 0
        global_step = 0
        preload = training_config['preload']
        weight_filename = latest_weights_file_path(training_config) if preload == 'latest' else get_weights_file_path(training_config, preload) if preload else None

        if weight_filename:
            print(f'Preloading weights {weight_filename}')
            state = torch.load(weight_filename)
            model.load_state_dict(state['model_state_dict'])
            initial_epoch = state['epoch'] + 1
            optimizer.load_state_dict(state['optimizer_state_dict'])
            global_step = state['global_step']
        else:
            print('No model to preload, starting from scratch')

        mlm_loss_fn = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1).to(device)
        nsp_loss_fn = nn.CrossEntropyLoss().to(device)

        print("test1")
        Trainer.run_test(test_docs, test_processor)
        print("end test1")

        for epoch in range(initial_epoch, training_config['num_epochs']):
            torch.cuda.empty_cache()
            model.train()
            batch_iterator = tqdm(train_dataloader, desc=f"Processing Epoch {epoch:02d}")

            total_epoch_loss = 0
            total_epoch_mlm_loss = 0
            total_epoch_nsp_loss = 0

            for batch in batch_iterator:
                token_ids = batch['token_ids_tensor'].to(device)
                token_type_ids = batch['token_type_ids_tensor'].to(device)
                attention_mask = batch['attention_mask_tensor'].to(device)
                masked_label = batch['masked_label_tensor'].to(device)
                next_sentence_label = batch['next_sentence_label_tensor'].to(device)

                mlm_logits, nsp_logits = model(token_ids, attention_mask, token_type_ids)
                mlm_loss = mlm_loss_fn(mlm_logits.view(-1, vocab_size), masked_label.view(-1))
                nsp_loss = nsp_loss_fn(nsp_logits.view(-1, 2), next_sentence_label.view(-1))

                loss = mlm_loss + nsp_loss
                batch_iterator.set_postfix({'loss': f'{loss.item():6.3f}'})

                total_epoch_loss += loss.item()
                total_epoch_mlm_loss += mlm_loss.item()
                total_epoch_nsp_loss += nsp_loss.item()

                loss.backward()

                optimizer.step()
                optimizer.zero_grad(set_to_none=True) 

                global_step += 1 

            avg_train_loss = total_epoch_loss / len(train_dataloader)
            avg_train_mlm_loss = total_epoch_mlm_loss / len(train_dataloader)
            avg_train_nsp_loss = total_epoch_nsp_loss / len(train_dataloader)
            print(f"Epoch {epoch:02d} Average Train Loss: {avg_train_loss:6.3f} | MLM: {avg_train_mlm_loss:6.3f} | NSP: {avg_train_nsp_loss:6.3f}")

            avg_val_loss, avg_val_mlm_loss, avg_val_nsp_loss = Trainer.run_validation(model, val_dataloader, mlm_loss_fn, nsp_loss_fn, device, vocab_size)   

            loss_track_dict = {'avg_val_loss': avg_val_loss,
                               'avg_val_mlm_loss': avg_val_mlm_loss,
                               'avg_val_nsp_loss': avg_val_nsp_loss,
                               'avg_train_loss': avg_train_loss,
                               'avg_train_mlm_loss': avg_train_mlm_loss,
                               'avg_train_nsp_loss': avg_train_nsp_loss}

            weight_filename = get_weights_file_path(training_config, f"{epoch:02d}")
            torch.save({'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'global_step': global_step,
                        'loss_track_dict': loss_track_dict},
                        weight_filename) 
            
            Trainer.run_test(test_docs, test_processor)
            
    @staticmethod
    def run():
        data_config = get_data_config()
        training_config = get_train_config()
        model_config = get_bert_config()

        Trainer.train_model(training_config, data_config, model_config)

