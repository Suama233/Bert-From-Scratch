import torch

from torch.utils.data import Dataset, DataLoader

from tokenizer import BertTokenizer

from model import BertForPreTraining

from pathlib import Path

import random

import pickle


class BertPreTrainDataSet(Dataset):

    def __init__(self, pair_sentences: list[tuple[str]], tokenizer: BertTokenizer, max_seq_len: int, special_tokens_dict: dict[str, str], masked_lm_prob: float, max_predictions_per_seq: int):
        self.pair_sentences = pair_sentences
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.special_tokens_dict = special_tokens_dict
        self.masked_lm_prob = masked_lm_prob
        self.max_predictions_per_seq = max_predictions_per_seq

    def __len__(self):
        return len(self.pair_sentences)

    def __getitem__(self, idx):

        sentence_a, sentence_b, nsp_label = self._get_nsp_pair(idx)
        integrated_sentence = self._integrate_nsp_pair((sentence_a, sentence_b))
        integrated_sentence_tokenized = self._get_tokenized_input_text(integrated_sentence)
        tokens, masked_positions, masked_labels = self._get_masked_tokens(integrated_sentence_tokenized, self.masked_lm_prob, self.max_predictions_per_seq)
        token_type_ids = self._get_token_type_ids(tokens)

        return {'tokens': tokens,
                'masked_positions': masked_positions,
                'masked_labels': masked_labels,
                'next_sentence_label': nsp_label,
                'token_type_ids': token_type_ids}

    def _sentence_punctuation(self, sentence: str) -> str:
        if len(sentence) > self.max_seq_len:
            return sentence[0:self.max_seq_len]
        return sentence

    def _get_nsp_pair(self, idx) -> tuple[str, str, int]:
        sentence_a = self.pair_sentences[idx][0]
        if (self.pair_sentences[idx][1] == "") :
            sentence_b = self.pair_sentences[random.randint(0, len(self.pair_sentences) - 1)][1]
            nsp_label = 1     
        elif random.random() > 0.5:
            sentence_b = self.pair_sentences[idx][1]
            nsp_label = 0 # is next
        else:
            sentence_b = self.pair_sentences[random.randint(0, len(self.pair_sentences) - 1)][1]
            nsp_label = 1 # not next
        return self._sentence_punctuation(sentence_a), self._sentence_punctuation(sentence_b), nsp_label

    def _integrate_nsp_pair(self, pair: tuple[str, str]) -> str:

        def _add_special_tokens(pair: tuple[str, str]) -> str:
            return (self.special_tokens_dict['CLS'] + " " +
                    pair[0] + " " + 
                    self.special_tokens_dict['SEP'] + " " +
                    pair[1] + " " + 
                    self.special_tokens_dict['SEP'])

        return self._sentence_punctuation(_add_special_tokens(pair))

    def _get_tokenized_input_text(self, input_sentence: str) -> list[str]:
        return self._sentence_punctuation(self.tokenizer.tokenize(input_sentence))

    def _get_masked_tokens(self, 
                           input_tokens: list[str], 
                           masked_lm_prob: float, 
                           max_predictions_per_seq: int) -> tuple[list[str], list[int], list[str]]:
        maskable_indice = [i for i, token in enumerate(input_tokens)
                           if token not in ('[CLS]', '[SEP]')]
        random.shuffle(maskable_indice)

        masked_tokens = list(input_tokens) # make a copy?
        num_to_predict = min(max_predictions_per_seq, max(1, int(round(len(input_tokens) * masked_lm_prob))))

        masked_info: list[tuple[int, str]] = []

        inv_vocab = self.tokenizer.get_inv_vocab()

        for index in maskable_indice[: num_to_predict]:
            masked_token = None
            option_prob = random.random()
            if option_prob < 0.8:
                masked_token = self.special_tokens_dict['MASK']
            elif option_prob < 0.9:
                masked_token = input_tokens[index]
            else:
                masked_token = inv_vocab[random.randint(0, len(inv_vocab) - 1)]

            masked_tokens[index] = masked_token
            masked_info.append((index, input_tokens[index]))

        masked_info.sort(key=lambda x: x[0])
        masked_positions = [x[0] for x in masked_info]
        masked_labels = [x[1] for x in masked_info]

        return masked_tokens, masked_positions, masked_labels

    def _get_token_type_ids(self, tokens: list[str]) -> list[int]:
        cnt = 0
        token_type = []
        for token in tokens:
            token_type.append(cnt)
            if token == '[SEP]':
                cnt += 1
        return token_type



class BertDataCollator():
    
    def __init__(self, tokenizer: BertTokenizer, max_seq_len: int, special_tokens_dict: dict[str, str]):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.special_tokens_dict = special_tokens_dict

    def __call__(self, batch: list[dict[str, any]]) -> dict[str, torch.Tensor]:
        tokens_ids_batch = []
        attention_mask_batch = []
        masked_label_batch = []
        next_sentence_label_batch = []
        token_type_ids_batch = []

        for sample in batch:
            tokens = sample['tokens']
            token_type_ids = sample['token_type_ids']
            masked_positions = sample['masked_positions']
            masked_labels = sample['masked_labels']
            next_sentence_label = sample['next_sentence_label']

            token_ids_list_total, attention_mask = self._get_token_ids_and_attention_mask_list(tokens)
            padded_token_type_ids = self._get_padded_token_type_ids(token_type_ids)
            sample_masked_label_list = self._get_masked_label_list(masked_positions, masked_labels)

            tokens_ids_batch.append(token_ids_list_total)
            attention_mask_batch.append(attention_mask)
            token_type_ids_batch.append(padded_token_type_ids)
            masked_label_batch.append(sample_masked_label_list)
            next_sentence_label_batch.append(next_sentence_label)

        return {'token_ids_tensor': torch.tensor(tokens_ids_batch, dtype=torch.long),
                'token_type_ids_tensor': torch.tensor(token_type_ids_batch, dtype=torch.long),
                'attention_mask_tensor': torch.tensor(attention_mask_batch, dtype=torch.long),
                'masked_label_tensor': torch.tensor(masked_label_batch, dtype=torch.long),
                'next_sentence_label_tensor': torch.tensor(next_sentence_label_batch, dtype=torch.long)}

    
    def _get_token_ids_and_attention_mask_list(self, tokens: list[str]) -> tuple[list[int], list[int]]:
            
        token_ids_list = self.tokenizer.convert_tokens_to_ids(tokens)
        pad_len = self.max_seq_len - len(tokens)
        padding_list = [self.special_tokens_dict['PAD']] * pad_len
        padding_ids_list = self.tokenizer.convert_tokens_to_ids(padding_list)
        attention_mask = [1] * len(token_ids_list) + [0] * len(padding_ids_list)
        token_ids_list_total = token_ids_list + padding_ids_list

        return token_ids_list_total, attention_mask

    def _get_padded_token_type_ids(self, token_type_ids: list[int]) -> list[int]:

        pad_len = self.max_seq_len - len(token_type_ids)
        return token_type_ids + [0] * pad_len
            
    def _get_masked_label_list(self, masked_positions: list[int], masked_labels: list[str]) -> list[int]:

        sample_masked_label_list = [-100] * self.max_seq_len
        for pos, label_token in zip(masked_positions, masked_labels):
            if pos < self.max_seq_len:
                sample_masked_label_list[pos] = self.tokenizer.convert_token_to_index(label_token)
        return sample_masked_label_list


            
class DataProcessor:

    def __init__(self, tokenizer: BertTokenizer, config: dict):
        self.folder_path = config['folder_path']
        self.max_seq_len = config['max_seq_len']
        self.tokenizer = tokenizer
        self.batch_size = config['batch_size']
        self.special_tokens_dict = config["special_tokens_dict"]
        self.masked_lm_prob = config['masked_lm_prob']
        self.max_predictions_per_seq = config['max_predictions_per_seq']       
        self.train_docs: list[list[str]] = self.get_docs_from_pickle(self.folder_path, 'train')
        self.valid_docs: list[list[str]] = self.get_docs_from_pickle(self.folder_path, 'valid')
        self.test_docs: list[list[str]] = self.get_docs_from_pickle(self.folder_path, 'test')

    def get_docs_from_pickle(self, folder_path: str, type: str) -> list[list[str]] :

        if type == 'train':
            file_path = folder_path + '/train.pkl'
        elif type == 'valid':
            file_path = folder_path + '/validation.pkl'
        elif type == 'test':
            file_path = folder_path + '/test.pkl'
        else :
            raise ValueError("type must be 'train', 'valid' or 'test'")
        file_path = Path(file_path)

        with open(file_path, "rb") as f:
            docs = pickle.load(f)
        return docs

    def _get_training_examples(self, docs: list[list[str]]) -> list[tuple[str]]:
        total_pair_sentences = []
        for sentences in docs:
            for idx in range(len(sentences)):
                if idx + 1 < len(sentences):
                    total_pair_sentences.append((sentences[idx], sentences[idx + 1]))
                else:
                    total_pair_sentences.append((sentences[idx], ""))
        return total_pair_sentences
    
    def get_test_examples(self) -> list[tuple[str, str]]:
        raw_docs = self.get_docs_from_pickle(self.folder_path, "test")
        return self._get_training_examples(raw_docs)

    def get_bert_dataset(self, type: str) -> Dataset:
        if type == 'train':
            docs = self.train_docs
        elif type == 'valid':
            docs = self.valid_docs
        elif type == 'test':
            docs = self.test_docs
        else :
            raise ValueError("type must be 'train', 'valid' or 'test'")

        pair_sentences = self._get_training_examples(docs)

        return BertPreTrainDataSet(pair_sentences, 
                                   self.tokenizer, 
                                   self.max_seq_len, 
                                   self.special_tokens_dict,
                                   self.masked_lm_prob,
                                   self.max_predictions_per_seq)

    def get_bert_collator(self) -> BertDataCollator:

        return BertDataCollator(self.tokenizer, self.max_seq_len, self.special_tokens_dict)

    def get_bert_dataloader(self, type: str):

        dataset = self.get_bert_dataset(type)
        collator = self.get_bert_collator()

        if str == 'test':
            return DataLoader(dataset=dataset, batch_size=1, collate_fn=collator)

        return DataLoader(dataset=dataset, batch_size=self.batch_size, collate_fn=collator)
    


class InputDataProcessor:

    def __init__(self, tokenizer: BertTokenizer, data_config, model: BertForPreTraining, is_test: bool):
        self.tokenizer = tokenizer
        self.max_seq_len = data_config['max_seq_len']
        self.special_tokens_dict = data_config['special_tokens_dict']
        self.masked_lm_prob = data_config['masked_lm_prob']
        self.max_predictions_per_seq = data_config['max_predictions_per_seq']
        self.is_test = is_test
        self.model = model
    
    def random_sample_batch_generate(self, docs: list[tuple[str, str]], n_examples: int) -> list[dict[str, any]]:

        batch = []

        docs_len = len(docs)

        for _ in range(n_examples):
            random_num = random.randint(0, docs_len - 1)
            sentence_a, sentence_b, nsp_label = self._get_nsp_pair(docs, random_num)

            batch.append(self._process_single_sentence_pair(sentence_a, sentence_b, nsp_label, is_test=True)) 

        return batch
    
    def predict_sample(self, batch: list[dict[str, any]]) -> None:

        tensor_batch: list[dict[str, any]] = self._list_to_tensor_batch(batch)

        
        input_tensor = self._get_input_tensor(tensor_batch)


        mlm_logits, nsp_logits = self._tensor_predict(input_tensor, self.model)


        answer_batch = self._translate_logits(mlm_logits, nsp_logits, batch)


        self._print_prediction_batch(batch, answer_batch)

    def process_input_sentence_pair(self, sentence_a: str, sentence_b: str) -> list[dict[str, any]]:
        return [self._process_single_sentence_pair(sentence_a, sentence_b, nsp_label=1, is_test=False)]

    def _process_single_sentence_pair(self, sentence_a: str, sentence_b: str, nsp_label: int, is_test:bool) -> dict[str, any]:

        integrated_sentence = self._integrate_nsp_pair((sentence_a, sentence_b))
        integrated_sentence_tokenized = self._get_tokenized_input_text(integrated_sentence)
        
        if not is_test and not self._check_has_mask(integrated_sentence_tokenized):
            raise ValueError("Inputs should involve `[MASK]`")

        token_type_ids = self._get_token_type_ids(integrated_sentence_tokenized)    
        masked_tokens, masked_positions, masked_labels = self._get_masked_tokens(integrated_sentence_tokenized, self.masked_lm_prob, self.max_predictions_per_seq)
        masked_sentence_a, masked_sentence_b = self._get_masked_sentences(masked_tokens)

  
        token_ids_list_total, attention_mask = self._get_token_ids_and_attention_mask_list(masked_tokens)
        padded_token_type_ids = self._get_padded_token_type_ids(token_type_ids)
        sample_masked_label_list = self._get_masked_label_list(masked_positions, masked_labels)


        return {'raw_sentence_a': sentence_a,
                'raw_sentence_b': sentence_b,
                'masked_sentence_a': masked_sentence_a,
                'masked_sentence_b': masked_sentence_b,
                'token_ids': token_ids_list_total,
                'token_type_ids': padded_token_type_ids,
                'attention_mask': attention_mask,
                'masked_label': sample_masked_label_list,
                'next_sentence_label': nsp_label}


    def _get_nsp_pair(self, docs: list[tuple[str, str]], idx: int) -> tuple[str, str, int]:
        sentence_a = docs[idx][0]
        if (docs[idx][1] == "") :
            sentence_b = docs[random.randint(0, len(docs) - 1)][1]
            nsp_label = 1     
        elif random.random() > 0.5:
            sentence_b = docs[idx][1]
            nsp_label = 0 # is next
        else:
            sentence_b = docs[random.randint(0, len(docs) - 1)][1]
            nsp_label = 1 # not next
        return self._sentence_punctuation(sentence_a), self._sentence_punctuation(sentence_b), nsp_label
    
    def _sentence_punctuation(self, sentence: str) -> str:
        if len(sentence) > self.max_seq_len:
            return sentence[0:self.max_seq_len]
        return sentence

    def _integrate_nsp_pair(self, pair: tuple[str, str]) -> str:

        def _add_special_tokens(pair: tuple[str, str]) -> str:
            return (self.special_tokens_dict['CLS'] + " " +
                    pair[0] + " " + 
                    self.special_tokens_dict['SEP'] + " " +
                    pair[1] + " " + 
                    self.special_tokens_dict['SEP'])

        return self._sentence_punctuation(_add_special_tokens(pair))

    def _get_tokenized_input_text(self, input_sentence: str) -> list[str]:
        return self._sentence_punctuation(self.tokenizer.tokenize(input_sentence))

    def _check_has_mask(self, sentence_tokens: list[str]) -> bool:
        return ( '[MASK]' in sentence_tokens)

    def _get_masked_tokens(self, 
                           input_tokens: list[str], 
                           masked_lm_prob: float, 
                           max_predictions_per_seq: int) -> tuple[list[str], list[int], list[str]]:
        maskable_indice = [i for i, token in enumerate(input_tokens)
                           if token not in ('[CLS]', '[SEP]')]
        random.shuffle(maskable_indice)

        masked_tokens = list(input_tokens) 
        num_to_predict = min(max_predictions_per_seq, max(1, int(round(len(input_tokens) * masked_lm_prob))))

        masked_info: list[tuple[int, str]] = []

        inv_vocab = self.tokenizer.get_inv_vocab()

        for index in maskable_indice[: num_to_predict]:
            masked_token = None
            option_prob = random.random()
            if option_prob < 0.8:
                masked_token = self.special_tokens_dict['MASK']
            elif option_prob < 0.9:
                masked_token = input_tokens[index]
            else:
                masked_token = inv_vocab[random.randint(0, len(inv_vocab) - 1)]

            masked_tokens[index] = masked_token
            masked_info.append((index, input_tokens[index]))

        masked_info.sort(key=lambda x: x[0])
        masked_positions = [x[0] for x in masked_info]
        masked_labels = [x[1] for x in masked_info]

        return masked_tokens, masked_positions, masked_labels

    def _get_token_type_ids(self, tokens: list[str]) -> list[int]:
        cnt = 0
        token_type = []
        for token in tokens:
            token_type.append(cnt)
            if token == '[SEP]':
                cnt += 1
        return token_type
    
    def _get_masked_sentences(self, token_ids_list_total: list[str]) -> tuple[str, str]:
            list_a = ""
            list_b = ""
            
            sep_a_start_index = -1
            sep_b_start_index = -1

            for index in range(len(token_ids_list_total) - 2):
                if (token_ids_list_total[index] == '[' and 
                    token_ids_list_total[index + 1] == 'sep' and 
                    token_ids_list_total[index + 2] == ']'):
                    
                    sep_a_start_index = index

                    for index_b in range(sep_a_start_index + 3, len(token_ids_list_total) - 2):
                        if (token_ids_list_total[index_b] == '[' and 
                            token_ids_list_total[index_b + 1] == 'sep' and 
                            token_ids_list_total[index_b + 2] == ']'):
                            
                            sep_b_start_index = index_b
                            break 
                    
                    break 
            if sep_a_start_index == -1 or sep_b_start_index == -1:
                return list_a, list_b
            list_a = " ".join(token_ids_list_total[3 : sep_a_start_index])
            list_b = " ".join(token_ids_list_total[sep_a_start_index + 3 : sep_b_start_index])

            return list_a, list_b
    
    


    def _get_token_ids_and_attention_mask_list(self, tokens: list[str]) -> tuple[list[int], list[int]]:
            
        token_ids_list = self.tokenizer.convert_tokens_to_ids(tokens)
        pad_len = self.max_seq_len - len(tokens)
        padding_list = [self.special_tokens_dict['PAD']] * pad_len
        padding_ids_list = self.tokenizer.convert_tokens_to_ids(padding_list)
        attention_mask = [1] * len(token_ids_list) + [0] * len(padding_ids_list)
        token_ids_list_total = token_ids_list + padding_ids_list

        return token_ids_list_total, attention_mask

    def _get_padded_token_type_ids(self, token_type_ids: list[int]) -> list[int]:

        pad_len = self.max_seq_len - len(token_type_ids)
        return token_type_ids + [0] * pad_len
            
    def _get_masked_label_list(self, masked_positions: list[int], masked_labels: list[str]) -> list[int]:

        sample_masked_label_list = [-100] * self.max_seq_len
        for pos, label_token in zip(masked_positions, masked_labels):
            if pos < self.max_seq_len:
                sample_masked_label_list[pos] = self.tokenizer.convert_token_to_index(label_token)
        return sample_masked_label_list
    
    def _list_to_tensor_batch(self, batch: list[dict[str, any]]) -> list[dict[str, torch.Tensor]]:
        tensor_batch = [{'token_ids_tensor': torch.tensor(sample['token_ids'], dtype=torch.long),
                         'token_type_ids_tensor': torch.tensor(sample['token_type_ids'], dtype=torch.long),
                         'attention_mask_tensor': torch.tensor(sample['attention_mask'], dtype=torch.long)}
                         for sample in batch]
        return tensor_batch

    def _get_input_tensor(self, tensor_batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        keys = tensor_batch[0].keys()
        batch_out = {}
        for key in keys:
            tensors = [item[key] for item in tensor_batch]
            batch_out[key] = torch.stack(tensors, dim=0)
        return batch_out

    def _move_to_device(self, input_tensor: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
        return {k: v.to(device) for k, v in input_tensor.items()}

    def _tensor_predict(self, input_tensor: dict[str, torch.Tensor], model: BertForPreTraining) -> tuple[torch.Tensor, torch.Tensor]:

        device = next(model.parameters()).device
        input_tensor = self._move_to_device(input_tensor, device)

        model.eval()
        with torch.no_grad():
            mlm_logits, nsp_logits = model(input_tensor['token_ids_tensor'], input_tensor['attention_mask_tensor'], input_tensor['token_type_ids_tensor'])
        return mlm_logits, nsp_logits
    
    def _translate_logits(self, mlm_logits: torch.Tensor, nsp_logits: torch.Tensor, input_batch: list[dict[str, any]]) -> list[dict[str, any]]:
        nsp_probs = torch.softmax(nsp_logits, dim=-1)
        nsp_pred = torch.argmax(nsp_probs, dim=-1)
        pred_label = ["IsNext" if nsp_pred[i] == 0 else "NotNext"  for i in range(len(nsp_pred))]

        mlm_pred_ids = torch.argmax(mlm_logits, dim=-1)
        results = []
        for i in range(mlm_pred_ids.size(0)):
            original_tokens = self.tokenizer.convert_ids_to_tokens(input_batch[i]['token_ids'])
            masked_positions = [pos for pos, label_id in enumerate(input_batch[i]['masked_label']) if label_id != -100]
            predicted_tokens = list(original_tokens)
            for pos in masked_positions:
                pred_id = mlm_pred_ids[i][pos].item()
                predicted_tokens[pos] = self.tokenizer.convert_ids_to_tokens([pred_id])[0]
            pred_sen_a, pred_sen_b = self._get_masked_sentences(predicted_tokens)

            results.append({
                "pred_nsp_label": pred_label[i],
                "pred_mlm_sentence_a": pred_sen_a,
                "pred_mlm_sentence_b": pred_sen_b
            })
            

        return results

    def _print_prediction_batch(self, batch: list[dict[str, any]], result_batch: list[dict[str, any]]) -> None:
        for item_in, item_out in zip(batch, result_batch):
            print(f"""
=========
raw sentence :
    sentence a : {item_in['raw_sentence_a']}
    sentence b : {item_in['raw_sentence_b']}
masked sentence :
    sentence_a : {item_in['masked_sentence_a']}
    sentence_b : {item_in['masked_sentence_b']}
mask prediction :
    sentence a : {item_out['pred_mlm_sentence_a']}
    sentence b : {item_out['pred_mlm_sentence_b']}
sentences relationship : {item_out['pred_nsp_label']}
predicted sentences relationship : {'IsNext' if item_in['next_sentence_label'] == 0 else 'NotNext'}
=========
                  """)
