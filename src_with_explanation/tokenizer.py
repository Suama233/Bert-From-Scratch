from pathlib import Path
import unicodedata
import string


class WordLevelTokenizer:
    """Runs basic tokenization (punctuation splitting, lower casing, etc.)."""

    def __init__(self, do_lower_case: bool=True):
        """Constructs a BasicTokenizer.
        
        Args:
            do_lower_case: Whether to lower case the input.
        """
        self.do_lower_case = do_lower_case

    @staticmethod
    def _is_control(char: str) -> bool:
        """Checks whether `chars` is a control character."""
        if char in {"\t", "\n", "\r"}:
            return False
        return unicodedata.category(char) in ("Cc", "Cf")

    @staticmethod
    def _is_chinese_char(cp : int) -> bool:
        """Checks whether CP is the codepoint of a CJK character."""
        if ((cp >= 0x4E00 and cp <= 0x9FFF) or  
            (cp >= 0x3400 and cp <= 0x4DBF) or  
            (cp >= 0x20000 and cp <= 0x2A6DF) or  
            (cp >= 0x2A700 and cp <= 0x2B73F) or  
            (cp >= 0x2B740 and cp <= 0x2B81F) or  
            (cp >= 0x2B820 and cp <= 0x2CEAF) or
            (cp >= 0xF900 and cp <= 0xFAFF) or  
            (cp >= 0x2F800 and cp <= 0x2FA1F)):  
            return True
        return False 

    @staticmethod
    def _is_whitespace(char: str) -> bool:
        """Checks whether `chars` is a whitespace character."""
        return char.isspace()

    @staticmethod
    def _is_punctuation(char: str) -> bool:
        """Checks whether `chars` is a punctuation character."""
        if char in string.punctuation:
            return True
        return unicodedata.category(char).startswith("P")

    @staticmethod
    def _run_strip_accents(text: str) -> str:
        """Strips accents from a piece of text.E.g. naïve --> naive."""
        text = unicodedata.normalize("NFD", text)
        return "".join(char for char in text if unicodedata.category(char) != "Mn")

    @staticmethod
    def _run_split_on_punc(text: str) -> list[str]:
        """Splits text by punctuation while keeping punctuation as separate tokens."""
        tokens, current = [], []
        for char in text:
            if WordLevelTokenizer._is_punctuation(char):
                if current != []:
                    tokens.append("".join(current))
                    current = []
                tokens.append(char)
            else:
                current.append(char)
        if current:
            tokens.append("".join(current))
        return tokens  
    
    @staticmethod
    def _tokenize_chinese_chars(text: str) -> str:
        """Adds whitespace around any CJK character."""
        return "".join(f" {char} " 
                       if WordLevelTokenizer._is_chinese_char(ord(char)) else char
                       for char in text) 

    @staticmethod
    def _clean_text(text: str) -> str:
        """Performs invalid character removal and whitespace cleanup on text."""
        output = []
        for char in text:
            cp = ord(char)
            if cp == 0 or cp == 0xfffd or WordLevelTokenizer._is_control(char):
                continue
            if WordLevelTokenizer._is_whitespace(char): 
                output.append(" ")
            else:
                output.append(char)
        return "".join(output)

    @staticmethod
    def _whitespace_tokenize(text: str) -> list:
        """Runs basic whitespace cleaning and splitting on a piece of text."""
        text = text.strip()
        if not text:
            return []
        tokens = text.split()
        return tokens

    def tokenize(self, text):
        """Tokenizes a piece of text"""
        text = self._clean_text(text)
        text = self._tokenize_chinese_chars(text)
        
        
        orig_tokens = WordLevelTokenizer._whitespace_tokenize(text)
        split_tokens = []
        for token in orig_tokens:
            if self.do_lower_case:
                token = token.lower()
                token = WordLevelTokenizer._run_strip_accents(token)
            split_tokens.extend(WordLevelTokenizer._run_split_on_punc(token))
        
        output_tokens = WordLevelTokenizer._whitespace_tokenize(" ".join(split_tokens))
        return output_tokens


        
class WordPieceTokenizer:
    """Runs WordPiece tokenization."""

    def __init__(self, vocab: dict[str, int], unk_token: str="[UNK]", max_input_chars_per_word: int=200):
        self.vocab = vocab
        self.unk_token = unk_token
        self.max_input_chars_per_word = max_input_chars_per_word
    
    @staticmethod
    def _whitespace_tokenize(text: str) -> list:
        """Runs basic whitespace cleaning and splitting on a piece of text."""
        text = text.strip()
        if not text:
            return []
        tokens = text.split()
        return tokens
    
    def tokenize(self, text: str) -> list[str]:
        """Tokenizes a piece of text into its word pieces."""
        output_tokens = []
        for token in WordPieceTokenizer._whitespace_tokenize(text):
            chars = list(token)

            if len(chars) > self.max_input_chars_per_word:
                output_tokens.append(self.unk_token)
                continue

            is_bad = False
            start = 0
            sub_tokens = []
            while start < len(chars):
                end = len(chars)
                cur_substr = None
                while start < end:
                    substr = "".join(chars[start:end])
                    if start > 0:
                        substr = "##" + substr
                    if substr in self.vocab:
                        cur_substr = substr
                        break
                    end -= 1
                if cur_substr is None:
                    is_bad = True
                    break
                sub_tokens.append(cur_substr)
                start = end

            if is_bad:
                output_tokens.append(self.unk_token)
            else:
                output_tokens.extend(sub_tokens)
        return output_tokens


        
class BertTokenizer:
    """Runs end-to-end tokenization."""
    def __init__(self, vocab_file: str, do_lower_case: bool=True):
        self.vocab = BertTokenizer.load_vocab(vocab_file)
        self.inv_vocab = {k: v for v, k in self.vocab.items()}
        self.word_level_tokenizer = WordLevelTokenizer(do_lower_case)
        self.word_piece_tokenizer = WordPieceTokenizer(vocab=self.vocab)
    
    def tokenize(self, text: str) -> list[str]:
        return [sub_token 
                for token in self.word_level_tokenizer.tokenize(text)
                for sub_token in self.word_piece_tokenizer.tokenize(token)]
    
    def get_vocab(self) -> dict[str, int]:
        return self.vocab
    def get_inv_vocab(self) -> dict[int, str]:
        return self.inv_vocab
        
    def convert_tokens_to_ids(self, items: list[str]) -> list[int]:
        """Converts a sequence of [tokens[ids]] using the vocab"""
        return [self.vocab[item] for item in items]

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        """Converts a sequences of [ids[tokens]] using the inverse vocab"""
        return [self.inv_vocab[id] for id in ids] 
    
    def convert_token_to_index(self, token: str) -> int:
        return self.vocab[token]

    def convert_index_to_token(self, index: int) -> str:
        return self.inv_vocab[index]

    @staticmethod
    def load_vocab(vocab_file: str) -> dict[str, int]:
        """Loads a vocabulary file into a dictionary"""
        vocab = dict()
        with Path(vocab_file,).open(mode='r', encoding='utf-8') as reader:
            vocab = {token.strip(): index for index, token in enumerate(reader) if token.strip()}
        return vocab
                

                