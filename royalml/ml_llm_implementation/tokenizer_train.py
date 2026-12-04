import sentencepiece as spm

def train_tokenizer():
    spm.SentencePieceTrainer.train(
        input='dataset.txt',
        model_prefix='ml',
        vocab_size=300,
        model_type='bpe',
        character_coverage=0.9995
    )

if __name__ == "__main__":
    train_tokenizer()
