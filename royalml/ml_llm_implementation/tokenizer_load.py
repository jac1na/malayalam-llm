import sentencepiece as spm

sp = spm.SentencePieceProcessor()
sp.load("ml.model")

text = "കേരളം മനോഹരമാണ്"
ids = sp.encode(text, out_type=int)
print(ids)
print(sp.decode(ids))
