from transformers import AutoTokenizer
import onnxruntime as ort
import numpy as np
import py_vncorenlp
from py_vncorenlp import VnCoreNLP
import yaml
from pathlib import Path

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)
model_config = config['model']
idx2label = config['idx2label']
label2idx = config['label2idx']
NUM_CLASSES = model_config['num_classes']
DROPOUT = model_config['dropout']
DEVICE = model_config['device']
MAX_LEN = model_config['max_len']

VNCORENLP_DIR = Path('./vncorenlp').resolve()
TOKENIZER_DIR = Path("./tokenizer").resolve()
ONNX_PATH = Path("ner_model.onnx").resolve()
# py_vncorenlp.download_model(save_dir=str(VNCORENLP_DIR))
segmenter = VnCoreNLP(annotators=['wseg'], save_dir=str(VNCORENLP_DIR))

tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))


session = ort.InferenceSession(ONNX_PATH)
def align_tokens(tokens, tags):
    current_word = []
    aligned_tokens = []
    aligned_tags = []
    current_tag = None
    for token, tag in zip(tokens, tags):
        if token.endswith("@@"):
            current_word.append(token)
            if current_tag is None:
                current_tag = tag
        else:
            if current_word:
                current_word.append(token)
                aligned_tokens.append(tokenizer.convert_tokens_to_string(current_word))
                aligned_tags.append(current_tag)
            else:
                aligned_tokens.append(token)
                aligned_tags.append(tag)
            current_word = []
            current_tag = None
    return aligned_tokens, aligned_tags

def inference(text):
    
    words = segmenter.word_segment(text)
    words = " ".join(words).split()
    # words = text.split()
    tokenized = tokenizer(words, is_split_into_words=True, return_tensors="np", padding="max_length", max_length=MAX_LEN)
    input_ids = tokenized.input_ids
    attention_mask = tokenized.attention_mask
    input_ids = input_ids
    attention_mask = attention_mask

    outputs = session.run(
        None,
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }
    )[0]
    preds = outputs.argmax(axis=1)[0]
    # print(preds.shape)
    tags = [idx2label[pred] for pred in preds]
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    tokens, tags = align_tokens(tokens, tags)
    current_tag = None
    current_words = []
    from collections import defaultdict
    output_tags = defaultdict(list)
    for i, (token, tag) in enumerate(zip(tokens, tags)):
        if token == '<pad>' or token == '<s>' or token == '</s>':
            continue
        if tag == 'O':
            current_tag = None
            continue
        suffix = tag.split('-')[-1]
        
        if current_tag is None:
            current_tag = suffix
            current_words = [token]
        elif current_tag == suffix:
           current_words.append(token)
        else:
            output_tags[current_tag].append(' '.join(current_words))
            current_tag = suffix
            current_words = [token]
    return output_tags

output = inference("Bệnh nhân nam 45 tuổi đến Bệnh viện Chợ Rẫy khám do đau gắt vùng thượng vị và buồn nôn sau khi ăn hải sản vào tối qua, hiện được chỉ định chụp CT ổ bụng và dùng Omeprazole 20mg")
for k, v in output.items():
    print(f"{k}: {v}")

# OCCUPATION: ['Bệnh_nhân']
# GENDER: ['nam']
# AGE: ['45 tuổi']
# 0: ['đến', 'do', 'và', 'sau khi ăn', ',', 'được', 'và']
# LOCATION: ['Bệnh_viện']
# ORGANIZATION: ['Chợ_Rẫy']
# DIAGNOSTICS: ['khám', 'chụp']
# DISEASESYMTOM: ['đau gắt', 'buồn_nôn']
# ORGAN: ['vùng thượng_vị', 'ổ_bụng']
# FOODDRINK: ['hải_sản']
# DATETIME: ['vào tối_qua', 'hiện']
# PREVENTIVEMED: ['chỉ_định']
# MEDDEVICETECHNIQUE: ['CT']
# TREATMENT: ['dùng']
