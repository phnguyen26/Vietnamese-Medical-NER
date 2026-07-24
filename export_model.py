from transformers import AutoModel
import torch
import torch.nn as nn
import yaml


with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)
model_config = config['model']
NUM_CLASSES = model_config['num_classes']
DROPOUT = model_config['dropout']
DEVICE = model_config['device']
MAX_LEN = model_config['max_len']

ONNX_PATH = "ner_model.onnx"
backbone = AutoModel.from_pretrained('vinai/phobert-base')

class NER(nn.Module):
    def __init__(self, num_classes, p):
        super(NER, self).__init__()
        self.encoder = backbone
        dim = self.encoder.config.hidden_size
        self.fc = nn.Sequential(
            nn.Dropout(p),
            nn.Linear(dim, num_classes)
        )

    def forward(self, input_ids, attention_mask):
        o1 = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        o2 = self.fc(o1.last_hidden_state)
        return o2.permute(0, 2, 1)
    
model = NER(num_classes=NUM_CLASSES, p=DROPOUT).to(DEVICE)
model.load_state_dict(torch.load("ner_model.bin", map_location=DEVICE))
input_ids = torch.randint(0, 100, (1, MAX_LEN)).to(DEVICE)
attention_mask = torch.ones_like(input_ids).to(DEVICE)

dummy_input = (input_ids, attention_mask)

torch.onnx.export(
    model,                  
    dummy_input,            
    ONNX_PATH,              
    input_names=["input_ids", "attention_mask"], 
    output_names=['output'],
    dynamic_axes={
        "input_ids": {0: "batch_size", 1: "seq_len"},
        "attention_mask": {0: "batch_size", 1: "seq_len"},
    }
)
print(f"ONNX model exported to {ONNX_PATH}")
