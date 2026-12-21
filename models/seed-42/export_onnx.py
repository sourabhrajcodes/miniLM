import torch
from transformers import AutoModel
torch.set_num_threads(4)
class Encoder(torch.nn.Module):
 def __init__(self):
  super().__init__()
  self.model=AutoModel.from_pretrained('backbone',local_files_only=True,attn_implementation='eager')
 def forward(self,input_ids,attention_mask):
  h=self.model(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
  m=attention_mask.unsqueeze(-1).float()
  return torch.nn.functional.normalize((h*m).sum(1)/m.sum(1).clamp(min=1e-9),dim=1)
if __name__=='__main__':
 import onnx
 model=Encoder().eval()
 x=torch.ones((2,12),dtype=torch.long)
 torch.onnx.export(model,(x,x),'MiniLM-FP32.onnx',opset_version=17,dynamo=False,input_names=['input_ids','attention_mask'],output_names=['embedding'],dynamic_axes={'input_ids':{0:'batch',1:'length'},'attention_mask':{0:'batch',1:'length'},'embedding':{0:'batch'}})
 g=onnx.load('MiniLM-FP32.onnx');onnx.checker.check_model(g)
 print('Validated',len(g.graph.node),set(t.data_type for t in g.graph.initializer))
