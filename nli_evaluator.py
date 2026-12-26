"""Multilingual NLI inference; one model instance per evaluator."""
MODEL_ID = 'MoritzLaurer/mDeBERTa-v3-base-mnli-xnli'


class NLIEvaluator:
    def __init__(self, model_id=MODEL_ID, device='auto'):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(self.device).eval()
        self.model_id = model_id
        self.labels = {int(i): str(label).lower() for i,label in self.model.config.id2label.items()}
        if set(self.labels.values()) != {'entailment','neutral','contradiction'}:
            raise ValueError(f'Unexpected model labels: {self.labels}')

    def predict(self, premise, hypotheses, batch_size=8):
        results = []
        for start in range(0,len(hypotheses),batch_size):
            batch = hypotheses[start:start+batch_size]
            inputs = self.tokenizer([premise]*len(batch), batch, padding=True, truncation=False, return_tensors='pt')
            limit = self.model.config.max_position_embeddings
            if inputs['input_ids'].shape[1] > limit:
                raise ValueError(f'NLI input exceeds {limit} tokens; no silent truncation')
            inputs = {k:v.to(self.device) for k,v in inputs.items()}
            with self.torch.inference_mode():
                probs = self.model(**inputs).logits.softmax(dim=-1).cpu().tolist()
            for row in probs:
                i = max(range(len(row)), key=row.__getitem__)
                results.append({'label':self.labels[i], 'confidence':row[i], 'probabilities':{self.labels[j]:p for j,p in enumerate(row)}})
        return results
