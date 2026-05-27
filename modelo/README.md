# Pacote NER com BERT + Label Studio

Arquivos incluídos:

- `scripts/01_preparar_base_ner_labelstudio.py`
- `scripts/02_treinar_ner_bert.py`
- `scripts/03_inferir_ner.py`
- `requirements.txt`
- `label_studio_config_ner.xml`
- `docs/Documentacao_NER_BERT_Label_Studio.docx`

## Fluxo sugerido

1. Exporte o projeto do Label Studio em JSON.
2. Gere os splits:

```bash
python scripts/01_preparar_base_ner_labelstudio.py \
  --input /caminho/export_label_studio.json \
  --output-dir data_ner
```

3. Treine o modelo:

```bash
python scripts/02_treinar_ner_bert.py \
  --train-file data_ner/train.jsonl \
  --validation-file data_ner/validation.jsonl \
  --test-file data_ner/test.jsonl \
  --output-dir outputs/ner_bert
```

4. Faça inferência:

```bash
python scripts/03_inferir_ner.py \
  --model-dir outputs/ner_bert/best_model \
  --text "João Pedro trabalha em Vitória."
```