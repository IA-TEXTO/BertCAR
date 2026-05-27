# Comparação de Modelos NER na Base de Validação

**Total de exemplos:** 226

## Métricas gerais

| Modelo | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| MEU_MODELO_FINE_TUNED | 0.8069 | 0.8140 | 0.8104 | 0.9812 |
| BERTIMBAU_NER_BASELINE | 0.2864 | 0.5828 | 0.3841 | 0.9193 |

## Métricas por classe - MEU_MODELO_FINE_TUNED

| Classe | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| PESSOA | 0.8166 | 0.8773 | 0.8459 | 269 |
| LOCAL | 0.8000 | 0.7733 | 0.7864 | 419 |

## Métricas por classe - BERTIMBAU_NER_BASELINE

| Classe | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| PESSOA | 0.3981 | 0.6171 | 0.4840 | 269 |
| LOCAL | 0.2391 | 0.5609 | 0.3352 | 419 |

## Conclusão

- Modelo vencedor no F1 da validação: **MEU_MODELO_FINE_TUNED**
- Diferença de F1: **+0.4263**
