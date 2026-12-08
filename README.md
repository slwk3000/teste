# Análise de Justificativas de Recurso de Glosas (Databricks)

Pipeline enxuto, otimizado para **Databricks (PySpark + Delta Lake)** e estruturado no padrão **Template v3 (Anti-Leakage)** com identidade visual **`Editorial`**, para separar o volume de devoluções em duas frentes acionáveis:

1. **Frente 1 — Glosas para Reavaliação na Origem (Sistêmico):** glosas com alta taxa de retorno (recurso sobre o universo glosado) e alta taxa de devolução **pulverizadas entre muitos prestadores** (baixo índice HHI → revisar regra/parametrização na operadora).
2. **Frente 2 — Retornos Suspeitos (Anomalia Concentrada):** justificativas repetitivas, com **baixa aderência semântica à glosa (BERT)** e alta devolução com **forte desvio/concentração em 1 ou poucos prestadores** frente aos demais prestadores na mesma glosa (alto *lift* histórico e/ou TUSS divergente fora do Padrão TISS).

---

## Estrutura dos Arquivos

| Arquivo | Função |
|---|---|
| `01_base_primaria_recurso_glosas.ipynb` | **Base Primária + NLP (BERT):** lê `provisioned_discovery.gcd_estudo_gls_recurso`, `fcust_custo` (universo glosado), `dmogl_motivo_glosa` e `gcd_segmentacoes`; aplica limpeza determinística, mascaramento de entidades (`<data>`, `<valor>`, `<tuss>`, `<num>`), flags TISS, embeddings `paraphrase-multilingual-MiniLM-L12-v2` com cache incremental Delta e gera os painéis analíticos sem *data leakage*. |
| `02_eda_e_modelagem_recurso_glosas.ipynb` | **EDA + Modelagem (Template v3):** auditoria de maturidade (IBNR), split Out-of-Time antes da EDA, funil estatístico completo, separação visual das Frentes 1 e 2, modelagem iterativa (`HistGradientBoostingClassifier` + `IsolationForest`), validação no hold-out, explicabilidade (Permutation Importance / SHAP), *error slicing* vs. guardrail e gravação da triagem final em Delta. |
| `editorial.py` & `editorial.mplstyle` | Biblioteca e estilo visual editorial fixo utilizado em todos os gráficos. |

---

## Ordem de Execução no Databricks

1. Garanta que `provisioned_discovery.gcd_estudo_gls_recurso` esteja atualizada (gerada pelo processo de extração base).
2. Execute **`01_base_primaria_recurso_glosas.ipynb`** (gera `gcd_rg_embeddings_cache`, `gcd_rg_base_primaria`, `gcd_rg_painel_glosa` e `gcd_rg_painel_modelagem`).
3. Execute **`02_eda_e_modelagem_recurso_glosas.ipynb`** (consome os painéis Delta e grava a fila operacional em `provisioned_discovery.gcd_rg_triagem_final`).
