# Previsão de Churn Evitável PME (Amil Saúde) — Databricks

Notebook ponta a ponta para análise exploratória, modelagem, validação *out-of-time*, calibração e priorização comercial de churn evitável na carteira PME, padronizado com o **Template v3 (Anti-Leakage)** e a biblioteca visual **`Editorial`**.

## Arquivos da Branch `churn_pme`

| Arquivo | Finalidade |
|---|---|
| `churn_pme_estudo_de_caso.ipynb` | Notebook final pronto para importar e executar no Databricks |
| `editorial.py` | Biblioteca visual editorial utilizada em todos os gráficos |
| `editorial.mplstyle` | Folha de estilo Matplotlib sincronizada com `editorial.py` |

## Como Importar e Rodar no Databricks

### Opção 1 — Databricks Git Folders / Repos *(Recomendado)*
1. No Databricks, vá em **Workspace → Git Folders → Add Git folder**.
2. Informe o repositório `https://github.com/slwk3000/teste.git` e selecione a branch **`churn_pme`**.
3. Abra `churn_pme_estudo_de_caso.ipynb`, anexe a um cluster (Databricks ML Runtime recomendado) e clique em **Run all**.

### Opção 2 — Import Manual de Arquivo
1. Faça upload de **`churn_pme_estudo_de_caso.ipynb`** e **`editorial.py`** para a **mesma pasta** no Workspace do Databricks.
2. Anexe ao cluster e execute as células em ordem.

## Parâmetros Ajustáveis (Célula 0)

* `TABELA`: `hive_metastore.provisioned_discovery.work_cayo_churn_pme_table`
* `FRAC_DEV`: fração de amostragem do período de desenvolvimento (`0.25` padrão para execução ágil no driver; ajustável até `1.0` conforme RAM disponível).
* `DATA_CORTE_DEV` / `DATA_CORTE_VAL`: cortes temporais padrão (`2025-09-01` e `2025-12-01`), com adaptação automática caso a janela rotulada da tabela mude.

## Principais Correções Aplicadas (vs. Versões Anteriores)

* **Tabela e schema validados:** alinhado exatamente com `work_cayo_churn_pme_table` e colunas confirmadas em produção (`ds_churn`, `ds_motivo_grupo`, 21 numéricas e 7 categóricas).
* **Tipagem segura Spark → Pandas:** projeção de colunas no Spark antes do `.toPandas()`, conversão explícita de `Decimal` para `float64` e normalização de flags categóricas (`fg_coparticipacao`) evitando erro no `SimpleImputer`.
* **Otimização para Databricks Shared Cluster:** `n_jobs=1` no CV/tuning (evitando duplicação de memória no driver e problemas de serialização), amostragem controlada para gráficos/MI/PDP e zero funções customizadas desnecessárias.
* **Correções analíticas e visuais:** correção de `var_vidas_12m` no mapa de calor 2D, comparação de taxa de churn na mesma escala (%), eliminação de erro `showfliers` em violin plots, tratamento de empates na regressão isotônica (Top 10%/20% exatos via `rank`) e padronização de todos os gráficos com `Editorial`.
