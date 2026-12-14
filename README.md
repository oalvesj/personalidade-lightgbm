# Classificacao de Tipos de Personalidade com LightGBM

Modelo de machine learning multiclasse para prever o tipo de personalidade de um individuo (Introvert, Extrovert ou Ambivert) a partir de 29 tracos psicologicos, usando LightGBM com otimizacao de hiperparametros via Optuna. Feito em Python.

## Dataset

Conjunto sintetico com 20.000 registros e 30 colunas (29 features numericas de 0 a 10 e a variavel-alvo `personality_type`), sem valores ausentes. O alvo e multiclasse e balanceado entre as tres categorias (Extrovert, Ambivert e Introvert), garantindo que o modelo nao fique viciado em nenhuma classe.

As features descrevem tracos como energia social, preferencia por tempo sozinho, propensao a conversar, conforto ao falar em publico, gosto por festas, criatividade, adaptabilidade, entre outros.

## Etapas

- Analise exploratoria: distribuicao do alvo e comparacao de tracos por tipo de personalidade
- Preparacao: codificacao do alvo com LabelEncoder e split estratificado treino/teste
- Modelo baseline com LightGBM (parametros padrao)
- Otimizacao de hiperparametros com Optuna (TPESampler) sobre uma particao de validacao
- Modelo final com os melhores hiperparametros e avaliacao no teste
- Analise da importancia das variaveis

## Resultados

| Modelo | Accuracy | F1-macro |
| --- | --- | --- |
| LightGBM (baseline) | 0,996 | 0,996 |
| LightGBM + Optuna | 0,996 | 0,996 |

O LightGBM atingiu acuracia proxima de 0,996 ja no baseline, acertando quase todos os individuos nas tres classes. O ganho da otimizacao foi pequeno porque a base, por ser sintetica e balanceada, ja e muito separavel. As variaveis ligadas a energia social, conforto ao falar em publico, gosto por festas e preferencia por tempo sozinho estao entre as mais importantes, coerente com a definicao de introversao e extroversao. O Optuna com TPESampler permitiu explorar o espaco de hiperparametros de forma eficiente.

## Tecnologias

- Python 3
- Pandas, NumPy
- Matplotlib, Seaborn
- LightGBM
- Optuna
- scikit-learn (metricas, split e LabelEncoder)
- Jupyter Notebook

## Como rodar

1. Instale as dependencias:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn lightgbm optuna
```

2. Abra o notebook `personalidade_lightgbm.ipynb`, selecione o kernel Python e execute todas as celulas. O arquivo `personality_synthetic_dataset.csv` precisa estar na mesma pasta.
