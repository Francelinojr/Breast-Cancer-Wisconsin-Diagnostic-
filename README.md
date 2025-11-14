# Breast-Cancer-Wisconsin-Diagnostic-
O projeto consiste na implementação, análise e comparação de três modelos de aprendizagem de máquina — Redes Neurais, Árvores de Decisão e Máquinas de Vetores de Suporte (SVM) — para a classificação de tumores de mama como benignos ou malignos, utilizando o conjunto de dados Breast Cancer Wisconsin (Diagnostic).

# INTRODUÇÃO

O presente relatório detalha o desenvolvimento de um projeto prático na disciplina de
Aprendizagem de Máquina, cujo objetivo é aplicar os conceitos teóricos abordados em um
problema de classificação de relevância social. O projeto consiste na implementação, análise e
comparação de três modelos de aprendizagem de máquina — Redes Neurais, Árvores de
Decisão e Máquinas de Vetores de Suporte (SVM) — para a classificação de tumores de mama
como benignos ou malignos, utilizando o conjunto de dados Breast Cancer Wisconsin
(Diagnostic).
Este documento está estruturado de acordo com as diretrizes do projeto, abrangendo desde a
análise e preparação dos dados até a implementação e avaliação de cada modelo, culminando
na escolha do classificador de melhor desempenho para o problema em questão. A
metodologia segue as boas práticas da área, com foco na justificativa das decisões tomadas
em cada etapa do processo.

# DATASET

O conjunto de dados utilizado é o Breast Cancer Wisconsin (Diagnostic), obtido a partir do
repositório de Machine Learning da UCI e disponibilizado no arquivo wdbc.data.csv. Este
dataset é amplamente utilizado na comunidade acadêmica para problemas de classificação
binária.

# Descrição do Dataset

As características do dataset foram computadas a partir de imagens digitalizadas de aspirados
por agulha fina (PAAF) de massas mamárias. O diagnóstico (variável alvo) classifica as massas
em duas categorias: M (Maligno) e B (Benigno).
Conforme a análise exploratória realizada, o dataset possui as seguintes dimensões:

Descrição                    Valor
Número de Amostras (N)       1069
Número de Parâmetros (p)     30

As 30 características (parâmetros) representam a média, o erro padrão e o "pior" valor de 10
atributos extraídos das imagens. A coluna de id foi desconsiderada por não possuir valor
preditivo.

# Análise Exploratória Inicial

A análise inicial revelou a seguinte distribuição de classes:
● Benigno (B): 671 amostras
● Maligno (M): 398 amostras
O dataset não apresentou valores ausentes, simplificando a etapa de limpeza de dados.

# TRATAMENTO DE DADOS BÁSICO
Seguindo as diretrizes do projeto, a etapa de tratamento de dados foi fundamental para
preparar o dataset para a modelagem.

#  Construção da Matriz X e Vetor Y

Os dados foram separados em uma Matriz de Features (X), com as 30 colunas de
características, e um Vetor Alvo (y), com o diagnóstico. A variável alvo categórica foi codificada
para formato numérico (M=1, B=0).
# Separação em Treinamento e Teste

O conjunto de dados foi dividido em 80% para treinamento e 20% para teste, utilizando
random_state=42 para garantir a reprodutibilidade. Essa proporção é adequada para o
tamanho do dataset, garantindo dados suficientes para o aprendizado e uma amostra
independente para avaliação final. A regra de "não mexer no teste" foi estritamente seguida.

# Normalização/Padronização dos Dados

Foi aplicada a Normalização (MinMaxScaler) sobre as features. A justificativa para esta
escolha é que Redes Neurais frequentemente convergem mais rápido com dados de entrada
em uma escala pequena e fixa como [0, 1], e o SVM também se beneficia de dados
escalonados. O scaler foi ajustado (.fit()) exclusivamente com os dados de treino e depois
aplicado (.transform()) a ambos os conjuntos, de treino e de teste, evitando vazamento de
dados.

# IMPLEMENTAÇÃO DOS MODELOS

A seguir, são detalhados a implementação e os resultados de cada um dos três modelos de
classificação.

# Modelo Baseado em Rede Neural (Keras)

# Arquitetura e Justificativa
O modelo foi construído com Keras, com uma arquitetura de duas camadas ocultas (64 e 32 neurônios com ativação ReLU) e uma camada de saída
Sigmoid para classificação binária. O otimizador adam e a perda binary_crossentropy foram
utilizados. O treinamento foi configurado com batch_size=32 e um critério de Early Stopping
para evitar overfitting.

# Análise de Overfitting (E_in e E_out) 

Os erros do modelo final, restaurado da melhor época pelo Early Stopping, foram:
● E_in: 0.0094
● E_out: 0.0187
A pequena diferença entre os erros indica que o modelo generalizou bem e que o Early
Stopping foi eficaz em prevenir o overfitting.
Análise de Overfitting:

<img width="651" height="416" alt="image" src="https://github.com/user-attachments/assets/638783d7-1997-4d77-aba6-bb40350636df" />

# Métricas de Qualidade

Métrica      Valor
Acurácia     0.9813
Precisão     1.0000
Recall       0.9500
F1-Score     0.9744

# Modelo de Árvore de Decisão

<img width="1298" height="803" alt="image" src="https://github.com/user-attachments/assets/4dd77463-dae4-4abb-a999-a45534273b25" />

# Aplicando Cost-Complexity Pruning:

<img width="1296" height="427" alt="image" src="https://github.com/user-attachments/assets/3632d920-c3ef-4d35-b1dd-548decdcf871" />

# Construção e Regularização (Poda) 

O modelo foi implementado com DecisionTreeClassifier e, para evitar o overfitting, foi aplicada a Poda de Complexidade de
Custo Mínimo. O parâmetro ccp_alpha foi otimizado via validação cruzada, resultando em um
valor ótimo de 0.001754, que gerou uma árvore final com 12 folhas e 6 de profundidade.
4.2.2 Análise de Overfitting (E_in e E_out) Os erros para a árvore podada e otimizada foram:
● E_in: 0.0070
● E_out: 0.0467
A poda foi eficaz em reduzir o overfitting da árvore inicial, diminuindo o erro de teste.

# Árvore de Decisão Otimizada:

<img width="1603" height="822" alt="image" src="https://github.com/user-attachments/assets/bebff371-7d73-4faa-a95e-2037101c8d5f" />

# Métricas de Qualidade

Métrica      Valor
Acurácia     0.9533
Precisão     0.9605
Recall       0.9125
F1-Score     0.9359

# Modelo de Máquina de Vetores de Suporte (SVM)

# Construção e Regularização (Grid Search) 

O modelo SVM com kernel RBF foi
otimizado com GridSearchCV para encontrar os melhores hiperparâmetros C (regularização) e
gamma (influência dos exemplos). Os melhores valores encontrados foram C=10 e
gamma=0.01.

# Análise de Generalização (E_in, E_out e Vetores de Suporte) 

Os erros e a complexidade do modelo otimizado foram:

● E_in:   0.0082
● E_out:  0.0140
● Vetores de Suporte: 60

<img width="1154" height="719" alt="image" src="https://github.com/user-attachments/assets/b06feae4-5cb5-4629-9b56-f23477f03cc4" />

O baixo número de vetores de suporte e a pequena diferença entre E_in e E_out (0.0058)
indicam uma excelente capacidade de generalização, conforme a teoria de VC para SVMs.

# Métricas de Qualidade

Métrica      Valor
Acurácia     0.9860
Precisão     1.0000
Recall       0.9625
F1-Score     0.9809

# ESCOLHA DO MELHOR MODELO

A seleção final foi baseada na comparação direta do desempenho dos três modelos otimizados
no conjunto de teste, conforme a Tabela 1.

Tabela 1 – Comparação de desempenho dos modelos

Modelo         Acurácia      Precisão       Recall       F1-Score
Rede Neural    0.9813        1.0000         0.9500       0.9744
Árvore de 
Decisão        0.9533        0.9605         0.9125       0.9359
SVM            0.9860        1.0000         0.9625       0.9809
Fonte: Dados da pesquisa (2025).

Justificativa da Escolha: A escolha do melhor modelo recai, conclusivamente, sobre o SVM.
A performance ponderada do SVM se destacou ao alcançar a maior acurácia e o maior
F1-Score. Mais importante, ele atingiu o equilíbrio ideal para a aplicabilidade prática do
problema: uma precisão de 100%, garantindo ausência de falso-positivos, aliada ao recall
mais alto (96.25%), minimizando o risco de falso-negativos. Embora seja um modelo
"caixa-preta", seu ganho em métricas críticas justifica a escolha sobre a interpretabilidade da
Árvore de Decisão. A complexidade computacional do Grid Search foi um investimento
justificado pela superioridade e confiabilidade do modelo final.

<img width="1262" height="850" alt="image" src="https://github.com/user-attachments/assets/6c8578c7-eb52-4053-8aca-8cb56dfddf0d" />

# CONCLUSÃO

Este projeto demonstrou com sucesso a aplicação e a avaliação rigorosa de três algoritmos de
aprendizagem de máquina para a classificação de câncer de mama. A metodologia, desde o
pré-processing até a validação, seguiu uma estrutura robusta que permitiu uma comparação
justa e informada.
O modelo SVM emergiu como o classificador de melhor desempenho, alcançando a
performance mais alta e mais balanceada no conjunto de teste, além de demonstrar excelente
capacidade de generalização. A Rede Neural e a Árvore de Decisão também se mostraram
modelos eficazes, mas foram superados pelo SVM em métricas de importância crítica para o
diagnóstico médico.
O desenvolvimento deste projeto permitiu solidificar os conhecimentos teóricos da disciplina em
uma aplicação prática e relevante, reforçando a importância de uma metodologia estruturada
para a construção de soluções de aprendizado de máquina eficazes e confiáveis.

# Matriz de confusão - SVM:

<img width="982" height="747" alt="image" src="https://github.com/user-attachments/assets/84b98062-b5fc-48b1-9f74-1afc7e680235" />

# Validação Cruzada:

<img width="1280" height="758" alt="image" src="https://github.com/user-attachments/assets/ea4b3117-125e-4ab9-a74a-2dde978e0d71" />




