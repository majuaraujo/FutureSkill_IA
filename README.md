# FutureSkill IA – Classificação de Cursos com Alta Empregabilidade
---
Maria Julia Araujo Rodrigues – RM 553384
---

## 1. Descrição da Solução
Este projeto integra a Global Solution FIAP 2025 – O Futuro do Trabalho e demonstra como a Inteligência Artificial pode apoiar decisões educacionais.

A aplicação, desenvolvida em Python (IDE PyCharm) com scikit-learn, utiliza um modelo de classificação binária (Logistic Regression) para prever se um curso da plataforma FutureSkill tem alta empregabilidade (1) ou não (0), com base em atributos como carga horária, nível, modalidade, foco, presença de mentoria, certificação e demanda de mercado.

## 3. Objetivo do Projeto
Apoiar a priorização de cursos e trilhas de aprendizagem para o futuro do trabalho, mostrando como modelos simples de IA podem identificar competências mais alinhadas às demandas de empregabilidade digital.

## 4. Tecnologias Utilizadas
- Python 3.9  
- pandas 2.3.3  
- numpy 2.0.2  
- scikit-learn 1.6.1  
- matplotlib 3.9.4  
- joblib 1.5.2  

## 5. Como Executar o Projeto

### 5.1 Ativar o ambiente virtual
```bash
venv\Scripts\activate
```

### 5.2 Instalar dependências
```bash
pip install -r requirements.txt
```

Ou, se preferir:
```bash
pip install pandas numpy scikit-learn matplotlib joblib
```

### 7. Resultados Obtidos
- Acurácia no teste: 100%
- Validação cruzada (5-fold): média 0.95 (± 0.10)
- Predição de exemplo: curso de IA e Dados → alta empregabilidade (95%)

### 8. Estratégia de Machine Learning
1. Criação de dataset simulado com características de cursos FutureSkill.
2. Separação em X (features) e y (rótulo).
3. Pré-processamento com ColumnTransformer:
StandardScaler para variáveis numéricas
OneHotEncoder para variáveis categóricas
4. Treinamento com Logistic Regression (regularização L2). 
5. Avaliação com validação cruzada estratificada (5 dobras). 
6. Predição para um novo curso de exemplo.

### 9. Conexão com o Futuro do Trabalho
A inteligência artificial funciona como um auxílio na seleção de cursos, mostrando aqueles 
que têm mais chance de levar a um emprego. Essa solução destaca a importância de aprender novas
habilidades e melhorar as já existentes como bases para a mudança na carreira no futuro do trabalho.

### 10. Requisitos
pandas
numpy
scikit-learn
matplotlib
joblib

