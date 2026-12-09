# 🧠 NEURAL NETWORK LAB

## ✦ Sobre o workshop

O Neural Network Lab foi desenvolvido como parte do workshop desenvolvido para a Residência em IA do Instituto de Pesquisas Eldorado, com a proposta de aproximar os participantes dos conceitos de Inteligência Artificial e Aprendizado de Máquina por meio de experiências práticas.

Mais do que apresentar conceitos teóricos, queremos que você tenha a oportunidade de experimentar, testar possibilidades e observar como diferentes modelos aprendem a partir dos dados.

**A proposta é simples:** aprender fazendo.

#

## ✦ Explore os desafios

O laboratório reúne dois desafios que exploram diferentes abordagens de aprendizado de máquina:

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>01 | Aprendizado supervisionado</h3>
      Uma rede neural será treinada para reconhecer números escritos à mão.
  Você poderá modificar parâmetros, acompanhar o treinamento e testar a capacidade do modelo de identificar imagens.
      
  <strong>O que explorar?</strong>
  <ul>
    <li>Treinamento de uma rede neural MLP</li>
    <li>Funções de ativação</li>
    <li>Épocas e taxa de aprendizado</li>
    <li>Acurácia e perda</li>
  </ul>
</td>
<td width="50%" valign="top">
  <h3>02 | Aprendizado não supervisionado</h3>

  Um experimento voltado à identificação de padrões e estruturas presentes nos dados, sem depender de respostas previamente identificadas.
  
  <strong>O que explorar?</strong>
  <ul>
    <li>Aprendizado a partir dos dados</li>
    <li>Identificação de padrões</li>
    <li>Comportamento do algoritmo</li>
    <li>Análise dos resultados</li>
  </ul>
</td>
  </tr>
</table>

#

## ✦ Sua experiência no laboratório

A experiência foi pensada para que você participe ativamente de cada etapa do processo.

**01. Escolha um desafio**

Selecione a abordagem de aprendizado de máquina que deseja explorar.

**02. Configure o modelo**

Experimente os parâmetros disponíveis e observe como suas escolhas podem influenciar o comportamento do algoritmo.

**03. Execute o treinamento**

Acompanhe o processo de aprendizagem e veja como o modelo evolui.

**04. Teste os resultados**

Utilize o modelo treinado para realizar classificações ou explorar os padrões encontrados.

**05. Analise o desempenho**

Observe as métricas, compare os resultados e entenda o que aconteceu durante o experimento.

Não existe apenas uma configuração possível. Experimente, compare e descubra como suas escolhas influenciam os resultados!

#

## ✦ Como acessar?

O laboratório funciona diretamente no navegador:


<p align="center">
  <a href="https://19loren.github.io/neural-network-lab/">
    <img
      src="https://img.shields.io/badge/ACESSAR%20LABORAT%C3%93RIO-4263eb?style=for-the-badge&labelColor=4263eb"
      alt="Acessar laboratório"
      style="border-radius: 12px;"
    >
  </a>
</p>


1. Clique no botão acima.
2. Aguarde o carregamento da plataforma.
3. Escolha um dos desafios.
4. Comece a explorar!

#

## ✦ Estrutura do projeto

```text
neural-network-lab/
├── data/
│   ├── tbca_som.csv
│   └── digits.json
│
├── index.html
├── style.css
├── script.js
├── prep_data.py
└── README.md
```

### Dados do experimento SOM

O arquivo [`data/tbca_som.csv`](./data/tbca_som.csv) alimenta o desafio não supervisionado de mapa auto-organizável (SOM). Sua fonte imediata é o projeto [`raul-rznd/web-scraping-tbca`](https://github.com/raul-rznd/web-scraping-tbca), que extrai dados da **Tabela Brasileira de Composição de Alimentos (TBCA)** e os disponibiliza em JSON no arquivo `alimentos.txt`. Depois, o grupo CNV filtrou os registros para retirar receitas e alimentos compostos. A TBCA é desenvolvida de forma integrada pela rede BRASILFOODS, Universidade de São Paulo (USP) e Food Research Center (FoRC); consulte também a [página oficial da TBCA](https://www.tbca.net.br/).

O `tbca_som.csv` contém 2.556 alimentos e 63 colunas; as 37 colunas com prefixo `n_` são as variáveis nutricionais usadas como entrada da SOM.


**Normalização:** na preparação da base pelo grupo CNV, os 37 campos `n_` foram normalizados pelo método min-max. A aplicação usa esses valores como estão no CSV e não repete a normalização.

Os campos `grupo` e `descricao` são mantidos para identificar e apresentar os alimentos; não são entradas da SOM.

O arquivo `data/digits.json` é independente: `prep_data.py` o gera a partir do conjunto `load_digits` do scikit-learn, divide treino e teste e divide os valores dos pixels por 16 para colocá-los entre 0 e 1.

#

## ✦ Sobre o desenvolvimento

Projeto desenvolvido por Loren Tavolaro [@19loren](https://github.com/19loren) e Marília Themer [mfloriamthemer-code](https://github.com/mfloriamthemer-code).

Nosso objetivo é tornar o aprendizado sobre redes neurais mais acessível, aproximando a teoria da prática e incentivando a experimentação.
