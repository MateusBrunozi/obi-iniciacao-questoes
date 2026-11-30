# Questões da OBI Iniciação classificadas pela Taxonomia de Bloom

Conjunto de dados com as questões de múltipla escolha das provas da **modalidade Iniciação da Olimpíada Brasileira de Informática (OBI)**, de 2005 a 2024, em formato estruturado. Cada questão é classificada em um nível da Taxonomia de Bloom revisada e acompanhada da justificativa da classificação e da marcação de deduplicação.

## Autores

- **Mateus Brunozi**
- **Nicole Alves Rodrigues**

Os dois fizeram a extração das questões. O conjunto foi construído no Instituto Federal Goiano e é usado nos trabalhos de conclusão de curso dos dois autores.

## Fonte das questões

As questões são da **Olimpíada Brasileira de Informática (OBI)**, promovida pela **Sociedade Brasileira de Computação (SBC)** e organizada pelo Instituto de Computação da Unicamp. As provas são públicas e estão disponíveis em PDF no acervo de anos anteriores do site oficial:

<https://olimpiada.ic.unicamp.br/passadas/> (acesso em 17 mar. 2026)

Este repositório só reúne essas questões em formato estruturado. Os direitos sobre o texto das questões continuam sendo da OBI e da SBC.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `OBI_bloom.csv` | Corpus completo: 2.444 questões, com o nível de Bloom e a justificativa |
| `OBI_bloom_dedup.csv` | Corpus deduplicado: 659 questões |
| `OBI_bloom_dedup_removidas.csv` | As 1.785 questões removidas na deduplicação, com a questão mantida no lugar |
| `classificar_obi.py` | Script da classificação pela Taxonomia de Bloom |
| `deduplicar_obi.py` | Script da deduplicação semântica |

### Colunas de `OBI_bloom.csv` e `OBI_bloom_dedup.csv`

| Coluna | Descrição |
|---|---|
| `id` | Número da questão dentro da prova |
| `contexto` | Texto-base da questão, compartilhado entre as questões de um mesmo bloco |
| `enunciado` | Pergunta |
| `alternativa_A` a `alternativa_E` | Alternativas |
| `resposta_correta` | Gabarito oficial da prova |
| `nível` | Nível da Iniciação: `1`, `2` ou `Júnior` |
| `fase` | Fase da prova, como consta no acervo |
| `ano` | Ano da prova |
| `nivel_bloom` | Nível da Taxonomia de Bloom atribuído |
| `justificativa_bloom` | Justificativa textual da classificação |

O `id` se repete entre provas, porque é o número da questão. Uma questão é identificada pela combinação de `ano`, `fase`, `nível` e `id`.

### Colunas de `OBI_bloom_dedup_removidas.csv`

| Coluna | Descrição |
|---|---|
| `id_removido` | `id` da questão removida |
| `enunciado_removido` | Início do enunciado da questão removida |
| `nivel_bloom_removido` | Nível de Bloom da questão removida |
| `id_mantido` | `id` da questão mantida no grupo |
| `similaridade` | Similaridade de cosseno entre as duas |

## Como o conjunto foi construído

1. **Coleta.** As questões foram extraídas dos PDFs das provas da modalidade Iniciação, de 2005 a 2024. Até 2017 a modalidade tinha os níveis 1 e 2, e o nível Júnior aparece a partir de 2018.
2. **Extração.** A extração foi feita com o apoio de modelos de linguagem: a maior parte com o Gemma 3 de 12 bilhões de parâmetros, executado localmente, e uma parte menor com o Gemini, do Google. Os conjuntos extraídos pelos dois autores foram reunidos em um único arquivo. A fidelidade foi conferida por amostragem: 30 questões foram comparadas com as provas originais, sem divergências.
3. **Classificação.** Cada questão foi classificada em um dos seis níveis da Taxonomia de Bloom revisada (Lembrar, Compreender, Aplicar, Analisar, Avaliar e Criar) pelo modelo Gemma 3 4B, executado localmente via LM Studio com temperatura 0,1 (`classificar_obi.py`). O modelo devolve o nível e uma justificativa, e as duas ficam no corpus. A classificação é automática e não foi revisada por especialistas.
4. **Deduplicação.** As provas reaproveitam contextos entre edições. Foram geradas representações vetoriais de cada questão, a partir dos 200 primeiros caracteres do contexto somados ao enunciado, com o modelo `nomic-embed-text-v1.5`, e calculada a similaridade de cosseno entre todos os pares. Os pares com similaridade igual ou superior a 0,90 foram agrupados, e em cada grupo ficou uma questão por nível de Bloom distinto (`deduplicar_obi.py`). Como os grupos se formam por encadeamento, uma questão removida pode ter similaridade menor que 0,90 com a questão mantida.

## Distribuição por nível de Bloom

| Nível | Corpus completo | Corpus deduplicado |
|---|---:|---:|
| Analisar | 1.208 | 252 |
| Aplicar | 864 | 248 |
| Avaliar | 293 | 114 |
| Compreender | 68 | 38 |
| Lembrar | 10 | 6 |
| Criar | 1 | 1 |
| **Total** | **2.444** | **659** |

## Confiabilidade da classificação

**Use os níveis de Bloom com cautela.** Eles foram atribuídos por um modelo de linguagem de pequeno porte e não foram revisados questão por questão.

Para medir a confiabilidade, Mateus Brunozi classificou manualmente 75 questões do corpus deduplicado. Ele não tinha acesso ao nível dado pelo modelo durante a classificação. As 75 questões eram 50 sorteadas e as 25 usadas como exemplos no gerador de questões do TCC. A concordância com o modelo foi baixa:

| Conjunto | n | Mesmo nível | Até 1 nível de distância | Kappa de Cohen | Kappa ponderado linear |
|---|---:|---:|---:|---:|---:|
| Amostra aleatória | 50 | 48,0% | 92,0% | 0,19 | 0,22 |
| Exemplos do gerador | 25 | 36,0% | 64,0% | 0,20 | 0,20 |

- O erro mais comum é entre **Aplicar** e **Analisar**: 16 das 26 divergências da amostra. Em geral, o modelo classifica como Aplicar questões que a classificação manual pôs em Analisar.
- O modelo atribuiu **Avaliar** a 6 questões da amostra. A classificação manual não colocou nenhuma delas nesse nível. A proporção de Avaliar na tabela acima provavelmente está superestimada.
- Nos níveis com poucas questões (**Lembrar** e **Compreender**), nenhum dos exemplos verificados foi confirmado pela classificação manual.
- A concentração do corpus em Aplicar e Analisar se mantém na classificação manual: 47 das 50 questões da amostra.

A classificação manual foi feita por um único avaliador, então ela não é um padrão de referência definitivo. Para usos que dependam do nível de cada questão, recomenda-se revisar o rótulo antes.

## Observações

- Algumas questões têm `resposta_correta` igual a `*` ou vazia (11 no corpus completo), ou com mais de uma alternativa aceita, como `B ou D`. O valor foi mantido como consta na extração.
- No arquivo de removidas, `id_mantido` traz só o número da questão. A questão mantida deve ser buscada em `OBI_bloom_dedup.csv` pela prova da questão removida.

## Como reproduzir

Requisitos: Python 3.10 ou superior, `pip install pandas requests numpy tqdm` e o [LM Studio](https://lmstudio.ai/) rodando em `http://localhost:1234`.

```
python classificar_obi.py --input OBI_bloom.csv --output OBI_bloom_reclassificado.csv --model google/gemma-3-4b
python deduplicar_obi.py --input OBI_bloom.csv --output OBI_bloom_dedup.csv --threshold 0.90
```

O primeiro comando refaz a classificação a partir das questões do corpus e grava o resultado em um arquivo novo. O segundo refaz a deduplicação. Como a classificação é feita por um modelo de linguagem, uma nova execução pode atribuir níveis diferentes em parte das questões.

## Licença e direitos

Copyright (c) 2026 Mateus Brunozi e Nicole Alves Rodrigues.

A organização estruturada dos dados, o nível de Bloom atribuído, a justificativa
da classificação e a marcação de deduplicação estão licenciados sob a Creative
Commons Atribuição 4.0 Internacional (CC BY 4.0), arquivo `LICENSE`.

O texto das questões é da Olimpíada Brasileira de Informática (OBI) e da
Sociedade Brasileira de Computação (SBC), que mantêm os direitos sobre ele.
As provas originais estão em https://olimpiada.ic.unicamp.br/passadas/.

## Como citar

BRUNOZI, Mateus; RODRIGUES, Nicole Alves. **Questões da OBI Iniciação classificadas pela Taxonomia de Bloom**. 2026. Disponível em: <https://github.com/MateusBrunozi/obi-iniciacao-questoes>.
