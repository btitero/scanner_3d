
# Scanner 3D de baixo custo: aquisição e processamento de nuvens de pontos

**Trabalho de Conclusão de Curso (TCC)**  
Engenharia de Sistemas Ciber-Físicos  
Pontifícia Universidade Católica de São Paulo (PUC-SP)

## 1. Descrição do projeto

Este repositório reúne os códigos-fonte desenvolvidos para a aquisição, reconstrução e processamento de nuvens de pontos tridimensionais por meio de um scanner óptico de baixo custo, composto por câmera, laser de linha e mesa giratória automatizada.

A reconstrução geométrica combina triangulação a laser e reconstrução por silhuetas (*Visual Hull*), integrando informações complementares sobre a superfície do objeto.

A nuvem de pontos resultante constitui a entrada de duas cadeias de processamento: uma baseada em métodos geométricos clássicos e outra em técnicas de aprendizado profundo (*Deep Learning*).

O objetivo do estudo é comparar essas abordagens quanto à remoção de ruído, à densificação, ao preenchimento de lacunas e à consistência geométrica, culminando na geração de malhas tridimensionais.

## 2. Arquitetura do sistema

O protótipo utiliza uma câmera RGB, um laser de linha e uma mesa giratória acionada por motor de passo NEMA 17, driver TMC2209 e microcontrolador ESP32. A comunicação entre o firmware e a aplicação Python ocorre por interface serial USB.

O processo de reconstrução é organizado nas seguintes etapas:

```mermaid
flowchart TD
    A[Calibração geométrica] --> B[Aquisição angular de imagens]
    B --> C[Triangulação a laser]
    B --> D[Visual Hull]
    C --> E[Fusão geométrica: Nuvem 0]
    D --> E
    E --> F[S1 clássico: filtragem]
    E --> G[S1 neural: filtragem]
    F --> H[Limpeza geométrica comum]
    G --> I[Limpeza geométrica comum]
    H --> J[S2 clássico: Poisson]
    I --> K[S2 neural: SDF]
    J --> L[S3: diagnóstico e tratamento]
    K --> M[S3: diagnóstico e tratamento]
    L --> N[Malha final clássica]
    M --> O[Malha final da cadeia neural]
```

### 2.1. Calibração e aquisição

A calibração determina os parâmetros intrínsecos e de distorção da câmera, a equação do plano laser e a posição, direção e sentido do eixo de rotação da mesa.

Os parâmetros são armazenados em formato JSON e utilizados nas etapas de aquisição e reconstrução.

A captura registra uma imagem de fundo sem o objeto e pares de imagens com laser desligado (`off`) e ligado (`on`) para cada posição angular.

O passo angular é configurável e deve dividir 360°. Uma varredura com passo de 1° corresponde a 360 posições e 720 imagens do objeto, além da imagem de fundo.

### 2.2. Triangulação a laser

A linha projetada é identificada pela subtração do canal vermelho das imagens `on` e `off`, restrita a uma região de interesse (ROI).

A posição horizontal da linha é estimada por centroide ponderado de intensidade, com precisão subpixel.

Após a correção da distorção óptica, os raios de projeção são intersectados com o plano laser calibrado. As coordenadas tridimensionais são transformadas para um referencial comum mediante compensação da rotação da mesa.

As dimensões espaciais são expressas em milímetros.

### 2.3. Reconstrução por silhuetas e fusão geométrica

O método *Visual Hull* estima o volume compatível com as silhuetas do objeto nas diferentes vistas, por projeção e avaliação de uma grade volumétrica.

A reconstrução fornece informações sobre a envoltória externa, incluindo regiões não observadas diretamente pelo laser.

A fusão integra os pontos provenientes do laser e do casco visual em um referencial comum, preservando a identificação de origem e as medidas de entrada.

A saída desta etapa é denominada **Nuvem 0**, utilizada como referência inicial para ambas as cadeias de processamento.

## 3. Processamento e reconstrução de superfície

A metodologia experimental estabelece duas cadeias de processamento independentes, submetidas às mesmas condições iniciais de aquisição e reconstrução geométrica.

| Etapa | Métodos clássicos | Deep Learning |
| --- | --- | --- |
| S1 — Tratamento de ruído | Statistical Outlier Removal (SOR), Radius Outlier Removal (ROR) e Moving Least Squares (MLS). | Rede neural autossupervisionada de ponto cego, com agregação de vizinhança e estimativa da superfície local. |
| S1 — Limpeza geométrica | Remoção de pontos associados à mesa, inconsistências geométricas, redundâncias e componentes isolados. | Mesmos critérios geométricos aplicados à cadeia clássica. |
| S2 — Densificação e lacunas | Screened Poisson, estimação de normais e amostragem de superfície. | Função de distância neural (SDF), representada por uma MLP e regularizada pela equação eikonal. |
| S3 — Consistência geométrica | Diagnóstico entre vistas, comparação laser–casco e correção rígida ou local opcional. | Mesmo procedimento de diagnóstico e tratamento opcional. |
| Reconstrução final | Geração de malha e exportação STL e STEP. | Mesmo procedimento de geração e exportação de malha. |

### 3.1. Processamento clássico

A abordagem clássica emprega operadores estatísticos e geométricos para identificação de pontos discrepantes, suavização de superfícies, densificação e reconstrução tridimensional.

São utilizados os seguintes métodos:

- **Statistical Outlier Removal (SOR):** identificação de pontos discrepantes por meio da distribuição estatística das distâncias entre vizinhos.
- **Radius Outlier Removal (ROR):** remoção de pontos com suporte insuficiente de vizinhança.
- **Moving Least Squares (MLS):** suavização geométrica mediante aproximação local da superfície.
- **Screened Poisson:** reconstrução de superfícies a partir da distribuição espacial dos pontos e de suas normais.
- **Iterative Closest Point (ICP):** registro e diagnóstico de inconsistências geométricas.
- **Marching Cubes:** extração de superfícies a partir de representações volumétricas.

### 3.2. Processamento baseado em Deep Learning

A abordagem neural investiga a utilização de modelos de aprendizado profundo aplicados diretamente às nuvens de pontos adquiridas pelo protótipo.

Na etapa S1, o treinamento ocorre sobre a própria nuvem adquirida, sem necessidade de pesos pré-treinados ou bases de dados externas.

A rede estima a posição do ponto a partir de sua vizinhança local, excluindo o próprio ponto da agregação de vizinhos.

Na etapa S2, a superfície é representada implicitamente por uma função de distância neural (*Signed Distance Function — SDF*).

A superfície reconstruída corresponde ao conjunto de nível zero da função aprendida. Os pontos candidatos são projetados sobre essa superfície e submetidos aos critérios geométricos empregados no método clássico.

Esses critérios incluem limites de distância à nuvem existente e restrições associadas ao casco visual e à mesa.

As cadeias de processamento possuem caráter híbrido, uma vez que os métodos neurais são integrados a operações geométricas convencionais.

### 3.3. Reconstrução de malhas

A etapa final combina reconstrução por Poisson, discretização volumétrica e Marching Cubes, com fechamento da base não observada.

Os modelos resultantes são exportados nos formatos STL e STEP.

A representação STEP é constituída por faces planas, não correspondendo a uma reconstrução por superfícies paramétricas ajustadas.

## 4. Organização do repositório

```text
scanner_3d/
├── 00_arduino/
│   └── mesa_giratoria/
│       └── mesa_giratoria.ino
├── 01_calibracao/
│   ├── calibracao.py
│   ├── calibracao.exemplo.json
│   └── tabuleiros_calibracao_A4.pdf
├── 02_escaneamento/
│   ├── captura.py
│   └── metadados.exemplo.json
├── 03_nuvem_bruta/
│   ├── etapa_00.py
│   ├── etapa_01_laser.py
│   ├── etapa_02_visual_hull.py
│   ├── etapa_03_fusao.py
│   └── execucao.exemplo.json
├── 04_tratamento/
│   ├── etapa_00.py
│   ├── etapa_01_s1_classico.py
│   ├── etapa_01_s1_deep.py
│   ├── etapa_01_s1_final.py
│   ├── etapa_02_s2_classico.py
│   ├── etapa_02_s2_deep.py
│   ├── etapa_03_s3_diagnostico.py
│   ├── etapa_03_s3_tratamento.py
│   ├── etapa_04_malha_final.py
│   └── execucao.exemplo.json
├── exemplos/
│   └── suzanne/
│       └── nuvem_0_bruta.ply
├── configuracao.json
├── requirements.txt
├── .gitignore
└── README.md
```

| Diretório | Descrição |
| --- | --- |
| `00_arduino` | Firmware responsável pelo controle da mesa giratória e do laser. |
| `01_calibracao` | Calibração da câmera, plano laser e eixo de rotação. |
| `02_escaneamento` | Aquisição automatizada das imagens. |
| `03_nuvem_bruta` | Reconstrução geométrica e fusão das nuvens de pontos. |
| `04_tratamento` | Processamento clássico, neural e reconstrução de malhas. |
| `exemplos` | Dados experimentais disponibilizados para visualização. |

## 5. Ambiente computacional

### 5.1. Hardware

| Componente | Especificação |
| --- | --- |
| Microcontrolador | ESP32 |
| Motor de passo | NEMA 17 |
| Driver | MKS TMC2209 |
| Câmera | Multilaser Webcam WC-051 |
| Sistema óptico | Laser de linha |
| Sistema mecânico | Mesa giratória automatizada |
| Alimentação do motor | Fonte 12 V / 5 A |
| Comunicação | Interface serial USB |

### 5.2. Software e bibliotecas

O ambiente computacional de referência utiliza Python 3.12 em Windows.

O desenvolvimento do firmware utiliza Arduino IDE, suporte à arquitetura ESP32 e biblioteca AccelStepper.

| Biblioteca | Aplicação |
| --- | --- |
| NumPy | Operações matriciais e processamento numérico. |
| SciPy | Operações geométricas, vizinhanças e processamento volumétrico. |
| OpenCV | Calibração, aquisição, segmentação e projeção de imagens. |
| PySerial | Comunicação serial com o microcontrolador. |
| Open3D | Processamento e reconstrução de nuvens de pontos. |
| PyTorch | Implementação e treinamento dos modelos neurais. |
| scikit-image | Reconstrução de malhas por Marching Cubes. |

### 5.3. Dependências

As dependências computacionais estão relacionadas no arquivo `requirements.txt`.

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## 6. Configuração e execução

### 6.1. Configuração do sistema

O arquivo `configuracao.json` centraliza os parâmetros físicos e computacionais utilizados durante a aquisição e calibração.

Entre os parâmetros configuráveis estão:

- Diâmetro da mesa giratória.
- Índice e resolução da câmera.
- Porta de comunicação serial.
- Dimensões dos tabuleiros de calibração.
- Amplitude e passo angular.
- Parâmetros associados à calibração do eixo de rotação.

Os parâmetros devem corresponder ao arranjo físico empregado durante a aquisição.

### 6.2. Firmware e controle

| Função | GPIO |
| --- | --- |
| STEP | 18 |
| DIR | 19 |
| ENABLE | 21 |
| LED | 23 |
| LASER | 25 |

A configuração de referência utiliza 200 passos por revolução, microstepping de 1/8 e relação de transmissão de 1:1.

A comunicação serial opera a 115200 baud.

### 6.3. Calibração e aquisição

A calibração compreende três fases: câmera, plano laser e eixo da mesa giratória.

```bash
cd 01_calibracao
python calibracao.py

cd ../02_escaneamento
python captura.py --teste motor
python captura.py --teste laser
python captura.py --teste 360
python captura.py suzanne --passo 1
```

A aquisição gera um diretório contendo:

- Imagem de fundo.
- Imagens com laser desligado.
- Imagens com laser ligado.
- Metadados da aquisição.

### 6.4. Reconstrução geométrica

A partir da raiz do repositório:

```bash
cd 03_nuvem_bruta

python etapa_00.py
python etapa_01_laser.py
python etapa_02_visual_hull.py
python etapa_03_fusao.py
```

A etapa de inicialização estabelece os parâmetros da execução, incluindo identificação do objeto, versão, passo angular, dimensões aproximadas e dados de calibração.

Os resultados são organizados por objeto e versão experimental.

### 6.5. Processamento comparativo

A partir da raiz do repositório, considerando uma execução completa identificada como `Suzanne/V1`:

```bash
cd 04_tratamento

python etapa_00.py "../03_nuvem_bruta/Resultados/Suzanne/V1"

python etapa_01_s1_classico.py
python etapa_01_s1_deep.py
python etapa_01_s1_final.py

python etapa_02_s2_classico.py
python etapa_02_s2_deep.py

python etapa_03_s3_diagnostico.py
python etapa_03_s3_tratamento.py

python etapa_04_malha_final.py
```

Os módulos utilizam os resultados produzidos pelas etapas precedentes, mantendo arquivos intermediários, parâmetros experimentais e registros de diagnóstico.

Essa estrutura permite a rastreabilidade das transformações aplicadas à nuvem de pontos ao longo do processamento.

## 7. Exemplo experimental: Suzanne

O repositório inclui uma nuvem de pontos bruta obtida a partir do modelo Suzanne, disponível no Blender.

A geometria apresenta superfícies curvas, regiões côncavas e estruturas finas, permitindo investigar limitações de visibilidade, aquisição e reconstrução tridimensional.

| Parâmetro | Valor |
| --- | ---: |
| Passo angular | 1° |
| Posições angulares | 360 |
| Pontos provenientes da triangulação a laser | 88.915 |
| Pontos provenientes do Visual Hull | 61.262 |
| Total de pontos | 150.177 |
| Resolução voxelar | 0,5 mm |

**Arquivo experimental:** [nuvem_0_bruta.ply](exemplos/suzanne/nuvem_0_bruta.ply)

O arquivo contém coordenadas tridimensionais e atributos RGB, podendo ser visualizado em ferramentas como:

- Open3D
- CloudCompare
- MeshLab

Os quantitativos apresentados caracterizam a aquisição experimental e não constituem, isoladamente, medidas de precisão dimensional.

O exemplo disponibilizado destina-se à visualização da nuvem bruta. A execução integral das etapas de tratamento requer os demais artefatos intermediários da reconstrução.

## 8. Limitações e reprodutibilidade científica

A reconstrução tridimensional está sujeita às limitações físicas e computacionais associadas ao sistema de aquisição.

- A triangulação depende da visibilidade simultânea da linha laser e da câmera, da qualidade da calibração e das propriedades ópticas do objeto.
- O Visual Hull não recupera concavidades que não se manifestam nas silhuetas observadas.
- A densificação e o fechamento de superfícies introduzem geometria estimada computacionalmente.
- Pontos inferidos não equivalem a novas medições físicas.
- Os diagnósticos de consistência interna não substituem a comparação com uma referência geométrica independente para avaliação da exatidão absoluta.
- As dependências computacionais não possuem versões fixadas no arquivo requirements.txt. As condições do ambiente devem ser registradas durante as avaliações experimentais.

A organização modular do projeto permite a execução independente das etapas, a comparação entre abordagens e o acompanhamento das transformações geométricas aplicadas aos dados.

Arquivos de calibração ativa, imagens de aquisição, ambientes virtuais e resultados intermediários locais são excluídos do versionamento pelo arquivo `.gitignore`.

Os arquivos `*.exemplo.json` documentam a estrutura dos dados utilizados pelo sistema.
