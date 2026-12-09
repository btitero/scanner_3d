# Scanner 3D de baixo custo — triangulação a laser com mesa giratória

Webcam + laser de linha + mesa giratória (ESP32 e motor de passo). O objeto gira; em cada posição o
programa fotografa com o laser apagado e aceso. Das fotos saem uma **nuvem de pontos bruta** (laser +
silhuetas) e, depois, os **tratamentos** clássico e por deep learning, até a malha final (STL e STEP).

```text
scanner3d/
├─ configuracao.json        ← o ÚNICO lugar com os dados do seu scanner (mesa, câmera, porta, tabuleiros)
├─ requirements.txt
├─ 00_arduino/              firmware do ESP32 (mesa giratória + laser)
├─ 01_calibracao/           câmera, plano do laser e eixo da mesa  → calibracao.json
├─ 02_escaneamento/         testes e captura das fotos             → capturas/<objeto>_<data>/
├─ 03_nuvem_bruta/          etapas 00 a 03: laser + visual hull     → Resultados/<objeto>/<versão>/
├─ 04_tratamento/           etapas 00 a 04: S1, S2, S3 e malha final
└─ exemplos/suzanne/        nuvem bruta de exemplo
```

Os arquivos `*.exemplo.json` mostram o formato do que cada pasta gera (exemplo: Suzanne).

---

## 0. Instalação (uma vez)

**Python 3.12** (Windows). No Prompt de Comando, dentro da pasta `scanner3d`:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Toda vez que abrir um Prompt novo, ative de novo: `.venv\Scripts\activate`.

**Arduino IDE**: instale as placas ESP32 (Espressif) e a biblioteca **AccelStepper**.

---

## 1. Configuração — `configuracao.json`

Os valores que estão no arquivo são do scanner de referência. Troque pelos seus:

| Campo | O que é |
|---|---|
| `mesa_diametro_mm` | Diâmetro do tampo da mesa giratória (ex.: 250). O visual hull procura o objeto até metade disso a partir do eixo. |
| `camera_indice` | Número da webcam (0, 1, 2…). Webcam de notebook costuma ser 0; a externa, 1. |
| `resolucao` | Resolução da webcam, `[largura, altura]`. A calibração só vale nessa resolução. |
| `porta_serial` | Porta do ESP32 (Gerenciador de Dispositivos → Portas COM). |
| `tabuleiro_A` | Tabuleiro da câmera: `cantos` internos e `quadrado_mm` **medido** (5 quadrados com paquímetro ÷ 5). |
| `tabuleiro_B` | Tabuleiro do laser e do eixo: `cantos`, `quadrado_mm` medido, `margem_mm` e `faixa_mm` (margem branca e faixa branca do recorte) e `espessura_mm` (papel + base). |
| `calibracao_giro_max_graus`, `calibracao_passo_graus` | Etapa 3 da calibração: a mesa vai de −giro_max a +giro_max, de passo em passo. |

---

## 2. Firmware — `00_arduino/mesa_giratoria`

1. Abra `mesa_giratoria.ino` no Arduino IDE. Placa: **ESP32 Dev Module**.
2. Confira no topo do arquivo a pinagem (STEP 18, DIR 19, EN 21, LED 23, LASER 25) e o `MICROSTEP` (8), que tem que ser igual ao configurado no driver.
3. Grave no ESP32 e **feche o Monitor Serial** (ele ocupa a porta).

Comandos do firmware (115200 baud): `?` teste · `L1`/`L0` laser · `G <graus>` gira e responde `OK G <ângulo>` quando parou · `A` ângulo atual · `Z` zera o ângulo.

---

## 3. Calibração — `01_calibracao`

1. Imprima `tabuleiros_calibracao_A4.pdf` em **escala 100%** (desligue "ajustar à página"), cole em superfície rígida, meça 5 quadrados de cada tabuleiro e preencha `configuracao.json`.
2. Rode:

```bat
cd 01_calibracao
python calibracao.py
```

| Etapa | O que fazer |
|---|---|
| 1/3 Câmera | Tabuleiro A na mão, a ~20–30 cm. Mude de lugar **e** de inclinação (~30°) e segure parado: a foto sai sozinha (ESPAÇO força). Pontos verdes = cantos já fotografados; cubra a imagem toda. ENTER com 10+ fotos. |
| 2/3 Laser | Tabuleiro B apoiado e parado, com a linha do laser cruzando a faixa branca. ESPAÇO tira a foto apagada e a acesa. Faça 4+ poses mudando inclinação e distância. ENTER. |
| 3/3 Eixo | Tabuleiro B preso firme na mesa, inclinado para a câmera. ESPAÇO: o motor gira sozinho e fotografa. Não toque na mesa. |

No fim aparece o resumo (erro da câmera em px, resíduo do laser e do eixo em mm, laser × eixo em graus) e a pergunta **"Usar esta calibração como ATIVA? [s/N]"**. Com **s**:

- a calibração anterior vai para `historico/<data>/`, com as fotos;
- o novo `calibracao.json` é **copiado sozinho para `02_escaneamento` e `03_nuvem_bruta`**, substituindo a cópia antiga.

Outros comandos: `python calibracao.py --conferir` (recalcula a ativa pelas fotos dela, não grava nada) e `python calibracao.py --distribuir` (copia a ativa de novo para 02 e 03).

> Mexeu na câmera, no laser ou na mesa? Calibre de novo. As versões da nuvem bruta já criadas guardam a calibração com que foram feitas.

---

## 4. Testes e escaneamento — `02_escaneamento`

```bat
cd ..\02_escaneamento
python captura.py --teste motor
python captura.py --teste laser
python captura.py --teste 360
python captura.py suzanne --passo 1
```

- `--teste motor`: gira 10° e mostra quanto a mesa girou (`--graus 5` muda o valor).
- `--teste laser`: foto apagada + acesa; mostra a linha achada em verde e salva as três imagens em `testes\` com data e hora.
- `--teste 360`: uma volta com o laser aceso e imagem ao vivo.
- `suzanne --passo 1`: varredura de 1 em 1 grau (360 posições).

Na varredura:
1. "RETIRE o objeto" → ENTER: fotografa só o fundo (`fundo.jpg`).
2. "COLOQUE o objeto" no centro (linha amarela = eixo da mesa) → ENTER.
3. Em cada posição: foto apagada, foto acesa, gira o passo. Q interrompe.

O passo tem que dividir 360 (0,5 · 1 · 2 · 3 · 4 · 5 · 10…). Opção `--exposicao -6` fixa a exposição.

Saída: `capturas\suzanne_<AAAAMMDD-HHMMSS>\` com `fundo.jpg`, `pos_000_off.jpg`, `pos_000_on.jpg`, … e `metadados.json`.

---

## 5. Nuvem bruta — `03_nuvem_bruta`

```bat
cd ..\03_nuvem_bruta
python etapa_00.py
python etapa_01_laser.py
python etapa_02_visual_hull.py
python etapa_03_fusao.py
```

| Etapa | O que acontece |
|---|---|
| `etapa_00` | Menu: **1** novo objeto/versão · **2** atualizar dimensões · **3** voltar a uma versão existente. Na opção 1: cole o caminho da pasta da captura, nome (ex.: `Suzanne`), versão (ex.: `V1`), passo (o mesmo da captura) e dimensões aproximadas. Cria `Resultados\Suzanne\V1\` com uma cópia da calibração. |
| `etapa_01_laser` | Desenhe um retângulo (ROI) em volta da região do laser e confirme com ENTER. Gera `laser_bruto.ply`. |
| `etapa_02_visual_hull` | ROI incluindo o objeto em **todos** os ângulos. Gera o casco pelas silhuetas (usa `fundo.jpg`). No fim: "Ativar este Visual Hull? (s/n)" → **s**. Opções: `--tampo-auto`, `--voxel 0.5`, `--raio-mm` (padrão = metade de `mesa_diametro_mm`). |
| `etapa_03_fusao` | Junta laser + casco sem descartar medidas → `Nuvem_0_<data>\nuvem_0_bruta.ply`. No visualizador, teclas 1–6 trocam as cores. |

As etapas 01 a 03 trabalham sempre na versão ativada pela `etapa_00`.

---

## 6. Tratamento — `04_tratamento`

```bat
cd ..\04_tratamento
python etapa_00.py "..\03_nuvem_bruta\Resultados\Suzanne\V1"
python etapa_01_s1_classico.py
python etapa_01_s1_deep.py
python etapa_01_s1_final.py
python etapa_02_s2_classico.py
python etapa_02_s2_deep.py
python etapa_03_s3_diagnostico.py
python etapa_03_s3_tratamento.py
python etapa_04_malha_final.py
```

| Etapa | O que faz |
|---|---|
| `etapa_00` | Escolhe a versão a tratar (caminho completo ou relativo) e confere se ela tem calibração, casco e Nuvem_0. |
| `etapa_01_s1_*` | S1: ruído e pontos soltos — clássico (SOR, ROR, MLS) e deep (rede auto-supervisionada treinada na própria nuvem); o `s1_final` aplica a mesma limpeza física às duas. |
| `etapa_02_s2_*` | S2: densidade e lacunas — clássico (Poisson rastreado) e deep (função de distância neural). |
| `etapa_03_s3_*` | S3: diagnóstico de desalinhamento e, por escolha sua (n/r/l/a), o tratamento. |
| `etapa_04_malha_final` | Malha fechada em STL e STEP. |

Cada etapa usa o resultado **mais recente** da anterior. Tudo fica dentro da versão escolhida:
`Resultados\Suzanne\V1\Nuvem_0_…\S1_Classico_…\S1_Final_…\S2_Classico_…\S3_…\S3_Tratamento_…\Malha_…`

---

## 7. Exemplo: Suzanne

A Suzanne é a "cabeça de macaco" do Blender (*Add → Mesh → Monkey*): qualquer pessoa consegue o
modelo digital, imprimir e comparar o escaneamento com ele. Curvas, orelhas finas e concavidades
(olhos, boca) testam bem o scanner.

`exemplos/suzanne/nuvem_0_bruta.ply` é a saída da `etapa_03_fusao` para uma captura de 360 posições
(passo de 1°): 150 177 pontos, sendo 88 915 do laser e 61 262 do visual hull, voxel de 0,5 mm. Abre
no MeshLab, CloudCompare ou Open3D.

---

## 8. O que não vai para o GitHub

O `.gitignore` deixa de fora o que é de cada pessoa: `calibracao.json` e as fotos da calibração,
`capturas\`, `testes\`, `03_nuvem_bruta\Resultados\`, `execucao.json` e `.venv\`.

## 9. Subir para o GitHub (GitHub Desktop)

1. Instale o GitHub Desktop e entre na sua conta.
2. *File → Add local repository* → escolha a pasta `scanner3d` → *create a repository* (se ele oferecer).
3. Confira na lista da esquerda que só aparecem código, `*.exemplo.json`, o PDF e o exemplo da Suzanne.
4. Escreva um resumo (ex.: "primeira versão") → *Commit to main* → *Publish repository*.
