# Chess Vision Studio — Human vs AI

Aplicação desktop para jogar xadrez contra uma IA enquanto as jogadas são executadas fisicamente em um tabuleiro real capturado por webcam.

## Arquitetura

- `backend/vision.py`: captura, calibração, visão computacional e reconhecimento de jogadas.
- `backend/game.py`: PGN e descrição de peças/jogadas.
- `backend/ai.py`: integração assíncrona com OpenAI e validação do movimento retornado.
- `bridge.py`: ponte PySide6 WebChannel entre Python e o frontend.
- `frontend/`: UX HTML/CSS/JavaScript responsiva.
- `main.py`: inicialização da aplicação desktop.

## Instalação

Recomendado: Python 3.10–3.13 em ambiente virtual.

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

Crie `.env` na raiz:

```env
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-5.6-luna
CAMERA_INDEX=1
DEBUG_VISION=false
```

## Executar

```bash
python main.py
```

## Uso

1. Coloque o tabuleiro na posição inicial.
2. Clique nos quatro cantos na ordem: superior esquerdo, superior direito, inferior direito, inferior esquerdo.
3. Espere a calibração terminar.
4. Você joga com as brancas.
5. Faça a jogada física.
6. A IA analisa a posição.
7. A aplicação informa a **peça**, a **origem**, o **destino**, a **notação SAN** e a explicação.
8. Mova fisicamente a peça preta indicada.
9. A webcam confirma o lance e a partida continua.

## Segurança da chave

`.env` está no `.gitignore`. A opção de configurar pela interface mantém a chave apenas na sessão atual e não grava a chave em disco.

## Visão computacional e ruído

A versão atual compara a estrutura da imagem de cada casa com o estado de referência usando correção de brilho, correlação estrutural e um modelo de ruído aprendido durante a calibração. Por padrão, os valores numéricos de diagnóstico ficam ocultos para não poluir a interface. Para diagnóstico avançado, use `DEBUG_VISION=true` no `.env`.

## Observação

O jogador IA atualmente usa a OpenAI para a escolha estratégica do lance. O `python-chess` continua sendo a autoridade para regras e legalidade. Stockfish pode ser incorporado posteriormente como engine de avaliação.

## Calibração

Ao iniciar, a tela entra automaticamente em modo de calibração. Clique diretamente sobre a imagem da webcam nestes pontos:

1. canto superior esquerdo do tabuleiro;
2. canto superior direito;
3. canto inferior direito;
4. canto inferior esquerdo.

O cálculo dos cliques considera a área real da imagem quando o vídeo estiver em `object-fit: contain`, incluindo letterbox. Não clique na área preta fora da imagem.

A interface não usa scroll vertical na página principal. O histórico é mantido dentro do espaço fixo da aplicação para preservar o layout.
