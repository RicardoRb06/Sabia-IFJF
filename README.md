# Sabiá: Assistente Virtual Universitário

O Sabiá é um chatbot que responde, em português, a perguntas sobre documentos institucionais em PDF, como regulamentos, editais e manuais. Em vez de procurar a informação em vários arquivos, a pessoa pergunta em linguagem natural e recebe uma resposta baseada nos documentos.

Ele é o ponto de partida de um projeto PIBITI do IF Sudeste MG, campus Juiz de Fora, que pretende responder também a perguntas sobre o conteúdo do portal institucional.

## Como rodar

Os comandos abaixo são para o PowerShell. Rode todos na raiz do projeto.

1. Baixe o projeto:

   ```powershell
   git clone -b dev https://github.com/RicardoRb06/Sabia-IFJF.git
   cd Sabia-IFJF
   ```

2. Instale as dependências:

   ```powershell
   uv sync
   ```

3. Crie o arquivo `.env` e preencha com as suas chaves:

   ```powershell
   Copy-Item .env.example .env
   ```

4. Crie a pasta dos documentos e coloque nela pelo menos um PDF com texto selecionável:

   ```powershell
   mkdir src/pdfs
   ```

5. Inicie o app:

   ```powershell
   uv run streamlit run src/app.py
   ```

O app abre em `http://localhost:8501`.
