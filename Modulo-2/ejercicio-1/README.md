# Refactorización a LCEL asíncrono

Este ejercicio recibe `{"pregunta": "..."}` y compone `ChatPromptTemplate | ChatOpenAI | StrOutputParser`. La llamada `await chain.ainvoke(...)` devuelve un `str` y se imprime como texto plano.

## Ejecutar

Desde este directorio:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Editá `.env` y reemplazá **literalmente** `tu_clave_de_openai` por tu clave API real de OpenAI. El texto de ejemplo produce un error `401`. Después ejecutá:

```bash
python main.py
```

Podés cambiar la pregunta modificando el valor de `"pregunta"` en `main.py`. La clave del diccionario debe seguir coincidiendo con `{pregunta}` en el prompt.
