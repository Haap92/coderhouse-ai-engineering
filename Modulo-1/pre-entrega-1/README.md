# Pre-entrega 1: Unified Async LLM Client

Cliente asíncrono de Python 3.14 con una interfaz común para OpenAI, Anthropic y un proveedor `mock` que funciona sin claves ni red. `generate()` devuelve un `ModelResponse` con `provider` y `content`; `stream()` entrega fragmentos con `async for`. Los mensajes y la configuración del modelo se validan con Pydantic.

## Instalación

Desde `Modulo-1/pre-entrega-1`:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
```

La consigna menciona Python 3.12. El proyecto no usa funciones exclusivas de 3.14, pero este entorno local se preparó y probó con 3.14 porque 3.12 no está instalado.

El ejemplo usa `LLM_PROVIDER=mock` y no necesita API keys. Para probar un proveedor real, editá `.env`: elegí `LLM_PROVIDER=openai` o `LLM_PROVIDER=anthropic` y colocá la clave correspondiente. `OPENAI_MODEL` y `ANTHROPIC_MODEL` son opcionales; el ejemplo incluye valores predeterminados. `LLM_TEMPERATURE` se valida entre 0 y 2 y se aplica en los modelos que la admiten. `LLM_MAX_TOKENS` debe ser mayor que 0 y se aplica a ambos proveedores. `.env` está ignorado por Git. Con un proveedor real, cada ejecución hace dos solicitudes y puede consumir créditos.

## Ejecución

```bash
python main.py
```

Para probar el `mock` sin modificar tu `.env` actual:

```bash
LLM_PROVIDER=mock python main.py
```

Pruebas sin consumir créditos:

```bash
python -m unittest -v test_clients.py
```

El script pregunta «¿Qué es la entropía?» dos veces: primero imprime la respuesta completa y luego los fragmentos en streaming. El `mock` reproduce la respuesta fija y las pausas de [cliente_mock.py del profesor](https://github.com/soldiersnake/Comision_102140/blob/main/CLASE_01/cliente_mock.py). Si falta configuración, informa el error sin iniciar solicitudes.

`generate_with_retries()` aplica un timeout de 30 segundos por intento y reintenta hasta 3 veces ante fallos de red, rate limit o timeout, con esperas de 2 y 4 segundos. Los SDK tienen sus reintentos internos desactivados para evitar solicitudes adicionales. Los errores de autenticación y otros rechazos de API no se reintentan. `main.py` muestra el último `LLMClientError` con un código (`authentication`, `network`, `rate_limit`, `timeout` o `api`) sin traceback. El streaming no reintenta después de emitir fragmentos, porque volver a empezar duplicaría parte de la respuesta.

## Uso desde otro módulo

```python
from manager import AsyncLLMManager
from retry import generate_with_retries
from schemas import ChatMessage

client = AsyncLLMManager.create_client()
messages = [ChatMessage(role="user", content="Hola")]
try:
    answer = await generate_with_retries(client, messages)
    print(answer.provider, answer.content)
    async for fragment in client.stream(messages):
        print(fragment, end="")
finally:
    await client.aclose()
```

`ChatMessage.role` admite `system`, `user` y `assistant`. Para Anthropic, los mensajes `system` se envían en el parámetro `system` de su API. `ModelConfig` requiere un nombre de modelo, `temperature` entre 0 y 2 y `max_tokens` mayor que 0. La API actual de Anthropic no admite `temperature`, así que el cliente no la envía. En OpenAI, GPT-6 Luna usa `reasoning_effort="none"` para admitirla; otros modelos GPT-5/6 omiten `temperature` porque su modo de razonamiento puede rechazarla.
