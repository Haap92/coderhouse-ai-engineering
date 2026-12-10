# Ejercicio 2: abstracción de clientes y configuración

`main.py` define una interfaz `BaseLLMClient`, dos implementaciones asíncronas
y una fábrica que elige el proveedor según `Provider`. `LLMConfig` hereda de
`BaseSettings`: lee variables de entorno y un `.env` de la carpeta desde la que
se ejecuta el programa. Guarda las claves como `SecretStr` y exige al menos
una clave no vacía al construirse. La fábrica comprueba además que esté la
clave del proveedor elegido. Los errores de los SDK se convierten en
`LLMClientError`.

## Ejecutar sin usar créditos

Con Python 3.12 o superior, desde esta carpeta:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Salida esperada:

```text
Cliente de OpenAI creado: OpenAIClient
Error esperado: Falta ANTHROPIC_API_KEY para usar Anthropic
```

La clave `sk-dummy` del ejemplo es ficticia. `main()` no llama a `chat()`, así
que no hace solicitudes a proveedores ni consume créditos. Si después querés
hacer una llamada real, cargá la clave desde el entorno o un archivo `.env`
ignorado por Git, construí `LLMConfig()` sin argumentos y usá
`await client.chat("Tu pregunta")`. La validación comprueba que la clave no
esté vacía; solo el proveedor puede confirmar que sea auténtica.
